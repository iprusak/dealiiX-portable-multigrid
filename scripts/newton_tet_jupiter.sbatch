#!/bin/bash
#SBATCH --job-name=newton-tet
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=newton-tet-jupiter-%j.out

# The twin of newton_tet_alex.sbatch on one H100 of JUPITER: Newton's method on
# the beam with tetrahedra (source/newton_elasticity_tet) against hexahedra
# (source/newton_elasticity), same grid of vertices (4 n x n x n cells with
# n = 2^r, 5 tetrahedra per cell), polynomial multigrid with one MueLu V-cycle
# on degree 1, CG. Builds the two drivers first (needs a deal.II with
# Tpetra + MueLu); the peak of the GPU memory is printed per run. Submit from
# the root of the clone.
#
#   MATERIALS="svk ogden"
#   DEGREES="2 3"
#   REFINEMENTS="4 5"  r of the hexahedra, n = 2^r of the tetrahedra
#   LOAD_STEPS=4
#   OPTIONS="--pmg --coarse=amg --outer=cg --newton-rel=1e-8"
#   RUN_TIMEOUT=1200   seconds per program run
#   BUILD=$PWD/build-jupiter-newton
#   DEAL_II_DIR=$WORK/dealii/dealii-trilinos

BUILD=${BUILD:-$PWD/build-jupiter-newton}
MATERIALS=${MATERIALS:-"svk ogden"}
DEGREES=${DEGREES:-"2 3"}
REFINEMENTS=${REFINEMENTS:-"4 5"}
LOAD_STEPS=${LOAD_STEPS:-4}
OPTIONS=${OPTIONS:-"--pmg --coarse=amg --outer=cg --newton-rel=1e-8"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}

source scripts/jupiter/env.sh "${DEAL_II_DIR:-$WORK/dealii/dealii-trilinos}"
export UCX_NUM_PPN=4
# mpicxx must call nvcc_wrapper (the one of the Kokkos deal.II was built with)
export OMPI_CXX=${OMPI_CXX:-$(dirname "$kokkos_lib")/bin/nvcc_wrapper}
echo "OMPI_CXX=$OMPI_CXX"
case $OMPI_CXX in
  *nvcc_wrapper) ;;
  *) echo "OMPI_CXX is not an nvcc_wrapper"; exit 1 ;;
esac
grep -hE 'DEAL_II_TRILINOS_WITH_TPETRA_MUELU$' "$DEAL_II_DIR"/include/deal.II/base/config.h ||
  { echo "deal.II in $DEAL_II_DIR has no MueLu"; exit 1; }

cmake -S . -B "$BUILD" -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DPORTABLE_MULTIGRID_DRIVERS=ON > /dev/null || exit 1
cmake --build "$BUILD" -j 2 --target source.newton_elasticity_tet source.newton_elasticity || exit 1

TET=$BUILD/source/newton_elasticity_tet/program
HEX=$BUILD/source/newton_elasticity/program
ldd $TET | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

SAMPLES=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$SAMPLES" &
SAMPLER=$!

summary=""
run()
{
  local name=$1
  shift
  local start_line=$(wc -l < "$SAMPLES")
  echo
  echo "=============== $name"
  timeout $RUN_TIMEOUT srun --mpi=pspmix --ntasks=1 --cpus-per-task=72 --cpu-bind=cores \
    --gpu-bind=closest "$@"
  local status=$?
  local peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
  echo "peak GPU memory during the run: $peak MiB (of $total)"
  summary="$summary\n$name: exit $status, peak $peak MiB"
}

for material in $MATERIALS; do
  # the body force for a deflection of about a quarter of the length
  case $material in
    svk) g=3e-3 ;;
    ogden) g=16 ;;
  esac
  for degree in $DEGREES; do
    for r in $REFINEMENTS; do
      n=$((2 ** r))
      run "tet $material degree $degree n $n" \
        $TET $degree $n $LOAD_STEPS $g 1e-10 --material=$material $OPTIONS
      run "hex $material degree $degree r $r" \
        $HEX $degree $r $LOAD_STEPS $g 1e-10 0 --material=$material $OPTIONS
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"

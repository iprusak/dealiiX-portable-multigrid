#!/bin/bash
#SBATCH --job-name=newton-tet
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=newton-tet-jupiter-%j.out

# Newton's method on the beam with tetrahedra (source/newton_elasticity_tet)
# against hexahedra (source/newton_elasticity) on one H100 of JUPITER: the same
# grid of vertices (4 n x n x n cells with n = 2^r, 5 tetrahedra per cell),
# polynomial multigrid with one MueLu V-cycle on degree 1. The defaults are the
# fastest configuration found on Alex: Ogden storage level 5, one AMG hierarchy
# for all load steps, extrapolated initial guess. Variants:
#   reference     all in double (build BUILD)
#   <outer>:<amg> residual in double, p-multigrid levels in float, linearization
#                 data stored once in float; the outer CG (--tangent=) and the
#                 MueLu hierarchy in double or float (builds BUILD-mixed,
#                 BUILD-mixed-amgf)
# Builds the drivers first (needs a deal.II with Tpetra + MueLu); the peak of
# the GPU memory is printed per run. Submit from the root of the clone.
#
#   VARIANTS="reference double:double double:float float:double float:float"
#   MATERIALS="svk ogden"
#   DEGREES="2 3"
#   REFINEMENTS="5 6"  r of the hexahedra, n = 2^r of the tetrahedra
#   LOAD_STEPS=10
#   CG_TOL=1e-6        relative, per Newton step
#   OPTIONS="--pmg --coarse=amg --outer=cg --amg-adaptive=3 --first-step=0.01 --extrapolate --newton-rel=1e-8"
#   RUN_TIMEOUT=1200   seconds per program run
#   BUILD=$PWD/build-jupiter-newton
#   DEAL_II_DIR=$WORK/dealii/dealii-trilinos

BUILD=${BUILD:-$PWD/build-jupiter-newton}
VARIANTS=${VARIANTS:-"reference double:double double:float float:double float:float"}
MATERIALS=${MATERIALS:-"svk ogden"}
DEGREES=${DEGREES:-"2 3"}
REFINEMENTS=${REFINEMENTS:-"5 6"}
LOAD_STEPS=${LOAD_STEPS:-10}
CG_TOL=${CG_TOL:-1e-6}
OPTIONS=${OPTIONS:-"--pmg --coarse=amg --outer=cg --amg-adaptive=3 --first-step=0.01 --extrapolate --newton-rel=1e-8"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}

source scripts/jupiter/env.sh "${DEAL_II_DIR:-$WORK/dealii/dealii-trilinos}"
export UCX_NUM_PPN=4
# mpicxx must call the nvcc_wrapper of the Kokkos deal.II was built with,
# whatever the login environment has set
export OMPI_CXX=$(dirname "$kokkos_lib")/bin/nvcc_wrapper
echo "OMPI_CXX=$OMPI_CXX"
[ -x "$OMPI_CXX" ] || { echo "no nvcc_wrapper at $OMPI_CXX"; exit 1; }
grep -hE 'DEAL_II_TRILINOS_WITH_TPETRA_MUELU$' "$DEAL_II_DIR"/include/deal.II/base/config.h ||
  { echo "deal.II in $DEAL_II_DIR has no MueLu"; exit 1; }

# sets dir (build), number (levels), data (float storage), amg and tangent
set_variant()
{
  dir=$BUILD-mixed number=float data=ON amg=double tangent=double
  case $1 in
    reference) dir=$BUILD number=double data=OFF ;;
    double:double) ;;
    double:float) dir=$BUILD-mixed-amgf amg=float ;;
    float:double) tangent=float ;;
    float:float) dir=$BUILD-mixed-amgf amg=float tangent=float ;;
    *) echo "unknown variant $1"; exit 1 ;;
  esac
}

if ! grep -qE '^#define DEAL_II_TRILINOS_WITH_TPETRA_INST_FLOAT' "$DEAL_II_DIR"/include/deal.II/base/config.h; then
  case "$VARIANTS " in
    *":float "*) echo "deal.II in $DEAL_II_DIR has no Tpetra in float"; exit 1 ;;
  esac
fi

for variant in $VARIANTS; do
  set_variant $variant
  cmake -S . -B "$dir" -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_BUILD_TYPE=Release \
    -DPORTABLE_MULTIGRID_DRIVERS=ON -DPORTABLE_MULTIGRID_BENCHMARKS=OFF \
    -DNEWTON_ELASTICITY_PMG_NUMBER=$number -DNEWTON_ELASTICITY_OGDEN_LEVEL=5 \
    -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=$data \
    -DNEWTON_ELASTICITY_AMG_NUMBER=$amg > /dev/null || exit 1
  cmake --build "$dir" -j 2 --target source.newton_elasticity_tet source.newton_elasticity || exit 1
  ldd "$dir/source/newton_elasticity_tet/program" | grep -E 'libdeal_II|libkokkoscore'
done

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)

SAMPLES=$(mktemp)
# one call per sample: the output of nvidia-smi -lms is buffered
while :; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 0.5
done > "$SAMPLES" 2> /dev/null &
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
  echo "exit $status, peak GPU memory during the run: $peak MiB (of $total)"
  summary="$summary\n$name: exit $status, peak $peak MiB"
}

# the sizes outermost: a time limit cuts off the largest runs only
for r in $REFINEMENTS; do
  n=$((2 ** r))
  for material in $MATERIALS; do
    # the body force for a deflection of about a quarter of the length
    case $material in
      svk) g=3e-3 ;;
      ogden) g=16 ;;
    esac
    for degree in $DEGREES; do
      for variant in $VARIANTS; do
        set_variant $variant
        run "$variant tet $material degree $degree n $n" \
          $dir/source/newton_elasticity_tet/program $degree $n $LOAD_STEPS $g $CG_TOL \
          --material=$material $OPTIONS --tangent=$tangent
        run "$variant hex $material degree $degree r $r" \
          $dir/source/newton_elasticity/program $degree $r $LOAD_STEPS $g $CG_TOL 0 \
          --material=$material $OPTIONS --tangent=$tangent
      done
    done
  done
done

kill $SAMPLER
rm -f "$SAMPLES"

echo
echo "=============== summary"
echo -e "$summary"

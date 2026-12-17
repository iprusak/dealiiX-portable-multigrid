#!/bin/bash -l
#SBATCH --job-name=tight-partitioner
#SBATCH --account=project_465002929
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=tight-partitioner-lumi-%j.out

# LUMI counterpart of tight_partitioner_alex.sbatch: LaplaceOperatorBK3 and its
# multigrid solver on up to 8 GPUs (MI250X dies) of one node, ghosts = DoFs of
# the owned cells (NEW) against all DoFs of the ghost cells (OLD), both built
# here with their own, identical driver (poisson_cube_bk3).
#   1. the BK3 and multigrid tests of NEW, on 1, 2 and 4 ranks
#   2. exchange, vmult and CG with a multigrid V-cycle, the versions after each
#      other at every size; tables of the times
#   3. the sizes that may run out of memory, on 8 ranks; tables again
# GPUs 2k and 2k+1 are the two dies of one MI250X.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has the two commits
#   OLD=1ce07cb  NEW=f04b3f0
#   SCRIPTS=origin/tight-partitioner    commit of the table script
#   IPC_CACHE=1000    MPICH_GPU_IPC_CACHE_MAX_SIZE. With the default of Cray
#     MPICH, 50, the V-cycle is up to 6 times slower on 8 GPUs and some runs end
#     in a GPU memory access fault (jobs 24588127, 24588481, 24589301).
#   DIR=$DX_BUILD/tight-partitioner-ipc$IPC_CACHE    sources, builds and logs,
#     removed first
#   DEGREES="1 2 3 4"  RANKS="8 4 2"  N_SMOOTH=5  OVERLAP=0
#   SIZES="6.4e4 2.5e5 1e6 4e6 1.6e7"    DoFs per GPU
#   MAX_CELLS=5000000    per rank in part 2, host memory (p=1: no 1.6e7)
#   TOP_RANKS=8  TOP="4:1.3e8,6.7e7 3:1.3e8,6.7e7 2:1.3e8,6.7e7 1:1.6e7"
#     degree:sizes, tried until one fits; " ": none
#   RUN_TIMEOUT=900   seconds per program run
#   ENV=/project/project_465002929/ivan/lumi-build/env-lumi.sh

source "${ENV:-/project/project_465002929/ivan/lumi-build/env-lumi.sh}"
SRC=${SRC:-$SLURM_SUBMIT_DIR}
SCRIPTS=${SCRIPTS:-origin/tight-partitioner}
IPC_CACHE=${IPC_CACHE:-1000}
DIR=${DIR:-$DX_BUILD/tight-partitioner-ipc$IPC_CACHE}
DEGREES=${DEGREES:-"1 2 3 4"}
RANKS=${RANKS:-"8 4 2"}
N_SMOOTH=${N_SMOOTH:-5}
OVERLAP=${OVERLAP:-0}
SIZES=${SIZES:-"6.4e4 2.5e5 1e6 4e6 1.6e7"}
MAX_CELLS=${MAX_CELLS:-5000000}
TOP_RANKS=${TOP_RANKS:-8}
TOP=${TOP:-"4:1.3e8,6.7e7 3:1.3e8,6.7e7 2:1.3e8,6.7e7 1:1.6e7"}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
NUMDIFF_DIR=${NUMDIFF_DIR:-$DX_ROOT/sw/numdiff}
versions="old new"
declare -A commit=([old]=${OLD:-1ce07cb} [new]=${NEW:-f04b3f0})

# 7 cores next to the GPU with the number of the local rank, which is the one
# that Kokkos selects (core 0 of each group of 8 is not available)
CPU_BIND=${CPU_BIND:-mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000}
# srun options for $1 ranks. A step only gets the cores that it asks for: ask
# for all 56, for the mask to be allowed with fewer than 8 ranks, too.
step() {
  echo "--ntasks=$1 --ntasks-per-node=$1 --cpus-per-task=$((56 / $1)) --cpu-bind=$CPU_BIND"
}
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_IPC_CACHE_MAX_SIZE=$IPC_CACHE
export OMP_NUM_THREADS=1

echo "$(hostname)   $(date)"
env | grep "^MPICH_GPU"
# without it deal.II sends device data through host buffers
grep "DEAL_II_MPI_WITH_DEVICE_SUPPORT" "$DX_DEALII/include/deal.II/base/config.h"
[ -x "$NUMDIFF_DIR/bin/numdiff" ] || { echo "no numdiff in $NUMDIFF_DIR"; exit 1; }

# the pinning, before the long builds
for ranks in $RANKS $TOP_RANKS; do
  echo "cores of $ranks ranks:"
  srun $(step $ranks) bash -c 'echo "  rank $SLURM_LOCALID: $(taskset -cp $$)"' || exit 1
done

case "$(basename "$DIR")" in
  tight-partitioner*) ;;
  *) echo "not removing DIR=$DIR: the name has to match tight-partitioner*" >&2; exit 1 ;;
esac
echo "removing $DIR"
rm -rf "$DIR"
mkdir -p "$DIR/run"
for version in $versions; do
  git -C "$SRC" log -1 --format="$version %H %s" ${commit[$version]} -- || exit 1
  mkdir -p "$DIR/$version"
  git -C "$SRC" archive ${commit[$version]} | tar -x -C "$DIR/$version"
  [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
done

git -C "$SRC" show $SCRIPTS:scripts/tight_partitioner_table.py > "$DIR/table.py" || exit 1

driver=performance_tests/poisson_cube_multigrid
configure=(-DDEAL_II_DIR="$DX_DEALII" -DCMAKE_CXX_COMPILER=${CXX_COMPILER:-CC}
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="$DX_GTL")
for version in $versions; do
  (cmake -S "$DIR/$version/$driver" -B "$DIR/build-$version" "${configure[@]}" \
     -DMG_VARIANTS=poisson_cube_bk3 &&
     cmake --build "$DIR/build-$version") > "$DIR/build-$version.log" 2>&1 &
done

failed=0
echo; echo "=============== tests   $(date)"
cmake -S "$DIR/new/tests" -B "$DIR/tests" "${configure[@]}" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=900 -DTESTSUITE_MPIEXEC=srun \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--cpus-per-task=1;--overlap;--cpu-bind=none" \
  > "$DIR/tests.log" 2>&1 || { cat "$DIR/tests.log"; exit 1; }
# without numdiff deal.II drops every output test without an error
tests="bk3|gmg_01|pmg_01"
n_tests=$(ctest --test-dir "$DIR/tests" -N -R "$tests" | grep -c "bk3.*mpirun=4")
echo "BK3 tests on 4 ranks registered: $n_tests"
[ "$n_tests" -ge 4 ] || { echo "expected 4"; failed=$((failed + 1)); }
ctest --test-dir "$DIR/tests" -j 8 --output-on-failure -R "$tests" \
  || failed=$((failed + 1))

wait
for version in $versions; do
  if [ ! -x "$DIR/build-$version/poisson_cube_bk3" ]; then
    grep -nE "error:|undefined" "$DIR/build-$version.log" | head -n 30
    tail -n 30 "$DIR/build-$version.log"; echo "$version does not compile"; exit 1
  fi
done
ldd "$DIR/build-new/poisson_cube_bk3" | grep -E "deal_II|kokkoscore|mpi|amdhip"

cd "$DIR/run" || exit 1

# run version ranks degree size-per-GPU; the doubling mesh has a size in every
# window of a factor 2
run() {
  local name=$1-np$2-p$3-$4
  local min max status
  read -r min max < <(python3 -c "n = $2 * $4; print(int(0.71 * n), int(1.42 * n))")
  echo "--- $1"
  timeout -k 20 $RUN_TIMEOUT srun $(step $2) "$DIR/build-$1/poisson_cube_bk3" \
    $3 $min $max $N_SMOOTH $N_SMOOTH d $OVERLAP > $name.log 2>&1
  status=$?
  grep -A 1 -E "mv_outer|mv_ghost_only" $name.log | grep -v "^--"
  # without a working MPI the ranks are independent programs
  if [ $status -eq 0 ] && ! grep -qE "^Number of MPI ranks: +$2$" $name.log; then
    echo "$name: not on $2 ranks"
    status=1
  fi
  [ $status -eq 0 ] || { echo "$name: exit $status"; grep -iE "alloc|error|killed" $name.log | head -n 5; }
  return $status
}

tables() {
  echo; echo "=============== old against new, times in ms   $(date)"
  python3 "$DIR/table.py"
}

echo; echo "=============== timings   $(date)"
for ranks in $RANKS; do
  for degree in $DEGREES; do
    for size in $SIZES; do
      python3 -c "exit($size / $degree**3 > $MAX_CELLS)" || continue
      echo; echo "=============== $ranks GPUs, degree $degree, $size DoFs per GPU"
      for version in $versions; do
        run $version $ranks $degree $size || failed=$((failed + 1))
      done
    done
  done
done
tables || failed=$((failed + 1))

# these may run out of memory: not a failure of the job
if [ -n "${TOP// }" ]; then
  for entry in $TOP; do
    degree=${entry%%:*}
    for version in $versions; do
      for size in $(echo ${entry#*:} | tr ',' ' '); do
        echo; echo "=============== $TOP_RANKS GPUs, degree $degree, $size DoFs per GPU (top)   $(date)"
        run $version $TOP_RANKS $degree $size && break
      done
    done
  done
  tables || failed=$((failed + 1))
fi

echo; echo "failed: $failed   $(date)"
[ $failed -eq 0 ]

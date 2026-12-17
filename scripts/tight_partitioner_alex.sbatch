#!/bin/bash -l
#SBATCH --job-name=tight-partitioner
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=128
#SBATCH --time=03:00:00
#SBATCH --output=tight-partitioner-alex-%j.out

# LaplaceOperatorBK3 and its multigrid solver on several A100s: ghosts = DoFs
# of the owned cells (COMMIT) against all DoFs of the ghost cells (BASE), both
# built here with their own, identical driver (poisson_cube_bk3).
#   1. the BK3 and multigrid tests of COMMIT, on 1, 2 and 4 ranks
#   2. exchange, vmult and CG with a multigrid V-cycle, BASE and COMMIT after
#      each other at every size; 8 ranks form a 2x2x2 partition
#   3. the largest size per GPU, last because its setup is slow
# The tables compare the times, CG iterations and reductions. "compute only"
# runs the same kernels in both versions: its ratio shows the noise.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has COMMIT and BASE
#   COMMIT=origin/tight-partitioner  BASE=1ce07cb
#   TEST_DIR=$HOME/codes/tight-partitioner-test    sources and builds, removed first
#   DEGREES="1 2 3 4"  RANKS="2 4 8"  N_SMOOTH=5  OVERLAP=0
#   SIZES="6.4e4 2.5e5 1e6 4e6 1.6e7"    DoFs per GPU
#   TOP_RANKS=8  TOP_DEGREES="2 3 4"  TOP_SIZES="1.3e8 6.7e7"  tried until one
#     fits; not p=1, its 1.3e8 cells per rank are too many for the host
#   RUN_TIMEOUT=1500   seconds per program run
#   ENV=$HOME/sw/env-alex-a100.sh

SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-origin/tight-partitioner}
BASE=${BASE:-1ce07cb}
TEST_DIR=${TEST_DIR:-$HOME/codes/tight-partitioner-test}
DEGREES=${DEGREES:-"1 2 3 4"}
RANKS=${RANKS:-"2 4 8"}
N_SMOOTH=${N_SMOOTH:-5}
OVERLAP=${OVERLAP:-0}
SIZES=${SIZES:-"6.4e4 2.5e5 1e6 4e6 1.6e7"}
TOP_RANKS=${TOP_RANKS:-8}
TOP_DEGREES=${TOP_DEGREES:-"2 3 4"}
TOP_SIZES=${TOP_SIZES:-"1.3e8 6.7e7"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1500}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi topo -m
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
# without it deal.II sends device data through host buffers
grep "DEAL_II_MPI_WITH_DEVICE_SUPPORT" "$DX_DEALII/include/deal.II/base/config.h"

new=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
old=$(git -C "$SRC" rev-parse --verify "$BASE^{commit}") || exit 1
git -C "$SRC" log -1 --format='new %H %s' "$new"
git -C "$SRC" log -1 --format='old %H %s' "$old"

# only a directory of this script ($WORK is the user's whole work directory)
case "$(basename "$TEST_DIR")" in
  tight-partitioner-*) ;;
  *) echo "TEST_DIR=$TEST_DIR does not end in tight-partitioner-<name>" >&2; exit 1 ;;
esac
echo "removing $TEST_DIR"
rm -rf "$TEST_DIR"
mkdir -p "$TEST_DIR/new" "$TEST_DIR/old" "$TEST_DIR/run"
git -C "$SRC" archive "$new" | tar -x -C "$TEST_DIR/new" || exit 1
git -C "$SRC" archive "$old" | tar -x -C "$TEST_DIR/old" || exit 1
driver=performance_tests/poisson_cube_multigrid

for version in old new; do
  (cmake -S "$TEST_DIR/$version/$driver" -B "$TEST_DIR/build-$version" -DDEAL_II_DIR="$DX_DEALII" \
     -DCMAKE_BUILD_TYPE=Release -DMG_VARIANTS=poisson_cube_bk3 \
     && cmake --build "$TEST_DIR/build-$version") > "$TEST_DIR/build-$version.log" 2>&1 &
done

failed=0
echo; echo "=============== tests"
cmake -S "$TEST_DIR/new/tests" -B "$TEST_DIR/tests" -DDEAL_II_DIR="$DX_DEALII" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=1800 -DTESTSUITE_MPIEXEC=mpiexec \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--oversubscribe;--bind-to;none" > "$TEST_DIR/tests.log" 2>&1 \
  || { cat "$TEST_DIR/tests.log"; exit 1; }
tests="bk3|gmg_01|pmg_01"
n_tests=$(ctest --test-dir "$TEST_DIR/tests" -N -R "$tests" | grep -c "bk3.*mpirun=4")
echo "BK3 tests on 4 ranks registered: $n_tests"
[ "$n_tests" -ge 4 ] || { echo "expected 4"; failed=$((failed + 1)); }
ctest --test-dir "$TEST_DIR/tests" -j 16 --output-on-failure -R "$tests" || failed=$((failed + 1))

wait
for version in old new; do
  if [ ! -x "$TEST_DIR/build-$version/poisson_cube_bk3" ]; then
    tail -n 60 "$TEST_DIR/build-$version.log"; echo "$version does not compile"; exit 1
  fi
done

cd "$TEST_DIR/run" || exit 1

# run version ranks degree size-per-GPU; the doubling mesh has a size in every
# window of a factor 2
run() {
  local name=$1-np$2-p$3-$4
  local min max
  read -r min max < <(python3 -c "n = $2 * $4; print(int(0.71 * n), int(1.42 * n))")
  echo "--- $1"
  timeout -k 20 $RUN_TIMEOUT mpiexec --oversubscribe --bind-to none -np $2 \
    "$TEST_DIR/build-$1/poisson_cube_bk3" $3 $min $max $N_SMOOTH $N_SMOOTH d $OVERLAP > $name.log 2>&1
  local status=$?
  grep -A 1 -E "mv_outer|mv_ghost_only" $name.log | grep -v "^--"
  [ $status -eq 0 ] || { echo "$name: exit $status"; grep -iE "alloc|error" $name.log | head -n 5; }
  return $status
}

for ranks in $RANKS; do
  for degree in $DEGREES; do
    for size in $SIZES; do
      echo; echo "=============== $ranks GPUs, degree $degree, $size DoFs per GPU"
      for version in old new; do
        run $version $ranks $degree $size || failed=$((failed + 1))
      done
    done
  done
done

# the top sizes may run out of memory: not a failure of the job. The tables
# come first, in case the time limit ends the job here.
if [ -n "${TOP_SIZES// }" ]; then
  echo; echo "=============== old against new without the top sizes, times in ms"
  python3 "$TEST_DIR/new/scripts/tight_partitioner_table.py"
fi
for degree in $TOP_DEGREES; do
  for version in old new; do
    for size in $TOP_SIZES; do
      echo; echo "=============== $TOP_RANKS GPUs, degree $degree, $size DoFs per GPU (top)"
      run $version $TOP_RANKS $degree $size && break
    done
  done
done

echo; echo "=============== old against new, times in ms"
python3 "$TEST_DIR/new/scripts/tight_partitioner_table.py" || failed=$((failed + 1))

echo; echo "failed: $failed"
[ $failed -eq 0 ]

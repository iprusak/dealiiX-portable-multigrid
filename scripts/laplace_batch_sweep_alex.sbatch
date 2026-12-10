#!/bin/bash -l
#SBATCH --job-name=laplace-batch-sweep
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=05:00:00
#SBATCH --output=laplace-batch-sweep-alex-%j.out

# The vmult variants of performance_tests/abstracted_batched_laplace (BK3 and
# the batched FEEvaluation ones) on the deformed doubling mesh of one size in
# [MIN_DOFS, MAX_DOFS) for cells_per_batch = BATCHES (0 = the current rule),
# per degree, on one A100 (40 GB) of Alex: the data for a batch-size rule.
# Builds the program first (on the compute node).
#
#   SRC=$HOME/codes/dealiiX-portable-benchmark-kernel   BUILD=$SRC/build-a100
#   DEGREES="1 2 3 4 5 6"   BATCHES="0 1 2 3 4 6 8 12 16 24 32"
#   MIN_DOFS=20000000   MAX_DOFS=40000000   RUN_TIMEOUT=900
#   ENV=$HOME/sw/env-alex-a100.sh

SRC=${SRC:-$HOME/codes/dealiiX-portable-benchmark-kernel}
BUILD=${BUILD:-$SRC/build-a100}
DEGREES=${DEGREES:-"1 2 3 4 5 6"}
BATCHES=${BATCHES:-"0 1 2 3 4 6 8 12 16 24 32"}
MIN_DOFS=${MIN_DOFS:-20000000}
MAX_DOFS=${MAX_DOFS:-40000000}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
echo "host $(hostname), OMPI_CXX=$OMPI_CXX"
git -C "$SRC" log -1 --format='commit %H (%D)'

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR="$DX_DEALII" \
    -DPORTABLE_MULTIGRID_DRIVERS=OFF || exit 1
fi
cmake --build "$BUILD" --target performance_tests.abstracted_batched_laplace -j 16 || exit 1

PROGRAM=$BUILD/performance_tests/abstracted_batched_laplace/program
cuobjdump --list-elf "$PROGRAM" | grep -q sm_80 || { echo "no sm_80 code in $PROGRAM"; exit 1; }
ldd $PROGRAM | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

summary=""
for degree in $DEGREES; do
  for batch in $BATCHES; do
    echo
    echo "=============== degree $degree, cells_per_batch $batch"
    timeout $RUN_TIMEOUT $PROGRAM 3 $degree $MIN_DOFS $MAX_DOFS d d $batch
    status=$?
    summary="$summary\ndegree $degree batch $batch: exit $status"
  done
done

echo
echo "=============== summary"
echo -e "$summary"

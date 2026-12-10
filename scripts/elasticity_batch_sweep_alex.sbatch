#!/bin/bash -l
#SBATCH --job-name=elasticity-batch-sweep
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=elasticity-batch-sweep-alex-%j.out

# All vmult variants of performance_tests/elasticity_residual at one mesh size
# for cells_per_batch = BATCHES (0 = the current rule), per material and
# degree, on one A100 (40 GB) of Alex: the data for a batch-size rule.
# vmult_dealii and vmult_portable ignore cells_per_batch. Uses an existing
# build (scripts/elasticity_vmult_portable_alex.sbatch).
#
#   BUILD=$HOME/codes/dealiiX-portable-benchmark-kernel/build-a100
#   MATERIALS="linear svk ogden"   DEGREES="1 2 3 4"
#   BATCHES="0 1 2 3 4 5 6 8"      DOFS=2e7   REPS=20   RUN_TIMEOUT=900
#   ENV=$HOME/sw/env-alex-a100.sh

BUILD=${BUILD:-$HOME/codes/dealiiX-portable-benchmark-kernel/build-a100}
MATERIALS=${MATERIALS:-"linear svk ogden"}
DEGREES=${DEGREES:-"1 2 3 4"}
BATCHES=${BATCHES:-"0 1 2 3 4 5 6 8"}
DOFS=${DOFS:-2e7}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

source "$ENV"
PROGRAM=$BUILD/performance_tests/elasticity_residual/program
ldd $PROGRAM | grep -E 'libdeal_II|libkokkoscore'
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

summary=""
for material in $MATERIALS; do
  for degree in $DEGREES; do
    for batch in $BATCHES; do
      echo
      echo "=============== $material, degree $degree, cells_per_batch $batch, target $DOFS DoFs"
      timeout $RUN_TIMEOUT $PROGRAM $degree $DOFS $REPS $batch $material
      status=$?
      summary="$summary\n$material degree $degree batch $batch: exit $status"
    done
  done
done

echo
echo "=============== summary"
echo -e "$summary"

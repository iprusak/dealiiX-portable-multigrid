#!/bin/bash -l
#SBATCH --job-name=elasticity-levels
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=elasticity-levels-alex-%j.out

# Throughput of the hexahedral elasticity operators at one size on one A100:
# performance_tests/elasticity_residual of COMMIT, built here, every material
# and degree REPEATS times (the A100 has two performance states that switch
# between runs).
#
#   COMMIT=<hash>            commit to build, required (a hash, not a branch)
#   SRC=$SLURM_SUBMIT_DIR    clone that has the commit
#   TEST_DIR=$HOME/codes/elasticity-levels-test-$SLURM_JOB_ID   source and
#     build; must not exist yet, nothing is deleted. Not called WORK: the login
#     profile on Alex sets that to the work directory.
#   ENV_FILE=$HOME/sw/env-alex-a100.sh   modules and paths of the build

SRC=${SRC:-$SLURM_SUBMIT_DIR}
TEST_DIR=${TEST_DIR:-$HOME/codes/elasticity-levels-test-${SLURM_JOB_ID:-$$}}
ENV_FILE=${ENV_FILE:-$HOME/sw/env-alex-a100.sh}
MATERIALS=${MATERIALS:-"linear svk svk0 ogden ogden0 ogden5"}
DEGREES=${DEGREES:-"2 4"}
DOFS=${DOFS:-3.2e7}
REPEATS=${REPEATS:-2}
REPS=${REPS:-20}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}

if [ -z "$COMMIT" ]; then
  echo "COMMIT=<hash> is required" >&2
  exit 1
fi

source "$ENV_FILE"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
grep "DEAL_II_WITH_64BIT_INDICES" "$DX_DEALII/include/deal.II/base/config.h"

echo "test directory: $TEST_DIR"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/source" || exit 1
git -C "$SRC" archive "$COMMIT" | tar -x -C "$TEST_DIR/source" || exit 1
echo "commit: $(git -C "$SRC" log -1 --format='%H %s' "$COMMIT")"
cmake -S "$TEST_DIR/source/performance_tests/elasticity_residual" -B "$TEST_DIR/build" \
  -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
  -DELASTICITY_RESIDUAL_MATERIALS="${MATERIALS// /;}" \
  -DELASTICITY_RESIDUAL_DEGREES="${DEGREES// /;}" || exit 1
cmake --build "$TEST_DIR/build" --target program -j 16 || exit 1

failed=0
for ((r = 0; r < REPEATS; ++r)); do
  for degree in $DEGREES; do
    for material in $MATERIALS; do
      echo
      echo "=============== repeat $r, degree $degree, $material, target $DOFS DoFs"
      timeout "$RUN_TIMEOUT" "$TEST_DIR/build/program" "$degree" "$DOFS" "$REPS" 0 "$material"
      status=$?
      echo "exit $status"
      [ $status -ne 0 ] && failed=$((failed + 1))
    done
  done
done

echo
echo "failed: $failed"
exit $((failed > 0))

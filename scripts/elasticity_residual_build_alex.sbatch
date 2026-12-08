#!/bin/bash -l
#SBATCH --job-name=elasticity-residual-build
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=elasticity-residual-build-alex-%j.out

# Builds performance_tests/elasticity_residual on a compute node of Alex, once
# per number type (ELASTICITY_RESIDUAL_NUMBER) in BUILD_PREFIX-<number>, then
# runs each program once at a small size: the header line prints the number
# type, "rel. difference" and "non-finite" check the result. Exits nonzero if a
# build or a check run fails, so that timing jobs can wait for it:
#   BUILDJOB=$(sbatch --parsable scripts/elasticity_residual_build_alex.sbatch)
#   BUILD=$PWD/build-a100-float sbatch --dependency=afterok:$BUILDJOB \
#     scripts/elasticity_residual_alex.sbatch
# Submit from the repository.
#
#   NUMBERS="double float"
#   MATERIALS="linear;svk;svk0;ogden;ogden0;ogden2;ogden3;ogden4;ogden5"
#   DEGREES="2;4"
#   BUILD_PREFIX=build-a100
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced

NUMBERS=${NUMBERS:-"double float"}
MATERIALS=${MATERIALS:-"linear;svk;svk0;ogden;ogden0;ogden2;ogden3;ogden4;ogden5"}
DEGREES=${DEGREES:-"2;4"}
BUILD_PREFIX=${BUILD_PREFIX:-build-a100}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

cd "$SLURM_SUBMIT_DIR"
source "$ENV"
echo "OMPI_CXX=$OMPI_CXX"
[ -x "$OMPI_CXX" ] || { echo "OMPI_CXX is not nvcc_wrapper: no device code"; exit 1; }
hostname
git log --oneline -1

for number in $NUMBERS; do
  build=$BUILD_PREFIX-$number
  echo
  echo "=============== build $build"
  cmake -S . -B "$build" -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
    -DPORTABLE_MULTIGRID_DRIVERS=OFF -DELASTICITY_RESIDUAL_NUMBER="$number" \
    -DELASTICITY_RESIDUAL_MATERIALS="$MATERIALS" -DELASTICITY_RESIDUAL_DEGREES="$DEGREES" ||
    exit 1
  cmake --build "$build" --target performance_tests.elasticity_residual -j "$SLURM_CPUS_PER_TASK" ||
    exit 1
done

for number in $NUMBERS; do
  build=$BUILD_PREFIX-$number
  echo
  echo "=============== check $build"
  cuobjdump --list-elf $(find "$build" -name "instantiation_*.cc.o" | head -1)
  material=$(echo "$MATERIALS" | tr ';' ' ' | awk '{ print $NF }')
  degree=$(echo "$DEGREES" | tr ';' ' ' | awk '{ print $1 }')
  "$build"/performance_tests/elasticity_residual/program $degree 1e6 3 0 $material || exit 1
done

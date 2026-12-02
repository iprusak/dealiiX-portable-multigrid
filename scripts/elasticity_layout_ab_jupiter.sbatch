#!/bin/bash
#SBATCH --job-name=elasticity-layout
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
#SBATCH --output=elasticity-layout-%j.out

# The stored linearization data component by component (LayoutLeft, BUILD_LEFT)
# against point by point (PORTABLE_ELASTICITY_LINEARIZATION_LAYOUT_RIGHT,
# BUILD_RIGHT): performance_tests/elasticity_residual of both builds, one after
# the other on the same 4 H100, per degree, size and material.
#
#   DEGREES="2 4"
#   MATERIALS="svk ogden ogden2 ogden3 ogden4 ogden5"
#   DOFS="6.4e7 5.12e8"   total DoFs (targets)
#   REPS=20
#   BUILD_LEFT=$HOME/codes/dealiiX-portable-multigrid/build-elasticity-levels
#   BUILD_RIGHT=$HOME/codes/dealiiX-portable-multigrid/build-layout-right

BUILD_LEFT=${BUILD_LEFT:-$HOME/codes/dealiiX-portable-multigrid/build-elasticity-levels}
BUILD_RIGHT=${BUILD_RIGHT:-$HOME/codes/dealiiX-portable-multigrid/build-layout-right}
DEGREES=${DEGREES:-"2 4"}
MATERIALS=${MATERIALS:-"svk ogden ogden2 ogden3 ogden4 ogden5"}
DOFS=${DOFS:-"6.4e7 5.12e8"}
REPS=${REPS:-20}

cd "$(dirname "$BUILD_RIGHT")"
source scripts/jupiter/env.sh "${DEAL_II_DIR:-$WORK/dealii/dealii-master}"
export UCX_NUM_PPN=4

for degree in $DEGREES; do
  for dofs in $DOFS; do
    for material in $MATERIALS; do
      for layout in left right; do
        build=$BUILD_LEFT
        [ $layout = right ] && build=$BUILD_RIGHT
        echo
        echo "=============== degree $degree, $material, $dofs DoFs, layout $layout"
        timeout 900 srun --mpi=pspmix --ntasks=4 --cpus-per-task=72 --cpu-bind=cores \
          --gpu-bind=closest $build/performance_tests/elasticity_residual/program \
          $degree $dofs $REPS 0 $material
        echo "exit $?"
      done
    done
  done
done

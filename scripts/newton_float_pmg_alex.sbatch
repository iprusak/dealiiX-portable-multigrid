#!/bin/bash -l
#SBATCH --job-name=newton-float-pmg
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=newton-float-pmg-alex-%j.out

# The Newton driver with the p-multigrid levels in double and in float
# (NEWTON_ELASTICITY_PMG_NUMBER; MueLu in double either way) on one A100 of
# Alex: builds source/newton_elasticity once per number type in
# BUILD_PREFIX-<number>, then runs the case below with each build.
# Submit from the repository: sbatch scripts/newton_float_pmg_alex.sbatch
#
#   DEGREE=2           polynomial degree
#   MATERIAL=ogden     svk or ogden
#   MESH=$PWD/../dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh
#   EXTRA=""           further driver options
#   BUILD_PREFIX=build-a100-newton
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced
# The case: the alveolar SVK case of the ExaDG comparison (isotropic stretch,
# 20 + 1 load steps, tolerances 1e-6), p-multigrid with one MueLu V-cycle on
# degree 1, the AMG rebuilt once per load step.

DEGREE=${DEGREE:-2}
MATERIAL=${MATERIAL:-ogden}
MESH=${MESH:-$SLURM_SUBMIT_DIR/../dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh}
EXTRA=${EXTRA:-}
BUILD_PREFIX=${BUILD_PREFIX:-build-a100-newton}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}

cd "$SLURM_SUBMIT_DIR"
source "$ENV"
echo "OMPI_CXX=$OMPI_CXX"
[ -x "$OMPI_CXX" ] || { echo "OMPI_CXX is not nvcc_wrapper: no device code"; exit 1; }
[ -f "$MESH" ] || { echo "missing mesh $MESH"; exit 1; }
hostname
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv

# both builds at once, half of the cores each
pids=""
for number in double float; do
  build=$BUILD_PREFIX-$number
  (cmake -S . -B "$build" -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
     -DPORTABLE_MULTIGRID_BENCHMARKS=OFF -DNEWTON_ELASTICITY_PMG_NUMBER="$number" \
     > "$build.configure.log" &&
     cmake --build "$build" --target source.newton_elasticity -j $((SLURM_CPUS_PER_TASK / 2)) \
     > "$build.build.log") &
  pids="$pids $!"
done
for pid in $pids; do
  wait $pid || { echo "build failed, see $BUILD_PREFIX-*.log"; exit 1; }
done

# bash's time: /usr/bin/time is missing on the compute nodes
TIMEFORMAT="wall time %R s"
for number in double float; do
  echo
  echo "=============== levels in $number"
  time \
    "$BUILD_PREFIX-$number"/source/newton_elasticity/program $DEGREE 0 20 0 1e-6 0 \
    --mesh="$MESH" --stretch=0.4938015821857216 --youngs=5.46e3 --material=$MATERIAL \
    --first-step=0.01 --extrapolate --cg-abs=1e-6 --newton-abs=1e-6 --newton-rel=1e-6 \
    --pmg --coarse=amg --amg-every=100 --device-memory $EXTRA
done

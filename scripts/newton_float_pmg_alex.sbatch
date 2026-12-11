#!/bin/bash -l
#SBATCH --job-name=newton-float-pmg
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=newton-float-pmg-alex-%j.out

# The Newton driver with the p-multigrid levels in double and in float
# (NEWTON_ELASTICITY_PMG_NUMBER; MueLu in the number type AMG below) on one A100 of
# Alex: builds source/newton_elasticity once per number type and Ogden
# storage level in BUILD_PREFIX-<number>[-L<level>][-amgf][-lf], then runs the case
# below with each build.
# Submit from the repository: sbatch scripts/newton_float_pmg_alex.sbatch
#
#   DEGREE=2           polynomial degree
#   MATERIAL=ogden     svk or ogden
#   MESH=$PWD/../dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh
#   LOAD_STEPS=20      load steps (plus the first step below)
#   EXTRA=""           further driver options, e.g. --amg-adaptive=3
#   VARIANTS=""        in place of NUMBERS x LEVELS: number:level[:amg[:data[:tangent]]],
#                      e.g. "double:1 float:5 float:5:double:float float:5:double:float:float";
#                      data float: linearization data in float, shared with the
#                      float fine level (NEWTON_ELASTICITY_LINEARIZATION_FLOAT, ...-lf);
#                      tangent float: the correction solve in float (--tangent=float)
#   OUTERS=fcg         outer solvers, each variant runs once per entry (--outer=)
#   AMG=double         number type of MueLu (NEWTON_ELASTICITY_AMG_NUMBER) of
#                      the variants without one; float builds in ...-amgf
#   CHECK=0            1: first run once more with --amg-assembly=check
#                      (level 0 always assembles the AMG matrix on the host)
#   NUMBERS="double float"
#   LEVELS=1           Ogden storage levels 0 .. 5 (NEWTON_ELASTICITY_OGDEN_LEVEL);
#                      level 1 builds in BUILD_PREFIX-<number>, others in -L<level>
#   BUILD_PREFIX=build-a100-newton
#   ENV=$HOME/sw/env-alex-a100.sh   the modules and paths of the build, sourced
#   DEALII=""          deal.II install in place of the DX_DEALII of ENV
# The case: the alveolar SVK case of the ExaDG comparison (isotropic stretch,
# LOAD_STEPS + 1 load steps, tolerances 1e-6), p-multigrid with one MueLu V-cycle on
# degree 1, the AMG rebuilt once per load step.

DEGREE=${DEGREE:-2}
MATERIAL=${MATERIAL:-ogden}
MESH=${MESH:-$SLURM_SUBMIT_DIR/../dealiiX-portable-multigrid/performance_tests/elasticity_residual/meshes/alveolar_hex_small.msh}
LOAD_STEPS=${LOAD_STEPS:-20}
EXTRA=${EXTRA:-}
CHECK=${CHECK:-0}
VARIANTS=${VARIANTS:-}
AMG=${AMG:-double}
OUTERS=${OUTERS:-fcg}
NUMBERS=${NUMBERS:-double float}
LEVELS=${LEVELS:-1}
BUILD_PREFIX=${BUILD_PREFIX:-build-a100-newton}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}
DEALII=${DEALII:-}

cd "$SLURM_SUBMIT_DIR"
source "$ENV"
[ -n "$DEALII" ] && DX_DEALII=$DEALII
echo "OMPI_CXX=$OMPI_CXX"
echo "DX_DEALII=$DX_DEALII"
[ -x "$OMPI_CXX" ] || { echo "OMPI_CXX is not nvcc_wrapper: no device code"; exit 1; }
[ -f "$MESH" ] || { echo "missing mesh $MESH"; exit 1; }
hostname
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv

build_dir() {
  local dir="$BUILD_PREFIX-$1"
  [ "$2" = 1 ] || dir="$dir-L$2"
  [ "$3" = float ] && dir="$dir-amgf"
  [ "$4" = float ] && dir="$dir-lf"
  echo "$dir"
}

# all builds at once, the cores shared
if [ -z "$VARIANTS" ]; then
  for number in $NUMBERS; do
    for level in $LEVELS; do
      VARIANTS="$VARIANTS $number:$level"
    done
  done
fi
builds=""
for v in $VARIANTS; do
  IFS=: read number level amg data tangent <<< "$v"
  amg=${amg:-$AMG}
  data=${data:-double}
  tangent=${tangent:-double}
  builds="$builds $(build_dir $number $level $amg $data):$number:$level:$amg:$data:$tangent"
done
n_builds=$(echo $builds | tr ' ' '\n' | sort -u -t: -k1,1 | wc -l)
jobs=$(( SLURM_CPUS_PER_TASK / n_builds )); [ $jobs -ge 1 ] || jobs=1
pids=""
for b in $(echo $builds | tr ' ' '\n' | sort -u -t: -k1,1); do
  IFS=: read build number level amg data tangent <<< "$b"
  lf=OFF; [ "$data" = float ] && lf=ON
  # configured build dirs: make reruns cmake itself when needed
  ({ [ -f "$build/Makefile" ] ||
     cmake -S . -B "$build" -DDEAL_II_DIR="$DX_DEALII" -DCMAKE_BUILD_TYPE=Release \
     -DPORTABLE_MULTIGRID_BENCHMARKS=OFF -DNEWTON_ELASTICITY_PMG_NUMBER="$number" \
     -DNEWTON_ELASTICITY_OGDEN_LEVEL="$level" -DNEWTON_ELASTICITY_AMG_NUMBER="$amg" \
     -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=$lf > "$build.configure.log"; } &&
     cmake --build "$build" --target source.newton_elasticity -j $jobs \
     > "$build.build.log") &
  pids="$pids $!"
done
for pid in $pids; do
  wait $pid || { echo "build failed, see $BUILD_PREFIX-*.log"; exit 1; }
done

# bash's time: /usr/bin/time is missing on the compute nodes
TIMEFORMAT="wall time %R s"
run() {
  local build=$1 number=$2 level=$3 amg=$4 data=$5 tangent=$6 assembly=$7 outer=$8
  echo
  echo "=============== levels in $number, Ogden storage level $level, AMG in $amg, data in $data, tangent in $tangent, AMG assembly $assembly, outer $outer"
  time \
    "$build"/source/newton_elasticity/program $DEGREE 0 $LOAD_STEPS 0 1e-6 0 \
    --mesh="$MESH" --stretch=0.4938015821857216 --youngs=5.46e3 --material=$MATERIAL \
    --first-step=0.01 --extrapolate --cg-abs=1e-6 --newton-abs=1e-6 --newton-rel=1e-6 \
    --pmg --coarse=amg --amg-every=100 --amg-assembly=$assembly --outer=$outer --tangent=$tangent --device-memory $EXTRA
}
first=1
for b in $builds; do
  IFS=: read build number level amg data tangent <<< "$b"
  assembly=cells; [ "$level" = 0 ] && assembly=host
  if [ "$CHECK" = 1 ] && [ $first = 1 ] && [ "$level" != 0 ]; then
    run "$build" $number $level $amg $data $tangent check ${OUTERS%% *}
  fi
  first=0
  for outer in $OUTERS; do
    run "$build" $number $level $amg $data $tangent $assembly $outer
  done
done

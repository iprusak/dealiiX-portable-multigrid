#!/bin/bash -l
#SBATCH --job-name=newton-exadg
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=newton-exadg-alex-%j.out

# All of Bugra's quasi-static ExaDG results (results/symmetric of
# dealii-X-Lung-Meshes.zip) on one A100: alveolar_{hex,tet}_small.msh, SVK and
# Ogden, p = 1, 2; symmetry conditions, F = 1.4938 I, Newton and CG to 1e-6
# absolute or relative. Our fastest configuration: p-multigrid levels, AMG,
# linearization data and outer CG in float, residual and solution in double,
# AMG rebuilt when CG slows down by a factor of 3, 10 load steps behind a small
# first one (ExaDG: 20). u at the last load step is kept (.vtu); writing the
# files counts as "other" in the times, not as solve.
# Builds COMMIT in TEST_DIR. Afterwards copy TEST_DIR/runs and compare with
#   scripts/compare_exadg.py <extracted results/symmetric> runs
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has COMMIT
#   COMMIT=origin/newton-exadg-results
#   TEST_DIR=$HOME/codes/newton-exadg-results   fixed; source, builds and runs, removed first
#   MESHES=$HOME/codes/lung_application/meshes
#   ENV=$HOME/sw/env-alex-a100-float.sh   deal.II and Trilinos with float
#   RUN_TIMEOUT=900   seconds per program run
#   LOAD_STEPS=10

SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-origin/newton-exadg-results}
TEST_DIR=$HOME/codes/newton-exadg-results
MESHES=${MESHES:-$HOME/codes/lung_application/meshes}
ENV=${ENV:-$HOME/sw/env-alex-a100-float.sh}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
LOAD_STEPS=${LOAD_STEPS:-10}

source "$ENV"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
for mesh in hex tet; do
  [ -f "$MESHES/alveolar_${mesh}_small.msh" ] || { echo "no mesh $MESHES/alveolar_${mesh}_small.msh" >&2; exit 1; }
done
echo "deal.II $DX_DEALII"
grep -q "define DEAL_II_TRILINOS_WITH_TPETRA_INST_FLOAT" "$DX_DEALII/include/deal.II/base/config.h" \
  || { echo "this deal.II has no Tpetra with float" >&2; exit 1; }

commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
# removed below: only a directory of this name
case $(basename "$TEST_DIR") in newton-exadg-results) ;; *) echo "TEST_DIR=$TEST_DIR" >&2; exit 1 ;; esac
echo "removing $TEST_DIR"
rm -rf -- "$TEST_DIR"
mkdir -p "$TEST_DIR/src" "$TEST_DIR/runs" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1

pids=()
for target in newton_elasticity newton_elasticity_tet; do
  (
    cmake -S "$TEST_DIR/src/source/$target" -B "$TEST_DIR/$target" -DDEAL_II_DIR="$DX_DEALII" \
      -DCMAKE_BUILD_TYPE=Release -DNEWTON_ELASTICITY_PMG_NUMBER=float \
      -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=ON -DNEWTON_ELASTICITY_AMG_NUMBER=float &&
      time cmake --build "$TEST_DIR/$target" --target program
  ) > "$TEST_DIR/$target.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do
  wait $pid || { tail -n 60 "$TEST_DIR"/newton_elasticity*.log; echo "build failed"; exit 1; }
done
grep real "$TEST_DIR"/newton_elasticity*.log

failed=0
# run mesh material degree
run()
{
  local mesh=$1 material=$2 degree=$3
  local name=$mesh-$material-p$degree
  local dir=$TEST_DIR/runs/$name model program
  [ $material = svk ] && model=--youngs=5.46e3 || model=--material=ogden
  mkdir -p "$dir"
  cd "$dir" || exit 1
  # hex: output is the 6th argument, tet: --output
  local arguments=($degree 0 $LOAD_STEPS 0 1e-6)
  if [ $mesh = hex ]; then
    program=$TEST_DIR/newton_elasticity/program
    arguments+=(1)
  else
    program=$TEST_DIR/newton_elasticity_tet/program
    arguments+=(--output)
  fi

  # one call per sample: nvidia-smi -lms buffers its output
  while :; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
    sleep 0.5
  done > memory.txt 2> /dev/null &
  local sampler=$!
  timeout $RUN_TIMEOUT mpirun -np 1 "$program" "${arguments[@]}" \
    --mesh="$MESHES/alveolar_${mesh}_small.msh" --stretch=0.4938015821857216 $model \
    --first-step=0.01 --cg-abs=1e-6 --newton-abs=1e-6 --newton-rel=1e-6 --no-predictor \
    --extrapolate --outer=cg --tangent=float --pmg --coarse=amg --amg-adaptive=3 \
    --smoothing-degree=5 --macroscopic > run.log 2>&1
  local status=$?
  kill $sampler
  wait $sampler 2> /dev/null
  echo "peak GPU memory: $(sort -n memory.txt | tail -n 1) MiB" >> run.log

  echo; echo "=============== $name: exit $status"
  if [ $status -ne 0 ]; then
    tail -n 40 run.log
    failed=$((failed + 1))
  else
    grep -E "^p-multigrid|^Newton:|max \|u\||^time:|^peak" run.log
    grep "macroscopic: load" run.log | tail -n 1
  fi
  # only the last load step is compared
  local file last
  printf -v last "solution_%02d" $((LOAD_STEPS + 1))
  for file in solution_*.vtu solution_*.pvtu; do
    [[ ! -f "$file" || "$file" == $last.* ]] || rm "$file"
  done
}

for mesh in hex tet; do
  for material in svk ogden; do
    for degree in 1 2; do
      run $mesh $material $degree
    done
  done
done

cd "$TEST_DIR/runs" || exit 1
tar -czf "$TEST_DIR/runs.tar.gz" . && ls -lh "$TEST_DIR/runs.tar.gz"
echo; echo "failed: $failed"
[ $failed -eq 0 ]

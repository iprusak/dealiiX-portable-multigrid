#!/bin/bash -l
#SBATCH --job-name=dg-exchange
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=dg-exchange-alex-%j.out

# LaplaceOperatorDG on several A100s: exchange of the face traces (COMMIT)
# against the exchange of the ghost cell DoFs (BASE), both built here with the
# driver of COMMIT (performance_tests/laplace_dg_vmult).
# "exchange only" is all that vmult() does besides the kernels: for COMMIT the
# traces packed, sent and unpacked, for BASE the ghost values of src.
#   1. the DG tests of COMMIT, on 1, 2 and 4 ranks
#   2. vmult, vmult_abstracted, exchange only and compute only, double, BASE
#      and COMMIT after each other at every size; 8 ranks form a 2x2x2
#      partition with face, edge and vertex neighbors
#   3. the largest size per GPU, last because its setup is slow
# The last lines compare |A src| and the times of the two versions.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has COMMIT and BASE
#   COMMIT=origin/dg-trace-exchange  BASE=98c9337
#   WORK=$HOME/codes/dg-exchange-test    sources and builds, removed first
#   DEGREES="1 2 3 4"  RANKS="2 4 8"  REPS=50
#   SIZES="6.4e4 2.5e5 1e6 4e6 1.6e7"    DoFs per GPU
#   TOP_RANKS=8  TOP_SIZES="1.3e8 6.7e7"  tried until one fits
#   RUN_TIMEOUT=1500   seconds per program run
#   ENV=$HOME/sw/env-alex-a100.sh

SRC=${SRC:-$SLURM_SUBMIT_DIR}
COMMIT=${COMMIT:-origin/dg-trace-exchange}
BASE=${BASE:-98c9337}
WORK=${WORK:-$HOME/codes/dg-exchange-test}
DEGREES=${DEGREES:-"1 2 3 4"}
RANKS=${RANKS:-"2 4 8"}
REPS=${REPS:-50}
SIZES=${SIZES:-"6.4e4 2.5e5 1e6 4e6 1.6e7"}
TOP_RANKS=${TOP_RANKS:-8}
TOP_SIZES=${TOP_SIZES:-"1.3e8 6.7e7"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1500}
ENV=${ENV:-$HOME/sw/env-alex-a100.sh}
JOBS=${SLURM_CPUS_PER_TASK:-16}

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

rm -rf "$WORK"
mkdir -p "$WORK/new" "$WORK/old" "$WORK/run"
git -C "$SRC" archive "$new" | tar -x -C "$WORK/new" || exit 1
git -C "$SRC" archive "$old" | tar -x -C "$WORK/old" || exit 1
driver=performance_tests/laplace_dg_vmult
cp "$WORK/new/$driver/program.cc" "$WORK/old/$driver/program.cc"

for version in old new; do
  (cmake -S "$WORK/$version/$driver" -B "$WORK/build-$version" -DDEAL_II_DIR="$DX_DEALII" \
     -DCMAKE_BUILD_TYPE=Release && cmake --build "$WORK/build-$version") \
    > "$WORK/build-$version.log" 2>&1 &
done

failed=0
echo; echo "=============== tests"
cmake -S "$WORK/new/tests" -B "$WORK/tests" -DDEAL_II_DIR="$DX_DEALII" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=1800 -DTESTSUITE_MPIEXEC=mpiexec \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--oversubscribe;--bind-to;none" > "$WORK/tests.log" 2>&1 \
  || { cat "$WORK/tests.log"; exit 1; }
n_tests=$(ctest --test-dir "$WORK/tests" -N -R "laplace_operator_dg_0[146]" | grep -c "mpirun=4")
echo "tests on 4 ranks registered: $n_tests"
[ "$n_tests" -ge 3 ] || { echo "expected 3"; failed=$((failed + 1)); }
ctest --test-dir "$WORK/tests" -j 16 --output-on-failure -R "laplace_operator_dg" \
  || failed=$((failed + 1))

wait
for version in old new; do
  if [ ! -x "$WORK/build-$version/program" ]; then
    tail -n 60 "$WORK/build-$version.log"; echo "$version does not compile"; exit 1
  fi
done

cd "$WORK/run" || exit 1

# run version ranks degree size-per-GPU
run() {
  local name=$1-np$2-p$3-$4
  local dofs; dofs=$(python3 -c "print($2 * $4)")
  echo "--- $1"
  timeout -k 20 $RUN_TIMEOUT mpiexec --oversubscribe --bind-to none -np $2 \
    "$WORK/build-$1/program" $3 $dofs $REPS d > $name.log 2>&1
  local status=$?
  grep -E "^degree=|^  " $name.log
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

# the top sizes may run out of memory: not a failure of the job
for degree in $DEGREES; do
  for version in old new; do
    for size in $TOP_SIZES; do
      echo; echo "=============== $TOP_RANKS GPUs, degree $degree, $size DoFs per GPU (top)"
      run $version $TOP_RANKS $degree $size && break
    done
  done
done

echo; echo "=============== old against new, median times in ms"
python3 - <<'EOF' || failed=$((failed + 1))
import glob, re, sys

def read(name):
    result = {}
    for line in open(name):
        m = re.match(r"  (.+?)\s+median\s+(\S+) ms", line)
        if m:
            result[m.group(1)] = float(m.group(2))
        m = re.search(r"\|A src\| (\S+)", line)
        if m:
            result["norm"] = float(m.group(1))
        m = re.search(r"cells=.* dofs=(\d+)", line)
        if m:
            result["dofs"] = int(m.group(1))
    return result

def key(name):
    m = re.match(r"old-np(\d+)-p(\d+)-(.+)\.log", name)
    return int(m.group(1)), int(m.group(2)), float(m.group(3))

columns = ["vmult", "vmult_abstracted", "exchange only", "compute only"]
print(f"{'GPUs':>4} {'p':>2} {'DoFs':>11} " + " ".join(f"{c:>28}" for c in columns) + "   |A src|")
bad = compared = 0
for name in sorted(glob.glob("old-*.log"), key=key):
    old = read(name)
    try:
        new = read("new" + name[3:])
    except FileNotFoundError:
        continue
    if "norm" not in old or "norm" not in new:
        continue
    cells = []
    for c in columns:
        if c in old and c in new:
            cells.append(f"{old[c]:9.4f} {new[c]:9.4f} {old[c] / new[c]:7.2f}x")
        else:
            cells.append(" " * 28)
    difference = abs(old["norm"] - new["norm"]) / old["norm"]
    compared += 1
    bad += difference > 1e-11
    ranks, degree, _ = key(name)
    print(f"{ranks:4d} {degree:2d} {old['dofs']:11d} " + " ".join(f"{c:>28}" for c in cells) +
          f"   {'OK' if difference <= 1e-11 else 'DIFFERS'} {difference:.1e}")
print(f"compared: {compared}, |A src| differs: {bad}")
sys.exit(bad > 0 or compared == 0)
EOF

echo; echo "failed: $failed"
[ $failed -eq 0 ]

#!/bin/bash -l
#SBATCH --job-name=dg-exchange
#SBATCH --account=project_465002929
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=dg-exchange-lumi-%j.out

# LUMI counterpart of laplace_dg_exchange_alex.sbatch, three versions of
# LaplaceOperatorDG on up to 8 GPUs (MI250X dies) of one node:
#   old      exchange of the ghost cell DoFs
#   twopack  exchange of the face traces through a deal.II vector, packed twice
#   new      exchange of the face traces, packed once
# all built here with the driver of new (performance_tests/laplace_dg_vmult).
#   1. the DG tests of new, on 1, 2 and 4 ranks
#   2. vmult, vmult_abstracted, exchange only and compute only, double, the
#      versions after each other at every size; tables of the times
#   3. the largest size per GPU on 8 ranks; tables again
# GPUs 2k and 2k+1 are the two dies of one MI250X.
#
#   SRC=$SLURM_SUBMIT_DIR    clone that has the three commits
#   OLD=98c9337  TWOPACK=cdc301f  NEW=ca9035b
#   SCRIPTS=origin/dg-trace-exchange    commit of the table script
#   DIR=$DX_BUILD/dg-exchange    sources, builds and logs, removed first
#   DEGREES="1 2 3 4"  RANKS="2 4 8"  REPS=50
#   SIZES="6.4e4 2.5e5 1e6 4e6 1.6e7"    DoFs per GPU
#   TOP_RANKS=8  TOP_SIZES="1.3e8 6.7e7"  tried until one fits; " ": none
#   RUN_TIMEOUT=900   seconds per program run
#   ENV=/project/project_465002929/ivan/lumi-build/env-lumi.sh

source "${ENV:-/project/project_465002929/ivan/lumi-build/env-lumi.sh}"
SRC=${SRC:-$SLURM_SUBMIT_DIR}
SCRIPTS=${SCRIPTS:-origin/dg-trace-exchange}
DIR=${DIR:-$DX_BUILD/dg-exchange}
DEGREES=${DEGREES:-"1 2 3 4"}
RANKS=${RANKS:-"2 4 8"}
REPS=${REPS:-50}
SIZES=${SIZES:-"6.4e4 2.5e5 1e6 4e6 1.6e7"}
TOP_RANKS=${TOP_RANKS:-8}
TOP_SIZES=${TOP_SIZES:-"1.3e8 6.7e7"}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
NUMDIFF_DIR=${NUMDIFF_DIR:-$DX_ROOT/sw/numdiff}
versions="old twopack new"
declare -A commit=([old]=${OLD:-98c9337} [twopack]=${TWOPACK:-cdc301f} [new]=${NEW:-ca9035b})

# 7 cores next to the GPU with the number of the local rank, which is the one
# that Kokkos selects (core 0 of each group of 8 is not available)
CPU_BIND=${CPU_BIND:-mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000}
# srun options for $1 ranks. A step only gets the cores that it asks for: ask
# for all 56, for the mask to be allowed with fewer than 8 ranks, too.
step() {
  echo "--ntasks=$1 --ntasks-per-node=$1 --cpus-per-task=$((56 / $1)) --cpu-bind=$CPU_BIND"
}
export MPICH_GPU_SUPPORT_ENABLED=1
export OMP_NUM_THREADS=1

echo "$(hostname)   $(date)"
# without it deal.II sends device data through host buffers
grep "DEAL_II_MPI_WITH_DEVICE_SUPPORT" "$DX_DEALII/include/deal.II/base/config.h"
[ -x "$NUMDIFF_DIR/bin/numdiff" ] || { echo "no numdiff in $NUMDIFF_DIR"; exit 1; }

# the pinning, before the long builds
for ranks in $RANKS $TOP_RANKS; do
  echo "cores of $ranks ranks:"
  srun $(step $ranks) bash -c 'echo "  rank $SLURM_LOCALID: $(taskset -cp $$)"' || exit 1
done

case "$(basename "$DIR")" in
  dg-exchange*) ;;
  *) echo "not removing DIR=$DIR: the name has to match dg-exchange*" >&2; exit 1 ;;
esac
echo "removing $DIR"
rm -rf "$DIR"
mkdir -p "$DIR/run"
for version in $versions; do
  git -C "$SRC" log -1 --format="$version %H %s" ${commit[$version]} -- || exit 1
  mkdir -p "$DIR/$version"
  git -C "$SRC" archive ${commit[$version]} | tar -x -C "$DIR/$version"
  [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
done

git -C "$SRC" show $SCRIPTS:scripts/laplace_dg_exchange_table.py > "$DIR/table.py" || exit 1

driver=performance_tests/laplace_dg_vmult
configure=(-DDEAL_II_DIR="$DX_DEALII" -DCMAKE_CXX_COMPILER=${CXX_COMPILER:-CC}
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="$DX_GTL")
for version in $versions; do
  [ $version = new ] || cp "$DIR/new/$driver/program.cc" "$DIR/$version/$driver/program.cc"
  (cmake -S "$DIR/$version/$driver" -B "$DIR/build-$version" "${configure[@]}" &&
     cmake --build "$DIR/build-$version") > "$DIR/build-$version.log" 2>&1 &
done

failed=0
echo; echo "=============== tests   $(date)"
cmake -S "$DIR/new/tests" -B "$DIR/tests" "${configure[@]}" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=900 -DTESTSUITE_MPIEXEC=srun \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--cpus-per-task=1;--overlap;--cpu-bind=none" \
  > "$DIR/tests.log" 2>&1 || { cat "$DIR/tests.log"; exit 1; }
# without numdiff deal.II drops every output test without an error
n_tests=$(ctest --test-dir "$DIR/tests" -N -R "laplace_operator_dg_0[146]" | grep -c "mpirun=4")
echo "tests on 4 ranks registered: $n_tests"
[ "$n_tests" -ge 3 ] || { echo "expected 3"; failed=$((failed + 1)); }
ctest --test-dir "$DIR/tests" -j 8 --output-on-failure -R "laplace_operator_dg" \
  || failed=$((failed + 1))

wait
for version in $versions; do
  if [ ! -x "$DIR/build-$version/program" ]; then
    grep -nE "error:|undefined" "$DIR/build-$version.log" | head -n 30
    tail -n 30 "$DIR/build-$version.log"; echo "$version does not compile"; exit 1
  fi
done
ldd "$DIR/build-new/program" | grep -E "deal_II|kokkoscore|mpi|amdhip"

cd "$DIR/run" || exit 1

# run version ranks degree size-per-GPU
run() {
  local name=$1-np$2-p$3-$4
  local dofs status
  dofs=$(python3 -c "print($2 * $4)")
  echo "--- $1"
  timeout -k 20 $RUN_TIMEOUT srun $(step $2) "$DIR/build-$1/program" $3 $dofs $REPS d > $name.log 2>&1
  status=$?
  grep -E "^degree=|^  " $name.log
  # without a working MPI the ranks are independent programs
  if [ $status -eq 0 ] && ! grep -q " ranks=$2 " $name.log; then
    echo "$name: not on $2 ranks"
    status=1
  fi
  [ $status -eq 0 ] || { echo "$name: exit $status"; grep -iE "alloc|error" $name.log | head -n 5; }
  return $status
}

tables() {
  echo; echo "=============== median times in ms   $(date)"
  python3 "$DIR/table.py" $versions
}

echo; echo "=============== timings   $(date)"
for ranks in $RANKS; do
  for degree in $DEGREES; do
    for size in $SIZES; do
      echo; echo "=============== $ranks GPUs, degree $degree, $size DoFs per GPU"
      for version in $versions; do
        run $version $ranks $degree $size || failed=$((failed + 1))
      done
    done
  done
done
tables || failed=$((failed + 1))

# the top sizes may run out of memory: not a failure of the job
for degree in $DEGREES; do
  for version in $versions; do
    for size in $TOP_SIZES; do
      echo; echo "=============== $TOP_RANKS GPUs, degree $degree, $size DoFs per GPU (top)"
      run $version $TOP_RANKS $degree $size && break
    done
  done
done
tables || failed=$((failed + 1))

echo; echo "failed: $failed   $(date)"
[ $failed -eq 0 ]

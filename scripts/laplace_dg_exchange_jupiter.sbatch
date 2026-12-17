#!/bin/bash
#SBATCH --job-name=dg-exchange
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=dg-exchange-jupiter-%j.out

# JUPITER counterpart of laplace_dg_exchange_alex.sbatch: LaplaceOperatorDG
# with the exchange of the face traces (new) against the exchange of the ghost
# cell DoFs (old), both built here with the driver of new
# (performance_tests/laplace_dg_vmult).
# "exchange only" is all that vmult() does besides the kernels: for new the
# traces packed, sent and unpacked, for old the ghost values of src.
#   1. the DG tests of new, on 1, 2 and 4 ranks
#   2. vmult, vmult_abstracted, exchange only and compute only, double, old
#      and new after each other at every size; 2 and 4 ranks on one node, 8
#      ranks on two nodes as a 2x2x2 partition
#   3. the largest size per GPU on 8 ranks
# The last lines compare |A src| and the times of the two versions.
#
# No git on the compute nodes: unpack both versions on a login node first,
#   DIR=$HOME/codes/dg-exchange-test; mkdir -p $DIR/new $DIR/old
#   git archive <new commit> | tar -x -C $DIR/new
#   git archive <old commit> | tar -x -C $DIR/old
#
#   DIR=$HOME/codes/dg-exchange-test    builds and logs in it are removed first
#   DEGREES="1 2 3 4"  RANKS="2 4 8"  REPS=50
#   SIZES="6.4e4 2.5e5 1e6 4e6 1.6e7 6.4e7"    DoFs per GPU
#   TOP_RANKS=8  TOP_SIZES="2.6e8 1.3e8"    tried until one fits
#   RUN_TIMEOUT=1200   seconds per program run (an OOM can hang the ranks)
#   DEAL_II_DIR=$WORK/dealii/dealii-master  NUMDIFF_DIR=$WORK/sw

DIR=${DIR:-$HOME/codes/dg-exchange-test}
DEGREES=${DEGREES:-"1 2 3 4"}
RANKS=${RANKS:-"2 4 8"}
REPS=${REPS:-50}
SIZES=${SIZES:-"6.4e4 2.5e5 1e6 4e6 1.6e7 6.4e7"}
TOP_RANKS=${TOP_RANKS:-8}
TOP_SIZES=${TOP_SIZES:-"2.6e8 1.3e8"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
NUMDIFF_DIR=${NUMDIFF_DIR:-$WORK/sw}
driver=performance_tests/laplace_dg_vmult

for version in old new; do
  if [ ! -f "$DIR/$version/$driver/program.cc" ]; then
    echo "no source in $DIR/$version, see the head of this script" >&2
    exit 1
  fi
done

source "$DIR/new/scripts/jupiter/env.sh" "${DEAL_II_DIR:-$WORK/dealii/dealii-master}"
export UCX_NUM_PPN=4
# mpicxx compiles through the nvcc_wrapper of deal.II's Kokkos
export OMPI_CC=gcc
export OMPI_CXX=$(dirname "$kokkos_lib")/bin/nvcc_wrapper

hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "OMPI_CXX=$OMPI_CXX"
if [ ! -x "$OMPI_CXX" ]; then
  echo "OMPI_CXX is not an nvcc_wrapper, mpicxx would compile without CUDA" >&2
  exit 1
fi
# without it deal.II sends device data through host buffers
grep "DEAL_II_MPI_WITH_DEVICE_SUPPORT" "$DEAL_II_DIR/include/deal.II/base/config.h"
cat "$DIR/COMMITS"

case "$(basename "$DIR")" in
  dg-exchange*) ;;
  *) echo "not removing DIR=$DIR: the name has to match dg-exchange*" >&2; exit 1 ;;
esac
echo "removing $DIR"
rm -rf "$DIR/build-old" "$DIR/build-new" "$DIR/tests" "$DIR/run"
mkdir -p "$DIR/run"
cp "$DIR/new/$driver/program.cc" "$DIR/old/$driver/program.cc"

for version in old new; do
  (cmake -S "$DIR/$version/$driver" -B "$DIR/build-$version" -DDEAL_II_DIR="$DEAL_II_DIR" \
     -DCMAKE_BUILD_TYPE=Release && cmake --build "$DIR/build-$version") \
    > "$DIR/build-$version.log" 2>&1 &
done

failed=0
echo; echo "=============== tests"
cmake -S "$DIR/new/tests" -B "$DIR/tests" -DDEAL_II_DIR="$DEAL_II_DIR" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" -DTEST_TIME_LIMIT=1800 -DTESTSUITE_MPIEXEC=srun \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--mpi=pspmix;--nodes=1;--cpu-bind=cores;--gpu-bind=closest" \
  > "$DIR/tests.log" 2>&1 || { cat "$DIR/tests.log"; exit 1; }
# without numdiff deal.II drops every output test without an error
n_tests=$(ctest --test-dir "$DIR/tests" -N -R "laplace_operator_dg_0[146]" | grep -c "mpirun=4")
echo "tests on 4 ranks registered: $n_tests"
[ "$n_tests" -ge 3 ] || { echo "expected 3"; failed=$((failed + 1)); }
ctest --test-dir "$DIR/tests" -j 16 --output-on-failure -R "laplace_operator_dg" \
  || failed=$((failed + 1))

wait
for version in old new; do
  if [ ! -x "$DIR/build-$version/program" ]; then
    tail -n 60 "$DIR/build-$version.log"; echo "$version does not compile"; exit 1
  fi
done
ldd "$DIR/build-new/program" | grep -E 'libdeal_II|libkokkoscore'

cd "$DIR/run" || exit 1

# run version ranks degree size-per-GPU; repeated after a SLURM communication
# error, 60 s apart
run() {
  local name=$1-np$2-p$3-$4
  local nodes=$((($2 + 3) / 4)) dofs status attempt
  dofs=$(python3 -c "print($2 * $4)")
  echo "--- $1"
  for attempt in 1 2 3; do
    timeout -k 20 $RUN_TIMEOUT srun --mpi=pspmix --nodes=$nodes --ntasks=$2 \
      --ntasks-per-node=$(($2 / nodes)) --cpus-per-task=72 --cpu-bind=cores --gpu-bind=closest \
      "$DIR/build-$1/program" $3 $dofs $REPS d > $name.log 2>&1
    status=$?
    if [ $status -ne 0 ] &&
      grep -q -e "Unable to confirm allocation" -e "Socket timed out" $name.log; then
      echo "SLURM communication error (attempt $attempt), repeated in 60 s"
      sleep 60
      continue
    fi
    break
  done
  grep -E "^degree=|^  " $name.log
  # a wrong MPI plugin starts independent 1-rank programs
  if [ $status -eq 0 ] && ! grep -q " ranks=$2 " $name.log; then
    echo "$name: not on $2 ranks"
    status=1
  fi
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
python3 "$DIR/new/scripts/laplace_dg_exchange_table.py" || failed=$((failed + 1))

echo; echo "failed: $failed"
[ $failed -eq 0 ]

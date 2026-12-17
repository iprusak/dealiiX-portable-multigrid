#!/bin/bash -l
#SBATCH --job-name=tight-multi
#SBATCH --account=project_465002929
#SBATCH --partition=standard-g
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=tight-multi-lumi-%j.out

# tight_partitioner_lumi.sbatch on several nodes, all 8 GPUs of each:
#   sbatch --nodes=4 scripts/tight_partitioner_multi_lumi.sbatch
# Uses the programs that tight_partitioner_lumi.sbatch built, deletes nothing.
#
#   DIR=$DX_BUILD/tight-partitioner-ipc1000    has build-old, build-new; logs in
#     run-nodes<nodes>-<job>
#   SRC=$SLURM_SUBMIT_DIR  SCRIPTS=origin/tight-partitioner    of the table script
#   DEGREES="1 2 3 4"  N_SMOOTH=5  OVERLAP=0  IPC_CACHE=1000  RUN_TIMEOUT=900
#   SIZES="6.4e4 2.5e5 1e6 4e6 1.6e7"    DoFs per GPU
#   MAX_CELLS=5000000    per rank in the first part, host memory
#   TOP="4:1.3e8,6.7e7 3:1.3e8,6.7e7 2:1.3e8,6.7e7 1:1.6e7"
#     degree:sizes, tried until one fits; " ": none

source "${ENV:-/project/project_465002929/ivan/lumi-build/env-lumi.sh}"
SRC=${SRC:-$SLURM_SUBMIT_DIR}
SCRIPTS=${SCRIPTS:-origin/tight-partitioner}
IPC_CACHE=${IPC_CACHE:-1000}
DIR=${DIR:-$DX_BUILD/tight-partitioner-ipc1000}
DEGREES=${DEGREES:-"1 2 3 4"}
N_SMOOTH=${N_SMOOTH:-5}
OVERLAP=${OVERLAP:-0}
SIZES=${SIZES:-"6.4e4 2.5e5 1e6 4e6 1.6e7"}
MAX_CELLS=${MAX_CELLS:-5000000}
TOP=${TOP:-"4:1.3e8,6.7e7 3:1.3e8,6.7e7 2:1.3e8,6.7e7 1:1.6e7"}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
NODES=${NODES:-$SLURM_JOB_NUM_NODES}
RANKS=$((8 * NODES))
TOP_RANKS=$RANKS
versions="old new"

# 7 cores next to the GPU with the number of the local rank, which is the one
# that Kokkos selects (core 0 of each group of 8 is not available)
CPU_BIND=${CPU_BIND:-mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000}
step() {
  echo "--nodes=$NODES --ntasks=$1 --ntasks-per-node=8 --cpus-per-task=7 --cpu-bind=$CPU_BIND"
}
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_IPC_CACHE_MAX_SIZE=$IPC_CACHE
export MPICH_OFI_NIC_POLICY=GPU    # each rank uses the network card at its GPU
export OMP_NUM_THREADS=1

echo "$NODES nodes: ${SLURM_JOB_NODELIST:-$(hostname)}   $(date)"
env | grep "^MPICH_"
for version in $versions; do
  [ -x "$DIR/build-$version/poisson_cube_bk3" ] || { echo "no program in $DIR/build-$version"; exit 1; }
done
echo "ranks per node:"
srun $(step $RANKS) hostname | sort | uniq -c || exit 1

run_dir=$DIR/run-nodes$NODES-${SLURM_JOB_ID:-local}
mkdir -p "$run_dir" && cd "$run_dir" || exit 1
git -C "$SRC" show $SCRIPTS:scripts/tight_partitioner_table.py > table.py || exit 1
echo "logs in $run_dir"
failed=0

# run version ranks degree size-per-GPU; the doubling mesh has a size in every
# window of a factor 2
run() {
  local name=$1-np$2-p$3-$4
  local min max status
  read -r min max < <(python3 -c "n = $2 * $4; print(int(0.71 * n), int(1.42 * n))")
  echo "--- $1"
  timeout -k 20 $RUN_TIMEOUT srun $(step $2) "$DIR/build-$1/poisson_cube_bk3" \
    $3 $min $max $N_SMOOTH $N_SMOOTH d $OVERLAP > $name.log 2>&1
  status=$?
  grep -A 1 -E "mv_outer|mv_ghost_only" $name.log | grep -v "^--"
  # without a working MPI the ranks are independent programs
  if [ $status -eq 0 ] && ! grep -qE "^Number of MPI ranks: +$2$" $name.log; then
    echo "$name: not on $2 ranks"
    status=1
  fi
  [ $status -eq 0 ] || { echo "$name: exit $status"; grep -iE "alloc|error|killed" $name.log | head -n 5; }
  return $status
}

tables() {
  echo; echo "=============== old against new, times in ms   $(date)"
  python3 table.py
}

echo; echo "=============== timings   $(date)"
for ranks in $RANKS; do
  for degree in $DEGREES; do
    for size in $SIZES; do
      python3 -c "exit($size / $degree**3 > $MAX_CELLS)" || continue
      echo; echo "=============== $ranks GPUs, degree $degree, $size DoFs per GPU"
      for version in $versions; do
        run $version $ranks $degree $size || failed=$((failed + 1))
      done
    done
  done
done
tables || failed=$((failed + 1))

# these may run out of memory: not a failure of the job
if [ -n "${TOP// }" ]; then
  for entry in $TOP; do
    degree=${entry%%:*}
    for version in $versions; do
      for size in $(echo ${entry#*:} | tr ',' ' '); do
        echo; echo "=============== $TOP_RANKS GPUs, degree $degree, $size DoFs per GPU (top)   $(date)"
        run $version $TOP_RANKS $degree $size && break
      done
    done
  done
  tables || failed=$((failed + 1))
fi

echo; echo "failed: $failed   $(date)"
[ $failed -eq 0 ]

#!/bin/bash -l
#SBATCH --job-name=ipc-crash
#SBATCH --account=project_465002929
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=ipc-crash-lumi-%j.out

# How often does poisson_cube_bk3 end in a GPU memory access fault in its CG
# solves, with the default IPC handle cache of Cray MPICH (50 handles) and with
# a larger one? In jobs 24588127 and 24588481 (p=1, 4e6 DoFs per GPU, 8 GPUs)
# it was 3 of 6 runs against 0 of 4. Each round runs old and new once with every
# setting; a run is stopped after its CG solves.
#
#   DIR=$DX_BUILD/tight-partitioner    has build-old, build-new; logs in run-crash-<job>
#   ROUNDS=10  SETTINGS="default cache1000"    also: noipc
#   DEGREE=1  SIZE=4e6    DoFs per GPU
#   RANKS=8  N_SMOOTH=5  RUN_TIMEOUT=240

source "${ENV:-/project/project_465002929/ivan/lumi-build/env-lumi.sh}"
DIR=${DIR:-$DX_BUILD/tight-partitioner}
ROUNDS=${ROUNDS:-10}
SETTINGS=${SETTINGS:-"default cache1000"}
DEGREE=${DEGREE:-1}
SIZE=${SIZE:-4e6}
RANKS=${RANKS:-8}
N_SMOOTH=${N_SMOOTH:-5}
RUN_TIMEOUT=${RUN_TIMEOUT:-240}
# as in tight_partitioner_lumi.sbatch
CPU_BIND=${CPU_BIND:-mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000}
export MPICH_GPU_SUPPORT_ENABLED=1
export OMP_NUM_THREADS=1

echo "$(hostname)   $(date)"
for version in old new; do
  [ -x "$DIR/build-$version/poisson_cube_bk3" ] || { echo "no program in $DIR/build-$version"; exit 1; }
done
run_dir=$DIR/run-crash-${SLURM_JOB_ID:-local}
mkdir -p "$run_dir" && cd "$run_dir" || exit 1
read -r min max < <(python3 -c "n = $RANKS * $SIZE; print(int(0.71 * n), int(1.42 * n))")
echo "degree $DEGREE, $SIZE DoFs per GPU, $RANKS GPUs, logs in $run_dir"

declare -A ok fault other
for setting in $SETTINGS; do
  for version in old new; do
    ok[$setting-$version]=0; fault[$setting-$version]=0; other[$setting-$version]=0
  done
done

table() {
  printf "%-10s %-4s %6s %6s %6s\n" setting code ok fault other
  local setting version key
  for setting in $SETTINGS; do
    for version in old new; do
      key=$setting-$version
      printf "%-10s %-4s %6d %6d %6d\n" $setting $version ${ok[$key]} ${fault[$key]} ${other[$key]}
    done
  done
}

for round in $(seq $ROUNDS); do
  for setting in $SETTINGS; do
    case $setting in
      default) vars=(MPICH_GPU_IPC_CACHE_MAX_SIZE=50) ;;
      cache1000) vars=(MPICH_GPU_IPC_CACHE_MAX_SIZE=1000) ;;
      noipc) vars=(MPICH_GPU_IPC_ENABLED=0) ;;
      *) echo "unknown setting $setting"; exit 1 ;;
    esac
    for version in old new; do
      key=$setting-$version
      log=$key-$round.log
      env "${vars[@]}" srun --ntasks=$RANKS --ntasks-per-node=$RANKS \
        --cpus-per-task=$((56 / RANKS)) --cpu-bind=$CPU_BIND "$DIR/build-$version/poisson_cube_bk3" \
        $DEGREE $min $max $N_SMOOTH $N_SMOOTH d 0 > $log 2>&1 &
      pid=$!
      start=$SECONDS
      while kill -0 $pid 2> /dev/null; do
        # printed after the last CG solve
        if grep -q "^Coarse solver" $log || [ $((SECONDS - start)) -ge $RUN_TIMEOUT ]; then
          kill $pid
          break
        fi
        sleep 1
      done
      wait $pid
      if grep -q "Memory access fault" $log; then
        result=fault; fault[$key]=$((fault[$key] + 1))
      elif grep -q "^Coarse solver" $log; then
        result=ok; ok[$key]=$((ok[$key] + 1))
      else
        result=other; other[$key]=$((other[$key] + 1))
      fi
      echo "round $round  $setting  $version  $result  $((SECONDS - start)) s  $(grep "^Time solve CG" $log | sort -k4 -g | head -n 1)"
      [ $result != other ] || tail -n 5 $log
    done
  done
  echo; echo "=============== after round $round   $(date)"
  table
  echo
done

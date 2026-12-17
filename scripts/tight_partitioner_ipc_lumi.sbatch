#!/bin/bash -l
#SBATCH --job-name=tight-ipc
#SBATCH --account=project_465002929
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=tight-ipc-lumi-%j.out

# Does the IPC handle cache of Cray MPICH (default: 50 handles, messages from
# 1024 bytes) slow down the V-cycle of poisson_cube_bk3? Runs the programs
# built by tight_partitioner_lumi.sbatch, which has to be finished, with
#   default    the settings of the system
#   cache1000  MPICH_GPU_IPC_CACHE_MAX_SIZE=1000
#   noipc      MPICH_GPU_IPC_ENABLED=0, copies through the host
# and prints the CG time and the times per level of one solve.
#
#   DIR=$DX_BUILD/tight-partitioner    has build-old, build-new; logs in run-ipc
#   CASES="1:2.5e5 1:1e6 2:2.5e5 4:2.5e5 4:4e6"    degree:DoFs per GPU
#   SETTINGS="default cache1000 noipc"  RANKS=8  N_SMOOTH=5

source "${ENV:-/project/project_465002929/ivan/lumi-build/env-lumi.sh}"
DIR=${DIR:-$DX_BUILD/tight-partitioner}
CASES=${CASES:-"1:2.5e5 1:1e6 2:2.5e5 4:2.5e5 4:4e6"}
SETTINGS=${SETTINGS:-"default cache1000 noipc"}
RANKS=${RANKS:-8}
N_SMOOTH=${N_SMOOTH:-5}
# as in tight_partitioner_lumi.sbatch
CPU_BIND=${CPU_BIND:-mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000}
export MPICH_GPU_SUPPORT_ENABLED=1
export OMP_NUM_THREADS=1

echo "$(hostname)   $(date)"
env | grep "^MPICH_"
for version in old new; do
  [ -x "$DIR/build-$version/poisson_cube_bk3" ] || { echo "no program in $DIR/build-$version"; exit 1; }
done
mkdir -p "$DIR/run-ipc" && cd "$DIR/run-ipc" || exit 1

failed=0
summary=""
for entry in $CASES; do
  degree=${entry%%:*}
  size=${entry#*:}
  read -r min max < <(python3 -c "n = $RANKS * $size; print(int(0.71 * n), int(1.42 * n))")
  for setting in $SETTINGS; do
    case $setting in
      default) vars=() ;;
      cache1000) vars=(MPICH_GPU_IPC_CACHE_MAX_SIZE=1000) ;;
      noipc) vars=(MPICH_GPU_IPC_ENABLED=0) ;;
      *) echo "unknown setting $setting"; exit 1 ;;
    esac
    for version in old new; do
      log=$setting-$version-p$degree-$size.log
      echo; echo "=============== degree $degree, $size DoFs per GPU, $setting, $version"
      env "${vars[@]}" timeout -k 20 300 srun --ntasks=$RANKS --ntasks-per-node=$RANKS \
        --cpus-per-task=$((56 / RANKS)) --cpu-bind=$CPU_BIND "$DIR/build-$version/poisson_cube_bk3" \
        $degree $min $max $N_SMOOTH $N_SMOOTH d 0 > $log 2>&1 \
        || { echo "exit $?"; tail -n 5 $log; failed=$((failed + 1)); }
      sed -n '/^Coarse solver/,/^matvec time dp/p' $log | grep -v "^matvec"
      summary+=$(printf "%2s %8s %-10s %-4s " $degree $size $setting $version)
      summary+=$(awk '/mv_outer/ { getline; printf "%12s %7s %12s", $6, $7, $4 }
                      /mv_ghost_only/ { getline; printf " %12s", $5 }' $log)$'\n'
    done
  done
done

echo; echo "=============== seconds   $(date)"
printf "%2s %8s %-10s %-4s %12s %7s %12s %12s\n" p DoFs/GPU setting code "CG solve" CG_its "vmult dbl" "exchange flt"
echo -n "$summary"
echo; echo "failed: $failed"
[ $failed -eq 0 ]

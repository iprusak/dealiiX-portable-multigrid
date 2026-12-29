#!/bin/bash -l
#SBATCH --job-name=ogden-scaling
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=01:30:00
#SBATCH --output=/e/project1/dealii-x/ivan/ogden-scaling-%j.out

# Ogden scaling runs on JUPITER, nodes with 4 H100 96 GB each (nodes and time on
# the command line: sbatch --nodes=4 --time=...): source/newton_elasticity of
# main (f08034c) in the configuration of ogden-smoke.sbatch (float levels,
# float linearization data, float MueLu, --tangent=float; Ogden in 10 load
# steps with the predictor), symmetry conditions. The stretch is STRAIN times
# the side length of the mesh (tkd_<L>mm_*), so F = (1 + STRAIN) I on every
# mesh. Ranks fill the nodes 4 at a time. Per run: setup breakdown, parts of
# the CG iteration, Newton/CG counts, solve time, ms per CG iteration (ms/CG:
# with the updates of the preconditioner, as the program prints it; ms/it: the
# CG iterations alone), peak GPU and host memory of the first node, and P11
# against the run of the same mesh, degree and stretch in REFERENCE_RUNS (an
# earlier job), else against the first such run here. The last line is "failed: 0" if every run
# finished and these agree.
#
#   SRC=$HOME/codes/dealiiX-portable-multigrid   clone that has COMMIT
#   COMMIT=f08034c
#   PROGRAM=   a binary of an earlier job; empty or not there: build here
#   REFERENCE_RUNS=   run folder of an earlier job, logs <mesh>-p<degree>-<bc>-<ranks>.log
#   TEST_DIR=/e/scratch/dealii-x/ivan/builds/ogden-scaling-$SLURM_JOB_ID   sources,
#     build, logs; must not exist yet, nothing is deleted
#   MESHES=/e/project1/dealii-x/ivan/meshes
#   DEAL_II_DIR=$WORK/dealii/dealii-trilinos   (as ogden-smoke.sbatch)
#   CASES="mesh:degree:ranks[:refinements] ..."   ranks: comma separated; default:
#     the 2-node gate at p = 4: tkd_2mm_n10 (298M DoFs) on 4 and 8 GPUs,
#     tkd_3mm_n10 (989M) on 8, tkd_2mm_n6 refined once (~860M) on 8
#   BCS=symmetric   or symmetric,periodic
#   STRAIN=0.2469007910928608   stretch / side length; 2 mm: the stretch of the
#     earlier jobs. Meshes not called tkd_<L>mm_*: STRETCH (0.4938015821857216)
#   RUN_TIMEOUT=2400   seconds per program run
#   TOLERANCE=1e-5     P11 between runs of the same case (Newton stops at 1e-6)

SRC=${SRC:-$HOME/codes/dealiiX-portable-multigrid}
COMMIT=${COMMIT:-f08034c}
TEST_DIR=${TEST_DIR:-/e/scratch/dealii-x/ivan/builds/ogden-scaling-${SLURM_JOB_ID:-$$}}
MESHES=${MESHES:-/e/project1/dealii-x/ivan/meshes}
CASES=${CASES:-"tkd_2mm_n10:4:4,8 tkd_3mm_n10:4:8 tkd_2mm_n6:4:8:1"}
BCS=${BCS:-symmetric}
STRAIN=${STRAIN:-0.2469007910928608}
STRETCH=${STRETCH:-0.4938015821857216}
PROGRAM=${PROGRAM:-}
REFERENCE_RUNS=${REFERENCE_RUNS:-}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}
TOLERANCE=${TOLERANCE:-1e-5}
SOLVER="10 0 1e-6 0 --tangent=float --smoothing-degree=5 --amg-adaptive=3 --first-step=0.01
  --extrapolate --cg-abs=1e-6 --newton-abs=1e-6 --newton-rel=1e-6 --device-memory
  --material=ogden --pmg --coarse=amg --macroscopic"

# P11 of the first run of each mesh-degree-bc
declare -A REFERENCE

source "$SRC/scripts/jupiter/env.sh" "${DEAL_II_DIR:-$WORK/dealii/dealii-trilinos}" || exit 1
# env.sh purges the modules; git is a module on JUPITER
command -v git > /dev/null || module load git
command -v git > /dev/null || { echo "no git after module load git"; exit 1; }
export UCX_NUM_PPN=4
# mpicxx must call the nvcc_wrapper of the Kokkos deal.II was built with
export OMPI_CXX=${NVCC_WRAPPER:-$(dirname "$kokkos_lib")/bin/nvcc_wrapper}
[ -x "$OMPI_CXX" ] || { echo "no nvcc_wrapper at $OMPI_CXX"; exit 1; }
for define in DEAL_II_TRILINOS_WITH_TPETRA_MUELU DEAL_II_TRILINOS_WITH_TPETRA_INST_FLOAT; do
  grep -qE "^#define $define" "$DEAL_II_DIR/include/deal.II/base/config.h" ||
    { echo "deal.II in $DEAL_II_DIR: no $define"; exit 1; }
done

echo "$(hostname)   $(date)"
grep -E "define DEAL_II_WITH_64BIT_INDICES" "$DEAL_II_DIR/include/deal.II/base/config.h" ||
  echo "deal.II without 64-bit indices: at most 4.29e9 DoFs"
for case in $CASES; do
  [ -f "$MESHES/${case%%:*}.msh" ] || { echo "no mesh $MESHES/${case%%:*}.msh"; exit 1; }
done
ls -l "$MESHES"
commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1
echo "TEST_DIR=$TEST_DIR"

if [ -n "$PROGRAM" ] && [ ! -x "$PROGRAM" ]; then
  echo "no $PROGRAM: building here"; PROGRAM=
fi
if [ -z "$PROGRAM" ]; then
  echo "===== build   $(date)"
  cmake -S "$TEST_DIR/src" -B "$TEST_DIR/build" -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_BUILD_TYPE=Release \
    -DPORTABLE_MULTIGRID_DRIVERS=ON -DPORTABLE_MULTIGRID_BENCHMARKS=OFF -DNEWTON_ELASTICITY_PMG_NUMBER=float -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=ON \
    -DNEWTON_ELASTICITY_AMG_NUMBER=float > "$TEST_DIR/configure.log" 2>&1 ||
    { cat "$TEST_DIR/configure.log"; echo "FAILED: configure"; exit 1; }
  cmake --build "$TEST_DIR/build" -j 4 --target source.newton_elasticity > "$TEST_DIR/build.log" 2>&1 ||
    { grep -E -A5 "error" "$TEST_DIR/build.log" | head -60; echo "FAILED: build"; exit 1; }
  PROGRAM=$TEST_DIR/build/source/newton_elasticity/program
fi
[ -x "$PROGRAM" ] || { echo "no $PROGRAM"; exit 1; }
ldd "$PROGRAM" | grep -E 'libdeal_II|libkokkoscore|libmuelu'
echo "program $PROGRAM   $(date)"
NODES=${SLURM_JOB_NUM_NODES:-1}
echo "nodes: $NODES (${SLURM_JOB_NODELIST:-$(hostname)}), reference runs: ${REFERENCE_RUNS:-none}"
echo "ranks on the nodes (host, local rank):"
srun --mpi=pspmix --ntasks=$((4 * NODES)) --ntasks-per-node=4 --cpus-per-task=72 --cpu-bind=cores --gpu-bind=closest \
  bash -c 'echo "$(hostname) $SLURM_LOCALID"' | sort | uniq -c | awk '{ printf "%s:%s ", $2, $3 } END { print "" }'

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
SAMPLES=$TEST_DIR/gpu-memory.samples
# one call per sample (nvidia-smi -lms buffers); used MiB of all GPUs
while :; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 0.5
done > "$SAMPLES" 2> /dev/null &
SAMPLER=$!
# used host memory in MiB
HOST_SAMPLES=$TEST_DIR/host-memory.samples
while :; do
  free -m | awk '/^Mem:/ { print $3 }'
  sleep 1
done > "$HOST_SAMPLES" 2> /dev/null &
HOST_SAMPLER=$!
free -g

cd "$TEST_DIR/run" || exit 1
failed=0
rows=()
for case in $CASES; do
  IFS=: read -r m p rank_list refinements <<< "$case"
  bcs=$BCS; refinements=${refinements:-0}
  # the side length from the name of the mesh
  stretch=$STRETCH
  [[ $m =~ ^tkd_([0-9.]+)mm_ ]] && stretch=$(awk -v s=$STRAIN -v l=${BASH_REMATCH[1]} 'BEGIN { printf "%.16g", s * l }')
  key=$m; [ $refinements -gt 0 ] && key=$m-r$refinements
  for ranks in ${rank_list//,/ }; do
    for b in ${bcs//,/ }; do
      name=$key-p$p-$b-$ranks
      flag=; [ $b = periodic ] && flag=--periodic
      echo; echo "--------------- $name   $(date)"
      start_line=$(wc -l < "$SAMPLES")
      host_line=$(wc -l < "$HOST_SAMPLES")
      [ $ranks -le $((4 * NODES)) ] || { echo "$name: more ranks than GPUs"; failed=$((failed + 1)); continue; }
      per_node=$((ranks < 4 ? ranks : 4))
      echo "stretch $stretch" > $name.log
      timeout -k 20 $RUN_TIMEOUT srun --mpi=pspmix --nodes=$(((ranks + 3) / 4)) --ntasks=$ranks --ntasks-per-node=$per_node \
        --cpus-per-task=72 --cpu-bind=cores --gpu-bind=closest \
        "$PROGRAM" $p $refinements $SOLVER --stretch=$stretch --mesh="$MESHES/$m.msh" $flag >> $name.log 2>&1
      status=$?
      peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
      host=$(tail -n +$((host_line + 1)) "$HOST_SAMPLES" |
        awk 'NR == 1 { first = $1 } $1 > max { max = $1 } END { printf "%.0f", (max - first) / 1024 }')
      echo "$name: stretch $stretch, peak GPU memory $peak MiB, host memory +$host GiB"
      if [ $status -ne 0 ]; then
        echo "$name: exit $status"; tail -n 40 $name.log; failed=$((failed + 1))
        rows+=("$(printf "%-30s exit %s, peak GPU %s MiB, host +%s GiB" $name $status $peak $host)"); continue
      fi
      grep -E "^Newton:|periodic:|macroscopic: load 1|max \|u\||^time:|device memory, rank 0|^  setup|^  update|^  residual|^  CG +[0-9.e+-]+ s |^  CG: " $name.log
      dofs=$(sed -n 's/.* dofs=\([0-9]*\) .*/\1/p' $name.log | head -1)
      t=$(awk '/^time: total/ { print $3 }' $name.log)
      counts=$(sed -n 's/.*Newton iterations \([0-9]*\), CG iterations \([0-9]*\),.*/\1 \2/p' $name.log)
      per_cg=$(sed -n 's/.*(\([0-9.e+-]*\) ms per CG iteration).*/\1/p' $name.log)
      solve=$(sed -n 's/^time: total .* + solve \([0-9.e+-]*\) s.*/\1/p' $name.log)
      # the CG iterations alone: the scope "CG" over the CG iterations
      per_it=$(awk -v n="${counts#* }" '$1 == "CG" && $3 == "s" { printf "%.1f", 1000 * $2 / n }' $name.log)
      P11=$(grep "macroscopic: load 1.0000000000e+00" $name.log | tail -n 1 |
        awk '{ for (i = 1; i <= NF; ++i) if ($i == "P") print $(i + 1) }')
      if [ -z "${REFERENCE[$key-p$p-$b]}" ] && [ -n "$REFERENCE_RUNS" ]; then
        for log in "$REFERENCE_RUNS"/$key-p$p-$b-*.log; do
          [ -f "$log" ] || continue
          # logs of the earlier jobs have no stretch line: all at STRETCH
          other=$(sed -n '1s/^stretch //p' "$log"); other=${other:-0.4938015821857216}
          [ "$other" = "$stretch" ] || { echo "not a reference (stretch $other): $log"; continue; }
          REFERENCE[$key-p$p-$b]=$(grep "macroscopic: load 1.0000000000e+00" "$log" | tail -n 1 |
            awk '{ for (i = 1; i <= NF; ++i) if ($i == "P") print $(i + 1) }')
          [ -n "${REFERENCE[$key-p$p-$b]}" ] && { echo "reference: $log"; break; }
        done
      fi
      [ -n "${REFERENCE[$key-p$p-$b]}" ] || { REFERENCE[$key-p$p-$b]=$P11; first_run=1; }
      reference=${REFERENCE[$key-p$p-$b]}
      verdict=$(awk -v a="$P11" -v b="$reference" -v tol=$TOLERANCE 'BEGIN {
        if (a == "" || b == "") { print "- NO VALUE"; exit }
        e = (a > b ? a - b : b - a) / b; printf "%.1e %s", e, (e <= tol) ? "OK" : "FAILED" }')
      [ -n "$first_run" ] && [ -n "$P11" ] && verdict="- first"
      first_run=
      echo "$name: P11 $P11, reference $reference, relative difference $verdict"
      [[ $verdict == *OK || $verdict == *first ]] || failed=$((failed + 1))
      gb=$(awk -v peak=$peak -v dofs=$dofs -v r=$ranks 'BEGIN { printf "%.3f", peak / 1024 / (dofs / r / 1e6) }')
      setup=$(sed -n 's/^time: total .* = setup \([0-9.e+-]*\) s.*/\1/p' $name.log)
      rows+=("$(printf "%-30s %10s %8s %8s %4s %6s %7s %7s %8s %7s %7s %14s %s" $name $dofs "$solve" "$setup" $counts "$per_cg" "$per_it" $peak $gb $host "$P11" "$verdict")")
    done
  done
done
kill $SAMPLER $HOST_SAMPLER

echo; echo "=============== summary   $(date)"
printf "%-30s %10s %8s %8s %4s %6s %7s %7s %8s %7s %7s %14s %s\n" run dofs "solve[s]" "setup[s]" Newt CG "ms/CG" "ms/it" "peakMiB" "GB/MDoF" "hostGiB" P11 "vs reference"
printf "%s\n" "${rows[@]}"
echo "ms/CG: solve with the updates of the preconditioner per CG iteration; ms/it: the CG iterations alone"
echo "peak MiB: the largest used memory of any GPU of the first node during the run; GB/MDoF: per GPU (DoFs / ranks)"
echo "host GiB: growth of the first node's used memory during the run"
echo "logs in $TEST_DIR/run"
echo "failed: $failed"

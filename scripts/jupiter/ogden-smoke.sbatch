#!/bin/bash -l
#SBATCH --job-name=ogden-smoke
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=01:30:00
#SBATCH --output=/e/project1/dealii-x/ivan/ogden-smoke-%j.out

# Smoke test before the Ogden scaling runs: source/newton_elasticity of main
# (f08034c, periodicity #150 + tight partitioner #161) on 1 and 4 H100 of one
# node, in the configuration of LUMI's known-good / d25-static (float levels,
# float linearization data, float MueLu, --tangent=float), Ogden, F = 1.4938 I
# in 10 load steps with the predictor, symmetric and periodic, on the D2.5 TKD
# meshes. Per run: P11 against LUMI d25-static 24668331 (same commit and
# options, 8 MI250X dies), Newton/CG counts, ms per CG iteration and the peak
# GPU memory (nvidia-smi, all GPUs) -> GB per million DoFs per GPU, the input
# for the sizes of the scaling runs. The last line is "failed: 0" if every run
# finished and agrees with LUMI.
#
#   SRC=$HOME/codes/dealiiX-portable-multigrid   clone that has COMMIT
#   COMMIT=f08034c
#   TEST_DIR=/e/scratch/dealii-x/ivan/builds/ogden-smoke-$SLURM_JOB_ID   sources,
#     build, logs; must not exist yet, nothing is deleted
#   MESHES=/e/project1/dealii-x/ivan/meshes   alveolar_hex_small.msh,
#     alveolar_hex.msh, tkd_2mm_n6.msh
#   CASES="mesh:degree:ranks[:bcs] ..."   bcs: symmetric,periodic (default both)
#   RUN_TIMEOUT=1200   seconds per program run
#   TOLERANCE=1e-5     P11 against LUMI (Newton stops at 1e-6)
#   DEAL_II_DIR=$WORK/dealii/dealii-trilinos   (as newton_tet_jupiter.sbatch)

SRC=${SRC:-$HOME/codes/dealiiX-portable-multigrid}
COMMIT=${COMMIT:-f08034c}
TEST_DIR=${TEST_DIR:-/e/scratch/dealii-x/ivan/builds/ogden-smoke-${SLURM_JOB_ID:-$$}}
MESHES=${MESHES:-/e/project1/dealii-x/ivan/meshes}
CASES=${CASES:-"alveolar_hex_small:2:1,4 alveolar_hex:2:4 alveolar_hex_small:4:4 alveolar_hex:4:4
  tkd_2mm_n6:2:4 tkd_2mm_n6:4:4 tkd_2mm_n6:4:1:symmetric"}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
TOLERANCE=${TOLERANCE:-1e-5}
SOLVER="0 10 0 1e-6 0 --tangent=float --smoothing-degree=5 --amg-adaptive=3 --first-step=0.01
  --extrapolate --cg-abs=1e-6 --newton-abs=1e-6 --newton-rel=1e-6 --device-memory
  --stretch=0.4938015821857216 --material=ogden --pmg --coarse=amg --macroscopic"

# P11 at F = 1.4938 I, LUMI d25-static 24668331
declare -A REFERENCE=(
  [alveolar_hex_small-p2-symmetric]=2.5530892422e+02 [alveolar_hex_small-p2-periodic]=2.5530871304e+02
  [alveolar_hex_small-p4-symmetric]=2.5410167744e+02 [alveolar_hex_small-p4-periodic]=2.5410167966e+02
  [alveolar_hex-p2-symmetric]=3.9746260339e+02 [alveolar_hex-p2-periodic]=3.9746262343e+02
  [alveolar_hex-p4-symmetric]=3.9578030191e+02 [alveolar_hex-p4-periodic]=3.9578030305e+02
  [tkd_2mm_n6-p2-symmetric]=1.6990190506e+02 [tkd_2mm_n6-p2-periodic]=1.6990190229e+02
  [tkd_2mm_n6-p4-symmetric]=1.6933394940e+02 [tkd_2mm_n6-p4-periodic]=1.6933395068e+02)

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
for mesh in alveolar_hex_small alveolar_hex tkd_2mm_n6; do
  [ -f "$MESHES/$mesh.msh" ] || { echo "no mesh $MESHES/$mesh.msh"; exit 1; }
done
commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
git -C "$SRC" log -1 --format='commit %H %s' "$commit"
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/src" "$TEST_DIR/run" || exit 1
git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1
echo "TEST_DIR=$TEST_DIR"

echo "===== build   $(date)"
cmake -S "$TEST_DIR/src" -B "$TEST_DIR/build" -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DPORTABLE_MULTIGRID_DRIVERS=ON -DPORTABLE_MULTIGRID_BENCHMARKS=OFF \
  -DNEWTON_ELASTICITY_PMG_NUMBER=float -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=ON \
  -DNEWTON_ELASTICITY_AMG_NUMBER=float > "$TEST_DIR/configure.log" 2>&1 ||
  { cat "$TEST_DIR/configure.log"; echo "FAILED: configure"; exit 1; }
cmake --build "$TEST_DIR/build" -j 4 --target source.newton_elasticity > "$TEST_DIR/build.log" 2>&1 ||
  { grep -E -A5 "error" "$TEST_DIR/build.log" | head -60; echo "FAILED: build"; exit 1; }
PROGRAM=$TEST_DIR/build/source/newton_elasticity/program
[ -x "$PROGRAM" ] || { echo "no $PROGRAM"; exit 1; }
ldd "$PROGRAM" | grep -E 'libdeal_II|libkokkoscore|libmuelu'
echo "built   $(date)"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
SAMPLES=$TEST_DIR/gpu-memory.samples
# one call per sample (nvidia-smi -lms buffers); used MiB of all GPUs
while :; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 0.5
done > "$SAMPLES" 2> /dev/null &
SAMPLER=$!

cd "$TEST_DIR/run" || exit 1
failed=0
rows=()
for case in $CASES; do
  IFS=: read -r m p rank_list bcs <<< "$case"
  bcs=${bcs:-symmetric,periodic}
  for ranks in ${rank_list//,/ }; do
    for b in ${bcs//,/ }; do
      name=$m-p$p-$b-$ranks
      flag=; [ $b = periodic ] && flag=--periodic
      echo; echo "--------------- $name   $(date)"
      start_line=$(wc -l < "$SAMPLES")
      timeout -k 20 $RUN_TIMEOUT srun --mpi=pspmix --ntasks=$ranks --ntasks-per-node=$ranks \
        --cpus-per-task=72 --cpu-bind=cores --gpu-bind=closest \
        "$PROGRAM" $p $SOLVER --mesh="$MESHES/$m.msh" $flag > $name.log 2>&1
      status=$?
      peak=$(tail -n +$((start_line + 1)) "$SAMPLES" | awk '$1 > max { max = $1 } END { print max + 0 }')
      if [ $status -ne 0 ]; then
        echo "$name: exit $status"; tail -n 40 $name.log; failed=$((failed + 1))
        rows+=("$(printf "%-34s exit %s" $name $status)"); continue
      fi
      grep -E "^Newton:|periodic:|macroscopic: load 1|max \|u\||^time:|device memory, rank 0" $name.log
      dofs=$(sed -n 's/.* dofs=\([0-9]*\) .*/\1/p' $name.log | head -1)
      t=$(awk '/^time: total/ { print $3 }' $name.log)
      counts=$(sed -n 's/.*Newton iterations \([0-9]*\), CG iterations \([0-9]*\),.*/\1 \2/p' $name.log)
      per_cg=$(sed -n 's/.*(\([0-9.e+-]*\) ms per CG iteration).*/\1/p' $name.log)
      P11=$(grep "macroscopic: load 1.0000000000e+00" $name.log | tail -n 1 |
        awk '{ for (i = 1; i <= NF; ++i) if ($i == "P") print $(i + 1) }')
      reference=${REFERENCE[$m-p$p-$b]}
      verdict=$(awk -v a="$P11" -v b="$reference" -v tol=$TOLERANCE 'BEGIN {
        if (a == "" || b == "") { print "- NO VALUE"; exit }
        e = (a > b ? a - b : b - a) / b; printf "%.1e %s", e, (e <= tol) ? "OK" : "FAILED" }')
      echo "$name: P11 $P11, LUMI $reference, relative difference $verdict"
      [[ $verdict == *OK ]] || failed=$((failed + 1))
      gb=$(awk -v peak=$peak -v dofs=$dofs -v r=$ranks 'BEGIN { printf "%.3f", peak / 1024 / (dofs / r / 1e6) }')
      rows+=("$(printf "%-34s %10s %8s %4s %6s %8s %8s %7s %14s %s" $name $dofs "$t" $counts "$per_cg" $peak $gb "$P11" "$verdict")")
    done
  done
done
kill $SAMPLER

echo; echo "=============== summary   $(date)"
printf "%-34s %10s %8s %4s %6s %8s %8s %7s %14s %s\n" run dofs "total[s]" Newt CG "ms/CG" "peakMiB" "GB/MDoF" P11 "vs LUMI"
printf "%s\n" "${rows[@]}"
echo "peak MiB: the largest used memory of any GPU of the node during the run; GB/MDoF: per GPU (DoFs / ranks)"
echo "LUMI d25-static 24668331 (8 MI250X dies), total [s]: small p2 19.0/16.2, hex p2 19.3/21.3, small p4 39.2/44.1,"
echo "  hex p4 68.0/76.2, tkd p2 39.6/52.4, tkd p4 179.9/219.8 (symmetric/periodic)"
echo "logs in $TEST_DIR/run"
echo "failed: $failed"

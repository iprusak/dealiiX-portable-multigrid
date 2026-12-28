#!/bin/bash -l
#SBATCH --job-name=tissue-breathing
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=tissue-breathing-alex-%j.out

# The breathing protocol of ExaDG's alveolar_tissue (input_surfactant.json) on the tetrahedral tissue mesh
# L30_smooth_tet.msh (2.78M tetrahedra, micrometres: --mesh-scale=1e-3) with source/newton_elasticity_tet:
# Ogden, Wiechert surfactant scaled by 0.4, symmetry conditions on the box, dt = 0.125; 40 steps to the stretch
# 1.1856 while gamma ramps to gamma_eq (t_eq = 5), then CYCLES breathing cycles of T = 4 with
# J(t) = 1 + 0.15 (1 - cos(2 pi (t - 5) / T)) / 2, F = 1.1856 J^(1/3) I. GMRES to 1e-3, Newton to 1e-6, the AMG
# rebuilt at the first Newton iteration of each step (as ExaDG). Per degree the runs VARIANTS x ADAPTIVE:
#   none      the preconditioner without the surface tension
#   positive  the positive part of its tangent in the AMG matrix (--surface-amg=positive, as ExaDG), and all
#             of it in the smoothers of the p-levels above degree 1 (--surface-pmg=all)
#   full      all of it in the AMG matrix (--surface-amg) and the smoothers
# ADAPTIVE: 0 rebuilds the AMG in each step; f > 0 keeps it over the steps until a solve needs f times the
# GMRES iterations per digit of the first solve after the last rebuild (--amg-adaptive=f).
# SURFACE_ASSEMBLY: the surface term of the AMG matrix on the device, on the host, or both with the largest
# difference per rebuild (check); --surface-amg-assembly.
# DIAGONAL: 1 with the surface tension in the diagonal of the level smoothers, 0 without
# (--surface-pmg-diagonal=0); it acts from degree 2 on.
# BLOCK: 0 with the inverse diagonal in the level smoothers, 1 with the inverse 3 x 3 node blocks
# (--smoother-block).
# EIGENVALUES=1: the largest eigenvalue estimate of the smoothers per Newton iteration
# (--smoother-eigenvalues; finest level first), its range per run after the table.
# EXTRA: more options for every run, e.g. --smoother-eig-iterations=40.
# The table: Newton and GMRES iterations, AMG rebuilds and the time per run; then P11, the area and the mean surface tension
# at the end of each cycle. Last line: "failed: N".
#
#   SRC=$HOME/codes/dealiiX-portable-multigrid   clone that has COMMIT; on the login node first
#     git -C $SRC fetch https://github.com/iprusak/dealiiX-portable-multigrid.git surface-tension-multigrid-alex
#   COMMIT=FETCH_HEAD   TEST_DIR=$HOME/codes/tissue-runs/tissue-$SLURM_JOB_ID (must not exist yet; nothing is
#     deleted)
#   MESH=$HOME/codes/lung_application/meshes/real_geometry/L30_smooth_tet.msh   MESH_SCALE=1e-3
#   DEGREES="1"   VARIANTS="positive" (none stalls on this mesh at step 3; full: fewer iterations, slower)
#   ADAPTIVE="0 1.5 2 3"   SURFACE_ASSEMBLY="device"   DIAGONAL="1"   CYCLES=2   RANKS=4   RUN_TIMEOUT=1200 (degree 1: 8-10 min per run on 4 A100;
#     raise it and --time for degree 2 or more cycles)
#   PROGRAM=   a binary of an earlier job (its TEST_DIR/build/program): no build
#   ENV=$HOME/sw/env-alex-a100-float.sh   DEAL_II=$HOME/sw/dealii/dealii-trilinos-float-a100 (MueLu in float)

ENV=${ENV:-$HOME/sw/env-alex-a100-float.sh}
source "$ENV"
SRC=${SRC:-$HOME/codes/dealiiX-portable-multigrid}
COMMIT=${COMMIT:-FETCH_HEAD}
TEST_DIR=${TEST_DIR:-$HOME/codes/tissue-runs/tissue-${SLURM_JOB_ID:-$$}}
MESH=${MESH:-$HOME/codes/lung_application/meshes/real_geometry/L30_smooth_tet.msh}
MESH_SCALE=${MESH_SCALE:-1e-3}
DEAL_II=${DEAL_II:-$HOME/sw/dealii/dealii-trilinos-float-a100}
DEGREES=${DEGREES:-"1"}
VARIANTS=${VARIANTS:-"positive"}
ADAPTIVE=${ADAPTIVE:-"0 1.5 2 3"}
SURFACE_ASSEMBLY=${SURFACE_ASSEMBLY:-"device"}
DIAGONAL=${DIAGONAL:-"1"}
BLOCK=${BLOCK:-"0"}
EIGENVALUES=${EIGENVALUES:-}
EXTRA=${EXTRA:-}
CYCLES=${CYCLES:-2}
RANKS=${RANKS:-4}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
AMG_NUMBER=${AMG_NUMBER:-float}
# p-levels: float with float linearization data, or double with double
PMG_NUMBER=${PMG_NUMBER:-float}
LINEARIZATION_FLOAT=ON
[ "$PMG_NUMBER" = float ] || LINEARIZATION_FLOAT=OFF
PROGRAM=${PROGRAM:-}
DRY_RUN=${DRY_RUN:-}
export OMP_NUM_THREADS=1

echo "$(hostname)   $(date)"
echo "TEST_DIR=$TEST_DIR"
if [ -z "$DRY_RUN" ]; then
  echo "OMPI_CXX=$OMPI_CXX"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  [ -f "$MESH" ] || { echo "no mesh $MESH"; exit 1; }
  [ -d "$DEAL_II" ] || { echo "no deal.II $DEAL_II"; exit 1; }
  [ -x "$OMPI_CXX" ] || { echo "OMPI_CXX=$OMPI_CXX is not nvcc_wrapper: no device code"; exit 1; }
fi

mkdir -p "$(dirname "$TEST_DIR")" || exit 1
mkdir "$TEST_DIR" || exit 1
mkdir "$TEST_DIR/run" || exit 1

if [ -n "$DRY_RUN" ]; then
  echo "===== dry run: no build, the commands only"
  PROGRAM=${PROGRAM:-program}
elif [ -n "$PROGRAM" ]; then
  [ -x "$PROGRAM" ] || { echo "no program $PROGRAM"; exit 1; }
  echo "===== no build: PROGRAM=$PROGRAM"
  ls -l "$PROGRAM"
else
  commit=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}") || exit 1
  git -C "$SRC" log -1 --format='commit %H %s' "$commit"
  mkdir "$TEST_DIR/src" || exit 1
  git -C "$SRC" archive "$commit" | tar -x -C "$TEST_DIR/src" || exit 1

  echo "===== build   $(date)"
  cmake -S "$TEST_DIR/src/source/newton_elasticity_tet" -B "$TEST_DIR/build" \
    -DDEAL_II_DIR="$DEAL_II" -DCMAKE_CXX_COMPILER=${CXX_COMPILER:-mpicxx} -DCMAKE_BUILD_TYPE=Release \
    -DNEWTON_ELASTICITY_PMG_NUMBER=$PMG_NUMBER -DNEWTON_ELASTICITY_AMG_NUMBER=$AMG_NUMBER \
    -DNEWTON_ELASTICITY_LINEARIZATION_FLOAT=$LINEARIZATION_FLOAT > "$TEST_DIR/build.log" 2>&1 &&
    cmake --build "$TEST_DIR/build" -j ${SLURM_CPUS_PER_TASK:-16} >> "$TEST_DIR/build.log" 2>&1 ||
    { tail -n 40 "$TEST_DIR/build.log"; echo "FAILED: build"; exit 1; }
  echo "built   $(date)"
  PROGRAM=$TEST_DIR/build/program
fi

cd "$TEST_DIR/run" || exit 1

# one waypoint per time step: the ramp (reached one step before t_eq, held), then the cycles
python3 - "$CYCLES" > path.txt <<'PY' || exit 1
import math, sys
cycles = int(sys.argv[1])
stretch, amplitude, period, dt, t_eq = 1.1856311014966876, 0.15, 4., 0.125, 5.
way = ["0:1", f"{t_eq - dt!r}:{stretch!r}", f"{t_eq!r}:{stretch!r}"]
for k in range(1, round(cycles * period / dt) + 1):
    J = 1. + amplitude * (1. - math.cos(2. * math.pi * k * dt / period)) / 2.
    way.append(f"{t_eq + k * dt!r}:{stretch * J ** (1. / 3.)!r}")
print(";".join(way), end="")
PY
echo "path: $(tr ';' '\n' < path.txt | wc -l) waypoints up to t = $(tr ';' '\n' < path.txt | tail -n 1 | cut -d: -f1)"

failed=0
names=""
PROTOCOL="0 1 0 1e-3 --outer=gmres --surface-tension=wiechert --surfactant-scaling=0.4 --time-step=0.125
  --equilibration-time=5 --smoothing-degree=5 --amg-every=1000 --extrapolate --cg-abs=1e-6 --newton-abs=1e-6
  --newton-rel=1e-6 --device-memory --material=ogden --pmg --coarse=amg --macroscopic --mesh-scale=$MESH_SCALE"

for p in $DEGREES; do
  for v in $VARIANTS; do
    case $v in none) opt= ;; positive) opt="--surface-pmg=all --surface-amg=positive" ;;
      # positive part in the AMG only, no surface term in the p-level smoothers
      amg) opt="--surface-amg=positive" ;;
      # positive part in the p-level smoothers and in the AMG
      pospart) opt="--surface-pmg=positive --surface-amg=positive" ;;
      full) opt="--surface-pmg=all --surface-amg" ;; *) echo "variant $v?"; exit 1 ;; esac
    for f in $ADAPTIVE; do for s in $SURFACE_ASSEMBLY; do for d in $DIAGONAL; do for b in $BLOCK; do
      name=tissue-p$p-$v
      run_opt=$opt
      [ "$d" = 1 ] || { name=$name-nodiag; run_opt="$opt --surface-pmg-diagonal=0"; }
      [ "$b" = 0 ] || { name=$name-block; run_opt="$run_opt --smoother-block"; }
      [ "$f" = 0 ] || { name=$name-a$f; run_opt="$run_opt --amg-adaptive=$f"; }
      [ $v = none ] || run_opt="$run_opt --surface-amg-assembly=$s"
      [ -z "$EIGENVALUES" ] || run_opt="$run_opt --smoother-eigenvalues"
      [ -z "$EXTRA" ] || run_opt="$run_opt $EXTRA"
      [ $s = device ] || name=$name-$s
      names="$names $name"
      echo; echo "--------------- $name   $(date)"
      echo "options: $run_opt"
      if [ -n "$DRY_RUN" ]; then
        echo mpirun -np $RANKS "$PROGRAM" $p $PROTOCOL $run_opt "--deformation-path=<path.txt>" --mesh="$MESH"
        continue
      fi
      timeout -k 20 $RUN_TIMEOUT mpirun -np $RANKS "$PROGRAM" $p $PROTOCOL $run_opt \
        "--deformation-path=$(cat path.txt)" --mesh="$MESH" > $name.log 2>&1
      status=$?
      if [ $status -ne 0 ]; then
        echo "$name: exit $status after $(grep -c '^load step' $name.log) steps"; tail -n 30 $name.log
        failed=$((failed + 1))
      else
        grep -E "^Newton:|^surface tension:|p-levels|AMG matrix \(|^max \|u\||^time: total" $name.log
        grep -E "^AMG hierarchies built|update: AMG" $name.log
        grep "surface term on the device" $name.log | awk '{ ++n; if ($NF + 0 >= worst) { worst = $NF + 0; line = $0 } }
          END { if (n) print n " rebuilds checked, the largest difference:" line }'
      fi
    done; done; done; done
  done
done

echo; echo "=============== summary   $(date)"
printf "%-30s %6s %9s %7s %8s %6s   %s\n" run steps "total [s]" Newton GMRES AMG "t: P11, area / S0, mean gamma at the end of the ramp and of each cycle"
for name in $names; do
  [ -f $name.log ] || continue
  awk -v name=$name '
    /^load step/ { ++steps }
    /^max \|u\|/ { for (i = 1; i <= NF; ++i) { if ($i == "Newton") newton = $(i + 2); if ($i == "CG" && gmres == "") gmres = $(i + 2) }
                   sub(",", "", newton); sub(",", "", gmres) }
    /^time: total/ { total = $3 }
    /^AMG hierarchies built/ { built = $NF }
    /^  macroscopic:/ { for (i = 1; i <= NF; ++i) { if ($i == "P") p11 = $(i + 1); if ($i == "area") { a0 = $(i + 1); a = $(i + 3) } }
                        if (steps >= 40 && (steps - 40) % 32 == 0)
                          points = points sprintf("  %g: %.5g, %.4f, %.4f", steps * 0.125, p11, a / a0, $NF) }
    END { printf "%-30s %6d %9s %7s %8s %6s %s\n", name, steps, total, newton, gmres, built, points }' $name.log
done

if [ -n "$EIGENVALUES" ]; then
  echo; echo "smoother lambda_max of the finest level over the Newton iterations: min, mean, max"
  for name in $names; do
    [ -f $name.log ] || continue
    awk -v name=$name '
      { for (i = 1; i < NF; ++i) if ($i == "lambda_max") { x = $(i + 1); sub(/\)/, "", x); x += 0; ++n; sum += x
            if (n == 1 || x < lo) lo = x; if (n == 1 || x > hi) hi = x } }
      END { if (n) printf "%-30s %6d values  %12.6g %12.6g %12.6g\n", name, n, lo, sum / n, hi }' $name.log
  done
fi

echo; echo "logs in $TEST_DIR/run   $(date)"
echo "failed: $failed"

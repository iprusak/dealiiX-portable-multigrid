#!/bin/bash
#SBATCH --job-name=tet-tests
#SBATCH --account=dealii-X
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --threads-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=tet-tests-jupiter-%j.out

# The tests of the testsuite (tests/) for tetrahedra on one JUPITER node, the
# twin of tet_tests_alex.sbatch. Configures tests/ into BUILD, compiles the
# selected tests in parallel, then runs them one after the other (the
# mpirun=N variants with srun -n N). Submit from the root of the clone.
#
#   TESTS=tet          regular expression of ctest -R
#   BUILD_JOBS=24      nvcc compilations at once
#   BUILD=$PWD/build-tests-jupiter-trilinos
#   DEAL_II_DIR=$WORK/dealii/dealii-trilinos   (Tpetra + MueLu: 36 tests;
#                      dealii-master without MueLu: 32)
#   NUMDIFF_DIR=$WORK/sw/bin

TESTS=${TESTS:-tet}
BUILD_JOBS=${BUILD_JOBS:-24}
BUILD=${BUILD:-$PWD/build-tests-jupiter-trilinos}
NUMDIFF_DIR=${NUMDIFF_DIR:-$WORK/sw/bin}

source scripts/jupiter/env.sh "${DEAL_II_DIR:-$WORK/dealii/dealii-trilinos}"
export UCX_NUM_PPN=4

# no git on the compute nodes: read the commit from .git (clone, not worktree)
head=$(cat .git/HEAD 2>/dev/null)
case $head in
  ref:*) ref=${head#ref: }
         echo "commit $(cat ".git/$ref" 2>/dev/null || grep " $ref\$" .git/packed-refs | cut -c1-40) ($ref)" ;;
  "")    echo "commit unknown (.git is not a directory)" ;;
  *)     echo "commit $head (detached)" ;;
esac
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
grep -hE 'DEAL_II_WITH_TRILINOS$|DEAL_II_TRILINOS_WITH_TPETRA(_MUELU)?$' \
  "$DEAL_II_DIR"/include/deal.II/base/config.h

cmake -S tests -B "$BUILD" \
  -DDEAL_II_DIR="$DEAL_II_DIR" \
  -DNUMDIFF_DIR="$NUMDIFF_DIR" \
  -DTESTSUITE_MPIEXEC=srun \
  -DTESTSUITE_MPIEXEC_PREFLAGS="--mpi=pspmix;--cpu-bind=cores;--gpu-bind=closest" \
  > "$BUILD.configure.log" || { cat "$BUILD.configure.log"; exit 1; }
grep NUMDIFF_EXECUTABLE "$BUILD/CMakeCache.txt"
ctest --test-dir "$BUILD" -N -R "$TESTS" | tail -1

# executables of the selected tests: the ctest names without the run variant
targets=$(ctest --test-dir "$BUILD" -N -R "$TESTS" |
            sed -nE 's#^ *Test +\#[0-9]+: ([^/]+)/([^.]+)(\..*)?\.(debug|release)$#\1.\2.\4#p' |
            sort -u)
echo "building $(echo $targets | wc -w) executables"
time cmake --build "$BUILD" -j "$BUILD_JOBS" --target $targets > "$BUILD.build.log" 2>&1 ||
  echo "build of some tests failed, see $BUILD.build.log (ctest reports them)"

time ctest --test-dir "$BUILD" -R "$TESTS" --output-on-failure

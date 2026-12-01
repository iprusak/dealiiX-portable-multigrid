#!/bin/bash
# Registers, stack and spill bytes of the elasticity_residual kernels, as nvcc
# reports them with --resource-usage, for the materials MATERIALS at degree
# DEGREE: a build of its own (BUILD), the compiler output in
# BUILD/resource-usage.log, here the kernels whose name contains FILTER.
# Run in the repository after sourcing the environment of the machine:
#   source scripts/jupiter/env.sh
#   scripts/elasticity_resource_usage.sh
#
#   MATERIALS="ogden2;ogden3"   DEGREE=2   BUILD=build-resource-usage
#   FILTER=LocalElasticityLinearizationOperator

MATERIALS=${MATERIALS:-"ogden2;ogden3"}
DEGREE=${DEGREE:-2}
BUILD=${BUILD:-build-resource-usage}
FILTER=${FILTER:-LocalElasticityLinearizationOperator}
LOG=$BUILD/resource-usage.log

cmake -S . -B "$BUILD" -DDEAL_II_DIR="$DEAL_II_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DPORTABLE_MULTIGRID_DRIVERS=OFF -DCMAKE_CXX_FLAGS="--resource-usage" \
  -DELASTICITY_RESIDUAL_MATERIALS="$MATERIALS" -DELASTICITY_RESIDUAL_DEGREES="$DEGREE" \
  > "$BUILD.configure.log" 2>&1 || { echo "configure failed, see $BUILD.configure.log"; exit 1; }

# one job: the report of a kernel stays in one piece
cmake --build "$BUILD" --target performance_tests.elasticity_residual -j 1 > "$LOG" 2>&1
echo "build exit $?, $(grep -c 'Compiling entry function' "$LOG") kernels in $LOG"

# OgdenLinearizationE<n>: n = level - 1; the two b<0|1> after it: fused, linearize
grep -A 3 "Compiling entry function.*$FILTER" "$LOG" |
  sed -E 's/.*OgdenLinearizationE([0-9]).*FEEvaluationI(Li[0-9]+E)+dEELb([01])ELb([01])E.*/kernel: Ogden enum \1, fused \3, linearize \4/' |
  grep -v "^--$"

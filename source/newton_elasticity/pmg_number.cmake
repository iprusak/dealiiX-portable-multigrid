# Number type of the p-multigrid levels of the Newton driver: double, or
# float (levels in float, MueLu AMG in double, the outer solver in double)
set(NEWTON_ELASTICITY_PMG_NUMBER "double" CACHE STRING
  "number type of the p-multigrid levels: double or float")
# Ogden storage level: 0 nothing stored, 1 .. 5 OgdenLinearization gradient ..
# folded (the stored data of all operators, double and float)
set(NEWTON_ELASTICITY_OGDEN_LEVEL "1" CACHE STRING
  "Ogden storage level of the Newton driver: 0 .. 5")
# Number type of the MueLu matrix and hierarchy: float needs Tpetra with float
set(NEWTON_ELASTICITY_AMG_NUMBER "double" CACHE STRING
  "number type of the MueLu AMG: double or float")
function(newton_elasticity_pmg_number _target)
  if(NOT NEWTON_ELASTICITY_PMG_NUMBER MATCHES "^(double|float)$")
    message(FATAL_ERROR "NEWTON_ELASTICITY_PMG_NUMBER must be double or float, "
      "not ${NEWTON_ELASTICITY_PMG_NUMBER}")
  endif()
  target_compile_definitions(${_target} PRIVATE
    NEWTON_ELASTICITY_PMG_NUMBER=${NEWTON_ELASTICITY_PMG_NUMBER})
  if(NOT NEWTON_ELASTICITY_OGDEN_LEVEL MATCHES "^[0-5]$")
    message(FATAL_ERROR "NEWTON_ELASTICITY_OGDEN_LEVEL must be 0 .. 5, "
      "not ${NEWTON_ELASTICITY_OGDEN_LEVEL}")
  endif()
  target_compile_definitions(${_target} PRIVATE
    NEWTON_ELASTICITY_OGDEN_LEVEL=${NEWTON_ELASTICITY_OGDEN_LEVEL})
  if(NOT NEWTON_ELASTICITY_AMG_NUMBER MATCHES "^(double|float)$")
    message(FATAL_ERROR "NEWTON_ELASTICITY_AMG_NUMBER must be double or float, "
      "not ${NEWTON_ELASTICITY_AMG_NUMBER}")
  endif()
  target_compile_definitions(${_target} PRIVATE
    NEWTON_ELASTICITY_AMG_NUMBER=${NEWTON_ELASTICITY_AMG_NUMBER})
endfunction()

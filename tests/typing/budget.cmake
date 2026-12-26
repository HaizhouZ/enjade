set(policy "src/enjade/solver/_schedule/policy.py")
file(STRINGS "${policy}" contracts REGEX "^[ \t]*post:")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${Python_EXECUTABLE}" -m crosshair check --report_all --per_condition_timeout 8 "${policy}"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" OUTPUT_VARIABLE report
  RESULT_VARIABLE result)
string(REGEX MATCHALL "Confirmed over all paths" confirmed "${report}")
list(LENGTH contracts expected_count)
list(LENGTH confirmed confirmed_count)
if(NOT result EQUAL 0 OR NOT expected_count OR NOT confirmed_count EQUAL expected_count)
  message(FATAL_ERROR "Unverified MeshBudget contracts\n${report}")
endif()
message(STATUS "CrossHair confirmed ${confirmed_count} MeshBudget contracts")

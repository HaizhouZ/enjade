function(check_symbolic policy pattern analysis)
  file(STRINGS "${policy}" contracts REGEX "${pattern}")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${Python_EXECUTABLE}" -m crosshair check --analysis_kind "${analysis}"
      --report_all --per_condition_timeout 8 "${policy}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" OUTPUT_VARIABLE report
    RESULT_VARIABLE result)
  string(REGEX MATCHALL "Confirmed over all paths" confirmed "${report}")
  list(LENGTH contracts expected_count)
  list(LENGTH confirmed confirmed_count)
  if(NOT result EQUAL 0 OR NOT expected_count OR NOT confirmed_count EQUAL expected_count)
    message(FATAL_ERROR "Unverified contracts in ${policy}\n${report}")
  endif()
  message(STATUS "CrossHair confirmed ${confirmed_count} contracts in ${policy}")
endfunction()

check_symbolic("src/enjade/core/budget.py" "^[ \t]*post:" PEP316)
check_symbolic("src/enjade/core/entity.py" "^@ensure" icontract)

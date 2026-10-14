cmake_minimum_required(VERSION 3.24)
project(vertex_lab LANGUAGES NONE)
find_package(Python REQUIRED COMPONENTS Interpreter)
find_program(NVCC NAMES nvcc REQUIRED)
find_program(HOST_CXX NAMES c++ g++ REQUIRED)
set(VERTEX_CUDA_ARCH "sm_89" CACHE STRING "CUDA target architecture (e.g. sm_89)")
if(NOT VERTEX_CUDA_ARCH MATCHES "^sm_[0-9]+[a-z]?$" )
  message(FATAL_ERROR "VERTEX_CUDA_ARCH must be an explicit sm_ target")
endif()
set(VERTEX_NATIVE_DIR "${CMAKE_SOURCE_DIR}/build/native" CACHE PATH "Native artifact output")
execute_process(COMMAND "${Python_EXECUTABLE}" -c
  "import importlib.util; print(next(iter(importlib.util.find_spec('tilelang').submodule_search_locations)))"
  OUTPUT_VARIABLE TILELANG_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(SOURCE_ROOT "${CMAKE_SOURCE_DIR}/src/vertex_lab")
file(GLOB_RECURSE KERNEL_SOURCES CONFIGURE_DEPENDS "${SOURCE_ROOT}/*.py" "${SOURCE_ROOT}/*.cuh")
file(GLOB_RECURSE COMPILER_HEADERS CONFIGURE_DEPENDS "${TILELANG_DIR}/*.h" "${TILELANG_DIR}/*.hpp" "${TILELANG_DIR}/*.cuh")
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/artifacts/manifest.json"
  COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${CMAKE_SOURCE_DIR}/src" "NVCC=${NVCC}"
    "${Python_EXECUTABLE}" -m vertex_lab.aot.build
    --output "${VERTEX_NATIVE_DIR}/artifacts" --architecture "${VERTEX_CUDA_ARCH}"
  DEPENDS ${KERNEL_SOURCES} ${COMPILER_HEADERS} "${NVCC}" "${HOST_CXX}" "${CMAKE_CURRENT_LIST_FILE}"
  VERBATIM USES_TERMINAL)
add_custom_target(tilelang_kernels ALL DEPENDS "${VERTEX_NATIVE_DIR}/artifacts/manifest.json")
set(NATIVE_OUTPUTS "")
foreach(name IN ITEMS live_assemble live_assemble_analytic pcg)
  set(flags "")
  if(name STREQUAL "pcg")
    set(source "${SOURCE_ROOT}/solver/pcg.cu")
    list(APPEND flags -DTHREAD_COUNT=288 -maxrregcount=72)
  else()
    set(source "${SOURCE_ROOT}/assembly/bsr/assemble.cu")
    if(name STREQUAL "live_assemble_analytic")
      list(APPEND flags -DVERTEX_ANALYTIC_CONTACT=1)
    endif()
  endif()
  set(output "${VERTEX_NATIVE_DIR}/pcg_artifacts/${name}.so")
  add_custom_command(OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${VERTEX_NATIVE_DIR}/pcg_artifacts"
    COMMAND "${NVCC}" -O3 -std=c++17 "-arch=${VERTEX_CUDA_ARCH}" -shared
      -Xcompiler=-fPIC -Xptxas=-v "-I${SOURCE_ROOT}" "-I${TILELANG_DIR}/src"
      "-I${TILELANG_DIR}/3rdparty/cutlass/include" ${flags}
      -MD -MF "${output}.d" "${source}" -o "${output}"
    DEPENDS "${source}" "${NVCC}" "${HOST_CXX}" "${CMAKE_CURRENT_LIST_FILE}"
    DEPFILE "${output}.d" VERBATIM)
  list(APPEND NATIVE_OUTPUTS "${output}")
endforeach()
execute_process(COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --includedir
  OUTPUT_VARIABLE FFI_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --libfiles
  OUTPUT_VARIABLE FFI_LIBRARY OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(RUNTIME_SUPPORT "${VERTEX_NATIVE_DIR}/pcg_artifacts/runtime.so")
add_custom_command(OUTPUT "${RUNTIME_SUPPORT}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${VERTEX_NATIVE_DIR}/pcg_artifacts"
  COMMAND "${HOST_CXX}" -O2 -std=c++17 -shared -fPIC "-I${FFI_INCLUDE}"
    "-I${TILELANG_DIR}/3rdparty/tvm/include"
    "${SOURCE_ROOT}/common/runtime.cc" "${FFI_LIBRARY}" -o "${RUNTIME_SUPPORT}"
  DEPENDS "${SOURCE_ROOT}/common/runtime.cc" "${FFI_LIBRARY}" VERBATIM)
list(APPEND NATIVE_OUTPUTS "${RUNTIME_SUPPORT}")
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/src/vertex_lab/aot/native_manifest.py"
    "${VERTEX_NATIVE_DIR}/pcg_artifacts" "${VERTEX_CUDA_ARCH}"
  DEPENDS ${NATIVE_OUTPUTS} "${SOURCE_ROOT}/aot/native_manifest.py" VERBATIM)
add_custom_target(cuda_kernels ALL DEPENDS "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json")
# Install only files named by a complete, hash-checked manifest.
install(CODE "execute_process(COMMAND \"${Python_EXECUTABLE}\" \"${SOURCE_ROOT}/aot/install.py\"
  \"${VERTEX_NATIVE_DIR}\" \"\${CMAKE_INSTALL_PREFIX}/vertex_lab/aot\" COMMAND_ERROR_IS_FATAL ANY)")

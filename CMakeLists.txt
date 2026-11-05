cmake_minimum_required(VERSION 3.24)
project(vertex_lab LANGUAGES NONE)
find_package(Python REQUIRED COMPONENTS Interpreter)
find_program(NVCC NAMES nvcc REQUIRED)
find_program(HOST_CXX NAMES c++ g++ REQUIRED)
find_package(CUDAToolkit 13 REQUIRED)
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
set(VERTEX_TYPE_STUB "${VERTEX_NATIVE_DIR}/types/vertex_lab/aot/_program_types.pyi")
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/artifacts/manifest.json" "${VERTEX_TYPE_STUB}"
  COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${CMAKE_SOURCE_DIR}/src" "NVCC=${NVCC}"
    "${Python_EXECUTABLE}" -m vertex_lab.aot.build
    --output "${VERTEX_NATIVE_DIR}/artifacts" --architecture "${VERTEX_CUDA_ARCH}"
  DEPENDS ${KERNEL_SOURCES} ${COMPILER_HEADERS} "${NVCC}" "${HOST_CXX}" "${CMAKE_CURRENT_LIST_FILE}"
  VERBATIM USES_TERMINAL)
add_custom_target(tilelang_kernels ALL DEPENDS "${VERTEX_NATIVE_DIR}/artifacts/manifest.json" "${VERTEX_TYPE_STUB}")
execute_process(COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --includedir
  OUTPUT_VARIABLE FFI_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${Python_EXECUTABLE}" -m tvm_ffi.config --libfiles
  OUTPUT_VARIABLE FFI_LIBRARY OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(RUNTIME_SUPPORT "${VERTEX_NATIVE_DIR}/pcg_artifacts/runtime.so")
set(RUNTIME_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})
list(TRANSFORM RUNTIME_INCLUDES PREPEND "--include=")
file(GLOB_RECURSE RUNTIME_HEADERS CONFIGURE_DEPENDS "${FFI_INCLUDE}/*.h")
add_custom_command(OUTPUT "${RUNTIME_SUPPORT}" "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json"
  COMMAND "${CMAKE_COMMAND}" -E env "CXX=${HOST_CXX}"
    "${Python_EXECUTABLE}" "${SOURCE_ROOT}/aot/build_runtime.py"
    "${VERTEX_NATIVE_DIR}/pcg_artifacts" "${VERTEX_CUDA_ARCH}"
    "--toolkit=${CUDAToolkit_LIBRARY_ROOT}" ${RUNTIME_INCLUDES}
  DEPENDS "${SOURCE_ROOT}/common/runtime.cc" "${SOURCE_ROOT}/aot/build_runtime.py"
    "${TILELANG_DIR}/contrib/cc.py" "${TILELANG_DIR}/contrib/nvcc.py"
    "${FFI_LIBRARY}" ${RUNTIME_HEADERS} ${COMPILER_HEADERS} "${HOST_CXX}"
    "$<TARGET_FILE:CUDA::cudart_static>"
    "${CMAKE_CURRENT_LIST_FILE}" VERBATIM)
add_custom_target(runtime_support ALL DEPENDS "${RUNTIME_SUPPORT}" "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json")
# Install only files named by a complete, hash-checked manifest.
install(CODE "execute_process(COMMAND \"${Python_EXECUTABLE}\" \"${SOURCE_ROOT}/aot/install.py\"
  \"${VERTEX_NATIVE_DIR}\" \"\${CMAKE_INSTALL_PREFIX}/vertex_lab/aot\" COMMAND_ERROR_IS_FATAL ANY)")

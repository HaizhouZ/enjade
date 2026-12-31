cmake_minimum_required(VERSION 3.27)
project(enjade LANGUAGES CXX CUDA)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
find_package(Python 3.13 REQUIRED COMPONENTS Interpreter)
find_program(VERTEX_TASKSET taskset REQUIRED)
set(VERTEX_PYTHON_ENV
  "PYTHON_CPU_COUNT=2" "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1" "MKL_NUM_THREADS=1")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env ${VERTEX_PYTHON_ENV} "${Python_EXECUTABLE}" -c
    "import os; print(';'.join(map(str, sorted(os.sched_getaffinity(0))[:12])))"
  OUTPUT_VARIABLE VERTEX_CODEGEN_CPUS OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
if(NOT VERTEX_CODEGEN_CPUS)
  message(FATAL_ERROR "No CPUs available for CuTe AOT compilation")
endif()
find_package(CUDAToolkit 13 REQUIRED)
set(VERTEX_CUDA_ARCH "auto" CACHE STRING "CUDA target architecture (auto or sm_NN)")
if(VERTEX_CUDA_ARCH STREQUAL "auto")
  set(native_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  list(REMOVE_DUPLICATES native_archs)
  list(LENGTH native_archs arch_count)
  if(NOT arch_count EQUAL 1 OR NOT native_archs MATCHES "^([0-9]+[a-z]?)(-real)?$")
    message(FATAL_ERROR "No unique GPU target detected. Set -DVERTEX_CUDA_ARCH=sm_NN for the target device.")
  endif()
  set(VERTEX_CUDA_ARCH "sm_${CMAKE_MATCH_1}")
endif()
message(STATUS "EnJade CUDA target: ${VERTEX_CUDA_ARCH}")
if(NOT VERTEX_CUDA_ARCH MATCHES "^sm_[0-9]+[a-z]?$")
  message(FATAL_ERROR "VERTEX_CUDA_ARCH must be an explicit sm_ target")
endif()
string(REGEX REPLACE "^sm_" "" VERTEX_ARCH_NUMBER "${VERTEX_CUDA_ARCH}")
set(CMAKE_CUDA_ARCHITECTURES "${VERTEX_ARCH_NUMBER}-real")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# One CPU per CuTe process bounds its native pools to four threads, including
# the caller and CUDA helper. Three compile/link jobs share the 12-thread budget.
set(VERTEX_BUILD_JOBS 3 CACHE STRING "Concurrent AOT compilers")
set_property(GLOBAL PROPERTY JOB_POOLS vertex_build=${VERTEX_BUILD_JOBS})
set(CMAKE_JOB_POOL_COMPILE vertex_build)
set(CMAKE_JOB_POOL_LINK vertex_build)
set(VERTEX_NATIVE_DIR "${CMAKE_SOURCE_DIR}/build/native" CACHE PATH "Native artifact output")
set(SOURCE_ROOT "${CMAKE_SOURCE_DIR}/src/enjade")
# The pinned upstream ships annotated Python sources without a py.typed
# marker. Let the type checker resolve those same sources without copying
# stubs or modifying the installed distribution.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "from importlib.util import find_spec; print(next(iter(find_spec('kCuteDSL').submodule_search_locations)))"
  OUTPUT_VARIABLE KCUTE_SOURCE OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
file(MAKE_DIRECTORY "${VERTEX_NATIVE_DIR}/types")
file(CREATE_LINK "${KCUTE_SOURCE}" "${VERTEX_NATIVE_DIR}/types/kCuteDSL" SYMBOLIC)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "from importlib.util import find_spec; print(next(iter(find_spec('cutlass').submodule_search_locations)))"
  OUTPUT_VARIABLE CUTLASS_SOURCE OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
file(CREATE_LINK "${CUTLASS_SOURCE}" "${VERTEX_NATIVE_DIR}/types/cutlass" SYMBOLIC)
# Make the generated native signatures visible alongside the regular source
# package. PEP 561 partial stubs extend only the compiler-owned AOT namespace.
file(MAKE_DIRECTORY "${VERTEX_NATIVE_DIR}/types/enjade-stubs")
file(WRITE "${VERTEX_NATIVE_DIR}/types/enjade-stubs/py.typed" "partial\n")
file(CREATE_LINK "../enjade/backend" "${VERTEX_NATIVE_DIR}/types/enjade-stubs/backend" SYMBOLIC)

# Materialize complete kCuteDSL operators before discovery, type checks and AOT.
file(GLOB_RECURSE KERNEL_TEMPLATES CONFIGURE_DEPENDS "${SOURCE_ROOT}/kernel.py.in")
set(KERNEL_GENERATOR "${CMAKE_SOURCE_DIR}/scripts/generate_kernels.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${KERNEL_TEMPLATES} "${KERNEL_GENERATOR}" "${CMAKE_SOURCE_DIR}/src/ruff.toml")
execute_process(COMMAND "${Python_EXECUTABLE}" "${KERNEL_GENERATOR}"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)

# Keep host validation ahead of code generation, including on incremental builds.
file(GLOB_RECURSE HOST_SOURCES CONFIGURE_DEPENDS
  "${SOURCE_ROOT}/*.py" "${CMAKE_SOURCE_DIR}/tests/typing/*.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${HOST_SOURCES} "${CMAKE_SOURCE_DIR}/tests/typing/mypy.ini" "${CMAKE_SOURCE_DIR}/tests/contact_matrix.py")
set(HOST_TYPES "${Python_EXECUTABLE}" tests/contact_matrix.py --types)
# Audit every sealed package, including primitive-only modules without an AOT entry.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/pyproject.toml")
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "from kCuteDSL.config import KCuteConfig; print(';'.join(KCuteConfig.load().enforced_modules))"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE CUTE_PACKAGES OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
add_custom_target(operator_contracts
  COMMAND "${Python_EXECUTABLE}" -m kCuteDSL.cli lint ${CUTE_PACKAGES}
  COMMAND "${Python_EXECUTABLE}" -m kCuteDSL.cli audit --strict-ci ${CUTE_PACKAGES}
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  COMMENT "Checking kCuteDSL operator packages" VERBATIM)
add_custom_target(kcutedsl_check
  COMMAND "${Python_EXECUTABLE}" -m kCuteDSL.cli check --strict-ci --stop-on-fail src/enjade tests
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  COMMENT "Checking the complete kCuteDSL migration" VERBATIM)
add_custom_target(host_contracts ALL
  COMMAND ${HOST_TYPES}
  COMMAND "${Python_EXECUTABLE}" tests/architecture/test_architecture.py --check
  COMMAND "${CMAKE_COMMAND}" "-DPython_EXECUTABLE=${Python_EXECUTABLE}" -P tests/typing/budget.cmake
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  COMMENT "Checking host protocols, ownership and MeshBudget contracts" VERBATIM)
add_dependencies(host_contracts operator_contracts)
set(CODEGEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${VERTEX_PYTHON_ENV} "${Python_EXECUTABLE}" -c
  "from cutlass.runtime import find_runtime_libraries; print(';'.join(find_runtime_libraries(enable_tvm_ffi=False)))"
  OUTPUT_VARIABLE CUTE_RUNTIME_LIBRARIES OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)

# Import CuTe once for all inventories, rather than restarting Python per module.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
    ${VERTEX_PYTHON_ENV}
    "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python_EXECUTABLE}" -m enjade.backend.aot.build
    --inventory --output "${VERTEX_NATIVE_DIR}/types"
  OUTPUT_VARIABLE VERTEX_CUTE_INVENTORY OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

# Module membership comes from the same registry that generates the ABI.
# Put expensive compilations first without maintaining a second module list.
string(JSON module_count LENGTH "${VERTEX_CUTE_INVENTORY}")
if(module_count EQUAL 0)
  message(FATAL_ERROR "No native operators discovered")
endif()
math(EXPR last_module "${module_count} - 1")
set(VERTEX_CUTE_MODULES)
foreach(index RANGE ${last_module})
  string(JSON module MEMBER "${VERTEX_CUTE_INVENTORY}" ${index})
  list(APPEND VERTEX_CUTE_MODULES "${module}")
endforeach()
foreach(module IN ITEMS solver.assembly.bsr.numeric.kernel domains.mpm.mpm_contact.kernel
                        interactions.contact.evaluation_ops.kernel)
  if(module IN_LIST VERTEX_CUTE_MODULES)
    list(REMOVE_ITEM VERTEX_CUTE_MODULES "${module}")
    list(PREPEND VERTEX_CUTE_MODULES "${module}")
  endif()
endforeach()

# Validate consumers against the current signatures, even after a kernel rename.
execute_process(COMMAND ${HOST_TYPES} WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)

# CUDA 13.3 headers require the CUDA support shipped with Clang 22 or newer.
find_program(VERTEX_CLANGXX NAMES clang++-22 clang++ REQUIRED)
execute_process(COMMAND "${VERTEX_CLANGXX}" --version
  OUTPUT_VARIABLE VERTEX_CLANG_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
if(NOT VERTEX_CLANG_VERSION MATCHES "clang version ([0-9]+)")
  message(FATAL_ERROR "Cannot determine Clang version: ${VERTEX_CLANGXX}")
endif()
if(CMAKE_MATCH_1 LESS 22)
  message(FATAL_ERROR "CUDA 13.3 grid synchronization requires Clang 22 or newer; set VERTEX_CLANGXX")
endif()
find_path(VERTEX_CUDA_CCCL_INCLUDE cuda/std/type_traits
  HINTS ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES cccl REQUIRED)
find_program(VERTEX_GCC NAMES gcc REQUIRED)
get_filename_component(VERTEX_GCC_BIN "${VERTEX_GCC}" DIRECTORY)
get_filename_component(VERTEX_GCC_ROOT "${VERTEX_GCC_BIN}" DIRECTORY)
get_filename_component(VERTEX_CUDA_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
get_filename_component(VERTEX_CUDA_ROOT "${VERTEX_CUDA_BIN}" DIRECTORY)
set(VERTEX_GRID_SYNC_BC "${CODEGEN_DIR}/grid_sync.bc")
# PCG and cooperative simplex link this bitcode during AOT generation.
install(FILES "${VERTEX_GRID_SYNC_BC}" DESTINATION enjade/backend)
add_custom_command(OUTPUT "${VERTEX_GRID_SYNC_BC}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CODEGEN_DIR}"
  COMMAND "${VERTEX_CLANGXX}" "--gcc-toolchain=${VERTEX_GCC_ROOT}" -x cuda --cuda-device-only
    "--cuda-gpu-arch=${VERTEX_CUDA_ARCH}" "--cuda-path=${VERTEX_CUDA_ROOT}"
    -I "${CUDAToolkit_INCLUDE_DIRS}" -I "${VERTEX_CUDA_CCCL_INCLUDE}" -nocudalib -emit-llvm -O3 -Wno-unknown-cuda-version -c
    "${SOURCE_ROOT}/backend/grid_sync.cu" -o "${VERTEX_GRID_SYNC_BC}"
  DEPENDS host_contracts "${SOURCE_ROOT}/backend/grid_sync.cu" JOB_POOL vertex_build VERBATIM)

# Interleave declared variants across the existing compiler pool. All shards
# link into one module, each with its own stamp and inlined helper dependencies.
function(vertex_cute_module module)
  # Keep the compile command stable when other operators enter or leave the inventory.
  string(SHA256 module_hash "${module}")
  string(SUBSTRING "${module_hash}" 0 7 module_index)
  list(LENGTH VERTEX_CODEGEN_CPUS cpu_count)
  string(REPLACE "." "_" target "${module}")
  string(REPLACE "." "/" source "${module}")
  set(directory "${CODEGEN_DIR}/${target}")
  get_filename_component(source_directory "${SOURCE_ROOT}/${source}.py" DIRECTORY)
  set(package_initializer)
  if(EXISTS "${source_directory}/__init__.py")
    set(package_initializer "${source_directory}/__init__.py")
  endif()
  string(JSON variant_count LENGTH "${VERTEX_CUTE_INVENTORY}" "${module}")
  if(variant_count EQUAL 0)
    message(FATAL_ERROR "No native symbols declared by ${module}")
  endif()
  math(EXPR last_variant "${variant_count} - 1")
  set(symbols)
  foreach(index RANGE ${last_variant})
    string(JSON symbol GET "${VERTEX_CUTE_INVENTORY}" "${module}" ${index})
    list(APPEND symbols "${symbol}")
  endforeach()
  message(STATUS "CuTe AOT ${module}: ${variant_count} declared specializations")
  set(module_generated_deps)
  set(grid_sync_option)
  set(cooperative_modules solver.pcg.sparse_solver.kernel domains.fluid.pressure.kernel solver.pcg.resident_ops.kernel domains.fem.rod_direct.kernel
                          solver.hybrid_dat.simplex.kernel solver.hybrid_dat.joint_resident.kernel)
  if(module IN_LIST cooperative_modules)
    list(APPEND module_generated_deps "${VERTEX_GRID_SYNC_BC}")
    set(grid_sync_option --grid-sync "${VERTEX_GRID_SYNC_BC}")
  endif()
  math(EXPR shards "(${variant_count} + 2) / 3")
  if(shards GREATER VERTEX_BUILD_JOBS)
    set(shards "${VERTEX_BUILD_JOBS}")
  endif()
  math(EXPR last_shard "${shards} - 1")
  set(objects)
  foreach(shard RANGE ${last_shard})
    math(EXPR cpu_index "(0x${module_index} + ${shard}) % ${cpu_count}")
    list(GET VERTEX_CODEGEN_CPUS ${cpu_index} codegen_cpu)
    set(outputs)
    set(headers)
    foreach(index RANGE ${shard} ${last_variant} ${shards})
      list(GET symbols ${index} symbol)
      list(APPEND outputs "${directory}/${symbol}.o")
      list(APPEND headers "${directory}/${symbol}.h")
    endforeach()
    list(APPEND objects ${outputs})
    add_custom_command(OUTPUT "${directory}/codegen-${shard}.stamp" ${outputs} BYPRODUCTS ${headers}
      COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
        ${VERTEX_PYTHON_ENV}
        "CUTE_DSL_ENABLE_TVM_FFI=0"
        "${VERTEX_TASKSET}" -c "${codegen_cpu}" "${Python_EXECUTABLE}" -m enjade.backend.aot.build
        --module "${module}" --output "${directory}" --architecture "${VERTEX_CUDA_ARCH}"
        ${grid_sync_option} --shard ${shard} ${shards} --depfile "${directory}/dependencies-${shard}.d"
      COMMAND "${CMAKE_COMMAND}" -E touch "${directory}/codegen-${shard}.stamp"
      DEPENDS "${SOURCE_ROOT}/${source}.py" "${SOURCE_ROOT}/__init__.py"
        ${package_initializer} "${SOURCE_ROOT}/backend/aot/__init__.py"
        "${SOURCE_ROOT}/backend/aot/build.py"
        ${module_generated_deps}
      DEPFILE "${directory}/dependencies-${shard}.d"
      COMMENT "CuTe native AOT: ${module}" JOB_POOL vertex_build VERBATIM)
  endforeach()
  set_source_files_properties(${objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(${target} MODULE ${objects})
  add_dependencies(${target} host_contracts)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/artifacts")
  target_link_libraries(${target} PRIVATE ${CUTE_RUNTIME_LIBRARIES} CUDA::cuda_driver)
  set_property(GLOBAL APPEND PROPERTY VERTEX_KERNEL_TARGETS ${target})
endfunction()

foreach(module IN LISTS VERTEX_CUTE_MODULES)
  vertex_cute_module("${module}")
endforeach()

get_property(KERNEL_TARGETS GLOBAL PROPERTY VERTEX_KERNEL_TARGETS)
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/artifacts/manifest.json"
  BYPRODUCTS "${VERTEX_NATIVE_DIR}/artifacts/programs.py"
    "${VERTEX_NATIVE_DIR}/types/enjade/backend/aot/_program_types.pyi"
  COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
    ${VERTEX_PYTHON_ENV}
    "${Python_EXECUTABLE}" -m enjade.backend.aot.build --manifest
    --modules ${VERTEX_CUTE_MODULES} --output "${VERTEX_NATIVE_DIR}/artifacts"
    --architecture "${VERTEX_CUDA_ARCH}"
  DEPENDS ${KERNEL_TARGETS} "${SOURCE_ROOT}/backend/aot/build.py"
    "${SOURCE_ROOT}/backend/aot/bindings.py" "${SOURCE_ROOT}/backend/aot/install.py"
  JOB_POOL vertex_build VERBATIM)
add_custom_target(cute_kernels ALL
  DEPENDS "${VERTEX_NATIVE_DIR}/artifacts/manifest.json")

add_library(vertex_galerkin MODULE "${SOURCE_ROOT}/solver/preconditioner/galerkin.cc")
target_link_libraries(vertex_galerkin PRIVATE CUDA::cublas CUDA::cusolver CUDA::cudart)
set_target_properties(vertex_galerkin PROPERTIES PREFIX "" OUTPUT_NAME galerkin
  LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/pcg_artifacts")
add_library(vertex_runtime MODULE "${SOURCE_ROOT}/backend/runtime.cc"
  "${SOURCE_ROOT}/execution/scheduler/prepare.cc")
target_link_libraries(vertex_runtime PRIVATE CUDA::cudart_static ${CMAKE_DL_LIBS})
set_target_properties(vertex_runtime PROPERTIES PREFIX "" OUTPUT_NAME runtime
  LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/pcg_artifacts")
add_dependencies(vertex_runtime host_contracts)
add_dependencies(vertex_galerkin host_contracts)
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json"
  COMMAND "${CMAKE_COMMAND}" -E env ${VERTEX_PYTHON_ENV} "${Python_EXECUTABLE}" "${SOURCE_ROOT}/backend/aot/build_runtime.py"
    "${VERTEX_NATIVE_DIR}/pcg_artifacts" "${VERTEX_CUDA_ARCH}"
  DEPENDS vertex_runtime vertex_galerkin "${SOURCE_ROOT}/backend/aot/build_runtime.py" JOB_POOL vertex_build VERBATIM)
add_custom_target(runtime_support ALL DEPENDS "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json")
install(CODE "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E env PYTHON_CPU_COUNT=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \"${Python_EXECUTABLE}\" \"${SOURCE_ROOT}/backend/aot/install.py\"
  \"${VERTEX_NATIVE_DIR}\" \"\${CMAKE_INSTALL_PREFIX}/enjade/backend/aot\" COMMAND_ERROR_IS_FATAL ANY)")


# Optional comparison against libuipc's native ACCD implementation.
set(VERTEX_LIBUIPC_SOURCE "${CMAKE_SOURCE_DIR}/build/external/libuipc-al" CACHE PATH "libuipc source checkout")
set(VERTEX_LIBUIPC_DEPS "${CMAKE_SOURCE_DIR}/build/external/libuipc-probe" CACHE PATH "libuipc header dependencies")
if(EXISTS "${VERTEX_LIBUIPC_SOURCE}/src/backends/cuda/utils/distance/ccd.h")
  add_library(enjade_libuipc_accd MODULE EXCLUDE_FROM_ALL "${SOURCE_ROOT}/interactions/contact/libuipc_accd.cu")
  set_target_properties(enjade_libuipc_accd PROPERTIES PREFIX "" OUTPUT_NAME libuipc_accd
    CUDA_STANDARD 20 LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/artifacts")
  target_compile_definitions(enjade_libuipc_accd PRIVATE FMT_HEADER_ONLY)
  target_compile_options(enjade_libuipc_accd PRIVATE --expt-relaxed-constexpr --extended-lambda)
  target_include_directories(enjade_libuipc_accd PRIVATE "${VERTEX_LIBUIPC_SOURCE}/include"
    "${VERTEX_LIBUIPC_SOURCE}/src" "${VERTEX_LIBUIPC_SOURCE}/src/backends/cuda"
    "${VERTEX_LIBUIPC_SOURCE}/src/backends/cuda/cuda_tool" "${VERTEX_LIBUIPC_SOURCE}/src/backends/backend"
    "${VERTEX_LIBUIPC_DEPS}/cpptrace/include" "${VERTEX_LIBUIPC_DEPS}/fmt/include"
    "${VERTEX_LIBUIPC_DEPS}/cppitertools" /usr/include/eigen3 "$ENV{CONDA_PREFIX}/include")
endif()

# Unit probes are never linked into the installed runtime.
if(NOT SKBUILD)
  set(probe_dir "${CODEGEN_DIR}/unit_probes")
  set(probe_objects "${probe_dir}/probe_0.o" "${probe_dir}/probe_6.o" "${probe_dir}/probe_12.o" "${probe_dir}/row_arena.o")
  list(APPEND probe_objects "${probe_dir}/box_mesh.o" "${probe_dir}/shape_distance.o")
  add_custom_command(OUTPUT ${probe_objects}
    COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
      ${VERTEX_PYTHON_ENV} "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python_EXECUTABLE}"
      "${CMAKE_SOURCE_DIR}/release/build_probe.py" "${probe_dir}" "${VERTEX_CUDA_ARCH}"
    DEPENDS release/build_probe.py "${SOURCE_ROOT}/core/fields/spec.py"
      "${SOURCE_ROOT}/solver/assembly/bsr/numeric/kernel.py" "${SOURCE_ROOT}/interactions/contact/evaluation_ops/common.py"
      "${SOURCE_ROOT}/core/geometry/simplex/common.py" "${SOURCE_ROOT}/core/geometry/features/common.py"
      "${SOURCE_ROOT}/core/geometry/features/components.py" "${SOURCE_ROOT}/core/geometry/queries/common.py"
      "${SOURCE_ROOT}/core/geometry/distance/common.py" "${SOURCE_ROOT}/core/geometry/affine_geometry/common.py" "${SOURCE_ROOT}/core/geometry/cylinder/common.py"
    JOB_POOL vertex_build VERBATIM)
  add_library(unit_probes MODULE ${probe_objects})
  add_dependencies(unit_probes host_contracts)
  set_target_properties(unit_probes PROPERTIES LINKER_LANGUAGE CXX PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}")
endif()

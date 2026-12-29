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
set_property(GLOBAL PROPERTY JOB_POOLS vertex_build=3)
set(CMAKE_JOB_POOL_COMPILE vertex_build)
set(CMAKE_JOB_POOL_LINK vertex_build)
set(VERTEX_NATIVE_DIR "${CMAKE_SOURCE_DIR}/build/native" CACHE PATH "Native artifact output")
set(SOURCE_ROOT "${CMAKE_SOURCE_DIR}/src/enjade")
# Fail before kernel discovery, including on incremental builds after a host edit.
file(GLOB_RECURSE HOST_SOURCES CONFIGURE_DEPENDS
  "${SOURCE_ROOT}/*.py" "${CMAKE_SOURCE_DIR}/tests/typing/*.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${HOST_SOURCES} "${CMAKE_SOURCE_DIR}/tests/typing/mypy.ini" "${CMAKE_SOURCE_DIR}/tests/contact_matrix.py")
set(HOST_TYPES "${Python_EXECUTABLE}" tests/contact_matrix.py --types)
execute_process(COMMAND ${HOST_TYPES} WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)
add_custom_target(host_contracts ALL
  COMMAND ${HOST_TYPES}
  COMMAND "${Python_EXECUTABLE}" tests/architecture/test_architecture.py --check
  COMMAND "${CMAKE_COMMAND}" "-DPython_EXECUTABLE=${Python_EXECUTABLE}" -P tests/typing/budget.cmake
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  COMMENT "Checking host protocols, ownership and MeshBudget contracts" VERBATIM)
set(CODEGEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${VERTEX_PYTHON_ENV} "${Python_EXECUTABLE}" -c
  "from cutlass.runtime import find_runtime_libraries; print(';'.join(find_runtime_libraries(enable_tvm_ffi=False)))"
  OUTPUT_VARIABLE CUTE_RUNTIME_LIBRARIES OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)

# Schedule the longest modules first so the final compile does not run alone.
set(VERTEX_CUTE_MODULES
  contact.contact_area contact.mpm_response model.mpm_solver assembly.bsr.runtime solver.soft_linesearch
  contact.dat_search contact.dat_refine solver.vertex_kernels model.body
  solver.dual_state_local_pcg contact.recovery model.preparation_kernels model.joint
  model.joint_block assembly.bsr.affine
  common.storage_kernels solver.refinement_kernels assembly.preparation model.control model.affine
  contact.preparation_kernels solver.pcg solver.pressure solver.galerkin common.preparation solver.run
  model.preparation assembly.local contact.bvh contact.point_dat contact.global_ccd contact.wrench
  solver.resident solver.rod_direct
  solver.segments model.topology_kernels
  solver._schedule.control solver.mpm_constitutive solver.stflip_coupling solver.cohesive
  solver.multihop solver.mpm_assembly solver.rod_kernels
  solver._schedule.bounds solver._schedule.local
  solver._schedule.grid solver.mpm_limits solver.mpm_local solver.mpm_transfer solver.stflip_transport
)
set(HYBRID_DAT_MODULES local_jacobi search programs)
set(HYBRID_DAT_TARGETS)
foreach(name IN LISTS HYBRID_DAT_MODULES)
  list(APPEND VERTEX_CUTE_MODULES "solver._hybrid_dat.${name}")
  list(APPEND HYBRID_DAT_TARGETS "solver__hybrid_dat_${name}")
endforeach()
# Import CuTe once for all inventories, rather than restarting Python per module.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
    ${VERTEX_PYTHON_ENV}
    "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python_EXECUTABLE}" -m enjade.aot.build
    --modules ${VERTEX_CUTE_MODULES} --inventory
  OUTPUT_VARIABLE VERTEX_CUTE_INVENTORY OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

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
install(FILES "${VERTEX_GRID_SYNC_BC}" DESTINATION enjade/common)
add_custom_command(OUTPUT "${VERTEX_GRID_SYNC_BC}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CODEGEN_DIR}"
  COMMAND "${VERTEX_CLANGXX}" "--gcc-toolchain=${VERTEX_GCC_ROOT}" -x cuda --cuda-device-only
    "--cuda-gpu-arch=${VERTEX_CUDA_ARCH}" "--cuda-path=${VERTEX_CUDA_ROOT}"
    -I "${CUDAToolkit_INCLUDE_DIRS}" -I "${VERTEX_CUDA_CCCL_INCLUDE}" -nocudalib -emit-llvm -O3 -Wno-unknown-cuda-version -c
    "${SOURCE_ROOT}/common/grid_sync.cu" -o "${VERTEX_GRID_SYNC_BC}"
  DEPENDS host_contracts "${SOURCE_ROOT}/common/grid_sync.cu" JOB_POOL vertex_build VERBATIM)

# One native export invocation per owning module. The module supplies the
# native symbols; CMake owns object dependencies and the final shared library.
function(vertex_cute_module module)
  list(FIND VERTEX_CUTE_MODULES "${module}" module_index)
  list(LENGTH VERTEX_CODEGEN_CPUS cpu_count)
  math(EXPR cpu_index "${module_index} % ${cpu_count}")
  list(GET VERTEX_CODEGEN_CPUS ${cpu_index} codegen_cpu)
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
  set(objects)
  set(headers)
  foreach(symbol IN LISTS symbols)
    list(APPEND objects "${directory}/${symbol}.o")
    list(APPEND headers "${directory}/${symbol}.h")
  endforeach()
  set(module_generated_deps)
  set(cooperative_modules solver.pcg solver.pressure solver.resident solver.rod_direct
                          solver._hybrid_dat.programs model.joint_block)
  if(module IN_LIST cooperative_modules)
    list(APPEND module_generated_deps "${VERTEX_GRID_SYNC_BC}")
  endif()
  add_custom_command(OUTPUT "${directory}/codegen.stamp" ${objects} BYPRODUCTS ${headers}
    COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
      ${VERTEX_PYTHON_ENV}
      "CUTE_DSL_ENABLE_TVM_FFI=0" "VERTEX_GRID_SYNC_BC=${VERTEX_GRID_SYNC_BC}"
      "${VERTEX_TASKSET}" -c "${codegen_cpu}" "${Python_EXECUTABLE}" -m enjade.aot.build
      --module "${module}" --output "${directory}" --architecture "${VERTEX_CUDA_ARCH}"
      --depfile "${directory}/dependencies.d"
    COMMAND "${CMAKE_COMMAND}" -E touch "${directory}/codegen.stamp"
    DEPENDS "${SOURCE_ROOT}/${source}.py" "${SOURCE_ROOT}/__init__.py"
      ${package_initializer} "${SOURCE_ROOT}/aot/__init__.py"
      "${SOURCE_ROOT}/aot/build.py" "${SOURCE_ROOT}/aot/declarations.py"
      ${module_generated_deps}
    DEPFILE "${directory}/dependencies.d"
    COMMENT "CuTe native AOT: ${module}" JOB_POOL vertex_build VERBATIM)
  set_source_files_properties(${objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(${target} MODULE ${objects})
  add_dependencies(${target} host_contracts)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/artifacts")
  target_link_libraries(${target} PRIVATE ${CUTE_RUNTIME_LIBRARIES} CUDA::cuda_driver)
  set_property(GLOBAL APPEND PROPERTY VERTEX_KERNEL_TARGETS ${target})
  set_property(GLOBAL APPEND PROPERTY VERTEX_KERNEL_MODULES ${module})
endfunction()

foreach(module IN LISTS VERTEX_CUTE_MODULES)
  vertex_cute_module("${module}")
endforeach()

get_property(KERNEL_MODULES GLOBAL PROPERTY VERTEX_KERNEL_MODULES)
get_property(KERNEL_TARGETS GLOBAL PROPERTY VERTEX_KERNEL_TARGETS)
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/artifacts/manifest.json"
  BYPRODUCTS "${VERTEX_NATIVE_DIR}/artifacts/programs.py"
    "${VERTEX_NATIVE_DIR}/types/enjade/aot/_program_types.pyi"
  COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src"
    ${VERTEX_PYTHON_ENV}
    "${Python_EXECUTABLE}" -m enjade.aot.build --manifest
    --modules ${KERNEL_MODULES} --output "${VERTEX_NATIVE_DIR}/artifacts"
    --architecture "${VERTEX_CUDA_ARCH}"
  DEPENDS ${KERNEL_TARGETS} "${SOURCE_ROOT}/aot/build.py"
    "${SOURCE_ROOT}/aot/bindings.py" "${SOURCE_ROOT}/aot/install.py"
  JOB_POOL vertex_build VERBATIM)
add_custom_target(cute_kernels ALL
  DEPENDS "${VERTEX_NATIVE_DIR}/artifacts/manifest.json")

# A separate inventory permits incremental development against the current
# artifact set without regenerating the ordinary simulation manifest.
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/artifacts/hybrid_dat_manifest.json"
  COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src" ${VERTEX_PYTHON_ENV}
    "${Python_EXECUTABLE}" "${SOURCE_ROOT}/solver/_hybrid_dat/build_manifest.py"
    "${VERTEX_NATIVE_DIR}/artifacts" "${VERTEX_CUDA_ARCH}"
    ${HYBRID_DAT_MODULES}
  DEPENDS ${HYBRID_DAT_TARGETS}
    "${SOURCE_ROOT}/solver/_hybrid_dat/build_manifest.py" "${SOURCE_ROOT}/aot/build.py"
  JOB_POOL vertex_build VERBATIM)
add_custom_target(hybrid_dat_kernels ALL DEPENDS "${VERTEX_NATIVE_DIR}/artifacts/hybrid_dat_manifest.json")

add_library(vertex_galerkin MODULE "${SOURCE_ROOT}/solver/galerkin.cc")
target_link_libraries(vertex_galerkin PRIVATE CUDA::cublas CUDA::cusolver CUDA::cudart)
set_target_properties(vertex_galerkin PROPERTIES PREFIX "" OUTPUT_NAME galerkin
  LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/pcg_artifacts")
add_library(vertex_runtime MODULE "${SOURCE_ROOT}/common/runtime.cc"
  "${SOURCE_ROOT}/solver/_schedule/prepare.cc")
target_link_libraries(vertex_runtime PRIVATE CUDA::cudart_static ${CMAKE_DL_LIBS})
set_target_properties(vertex_runtime PROPERTIES PREFIX "" OUTPUT_NAME runtime
  LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/pcg_artifacts")
add_dependencies(vertex_runtime host_contracts)
add_dependencies(vertex_galerkin host_contracts)
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json"
  COMMAND "${CMAKE_COMMAND}" -E env ${VERTEX_PYTHON_ENV} "${Python_EXECUTABLE}" "${SOURCE_ROOT}/aot/build_runtime.py"
    "${VERTEX_NATIVE_DIR}/pcg_artifacts" "${VERTEX_CUDA_ARCH}"
  DEPENDS vertex_runtime vertex_galerkin "${SOURCE_ROOT}/aot/build_runtime.py" JOB_POOL vertex_build VERBATIM)
add_custom_target(runtime_support ALL DEPENDS "${VERTEX_NATIVE_DIR}/pcg_artifacts/manifest.json")
install(CODE "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E env PYTHON_CPU_COUNT=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \"${Python_EXECUTABLE}\" \"${SOURCE_ROOT}/aot/install.py\"
  \"${VERTEX_NATIVE_DIR}\" \"\${CMAKE_INSTALL_PREFIX}/enjade/aot\" COMMAND_ERROR_IS_FATAL ANY)")


# Cloth-only FB uses the same launch ABI as the ordinary contact kernels.
set(fb_dir "${CODEGEN_DIR}/cloth_fb")
set(fb_any response_birth response_publish_fused prediction outer predict_planes)
set(fb_recovery planes)
set(fb_objects)
foreach(lib IN ITEMS any recovery)
  set(objects)
  foreach(symbol IN LISTS fb_${lib})
    list(APPEND objects "${fb_dir}/${symbol}.o")
  endforeach()
  list(APPEND fb_objects ${objects})
  set_source_files_properties(${objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(cloth_fb_${lib} MODULE ${objects})
  add_dependencies(cloth_fb_${lib} host_contracts)
  set_target_properties(cloth_fb_${lib} PROPERTIES LINKER_LANGUAGE CXX PREFIX "" OUTPUT_NAME "${lib}"
    LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/hybrid_dat")
  target_link_libraries(cloth_fb_${lib} PRIVATE ${CUTE_RUNTIME_LIBRARIES} CUDA::cuda_driver)
endforeach()
list(GET VERTEX_CODEGEN_CPUS 0 fb_cpu)
add_custom_command(OUTPUT ${fb_objects}
  COMMAND "${CMAKE_COMMAND}" -E env --modify "PYTHONPATH=path_list_prepend:${CMAKE_SOURCE_DIR}/src" ${VERTEX_PYTHON_ENV}
    "CUTE_DSL_ENABLE_TVM_FFI=0" "${VERTEX_TASKSET}" -c "${fb_cpu}" "${Python_EXECUTABLE}"
    -m enjade.aot.build_cloth_fb "${fb_dir}" "${VERTEX_CUDA_ARCH}"
  DEPENDS "${SOURCE_ROOT}/aot/build_cloth_fb.py" "${SOURCE_ROOT}/solver/vertex_kernels.py"
    "${SOURCE_ROOT}/contact/contact_area.py" "${SOURCE_ROOT}/contact/recovery.py"
    "${SOURCE_ROOT}/contact/response.py" "${SOURCE_ROOT}/contact/geometry.py"
    "${SOURCE_ROOT}/contact/views.py" "${SOURCE_ROOT}/aot/declarations.py"
  JOB_POOL vertex_build VERBATIM)
add_custom_command(OUTPUT "${VERTEX_NATIVE_DIR}/hybrid_dat/manifest.json"
  COMMAND "${CMAKE_COMMAND}" -E env ${VERTEX_PYTHON_ENV} "${Python_EXECUTABLE}"
    "${SOURCE_ROOT}/aot/cloth_fb_inventory.py" "${VERTEX_NATIVE_DIR}/hybrid_dat" "${VERTEX_CUDA_ARCH}"
  DEPENDS cloth_fb_any cloth_fb_recovery "${SOURCE_ROOT}/aot/cloth_fb_inventory.py"
  JOB_POOL vertex_build VERBATIM)
add_custom_target(cloth_fb_kernels DEPENDS "${VERTEX_NATIVE_DIR}/hybrid_dat/manifest.json")
add_dependencies(hybrid_dat_kernels cloth_fb_kernels)

# Optional comparison against libuipc's native ACCD implementation.
set(VERTEX_LIBUIPC_SOURCE "${CMAKE_SOURCE_DIR}/build/external/libuipc-al" CACHE PATH "libuipc source checkout")
set(VERTEX_LIBUIPC_DEPS "${CMAKE_SOURCE_DIR}/build/external/libuipc-probe" CACHE PATH "libuipc header dependencies")
if(EXISTS "${VERTEX_LIBUIPC_SOURCE}/src/backends/cuda/utils/distance/ccd.h")
  add_library(enjade_libuipc_accd MODULE EXCLUDE_FROM_ALL "${SOURCE_ROOT}/contact/libuipc_accd.cu")
  set_target_properties(enjade_libuipc_accd PROPERTIES PREFIX "" OUTPUT_NAME libuipc_accd
    CUDA_STANDARD 20 LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}/artifacts")
  target_compile_definitions(enjade_libuipc_accd PRIVATE FMT_HEADER_ONLY)
  target_compile_options(enjade_libuipc_accd PRIVATE --expt-relaxed-constexpr --extended-lambda)
  target_include_directories(enjade_libuipc_accd PRIVATE "${VERTEX_LIBUIPC_SOURCE}/include"
    "${VERTEX_LIBUIPC_SOURCE}/src" "${VERTEX_LIBUIPC_SOURCE}/src/backends/cuda"
    "${VERTEX_LIBUIPC_SOURCE}/src/backends/cuda/cuda_tool" "${VERTEX_LIBUIPC_SOURCE}/src/backends/common"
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
    DEPENDS release/build_probe.py "${SOURCE_ROOT}/contact/views.py" "${SOURCE_ROOT}/common/fields.py"
      "${SOURCE_ROOT}/assembly/bsr/runtime.py" "${SOURCE_ROOT}/contact/contact_area.py"
      "${SOURCE_ROOT}/contact/geometry.py" "${SOURCE_ROOT}/contact/affine_geometry.py" "${SOURCE_ROOT}/contact/cylinder.py"
    JOB_POOL vertex_build VERBATIM)
  add_library(unit_probes MODULE ${probe_objects})
  add_dependencies(unit_probes host_contracts)
  set_target_properties(unit_probes PROPERTIES LINKER_LANGUAGE CXX PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${VERTEX_NATIVE_DIR}")
endif()

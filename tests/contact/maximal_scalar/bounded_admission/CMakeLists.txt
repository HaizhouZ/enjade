cmake_minimum_required(VERSION 3.22)
project(bounded_dat_admission LANGUAGES CUDA CXX)

set(SIMPLEX_SOURCE_DIR "" CACHE PATH "Native two-direction spatial simplex source directory")
find_program(PATCH_EXECUTABLE patch REQUIRED)
set(native "${SIMPLEX_SOURCE_DIR}/franka_shared_simplex.cu")
set(components "${SIMPLEX_SOURCE_DIR}/maximal_scalar/spatial_components.cuh")
set(admission "${CMAKE_CURRENT_LIST_DIR}/..")
set(patch_file "${admission}/bounded_admission.patch")

# Stage the exact native component layout in the binary tree.
configure_file("${native}" franka_shared_simplex.cu COPYONLY)
configure_file("${components}" maximal_scalar/spatial_components.cuh COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch_file}")
execute_process(COMMAND "${PATCH_EXECUTABLE}" --batch --fuzz=0 -p1 -i "${patch_file}"
                WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" COMMAND_ERROR_IS_FATAL ANY)
add_library(bounded_dat SHARED
    "${CMAKE_CURRENT_BINARY_DIR}/franka_shared_simplex.cu"
    "${admission}/resident_primal/resident.cu" working_set.cu)
target_include_directories(bounded_dat PRIVATE "${admission}/..")
target_compile_definitions(bounded_dat PRIVATE VERTEX_DISTRIBUTED_INVERSE
    VERTEX_MAXIMAL_SCALAR_EXPERIMENT VERTEX_OWNER_ROWS VERTEX_SPARSE_SPATIAL_INVERSE VERTEX_SPATIAL_ROWS)
set_target_properties(bounded_dat PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)

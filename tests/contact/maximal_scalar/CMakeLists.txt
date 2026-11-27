cmake_minimum_required(VERSION 3.24)
project(maximal_scalar_dat LANGUAGES CXX CUDA)
add_library(maximal_scalar_dat SHARED acceptance.cu)
set_target_properties(maximal_scalar_dat PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

option(MAXIMAL_ENDPOINT_BOUND "Build the historical endpoint comparison entry point" OFF)
if(MAXIMAL_ENDPOINT_BOUND)
    target_compile_definitions(maximal_scalar_dat PRIVATE MAXIMAL_ENDPOINT_BOUND)
endif()

add_library(maximal_scene_rows SHARED scene_rows.cu)
set_target_properties(maximal_scene_rows PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

# Isolated W1 sandwich experiment. Its two CuTe entry points share one library.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(HISTORY_OBJECTS "${CMAKE_CURRENT_BINARY_DIR}/recover_history.o" "${CMAKE_CURRENT_BINARY_DIR}/prepare_history.o")
set(VERTEX_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../../src")
add_custom_command(OUTPUT ${HISTORY_OBJECTS}
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
        "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/accepted_tangent.py" --export "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS accepted_tangent.py recovery_vertex.py
        "${VERTEX_SRC}/vertex_lab/contact/recovery.py" "${VERTEX_SRC}/vertex_lab/contact/response.py"
        "${VERTEX_SRC}/vertex_lab/solver/dual_state_local_pcg.py" "${VERTEX_SRC}/vertex_lab/solver/vertex_kernels.py"
        "${VERTEX_SRC}/vertex_lab/model/affine.py" "${VERTEX_SRC}/vertex_lab/model/body.py"
    VERBATIM)
set_source_files_properties(${HISTORY_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(mesh_history MODULE EXCLUDE_FROM_ALL ${HISTORY_OBJECTS})
set_target_properties(mesh_history PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)

set(ADMISSION_OBJECTS "${CMAKE_CURRENT_BINARY_DIR}/persistent_geometry.o" "${CMAKE_CURRENT_BINARY_DIR}/response_geometry.o")
add_custom_command(OUTPUT ${ADMISSION_OBJECTS}
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
        "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/trial_admission.py" "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS trial_admission.py "${VERTEX_SRC}/vertex_lab/contact/contact_area.py" VERBATIM)
set_source_files_properties(${ADMISSION_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(trial_admission MODULE EXCLUDE_FROM_ALL ${ADMISSION_OBJECTS})
set_target_properties(trial_admission PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)

set(TRIAL_INPUT_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/trial_contact_input.patch" CACHE FILEPATH "Isolated mesh admission formulation")
set(CROSSING_OBJECTS "${CMAKE_CURRENT_BINARY_DIR}/persistent_geometry_cross.o" "${CMAKE_CURRENT_BINARY_DIR}/response_geometry_cross.o")
add_custom_command(OUTPUT ${CROSSING_OBJECTS}
    COMMAND patch --silent -o "${CMAKE_CURRENT_BINARY_DIR}/trial_contact_area.py"
        "${VERTEX_SRC}/vertex_lab/contact/contact_area.py" -i "${TRIAL_INPUT_PATCH}"
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
        "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/trial_admission.py" "${CMAKE_CURRENT_BINARY_DIR}" crossing
    DEPENDS trial_admission.py "${TRIAL_INPUT_PATCH}" "${VERTEX_SRC}/vertex_lab/contact/contact_area.py" VERBATIM)
set_source_files_properties(${CROSSING_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(trial_crossing MODULE EXCLUDE_FROM_ALL ${CROSSING_OBJECTS})
set_target_properties(trial_crossing PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)

foreach(support IN ITEMS point_support diameter_support box_support body_box_support)
    set(objects "")
    set(directory "${CMAKE_CURRENT_BINARY_DIR}/${support}")
    foreach(kind RANGE 0 1)
        foreach(fn refit group_query query_grow_small)
            list(APPEND objects "${directory}/${fn}_${kind}.o")
        endforeach()
    endforeach()
    add_custom_command(OUTPUT ${objects}
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${directory}"
        COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
            "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/point_support.py" "${directory}" "${support}"
        DEPENDS point_support.py "${VERTEX_SRC}/vertex_lab/contact/dat_search.py"
            "${VERTEX_SRC}/vertex_lab/contact/bvh.py" "${VERTEX_SRC}/vertex_lab/contact/geometry.py"
        VERBATIM)
    set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    add_library(${support} MODULE EXCLUDE_FROM_ALL ${objects})
    set_target_properties(${support} PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)
endforeach()

set(FORCE_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/trial_force.o")
add_custom_command(OUTPUT ${FORCE_OBJECT}
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
        "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/trial_force.py" "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS trial_force.py VERBATIM)
set_source_files_properties(${FORCE_OBJECT} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(trial_force MODULE EXCLUDE_FROM_ALL ${FORCE_OBJECT})
set_target_properties(trial_force PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)

add_library(cartesian_simplex SHARED ../franka_shared_simplex.cu cartesian_points.cu)
target_compile_definitions(cartesian_simplex PRIVATE VERTEX_CARTESIAN_DAT)
set_target_properties(cartesian_simplex PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

# Same solver source and compiler settings as the Cartesian diagnostic, with scalar rows.
add_library(scalar_simplex_timing SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu)
set_target_properties(scalar_simplex_timing PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

# Same Cartesian global LP and presolve with the independent point solves disabled.
add_library(cartesian_direct SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu cartesian_points.cu)
target_compile_definitions(cartesian_direct PRIVATE VERTEX_CARTESIAN_DAT VERTEX_CARTESIAN_DIRECT)
set_target_properties(cartesian_direct PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(cartesian_warm SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu cartesian_points.cu)
target_compile_definitions(cartesian_warm PRIVATE VERTEX_CARTESIAN_DAT VERTEX_POINT_WARM)
set_target_properties(cartesian_warm PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(cartesian_warm_rebase SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu cartesian_points.cu)
target_compile_definitions(cartesian_warm_rebase PRIVATE VERTEX_CARTESIAN_DAT VERTEX_POINT_WARM VERTEX_WARM_REBASE)
set_target_properties(cartesian_warm_rebase PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(cartesian_warm_resident SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu cartesian_points.cu)
target_compile_definitions(cartesian_warm_resident PRIVATE VERTEX_CARTESIAN_DAT VERTEX_POINT_WARM VERTEX_WARM_REBASE VERTEX_WARM_RESIDENT)
set_target_properties(cartesian_warm_resident PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

set(VERTEX_REPAIR_PROBE "" CACHE STRING "Optional resident solver probe (placement or cold)")
if(VERTEX_REPAIR_PROBE STREQUAL "placement")
    target_compile_definitions(cartesian_warm_resident PRIVATE VERTEX_REPAIR_PLACEMENT)
elseif(VERTEX_REPAIR_PROBE STREQUAL "cold")
    target_compile_definitions(cartesian_warm_resident PRIVATE VERTEX_REPAIR_FORCE_COLD)
endif()

add_library(body_simplex SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu)
target_compile_definitions(body_simplex PRIVATE VERTEX_OWNER_ROWS VERTEX_MAXIMAL_SCALAR_EXPERIMENT VERTEX_DISTRIBUTED_INVERSE VERTEX_RESIDENT_TABLEAU)
set_target_properties(body_simplex PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(body_cartesian SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu cartesian_points.cu scene_rows.cu)
target_compile_definitions(body_cartesian PRIVATE VERTEX_CARTESIAN_DAT VERTEX_CARTESIAN_DIRECT VERTEX_BODY_XYZ)
set_target_properties(body_cartesian PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(spatial_simplex SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu spatial_joints.cu)
target_compile_definitions(spatial_simplex PRIVATE VERTEX_OWNER_ROWS VERTEX_SPATIAL_ROWS VERTEX_MAXIMAL_SCALAR_EXPERIMENT VERTEX_DISTRIBUTED_INVERSE)
option(VERTEX_SPARSE_SPATIAL_INVERSE "Use the experimental sparse inverse update in spatial simplex" OFF)
if(VERTEX_SPARSE_SPATIAL_INVERSE)
    target_compile_definitions(spatial_simplex PRIVATE VERTEX_SPARSE_SPATIAL_INVERSE)
endif()
option(VERTEX_COOPERATIVE_PIVOT_UPDATE "Use idle cooperative-grid blocks for sparse inverse updates" OFF)
if(VERTEX_COOPERATIVE_PIVOT_UPDATE)
    target_compile_definitions(spatial_simplex PRIVATE VERTEX_SPARSE_SPATIAL_INVERSE VERTEX_PIVOT_TEAM)
endif()
set_target_properties(spatial_simplex PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(velocity_mesh SHARED EXCLUDE_FROM_ALL ../franka_shared_simplex.cu scene_rows.cu)
target_compile_definitions(velocity_mesh PRIVATE VERTEX_OWNER_ROWS VERTEX_VELOCITY_DAT VERTEX_MAXIMAL_SCALAR_EXPERIMENT VERTEX_DISTRIBUTED_INVERSE)
set_target_properties(velocity_mesh PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

set(PRESS_OBJECTS "${CMAKE_CURRENT_BINARY_DIR}/prediction.o" "${CMAKE_CURRENT_BINARY_DIR}/continued.o" "${CMAKE_CURRENT_BINARY_DIR}/outer.o")
add_custom_command(OUTPUT ${PRESS_OBJECTS}
    COMMAND patch --silent -o "${CMAKE_CURRENT_BINARY_DIR}/surface_gap_vertex.py"
        "${VERTEX_SRC}/vertex_lab/solver/vertex_kernels.py" -i "${CMAKE_CURRENT_SOURCE_DIR}/surface_gap_plane.patch"
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
        "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/export_surface_gap.py" "${CMAKE_CURRENT_BINARY_DIR}"
    DEPENDS export_surface_gap.py surface_gap_plane.patch "${VERTEX_SRC}/vertex_lab/solver/vertex_kernels.py" VERBATIM)
set_source_files_properties(${PRESS_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(surface_gap_plane MODULE EXCLUDE_FROM_ALL ${PRESS_OBJECTS})
set_target_properties(surface_gap_plane PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)

add_library(finger_preload SHARED EXCLUDE_FROM_ALL finger_preload.cu)
set_target_properties(finger_preload PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

set(ORDERED_DIR "${CMAKE_CURRENT_BINARY_DIR}/ordered-plane")
set(ORDERED_OBJECTS "")
foreach(name IN ITEMS prediction continued outer admit_initial admit_outer)
    list(APPEND ORDERED_OBJECTS "${ORDERED_DIR}/${name}.o")
endforeach()
add_custom_command(OUTPUT ${ORDERED_OBJECTS}
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${ORDERED_DIR}"
    COMMAND patch --silent -o "${ORDERED_DIR}/surface_gap_vertex.py"
        "${VERTEX_SRC}/vertex_lab/solver/vertex_kernels.py" -i "${CMAKE_CURRENT_SOURCE_DIR}/ordered_plane.patch"
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${VERTEX_SRC}" "OPENBLAS_NUM_THREADS=1"
        "OMP_NUM_THREADS=1" "CUTE_DSL_ENABLE_TVM_FFI=0" "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/export_surface_gap.py" "${ORDERED_DIR}" ordered
    DEPENDS export_surface_gap.py ordered_plane.py ordered_plane.patch "${VERTEX_SRC}/vertex_lab/solver/vertex_kernels.py" VERBATIM)
set_source_files_properties(${ORDERED_OBJECTS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(ordered_plane MODULE EXCLUDE_FROM_ALL ${ORDERED_OBJECTS})
set_target_properties(ordered_plane PROPERTIES PREFIX "" LINKER_LANGUAGE CXX)

add_library(fem_dominance SHARED EXCLUDE_FROM_ALL fem_dominance.cu)
set_target_properties(fem_dominance PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(reversible_jacobi SHARED EXCLUDE_FROM_ALL reversible_jacobi.cu)
set_target_properties(reversible_jacobi PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

add_library(displacement_objective SHARED EXCLUDE_FROM_ALL displacement_objective.cu)
set_target_properties(displacement_objective PROPERTIES CUDA_ARCHITECTURES 89 CUDA_STANDARD 17)

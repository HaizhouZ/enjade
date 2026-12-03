cmake_minimum_required(VERSION 3.24)
project(maximal_scalar_dat LANGUAGES CXX CUDA)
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

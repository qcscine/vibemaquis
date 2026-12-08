set(VM_VIBEMAQUIS_SOURCES
    dmrg/backend/engine.cpp
    dmrg/backend/planning_backend.cpp
    dmrg/backend/host_planned_backend.cpp
    dmrg/backend/stored_states.cpp
    dmrg/plan/gpu_home_plan.cpp
    dmrg/plan/gpu_home_tables.cpp
    dmrg/plan/gpu_home_ahead.cpp
    dmrg/plan/gpu_home_action_input.cpp
    dmrg/plan/gpu_home_mixes.cpp
    dmrg/plan/gpu_home_geometry.cpp
    dmrg/plan/gpu_home_aliases.cpp
    dmrg/plan/gpu_home_action_schedule.cpp
    dmrg/plan/gpu_home_action_census.cpp
    dmrg/plan/gpu_home_step.cpp
    dmrg/plan/gpu_home_action_layout.cpp
    dmrg/plan/gpu_home_action_diagonal.cpp
    dmrg/plan/gpu_home_action_bind.cpp
    dmrg/plan/gpu_home_action_calls.cpp
    dmrg/plan/gpu_home_step_census.cpp
    dmrg/plan/gpu_home_step_dispatch.cpp
    dmrg/tensor/reduced_tensor.cpp
    linalg/dense_factorization.cpp
    dmrg/hamiltonian/model.cpp
    dmrg/measurement/su2/fusion.cpp
    dmrg/measurement/su2_rdm_operator.cpp
    dmrg/measurement/su2_rdm_candidates.cpp
    dmrg/measurement/rdm_measurement.cpp
    dmrg/tensor/mps.cpp
    dmrg/tensor/ci_deas.cpp
    dmrg/tensor/initial_bonds.cpp
    dmrg/tensor/su2_two_site_tiles.cpp
    dmrg/tensor/two_site.cpp
    dmrg/contraction/operator_boundary.cpp
    dmrg/contraction/batched_action.cpp
    dmrg/contraction/batched_boundary.cpp
    dmrg/contraction/projection.cpp
    dmrg/contraction/recoupling.cpp
    dmrg/runtime/progress_event.cpp
    dmrg/roots/root_set_control.cpp
    dmrg/runtime/execution_guard.cpp
    io/checkpoint.cpp
    io/result_record.cpp
    dmrg/run/checkpoint_session.cpp
    dmrg/api/load_wf.cpp
    dmrg/runtime/telemetry.cpp
    dmrg/support/weights.cpp
    dmrg/tensor/wf_state.cpp
    dmrg/tensor/compress.cpp
    dmrg/roots/root_publication.cpp
    dmrg/api/dmrg.cpp
    dmrg/measurement/dense_rdms.cpp
    dmrg/measurement/packed_rdm3.cpp
    dmrg/measurement/rdm3.cpp
    dmrg/measurement/rdm_sweep.cpp
    dmrg/measurement/root_ensemble_rdms.cpp
    dmrg/measurement/orb_q_info.cpp
    dmrg/measurement/schmidt_spectrum.cpp
    dmrg/run/su2_dmrg.cpp
    dmrg/run/su2_orthogonal_root.cpp
    dmrg/run/su2_sweep_driver.cpp
    dmrg/run/su2_sweep_route.cpp
    dmrg/run/transition.cpp
    dmrg/run/root_projections.cpp
    dmrg/run/planned_sweep.cpp
    dmrg/run/extrapolation.cpp
    dmrg/run/su2_sweep_support.cpp
    dmrg/run/state_avg.cpp
    dmrg/run/scalar_dmrg.cpp
    io/fcidump.cpp
    io/direct_integrals.cpp
    io/integral_identity.cpp
    dmrg/run/input_policy.cpp
)

include(${CMAKE_CURRENT_LIST_DIR}/dmrg/backend/cuda/CMakeLists.txt)
set(VM_FRONTEND_SOURCES
    frontend/configuration.cpp
    frontend/toml_input.cpp
    frontend/resolved_json.cpp
    frontend/human_progress.cpp
    frontend/output.cpp
    frontend/run.cpp
    frontend/multi_root_progress.cpp
)

set(VM_WIGNERNJ_SOURCES
    ${libwignernj_SOURCE_DIR}/src/xalloc.c
    ${libwignernj_SOURCE_DIR}/src/primes.c
    ${libwignernj_SOURCE_DIR}/src/bigint.c
    ${libwignernj_SOURCE_DIR}/src/pfrac.c
    ${libwignernj_SOURCE_DIR}/src/scratch.c
    ${libwignernj_SOURCE_DIR}/src/wigner_exact.c
    ${libwignernj_SOURCE_DIR}/src/wigner6j.c
    ${libwignernj_SOURCE_DIR}/src/wigner9j.c
    ${libwignernj_SOURCE_DIR}/src/racah.c
    ${libwignernj_SOURCE_DIR}/src/fano_x.c
    ${libwignernj_SOURCE_DIR}/src/gaunt.c
    ${libwignernj_SOURCE_DIR}/src/real_ylm_in_complex_ylm.c
)

# libwignernj is reviewed third-party C compiled into the private payload.
# Suppress diagnostics for those sources only; repository-owned targets retain
# the strict warning policy configured at the project root.
if(MSVC)
    set_source_files_properties(${VM_WIGNERNJ_SOURCES}
        PROPERTIES COMPILE_OPTIONS /w)
else()
    set_source_files_properties(${VM_WIGNERNJ_SOURCES}
        PROPERTIES COMPILE_OPTIONS -w)
endif()

set(VM_EXECUTION_SOURCES
    execution/communicator.cpp
    execution/task_executor.cpp
)

set(VM_PLATFORM_SOURCES
    linalg/host_backend.cpp
    base/atomic_file.cpp
    base/host_memory.cpp
    dmrg/symmetry/wigner_adapter.cpp
)
file(GLOB VM_YAMLCPP_SOURCES CONFIGURE_DEPENDS "${yamlcpp_SOURCE_DIR}/src/*.cpp")
add_library(vibemaquis_yaml_objects OBJECT ${VM_YAMLCPP_SOURCES})
set_target_properties(vibemaquis_yaml_objects PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE YES
)
target_compile_features(vibemaquis_yaml_objects PRIVATE cxx_std_20)
target_compile_definitions(vibemaquis_yaml_objects PRIVATE YAML_CPP_STATIC_DEFINE)
target_include_directories(vibemaquis_yaml_objects PRIVATE
    ${yamlcpp_SOURCE_DIR}/include
    ${yamlcpp_SOURCE_DIR}/src
)
if(MSVC)
    target_compile_options(vibemaquis_yaml_objects PRIVATE /w)
else()
    target_compile_options(vibemaquis_yaml_objects PRIVATE -w)
endif()
configure_file(${PROJECT_SOURCE_DIR}/cmake/version.hpp.in
    ${PROJECT_BINARY_DIR}/include/vibemaquis/version.hpp @ONLY)
set(VM_PUBLIC_HEADERS
    ${PROJECT_SOURCE_DIR}/include/vibemaquis/dmrg.hpp
    ${PROJECT_SOURCE_DIR}/include/vibemaquis/progress.hpp
    ${PROJECT_BINARY_DIR}/include/vibemaquis/version.hpp
)

# Shared builds reuse one compiled private implementation slice in both the DSO
# and the standalone bundled CLI. This keeps internal frontend/driver bridges
# hidden without recompiling sources or widening the installed ABI.
if(BUILD_SHARED_LIBS)
    add_library(vibemaquis_private_objects OBJECT
        ${VM_VIBEMAQUIS_SOURCES}
        ${VM_FRONTEND_SOURCES}
        ${VM_EXECUTION_SOURCES}
        ${VM_PLATFORM_SOURCES}
        ${VM_WIGNERNJ_SOURCES}
    )
    set_target_properties(vibemaquis_private_objects PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES
        POSITION_INDEPENDENT_CODE YES
    )
    target_compile_features(vibemaquis_private_objects PRIVATE cxx_std_20)
    target_compile_definitions(vibemaquis_private_objects PRIVATE vibemaquis_EXPORTS)
    target_include_directories(vibemaquis_private_objects SYSTEM PRIVATE
        ${tomlplusplus_SOURCE_DIR}/include
        ${yamlcpp_SOURCE_DIR}/include
    )
    target_include_directories(vibemaquis_private_objects PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
        ${libwignernj_SOURCE_DIR}/include
        ${libwignernj_SOURCE_DIR}/src
    )
    target_link_libraries(vibemaquis_private_objects PRIVATE
        vibemaquis::blas HDF5::HDF5 Threads::Threads
    )
    set(VM_PRIVATE_IMPLEMENTATION_SOURCES
        $<TARGET_OBJECTS:vibemaquis_private_objects>
        $<TARGET_OBJECTS:vibemaquis_yaml_objects>
    )
else()
    set(VM_PRIVATE_IMPLEMENTATION_SOURCES
        ${VM_VIBEMAQUIS_SOURCES}
        $<TARGET_OBJECTS:vibemaquis_yaml_objects>
        ${VM_FRONTEND_SOURCES}
        ${VM_EXECUTION_SOURCES}
        ${VM_PLATFORM_SOURCES}
        ${VM_WIGNERNJ_SOURCES}
    )
endif()

# Keep exactly one production library with a closed C++ source slice.
add_library(vibemaquis)
target_sources(vibemaquis
    PRIVATE
        ${VM_PRIVATE_IMPLEMENTATION_SOURCES}
    PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS ${PROJECT_SOURCE_DIR}/include ${PROJECT_BINARY_DIR}/include
        FILES ${VM_PUBLIC_HEADERS}
)
add_library(vibemaquis::vibemaquis ALIAS vibemaquis)
set_target_properties(vibemaquis PROPERTIES
    EXPORT_NAME vibemaquis
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/src/driver"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/src/driver"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/src/driver"
)
target_compile_features(vibemaquis PUBLIC cxx_std_20)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(vibemaquis PUBLIC VIBEMAQUIS_STATIC_DEFINE)
endif()
foreach(_vm_feature IN ITEMS VM_ENABLE_CUDA VM_ENABLE_MPI)
    if(${_vm_feature})
        if(BUILD_SHARED_LIBS)
            target_compile_definitions(vibemaquis_private_objects PRIVATE ${_vm_feature})
        else()
            target_compile_definitions(vibemaquis PRIVATE ${_vm_feature})
        endif()
    endif()
endforeach()
target_include_directories(vibemaquis SYSTEM PRIVATE
    ${tomlplusplus_SOURCE_DIR}/include
    ${yamlcpp_SOURCE_DIR}/include
)
target_include_directories(vibemaquis
    PUBLIC
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${libwignernj_SOURCE_DIR}/include
        ${libwignernj_SOURCE_DIR}/src
)
# Define the complete production link boundary once.
set(VM_VIBEMAQUIS_LINK_LIBRARIES
    $<BUILD_INTERFACE:vibemaquis::blas>
    $<BUILD_INTERFACE:HDF5::HDF5>
    Threads::Threads
    ${CMAKE_DL_LIBS}
)
if(NOT BUILD_SHARED_LIBS)
    list(APPEND VM_VIBEMAQUIS_LINK_LIBRARIES $<INSTALL_INTERFACE:HDF5::HDF5>)
    # Static consumers rediscover the same provider class in the package config.
    # Shared consumers need only the already-linked runtime library.
    if(_vm_blas_resolved STREQUAL "mkl")
        list(APPEND VM_VIBEMAQUIS_LINK_LIBRARIES $<INSTALL_INTERFACE:MKL::MKL>)
    elseif(_vm_blas_resolved STREQUAL "accelerate")
        list(APPEND VM_VIBEMAQUIS_LINK_LIBRARIES "$<INSTALL_INTERFACE:-framework Accelerate>")
    else()
        list(APPEND VM_VIBEMAQUIS_LINK_LIBRARIES $<INSTALL_INTERFACE:BLAS::BLAS>)
        if(_vm_blas_separate_lapacke)
            list(APPEND VM_VIBEMAQUIS_LINK_LIBRARIES
                $<INSTALL_INTERFACE:LAPACKE::LAPACKE>)
        endif()
    endif()
endif()
if(NOT WIN32)
    list(APPEND VM_VIBEMAQUIS_LINK_LIBRARIES m)
endif()
target_link_libraries(vibemaquis PRIVATE ${VM_VIBEMAQUIS_LINK_LIBRARIES})
# The planners' Thrust (header-only): its include paths and host dispatch, not a link target.
foreach(_vm_target IN ITEMS vibemaquis vibemaquis_private_objects)
    if(TARGET ${_vm_target})
        target_include_directories(${_vm_target} SYSTEM PRIVATE
            $<TARGET_PROPERTY:vibemaquis_thrust,INTERFACE_INCLUDE_DIRECTORIES>)
        target_compile_definitions(${_vm_target} PRIVATE
            $<TARGET_PROPERTY:vibemaquis_thrust,INTERFACE_COMPILE_DEFINITIONS>)
    endif()
endforeach()
if(VM_ENABLE_CUDA)
    target_link_libraries(vibemaquis PRIVATE vibemaquis_cuda_objects CUDA::cusolver CUDA::cudart)
    if(BUILD_SHARED_LIBS)
        target_link_libraries(vibemaquis_private_objects PRIVATE CUDA::cusolver CUDA::cudart)
    endif()
endif()
if(VM_ENABLE_MPI)
    # shortcut: MPI builds are not installable as static packages (no find_dependency(MPI)).
    target_link_libraries(vibemaquis PRIVATE $<BUILD_INTERFACE:MPI::MPI_CXX>)
    if(BUILD_SHARED_LIBS)
        target_link_libraries(vibemaquis_private_objects PRIVATE MPI::MPI_CXX)
    endif()
endif()

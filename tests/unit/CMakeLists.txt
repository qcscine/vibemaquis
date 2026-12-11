include(Catch)

set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN YES)

# Implementation-unit tests consume hidden symbols by design. A shared build
# validates only installed/public boundaries and must not export those internals.
if(NOT BUILD_SHARED_LIBS)
add_executable(test_blas_static_lifetime execution/blas_static_lifetime.cpp)
target_link_libraries(test_blas_static_lifetime PRIVATE vibemaquis::vibemaquis)
target_include_directories(test_blas_static_lifetime PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(test_blas_static_lifetime PRIVATE cxx_std_20)
add_test(NAME vibemaquis_blas_static_lifetime COMMAND test_blas_static_lifetime)
set_tests_properties(vibemaquis_blas_static_lifetime PROPERTIES LABELS "ordinary" TIMEOUT 15)

set(_vm_vibemaquis_test_sources
    ${PROJECT_SOURCE_DIR}/tests/support/canonical_projection.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/environment_factor_oracle.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/dense_contraction.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/dense_overlap.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/mixed_overlap_oracle.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/two_site_tensor_ops.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/su2_coupling_reference.cpp
    support/generic_mpo_oracle.cpp
    support/generic_contraction_oracle.cpp
    dmrg/run/test_vibemaquis_scalar_dmrg.cpp
    dmrg/measurement/test_packed_rdm3.cpp
    dmrg/measurement/test_rdm_sweep.cpp
    dmrg/measurement/test_vibemaquis_one_orbital.cpp
    dmrg/roots/test_vibemaquis_root_publication.cpp
    dmrg/run/test_vibemaquis_dmrg.cpp
    dmrg/run/test_wavefunction_noise.cpp
    dmrg/run/test_vibemaquis_extrapolation.cpp
    dmrg/tensor/test_ci_deas.cpp
    dmrg/tensor/test_vibemaquis_wf_state.cpp
    dmrg/tensor/test_init_occ.cpp
    dmrg/tensor/test_compress.cpp
    dmrg/tensor/test_vibemaquis_mps_mpo_operations.cpp
    dmrg/measurement/test_vibemaquis_root_ensemble_rdms.cpp
    dmrg/tensor/test_vibemaquis_reduced_tensor.cpp
    dmrg/hamiltonian/test_vibemaquis_local_algebra.cpp
    dmrg/symmetry/test_vibemaquis_su2_fusion.cpp
    dmrg/measurement/test_vibemaquis_su2_rdm_operator.cpp
    dmrg/measurement/test_vibemaquis_rdm_measurement.cpp
    dmrg/hamiltonian/test_vibemaquis_terms.cpp
    dmrg/hamiltonian/test_vibemaquis_mpo.cpp
    dmrg/hamiltonian/test_vibemaquis_symbolic_mpo.cpp
    dmrg/tensor/test_vibemaquis_index_identity.cpp
    dmrg/contraction/test_operator_boundary.cpp
    dmrg/contraction/test_recoupling.cpp
    dmrg/contraction/test_conventions.cpp
    dmrg/backend/test_stored_states.cpp
    dmrg/backend/test_member_products.cpp
    dmrg/plan/test_action_counts.cpp
    dmrg/plan/test_gpu_home_plan.cpp
    dmrg/plan/test_gpu_home_call_list.cpp
    dmrg/plan/test_gemm_calls.cpp
    dmrg/plan/test_step_layout.cpp
    dmrg/contraction/test_vibemaquis_environment_factor.cpp
    dmrg/tensor/test_vibemaquis_two_site.cpp
    dmrg/run/test_vibemaquis_dmrg_input.cpp
    dmrg/run/test_vibemaquis_transition.cpp
    io/test_vibemaquis_integral_input.cpp
    io/test_vibemaquis_chkp.cpp
    dmrg/runtime/test_vibemaquis_execution_guard.cpp
    dmrg/runtime/test_vibemaquis_telemetry.cpp
    dmrg/support/test_vibemaquis_weights.cpp
    dmrg/runtime/test_vibemaquis_progress_event.cpp
    base/test_gaussian.cpp
    base/test_host_memory.cpp
    base/test_invariant.cpp
    execution/test_task_executor.cpp
    solver/test_davidson.cpp
    solver/test_vector_projection.cpp
    linalg/test_local_linear_algebra.cpp
    linalg/test_linalg.cpp
)
add_executable(test_vibemaquis ${_vm_vibemaquis_test_sources})
target_link_libraries(test_vibemaquis PRIVATE
    vibemaquis::vibemaquis vibemaquis::blas HDF5::HDF5 Catch2::Catch2WithMain vibemaquis_thrust
)
target_compile_definitions(test_vibemaquis PRIVATE
    VM_TEST_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
if(VM_SANITIZE STREQUAL "thread")
    target_compile_definitions(test_vibemaquis PRIVATE VM_TEST_TSAN)
endif()
if(NOT VM_ENABLE_CUDA)
    target_compile_definitions(test_vibemaquis PRIVATE VM_TEST_CUDA_UNAVAILABLE)
else()
    target_sources(test_vibemaquis PRIVATE core/test_cuda_check.cpp core/test_vendor_gemm.cu core/test_gpu_home_receive.cu core/test_gpu_home_calls.cu core/test_gpu_tier.cpp
                                           dmrg/backend/test_gpu_stored_states.cpp support/gpu_home_step_probe.cu)
    set_target_properties(test_vibemaquis PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(test_vibemaquis PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    target_link_libraries(test_vibemaquis PRIVATE vibemaquis_cuda_objects CUDA::cudart CUDA::cublas
                                                  NCCL::nccl)
endif()
if(VM_ENABLE_CUDA)
    # One process of two GPUs (a rank each) runs the distributed sweep; skipped with fewer GPUs
    # (Catch2's all-skipped exit code). NCCL_P2P_LEVEL=SYS makes NCCL read the other GPU's buffers
    # directly wherever peer access exists, the path NCCL 2.22 broke over PCIe.
    add_test(NAME distributed-cuda-one-process
        COMMAND test_vibemaquis "one process of two CUDA devices runs the distributed sweep"
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    set_tests_properties(distributed-cuda-one-process PROPERTIES
        LABELS "acceptance;large-memory"
        TIMEOUT 1200
        SKIP_RETURN_CODE 4
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;NCCL_P2P_LEVEL=SYS")
endif()
if(VM_ENABLE_MPI)
    # Runs attach to a caller's communicator (vibemaquis::set_communicator), over two ranks.
    add_executable(test_mpi_communicator execution/mpi_communicator.cpp)
    target_include_directories(test_mpi_communicator PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_mpi_communicator PRIVATE vibemaquis::vibemaquis MPI::MPI_CXX)
    add_test(NAME mpi-communicator
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_mpi_communicator>)
    set_tests_properties(mpi-communicator PROPERTIES LABELS "transport" TIMEOUT 30)
    if(NOT BUILD_SHARED_LIBS)
        add_executable(test_mpi_output_startup
            frontend/mpi_output_startup.cpp
            ${PROJECT_SOURCE_DIR}/src/frontend/cli.cpp)
        target_include_directories(test_mpi_output_startup PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(test_mpi_output_startup PRIVATE vibemaquis::vibemaquis MPI::MPI_CXX)
        target_compile_definitions(test_mpi_output_startup PRIVATE
            VM_TEST_FCIDUMP="${PROJECT_SOURCE_DIR}/tests/data/frontend/tiny_c1.fcidump")
        add_test(NAME mpi-output-startup
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:test_mpi_output_startup>)
        set_tests_properties(mpi-output-startup PROPERTIES
            LABELS "transport" TIMEOUT 30
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endif()
    if(NOT BUILD_SHARED_LIBS)
        add_executable(test_mpi_split_factorization execution/mpi_split_factorization.cpp)
        target_include_directories(test_mpi_split_factorization PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(test_mpi_split_factorization PRIVATE vibemaquis::vibemaquis MPI::MPI_CXX)
        add_test(NAME mpi-split-factorization
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:test_mpi_split_factorization>)
        set_tests_properties(mpi-split-factorization PROPERTIES
            LABELS "transport" TIMEOUT 30
            ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    endif()
    add_test(NAME mpi-output-preflight-failure
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/contract/check_distributed_failure.py
                --binary $<TARGET_FILE:vibemaquis_cli>
                --fcidump ${PROJECT_SOURCE_DIR}/tests/data/frontend/tiny_c1.fcidump
                --numproc-flag=${MPIEXEC_NUMPROC_FLAG} --case=output-preflight
                ${MPIEXEC_EXECUTABLE} ${MPIEXEC_PREFLAGS})
    set_tests_properties(mpi-output-preflight-failure PROPERTIES
        LABELS "transport" TIMEOUT 45
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endif()
if(VM_ENABLE_CUDA AND VM_ENABLE_MPI)
    add_executable(test_mpi_gpu_homes execution/mpi_gpu_homes.cpp)
    target_include_directories(test_mpi_gpu_homes PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(test_mpi_gpu_homes PRIVATE
        VM_TEST_FCIDUMP="${PROJECT_SOURCE_DIR}/benchmarks/perf/n2/n2-cas1428-ccpvdz-r2.118.fcidump")
    target_link_libraries(test_mpi_gpu_homes PRIVATE vibemaquis::vibemaquis vibemaquis_cuda_objects
                                                   CUDA::cudart CUDA::cublas NCCL::nccl MPI::MPI_CXX)
    add_test(NAME distributed-cuda-mpi-restart
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_mpi_gpu_homes>)
    set_tests_properties(distributed-cuda-mpi-restart PROPERTIES
        LABELS "cuda;transport;acceptance;large-memory" TIMEOUT 900 SKIP_RETURN_CODE 77
        RESOURCE_LOCK vibemaquis_gpu PROCESSORS 8
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    add_test(NAME distributed-cuda-rank-failure
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/contract/check_distributed_failure.py
                --binary $<TARGET_FILE:vibemaquis_cli>
                --fcidump ${PROJECT_SOURCE_DIR}/tests/data/frontend/tiny_c1.fcidump
                --numproc-flag=${MPIEXEC_NUMPROC_FLAG}
                ${MPIEXEC_EXECUTABLE} ${MPIEXEC_PREFLAGS})
    set_tests_properties(distributed-cuda-rank-failure PROPERTIES
        LABELS "cuda;transport" TIMEOUT 45 RESOURCE_LOCK vibemaquis_gpu
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
    # Shared physical GPUs fail before NCCL initialization.
    add_test(NAME distributed-cuda-shared-gpu-rejected
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/contract/check_distributed_failure.py
                --binary $<TARGET_FILE:vibemaquis_cli>
                --fcidump ${PROJECT_SOURCE_DIR}/tests/data/frontend/tiny_c1.fcidump
                --numproc-flag=${MPIEXEC_NUMPROC_FLAG} --case=shared-device
                ${MPIEXEC_EXECUTABLE} ${MPIEXEC_PREFLAGS})
    set_tests_properties(distributed-cuda-shared-gpu-rejected PROPERTIES
        LABELS "cuda;transport" TIMEOUT 45 RESOURCE_LOCK vibemaquis_gpu
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endif()
target_include_directories(test_vibemaquis PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/tests/support
    ${PROJECT_SOURCE_DIR}/tests/unit/support
)
target_compile_features(test_vibemaquis PRIVATE cxx_std_20)
catch_discover_tests(test_vibemaquis
    TEST_PREFIX "vibemaquis::ordinary::"
    TEST_SPEC "~[.]"
    DISCOVERY_MODE PRE_TEST
    TEST_LIST vm_vibemaquis_ordinary_tests
)
catch_discover_tests(test_vibemaquis
    TEST_PREFIX "vibemaquis::exhaustive::"
    TEST_SPEC "[.exhaustive]"
    DISCOVERY_MODE PRE_TEST
    TEST_LIST vm_vibemaquis_exhaustive_tests
)
catch_discover_tests(test_vibemaquis
    TEST_PREFIX "vibemaquis::slow::"
    TEST_SPEC "[.slow]"
    DISCOVERY_MODE PRE_TEST
    TEST_LIST vm_vibemaquis_slow_tests
)
catch_discover_tests(test_vibemaquis
    TEST_PREFIX "vibemaquis::setup-scale::"
    TEST_SPEC "[.performance]"
    DISCOVERY_MODE PRE_TEST
    TEST_LIST vm_vibemaquis_setup_scale_tests
)

endif()


include(${PROJECT_SOURCE_DIR}/tests/runners/runner-registration.cmake)
add_executable(test_frontend
    frontend/test_frontend_configuration.cpp
    frontend/test_frontend_json.cpp
    frontend/test_frontend_run.cpp
)
if(BUILD_SHARED_LIBS)
    target_sources(test_frontend PRIVATE
        $<TARGET_OBJECTS:vibemaquis_private_objects>
        $<TARGET_OBJECTS:vibemaquis_yaml_objects>
    )
    target_link_libraries(test_frontend PRIVATE
        vibemaquis::blas HDF5::HDF5 Threads::Threads Catch2::Catch2WithMain
    )
    if(VM_ENABLE_CUDA)
        target_link_libraries(test_frontend PRIVATE vibemaquis_cuda_objects)
    endif()
    if(NOT WIN32)
        target_link_libraries(test_frontend PRIVATE m)
    endif()
else()
    target_link_libraries(test_frontend PRIVATE
        vibemaquis::vibemaquis vibemaquis::blas HDF5::HDF5 Catch2::Catch2WithMain
    )
endif()
target_compile_definitions(test_frontend PRIVATE
    VM_TEST_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
target_include_directories(test_frontend PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)
target_include_directories(test_frontend SYSTEM PRIVATE
    ${tomlplusplus_SOURCE_DIR}/include
    ${yamlcpp_SOURCE_DIR}/include
)
target_compile_features(test_frontend PRIVATE cxx_std_20)
catch_discover_tests(test_frontend
    TEST_PREFIX "frontend::"
    TEST_SPEC "~[.]"
    DISCOVERY_MODE PRE_TEST
    TEST_LIST vm_frontend_tests
)
include(${PROJECT_SOURCE_DIR}/tests/contract/frontend-registration.cmake)

if(NOT BUILD_SHARED_LIBS)
add_executable(test_wigner_symbols
    core/test_wigner.cpp
    core/test_wigner_9j.cpp
    core/test_wigner_adapter.cpp
    core/test_su2_coupling_algebra.cpp
    ${PROJECT_SOURCE_DIR}/tests/support/canonical_projection.cpp
    core/test_su2_native_reduced_convention.cpp
)
target_link_libraries(test_wigner_symbols
    PRIVATE vibemaquis::vibemaquis Catch2::Catch2WithMain
)
target_compile_features(test_wigner_symbols PRIVATE cxx_std_20)
target_include_directories(test_wigner_symbols PRIVATE ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/tests/support)
catch_discover_tests(test_wigner_symbols
    TEST_PREFIX "wigner::"
    TEST_SPEC "~[.]"
    DISCOVERY_MODE PRE_TEST
    TEST_LIST vm_wigner_tests
)

add_executable(generate_su2_canonical_fixture
    ${PROJECT_SOURCE_DIR}/tests/oracle/generate_su2_canonical_fixture.cpp
)
target_link_libraries(generate_su2_canonical_fixture PRIVATE vibemaquis::vibemaquis)
target_compile_features(generate_su2_canonical_fixture PRIVATE cxx_std_20)
target_include_directories(generate_su2_canonical_fixture PRIVATE ${PROJECT_SOURCE_DIR}/src)

add_test(NAME "wigner::SU2 canonical TaggedTerm fixture is current"
    COMMAND generate_su2_canonical_fixture --check
            ${PROJECT_SOURCE_DIR}/tests/oracle/su2_canonical_tagged_terms.json
)
set_tests_properties("wigner::SU2 canonical TaggedTerm fixture is current" PROPERTIES
    LABELS ordinary
)

endif()

include(${PROJECT_SOURCE_DIR}/tests/runners/physical-registration.cmake)


set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
    ${CMAKE_CURRENT_LIST_DIR}/CatchLabels.cmake)
# The dry run plans through implementation units: static builds only, like the tests above.
if(NOT BUILD_SHARED_LIBS)
    add_subdirectory(${PROJECT_SOURCE_DIR}/tools/dryrun ${CMAKE_CURRENT_BINARY_DIR}/dryrun)
endif()

# Each CUDA engine owns its complete deterministic arena. Catch cases that use CUDA
# conditionally therefore share the same exclusive GPU lock as public consumers.
if(VM_ENABLE_CUDA)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/CatchGpuLocks.cmake" CONTENT
        "set_tests_properties(\${vm_vibemaquis_ordinary_tests} PROPERTIES RESOURCE_LOCK vibemaquis_gpu)\n")
    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
        "${CMAKE_CURRENT_BINARY_DIR}/CatchGpuLocks.cmake")
endif()

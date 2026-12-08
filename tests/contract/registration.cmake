add_test(NAME vibemaquis_vendor_gemm_routing
    COMMAND ${CMAKE_COMMAND} -DVM_SOURCE_DIR=${PROJECT_SOURCE_DIR}
            -P ${PROJECT_SOURCE_DIR}/tests/contract/vendor_gemm_routing.cmake)
set_tests_properties(vibemaquis_vendor_gemm_routing PROPERTIES LABELS ordinary)

add_test(
    NAME vibemaquis_cmake_dependencies
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/contract/test_cmake_dependencies.py
)
set_tests_properties(vibemaquis_cmake_dependencies PROPERTIES LABELS "ordinary" TIMEOUT 90)

add_test(
    NAME vibemaquis_physics_literals
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/contract/test_physics_literals.py
)
set_tests_properties(vibemaquis_physics_literals PROPERTIES
    LABELS "ordinary")

add_test(
    NAME vibemaquis_frontend_source_boundary
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/contract/test_frontend_source_boundary.py
)
set_tests_properties(vibemaquis_frontend_source_boundary PROPERTIES
    LABELS "ordinary")

add_test(
    NAME vibemaquis_su2_rdm_artifact_provenance
    COMMAND ${Python3_EXECUTABLE} -I
            ${PROJECT_SOURCE_DIR}/scripts/verify_su2_rdm_artifacts.py
            --source ${PROJECT_SOURCE_DIR}
)
set_tests_properties(vibemaquis_su2_rdm_artifact_provenance PROPERTIES
    LABELS "ordinary")

add_test(
    NAME vibemaquis_linalg_boundary
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/linalg_boundary_check.py
            --source ${PROJECT_SOURCE_DIR}
)
set_tests_properties(vibemaquis_linalg_boundary PROPERTIES
    LABELS "ordinary")

add_test(
    NAME vibemaquis_toml_docs_current
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/generate_toml_docs.py --check
)
set_tests_properties(vibemaquis_toml_docs_current PROPERTIES
    LABELS "ordinary")

add_subdirectory(unit)

if(VM_ENABLE_CUDA AND NOT BUILD_SHARED_LIBS)
    add_test(
        NAME vibemaquis_cuda_static_install_policy
        COMMAND ${CMAKE_COMMAND}
                -DVM_BUILD_DIR=${CMAKE_BINARY_DIR}
                -DVM_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/cuda-static-disabled-prefix
                -P ${PROJECT_SOURCE_DIR}/tests/contract/cuda_static_install_policy.cmake
    )
    set_tests_properties(vibemaquis_cuda_static_install_policy PROPERTIES
        LABELS "cuda"
    )
endif()

if(VM_INSTALL_ENABLED)
if(BUILD_SHARED_LIBS)
    set(VM_TEST_LINKAGE shared)
else()
    set(VM_TEST_LINKAGE static)
endif()
set(VM_TEST_INSTALL_PREFIX ${CMAKE_BINARY_DIR}/consumer-prefix)
add_test(
    NAME vibemaquis_install_package_fixture
    COMMAND ${CMAKE_COMMAND}
            -DVM_BUILD_DIR=${CMAKE_BINARY_DIR}
            -DVM_INSTALL_PREFIX=${VM_TEST_INSTALL_PREFIX}
            -DVM_INSTALL_CONFIG=$<CONFIG>
            -P ${PROJECT_SOURCE_DIR}/tests/contract/install_package_fixture.cmake
)
set_tests_properties(vibemaquis_install_package_fixture PROPERTIES
    FIXTURES_SETUP vibemaquis_installed_package
    LABELS "consumer"
)
add_test(
    NAME vibemaquis_installed_consumer
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/contract/run_package_consumer.py
            --build ${CMAKE_BINARY_DIR}/consumer-installed
            --package-dir ${VM_TEST_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/cmake/vibemaquis
            --prefix ${VM_TEST_INSTALL_PREFIX}
            --linkage ${VM_TEST_LINKAGE}
            --source ${PROJECT_SOURCE_DIR}/tests/contract/package_consumer
            --bindir ${CMAKE_INSTALL_BINDIR}
            --libdir ${CMAKE_INSTALL_LIBDIR}
            --includedir ${CMAKE_INSTALL_INCLUDEDIR}
            --datadir ${CMAKE_INSTALL_DATADIR}
            --minimal-toml ${PROJECT_SOURCE_DIR}/tests/data/frontend/minimal.toml
            --tiny-fcidump ${PROJECT_SOURCE_DIR}/tests/data/frontend/tiny_c1.fcidump
            --blas-provider ${_vm_blas_resolved}
            --separate-lapacke ${_vm_blas_separate_lapacke}
)
set_tests_properties(vibemaquis_installed_consumer PROPERTIES
    FIXTURES_REQUIRED vibemaquis_installed_package
    LABELS "ordinary;consumer"
)
endif()

set(VM_FRONTEND_CLI_CAPABILITY_ARGS)
if(VM_ENABLE_CUDA)
    list(APPEND VM_FRONTEND_CLI_CAPABILITY_ARGS --cuda-enabled)
endif()
add_test(
    NAME frontend_cli_contract
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/contract/run_frontend_cli.py
            --executable $<TARGET_FILE:vibemaquis_cli>
            --fixture ${PROJECT_SOURCE_DIR}/tests/data/frontend/tiny_c1.fcidump
            ${VM_FRONTEND_CLI_CAPABILITY_ARGS}
)
set_tests_properties(frontend_cli_contract PROPERTIES
    LABELS "ordinary"
    TIMEOUT 120
)

add_test(
    NAME vibemaquis_doc_outputs
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/regenerate_doc_outputs.py
            --executable $<TARGET_FILE:vibemaquis_cli> --check
)
set_tests_properties(vibemaquis_doc_outputs PROPERTIES
    LABELS "ordinary"
    TIMEOUT 60
)

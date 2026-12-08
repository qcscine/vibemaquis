if(NOT BUILD_SHARED_LIBS)
add_executable(vibemaquis_sequential_orthogonal_runner
    ../runners/vibemaquis_sequential_orthogonal_runner.cpp
)
target_link_libraries(vibemaquis_sequential_orthogonal_runner PRIVATE
    vibemaquis::vibemaquis vibemaquis::blas
)
target_include_directories(vibemaquis_sequential_orthogonal_runner PRIVATE
    ${PROJECT_SOURCE_DIR}/src
)
target_compile_features(vibemaquis_sequential_orthogonal_runner PRIVATE cxx_std_20)
add_test(NAME vibemaquis_sequential_orthogonal_roots
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/scripts/run_sequential_orthogonal_check.py
            --runner $<TARGET_FILE:vibemaquis_sequential_orthogonal_runner>
            --output ${CMAKE_CURRENT_BINARY_DIR}/sequential-orthogonal-scaling.json
            --fixtures ${PROJECT_SOURCE_DIR}/tests/data/multi_root/fixtures.json
            --manifest ${PROJECT_SOURCE_DIR}/tests/reference/multi_root_pyscf_2_13_1.json
)
set_tests_properties(vibemaquis_sequential_orthogonal_roots PROPERTIES
    LABELS "ordinary;physical"
    TIMEOUT 300
)

add_executable(vibemaquis_root_rdm_runner
    ../runners/vibemaquis_root_rdm_runner.cpp
)
target_link_libraries(vibemaquis_root_rdm_runner PRIVATE
    vibemaquis::vibemaquis vibemaquis::blas
)
target_compile_features(vibemaquis_root_rdm_runner PRIVATE cxx_std_20)
add_test(NAME vibemaquis_root_rdm_validation
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/scripts/run_root_rdm_validation.py
            --runner $<TARGET_FILE:vibemaquis_root_rdm_runner>
            --fixtures ${PROJECT_SOURCE_DIR}/tests/data/multi_root/fixtures.json
            --manifest ${PROJECT_SOURCE_DIR}/tests/reference/multi_root_pyscf_2_13_1.json
            --output ${CMAKE_CURRENT_BINARY_DIR}/root-rdm-validation.json
)
set_tests_properties(vibemaquis_root_rdm_validation PROPERTIES
    LABELS "ordinary;physical"
    TIMEOUT 600
)
endif()

add_executable(vibemaquis_consumer ../runners/vibemaquis_consumer.cpp)
target_link_libraries(vibemaquis_consumer PRIVATE vibemaquis::vibemaquis)
target_compile_features(vibemaquis_consumer PRIVATE cxx_std_20)
add_test(NAME vibemaquis_cas44
    COMMAND vibemaquis_consumer
            ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas44.fcidump
            -75.4361018847224 10 3,10,3)
add_test(NAME vibemaquis_cas44_reordered
    COMMAND vibemaquis_consumer
            ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas44.fcidump
            -75.4361018847224 10 3,10,3 reordered)
set_tests_properties(vibemaquis_cas44 vibemaquis_cas44_reordered PROPERTIES
    LABELS "physical"
    TIMEOUT 120
)

add_test(NAME vibemaquis_cas66
    COMMAND vibemaquis_consumer
            ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas66.fcidump
            -75.53747862315595 35 3,10,35,10,3)
set_tests_properties(vibemaquis_cas66 PROPERTIES
    LABELS "physical"
    TIMEOUT 360
)

# These checks use internal headers, so they link only against the static library.
if(NOT BUILD_SHARED_LIBS)
    add_executable(vibemaquis_davidson_molecular_check
        ../runners/vibemaquis_davidson_molecular_check.cpp)
    target_link_libraries(vibemaquis_davidson_molecular_check
        PRIVATE vibemaquis::vibemaquis vibemaquis::blas)
    target_include_directories(vibemaquis_davidson_molecular_check PRIVATE
        ${PROJECT_SOURCE_DIR}/src)
    target_compile_features(vibemaquis_davidson_molecular_check PRIVATE cxx_std_20)

    add_test(NAME vibemaquis_davidson_cas44
        COMMAND vibemaquis_davidson_molecular_check cas44
                ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas44.fcidump)
    add_test(NAME vibemaquis_davidson_cas44_reordered
        COMMAND vibemaquis_davidson_molecular_check cas44-reordered
                ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas44.fcidump)
    set_tests_properties(
        vibemaquis_davidson_cas44
        vibemaquis_davidson_cas44_reordered
        PROPERTIES
            LABELS "physical"
            TIMEOUT 120
    )

    add_test(NAME vibemaquis_davidson_cas66
        COMMAND vibemaquis_davidson_molecular_check cas66
                ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas66.fcidump)
    set_tests_properties(vibemaquis_davidson_cas66 PROPERTIES
        LABELS "physical"
        TIMEOUT 360
    )
endif()

# The CAS(8,8) result check uses the internal result YAML writer (static builds only).
if(NOT BUILD_SHARED_LIBS)
    add_executable(vibemaquis_cas88_result_check
        ../runners/vibemaquis_cas88_result_check.cpp)
    target_link_libraries(vibemaquis_cas88_result_check PRIVATE vibemaquis::vibemaquis)
    target_include_directories(vibemaquis_cas88_result_check PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_include_directories(vibemaquis_cas88_result_check SYSTEM PRIVATE
        ${yamlcpp_SOURCE_DIR}/include
    )
    target_compile_features(vibemaquis_cas88_result_check PRIVATE cxx_std_20)
    add_test(NAME vibemaquis_cas88_result
        COMMAND vibemaquis_cas88_result_check
                ${PROJECT_SOURCE_DIR}/tests/data/c2-ccpvdz-cas88.fcidump
                ${CMAKE_BINARY_DIR}/cas88-result.yaml
                ${CMAKE_BINARY_DIR}/cas88-progress.jsonl)
    set_tests_properties(vibemaquis_cas88_result PROPERTIES
        LABELS "physical"
        TIMEOUT 120
    )
endif()

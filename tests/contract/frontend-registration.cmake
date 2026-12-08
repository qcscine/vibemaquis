add_test(
    NAME frontend_temp_directory_concurrency
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/contract/run_frontend_temp_concurrency.py
            --executable $<TARGET_FILE:test_frontend>
)
set_tests_properties(frontend_temp_directory_concurrency PROPERTIES
    LABELS "ordinary"
    TIMEOUT 240
)

find_package(Python3 COMPONENTS Interpreter REQUIRED)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import yaml"
    RESULT_VARIABLE _vm_pyyaml_status
    ERROR_QUIET
)
if(NOT _vm_pyyaml_status EQUAL 0)
    message(FATAL_ERROR
        "Tests require PyYAML in ${Python3_EXECUTABLE}. "
        "Run uv sync --extra test, then configure with "
        "-DPython3_EXECUTABLE=${PROJECT_SOURCE_DIR}/.venv/bin/python.")
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/contract/registration.cmake)

foreach(required VM_BUILD_DIR VM_INSTALL_PREFIX)
    if(NOT DEFINED ${required} OR "${${required}}" STREQUAL "")
        message(FATAL_ERROR "${required} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${VM_INSTALL_PREFIX}")
set(install_config_args)
if(VM_INSTALL_CONFIG)
    list(APPEND install_config_args --config "${VM_INSTALL_CONFIG}")
endif()
execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${VM_BUILD_DIR}"
            --prefix "${VM_INSTALL_PREFIX}"
            ${install_config_args}
    RESULT_VARIABLE install_result
    OUTPUT_VARIABLE install_output
    ERROR_VARIABLE install_error
)
if(NOT install_result EQUAL 0)
    message(FATAL_ERROR
        "cmake --install failed (${install_result})\nstdout:\n${install_output}\nstderr:\n${install_error}")
endif()

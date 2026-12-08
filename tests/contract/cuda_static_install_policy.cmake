if(NOT DEFINED VM_BUILD_DIR OR NOT DEFINED VM_INSTALL_PREFIX)
    message(FATAL_ERROR "VM_BUILD_DIR and VM_INSTALL_PREFIX are required")
endif()

file(READ "${VM_BUILD_DIR}/CMakeCache.txt" _vm_cache)
foreach(_vm_required IN ITEMS "VM_ENABLE_CUDA:BOOL=ON" "BUILD_SHARED_LIBS:BOOL=OFF")
    if(NOT _vm_cache MATCHES "(^|\n)${_vm_required}($|\n)")
        message(FATAL_ERROR "CUDA static install policy requires a configured CUDA static build")
    endif()
endforeach()

foreach(_vm_forbidden_export IN ITEMS
        "${VM_BUILD_DIR}/vibemaquisConfig.cmake"
        "${VM_BUILD_DIR}/vibemaquisTargets.cmake")
    if(EXISTS "${_vm_forbidden_export}")
        message(FATAL_ERROR "CUDA static configure exports forbidden target: ${_vm_forbidden_export}")
    endif()
endforeach()

file(REMOVE_RECURSE "${VM_INSTALL_PREFIX}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${VM_BUILD_DIR}" --prefix "${VM_INSTALL_PREFIX}"
    RESULT_VARIABLE _vm_install_result
    OUTPUT_VARIABLE _vm_install_stdout
    ERROR_VARIABLE _vm_install_stderr
)
if(NOT _vm_install_result EQUAL 0)
    message(FATAL_ERROR
        "suppressed CUDA static install failed: ${_vm_install_stdout}${_vm_install_stderr}")
endif()

foreach(_vm_forbidden IN ITEMS
        "${VM_INSTALL_PREFIX}/bin/vibemaquis"
        "${VM_INSTALL_PREFIX}/include/vibemaquis/dmrg.hpp"
        "${VM_INSTALL_PREFIX}/lib/libvibemaquis.a"
        "${VM_INSTALL_PREFIX}/lib64/libvibemaquis.a"
        "${VM_INSTALL_PREFIX}/lib/cmake/vibemaquis/vibemaquisConfig.cmake"
        "${VM_INSTALL_PREFIX}/lib64/cmake/vibemaquis/vibemaquisConfig.cmake")
    if(EXISTS "${_vm_forbidden}")
        message(FATAL_ERROR "CUDA static install contains forbidden artifact: ${_vm_forbidden}")
    endif()
endforeach()

file(REMOVE_RECURSE "${VM_INSTALL_PREFIX}")
message(STATUS "CUDA static configure/install policy suppressed all Vibemaquis artifacts")

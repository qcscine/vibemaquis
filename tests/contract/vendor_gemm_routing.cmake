# All cuBLAS GEMMs under src/ must use the checked CUDA call site.
file(GLOB_RECURSE _vm_sources "${VM_SOURCE_DIR}/src/*.cpp" "${VM_SOURCE_DIR}/src/*.hpp"
     "${VM_SOURCE_DIR}/src/*.cu" "${VM_SOURCE_DIR}/src/*.cuh")
foreach(_vm_source IN LISTS _vm_sources)
    if(_vm_source STREQUAL "${VM_SOURCE_DIR}/src/dmrg/backend/cuda/vendor_gemm.hpp")
        continue()
    endif()
    file(READ "${_vm_source}" _vm_text)
    string(TOLOWER "${_vm_text}" _vm_text)
    if(_vm_text MATCHES "cublas[a-z0-9_]*gemm[a-z0-9_]*[ \t\r\n]*\\(")
        message(FATAL_ERROR "${_vm_source} calls cuBLAS GEMM directly; use vendor_gemm.hpp")
    endif()
endforeach()

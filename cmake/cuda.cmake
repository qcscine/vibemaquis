if(NOT VM_ENABLE_CUDA)
    return()
endif()

if(VM_SANITIZE)
    message(FATAL_ERROR "VM_ENABLE_CUDA does not yet support VM_SANITIZE")
endif()

# Unless chosen, the GPUs of the configuring machine (a host without one, such as a login node,
# passes CMAKE_CUDA_ARCHITECTURES, for example 90).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
# The GPU code relies on compute capability 8.0 (Ampere) or newer.
foreach(_vm_cuda_architecture IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX MATCH "^[0-9]+" _vm_cuda_capability "${_vm_cuda_architecture}")
    if(_vm_cuda_capability AND _vm_cuda_capability LESS 80)
        message(FATAL_ERROR "VM_ENABLE_CUDA requires compute capability 8.0 or newer; "
            "CMAKE_CUDA_ARCHITECTURES has ${_vm_cuda_architecture}")
    endif()
endforeach()
enable_language(CUDA)
find_package(CUDAToolkit 13.0 REQUIRED)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    message(FATAL_ERROR "VM_ENABLE_CUDA requires CUDA 13 or newer; found ${CMAKE_CUDA_COMPILER_VERSION}")
endif()
# The GPUs of every process exchange through NCCL. Before 2.23, NCCL read async-pool buffers of
# another GPU in the same process over PCIe direct P2P without access (illegal address).
find_package(NCCL 2.23 REQUIRED)
message(STATUS "vibemaquis CUDA: ${CMAKE_CUDA_COMPILER_VERSION}, architectures "
    "${CMAKE_CUDA_ARCHITECTURES}, NCCL ${NCCL_VERSION}")

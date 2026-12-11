if(VM_ENABLE_CUDA)
    set(VM_CUDA_EXTRA_COMPILE_OPTIONS "" CACHE STRING
        "Extra options passed to the production CUDA translation units")
    mark_as_advanced(VM_CUDA_EXTRA_COMPILE_OPTIONS)

    add_library(vibemaquis_cuda_objects OBJECT
        dmrg/backend/cuda/device.cu
        dmrg/backend/cuda/device_davidson.cu
        dmrg/backend/cuda/device_vectors.cu
        dmrg/backend/cuda/gpu_factorization.cu
        dmrg/backend/cuda/gpu_home_step_bond.cu
        dmrg/backend/cuda/gpu_planned_backend.cu
        dmrg/backend/cuda/gpu_bonds.cu
        dmrg/backend/cuda/gpu_home_states.cu
    )
    set_target_properties(vibemaquis_cuda_objects PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE YES
    )
    target_include_directories(vibemaquis_cuda_objects PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
    )
    target_compile_options(vibemaquis_cuda_objects PRIVATE
        # The planners' device passes are Thrust lambdas run on either side.
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;-Xcompiler=-Wall,-Wextra>
        $<$<AND:$<BOOL:${VM_WARNINGS_AS_ERRORS}>,$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>>:-Xcompiler=-Werror>
        ${VM_CUDA_EXTRA_COMPILE_OPTIONS}
    )
    # The GPUs of every process exchange through NCCL.
    target_link_libraries(vibemaquis_cuda_objects PRIVATE
        vibemaquis::blas vibemaquis_thrust CUDA::cudart CUDA::cublas CUDA::nvtx3 CUDA::cusolver NCCL::nccl)
    if(VM_ENABLE_MPI)
        target_compile_definitions(vibemaquis_cuda_objects PRIVATE VM_ENABLE_MPI)
    endif()
endif()


if(VM_ENABLE_CUDA AND BUILD_SHARED_LIBS)
    add_executable(vibemaquis_cuda_public_consumer
        ../runners/vibemaquis_cuda_public_consumer.cpp)
    target_link_libraries(vibemaquis_cuda_public_consumer PRIVATE vibemaquis::vibemaquis)
    target_compile_features(vibemaquis_cuda_public_consumer PRIVATE cxx_std_20)
    add_test(NAME vibemaquis_cuda_public_consumer COMMAND vibemaquis_cuda_public_consumer)
    set_tests_properties(vibemaquis_cuda_public_consumer PROPERTIES
        LABELS "ordinary;consumer;cuda"
        RESOURCE_LOCK vibemaquis_gpu)
endif()

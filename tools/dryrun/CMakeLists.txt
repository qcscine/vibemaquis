add_executable(dryrun dryrun.cpp)
target_link_libraries(dryrun PRIVATE vibemaquis::vibemaquis vibemaquis_thrust vibemaquis_blas)
target_compile_features(dryrun PRIVATE cxx_std_20)
target_compile_definitions(dryrun PRIVATE YAML_CPP_STATIC_DEFINE)
target_include_directories(dryrun PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(dryrun SYSTEM PRIVATE ${yamlcpp_SOURCE_DIR}/include)

add_executable(test_dryrun test_dryrun.cpp)
target_link_libraries(test_dryrun PRIVATE vibemaquis::vibemaquis vibemaquis_thrust
                                        vibemaquis_blas Catch2::Catch2WithMain)
target_compile_features(test_dryrun PRIVATE cxx_std_20)
target_include_directories(test_dryrun PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(test_dryrun PRIVATE VM_TEST_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
catch_discover_tests(test_dryrun TEST_PREFIX "dryrun::" PROPERTIES LABELS ordinary
                     DISCOVERY_MODE PRE_TEST)

# With CUDA, the measurement replay asks cuSOLVER for the GPU QRs' workspace, as the engine does.
if(VM_ENABLE_CUDA)
    add_executable(test_copy_chunks test_copy_chunks.cu)
    set_target_properties(test_copy_chunks PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(test_copy_chunks PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    target_include_directories(test_copy_chunks PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_copy_chunks PRIVATE vibemaquis::vibemaquis vibemaquis_thrust
        CUDA::cudart CUDA::cublas NCCL::nccl Catch2::Catch2WithMain)
    catch_discover_tests(test_copy_chunks TEST_PREFIX "dryrun::" PROPERTIES LABELS cuda
                        SKIP_RETURN_CODE 4 DISCOVERY_MODE PRE_TEST)
    foreach(target dryrun test_dryrun)
        target_link_libraries(${target} PRIVATE CUDA::cusolver CUDA::cudart)
        target_compile_definitions(${target} PRIVATE VM_DRYRUN_CUSOLVER)
    endforeach()
endif()

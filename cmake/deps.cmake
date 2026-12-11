include(FetchContent)

# Populate the reviewed libwignernj source without adding another library or
# install rule. Its C implementation is compiled privately into vibemaquis by
# src/CMakeLists.txt, leaving exactly one shipped production target.
FetchContent_Declare(
    libwignernj
    GIT_REPOSITORY https://github.com/susilehtola/libwignernj.git
    GIT_TAG        8976d3a80c54fbe4ca1a07d66a19cc9e0795f7dd
    GIT_SHALLOW    FALSE
    # Populate reviewed upstream sources without adding its library/install graph.
    SOURCE_SUBDIR  _vibemaquis_source_only
)
FetchContent_MakeAvailable(libwignernj)

# Populate the reviewed header-only TOML parser without adding a target,
# install rule, or downstream package dependency.
FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG        30172438cee64926dc41fdd9c11fb3ba5b2ba9de
    GIT_SHALLOW    FALSE
    SOURCE_SUBDIR  _vibemaquis_source_only
)
FetchContent_MakeAvailable(tomlplusplus)

# Compile the reviewed YAML parser/emitter privately into the solver payload.
FetchContent_Declare(
    yamlcpp
    GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
    GIT_TAG        56e3bb550c91fd7005566f19c079cb7a503223cf
    GIT_SHALLOW    FALSE
    SOURCE_SUBDIR  _vibemaquis_source_only
)
FetchContent_MakeAvailable(yamlcpp)

if(BUILD_TESTING)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.14.0
        GIT_SHALLOW    TRUE
        # Its headers are someone else's code: our warning policy does not apply to them.
        SYSTEM
    )
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
endif()

# Thrust (header-only CCCL) for the planners' passes: on the host, and on the GPU in CUDA builds.
# CUDA builds take the CUDA toolkit's copy, so host and device code instantiate one version.
add_library(vibemaquis_thrust INTERFACE)
if(VM_ENABLE_CUDA)
    foreach(_vm_cuda_include IN LISTS CUDAToolkit_INCLUDE_DIRS)
        if(EXISTS "${_vm_cuda_include}/cccl/thrust")
            target_include_directories(vibemaquis_thrust SYSTEM INTERFACE "${_vm_cuda_include}/cccl")
        endif()
    endforeach()
    target_include_directories(vibemaquis_thrust SYSTEM INTERFACE ${CUDAToolkit_INCLUDE_DIRS})
else()
    # CPU builds: an installed CCCL 3 (find_package) or, failing that, the pinned sources added as
    # a subproject; both define CCCL::CCCL, its Thrust dispatching the device system to the host.
    set(CCCL_THRUST_DEVICE_SYSTEM CPP CACHE STRING "Thrust device system of CCCL::Thrust" FORCE)
    FetchContent_Declare(
        CCCL
        GIT_REPOSITORY    https://github.com/NVIDIA/cccl.git
        GIT_TAG           v3.0.3
        GIT_SHALLOW       TRUE
        FIND_PACKAGE_ARGS 3.0 CONFIG
    )
    FetchContent_MakeAvailable(CCCL)
    target_link_libraries(vibemaquis_thrust INTERFACE CCCL::CCCL)
endif()
# Host translation units dispatch Thrust's device system to the host.
target_compile_definitions(vibemaquis_thrust INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP>)

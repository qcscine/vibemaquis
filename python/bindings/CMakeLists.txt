find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT nanobind_DIR)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        RESULT_VARIABLE nanobind_cmake_dir_status
        OUTPUT_VARIABLE nanobind_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()
find_package(nanobind 3.1.0 CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC
    module.cpp
    dmrg_bindings.cpp
    measurement_bindings.cpp
    direct_integral_bridge.cpp
    dmrg_options_bindings.cpp
)
target_link_libraries(_core PRIVATE vibemaquis::vibemaquis)
target_include_directories(_core PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(_core PRIVATE cxx_std_20)
set_target_properties(_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
if(VM_ENABLE_CUDA)
    target_link_libraries(_core PRIVATE vibemaquis_cuda_objects)
endif()
if(APPLE)
    target_link_options(_core PRIVATE
        "LINKER:-exported_symbols_list,${PROJECT_SOURCE_DIR}/cmake/python-extension-exports.apple"
    )
elseif(UNIX)
    target_link_options(_core PRIVATE
        "LINKER:--version-script=${PROJECT_SOURCE_DIR}/cmake/python-extension-exports.map"
    )
endif()

install(TARGETS _core
    LIBRARY DESTINATION vibemaquis
    RUNTIME DESTINATION vibemaquis
)

add_executable(vibemaquis_cli
    vibemaquis_main.cpp
    ../frontend/cli.cpp
)
if(BUILD_SHARED_LIBS)
    # The bundled CLI is standalone from the DSO and reuses the exact private
    # objects already compiled for it. Hidden bridges remain private and no
    # source is compiled twice.
    target_sources(vibemaquis_cli PRIVATE
        $<TARGET_OBJECTS:vibemaquis_private_objects>
        $<TARGET_OBJECTS:vibemaquis_yaml_objects>
    )
endif()
set_target_properties(vibemaquis_cli PROPERTIES
    OUTPUT_NAME vibemaquis
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if(APPLE)
    set_target_properties(vibemaquis_cli PROPERTIES
        INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}"
    )
elseif(UNIX)
    set_target_properties(vibemaquis_cli PROPERTIES
        INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
    )
endif()
if(BUILD_SHARED_LIBS)
    target_link_libraries(vibemaquis_cli PRIVATE
        vibemaquis::blas HDF5::HDF5 Threads::Threads
    )
    if(NOT WIN32)
        target_link_libraries(vibemaquis_cli PRIVATE m)
    endif()
else()
    target_link_libraries(vibemaquis_cli PRIVATE vibemaquis::vibemaquis)
endif()
if(VM_ENABLE_CUDA)
    target_link_libraries(vibemaquis_cli PRIVATE vibemaquis_cuda_objects)
endif()
if(VM_ENABLE_MPI AND BUILD_SHARED_LIBS)
    target_link_libraries(vibemaquis_cli PRIVATE MPI::MPI_CXX)
endif()
target_include_directories(vibemaquis_cli PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_BINARY_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)
target_include_directories(vibemaquis_cli SYSTEM PRIVATE
    ${tomlplusplus_SOURCE_DIR}/include
)
target_compile_features(vibemaquis_cli PRIVATE cxx_std_20)
if(VM_BUILD_PYTHON AND SKBUILD_SCRIPTS_DIR)
    install(TARGETS vibemaquis_cli RUNTIME DESTINATION "${SKBUILD_SCRIPTS_DIR}")
elseif(VM_INSTALL_ENABLED)
    install(TARGETS vibemaquis_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

cmake_minimum_required(VERSION 3.24)
project(vibemaquis_package_consumers LANGUAGES C CXX)

find_package(vibemaquis CONFIG REQUIRED)
find_package(vibemaquis CONFIG REQUIRED) # a second import is a no-op

get_target_property(VM_VIBEMAQUIS_IMPORTED vibemaquis::vibemaquis IMPORTED)
if(NOT VM_VIBEMAQUIS_IMPORTED)
    message(FATAL_ERROR "vibemaquis::vibemaquis is not an imported package target")
endif()
get_target_property(
    VM_VIBEMAQUIS_LINK_INTERFACE
    vibemaquis::vibemaquis
    INTERFACE_LINK_LIBRARIES
)
if(VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "-NOTFOUND$")
    set(VM_VIBEMAQUIS_LINK_INTERFACE "")
endif()

set(VM_BLAS_TARGET_PATTERN "vibemaquis::blas|BLAS::BLAS|MKL::MKL|LAPACKE::LAPACKE|-framework Accelerate")
if(VM_EXPECT_SHARED)
    if(VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "HDF5::HDF5")
        message(FATAL_ERROR "shared target leaks HDF5: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
    endif()
elseif(NOT VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "HDF5::HDF5" OR NOT TARGET HDF5::HDF5)
    message(FATAL_ERROR "static target does not close HDF5: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
endif()
if(VM_EXPECT_SHARED)
    if(VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "${VM_BLAS_TARGET_PATTERN}")
        message(FATAL_ERROR "installed shared target leaks BLAS: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
    endif()
elseif(VM_EXPECT_BLAS_PROVIDER STREQUAL "mkl")
    if(NOT VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "MKL::MKL" OR NOT TARGET MKL::MKL)
        message(FATAL_ERROR "installed static target does not close MKL: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
    endif()
elseif(VM_EXPECT_BLAS_PROVIDER STREQUAL "accelerate")
    if(NOT APPLE OR NOT VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "-framework Accelerate")
        message(FATAL_ERROR
            "installed static target does not close Accelerate: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
    endif()
else()
    if(NOT VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "BLAS::BLAS" OR NOT TARGET BLAS::BLAS)
        message(FATAL_ERROR "installed static target does not close BLAS: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
    endif()
    if(VM_EXPECT_SEPARATE_LAPACKE AND
       (NOT VM_VIBEMAQUIS_LINK_INTERFACE MATCHES "LAPACKE::LAPACKE" OR
        NOT TARGET LAPACKE::LAPACKE))
        message(FATAL_ERROR "installed static target does not close LAPACKE: ${VM_VIBEMAQUIS_LINK_INTERFACE}")
    endif()
endif()
file(WRITE "${CMAKE_BINARY_DIR}/imported-target-interface.txt"
    "${VM_VIBEMAQUIS_LINK_INTERFACE}\n")

add_executable(vibemaquis_package_consumer main.cpp)
target_link_libraries(vibemaquis_package_consumer PRIVATE vibemaquis::vibemaquis)
target_compile_features(vibemaquis_package_consumer PRIVATE cxx_std_20)

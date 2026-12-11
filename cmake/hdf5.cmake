# Shared HDF5 unless asked otherwise: a static solver archive does not need a static HDF5,
# and many distributions ship only the shared library by default.
if(VM_BUILD_PYTHON AND VM_PYTHON_STATIC_HDF5)
    set(HDF5_USE_STATIC_LIBRARIES ON)
elseif(NOT DEFINED HDF5_USE_STATIC_LIBRARIES)
    set(HDF5_USE_STATIC_LIBRARIES OFF)
endif()
find_package(HDF5 COMPONENTS C)
if(NOT HDF5_FOUND)
    message(FATAL_ERROR "HDF5 (C library and headers) was not found. Install it, for example:\n"
        "  Ubuntu/Debian: sudo apt install libhdf5-dev\n"
        "  Fedora:        sudo dnf install hdf5-devel\n"
        "  macOS:         brew install hdf5\n"
        "or point CMake at an installation with -DHDF5_ROOT=<prefix>.")
endif()

# FindHDF5 can accept an archive whose vendor runtime dependencies are missing.
# Link an executable now, rather than discovering that at the final CLI link.
# No code is run, so this check also works when cross-compiling.
function(vm_check_hdf5_link)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/vm-hdf5-link.c")
    file(WRITE "${source}" [[
#include <hdf5.h>
int main(void) {
    hid_t file = H5Fcreate("vibemaquis-hdf5-probe.h5", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0) return 1;
    return H5Fclose(file) < 0 || H5close() < 0;
}
]]
    )
    # Use the source-file signature supported by the CPU CMake 3.24 minimum.
    unset(VM_HDF5_LINKS CACHE)
    try_compile(VM_HDF5_LINKS
        "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/hdf5-link"
        SOURCES "${source}"
        LINK_LIBRARIES HDF5::HDF5
        OUTPUT_VARIABLE output
    )
    set(links "${VM_HDF5_LINKS}")
    unset(VM_HDF5_LINKS CACHE)
    if(NOT links)
        message(FATAL_ERROR
            "HDF5 C dependency link check failed (HDF5_USE_STATIC_LIBRARIES=${HDF5_USE_STATIC_LIBRARIES}). "
            "Select shared HDF5 with -DHDF5_USE_STATIC_LIBRARIES=OFF and -DHDF5_ROOT=<shared HDF5 prefix>, "
            "or supply a complete HDF5 package target including its compiler runtime dependencies "
            "(for example Intel libintlc for _intel_fast_memcpy).\nLinker output:\n${output}")
    endif()
endfunction()
vm_check_hdf5_link()

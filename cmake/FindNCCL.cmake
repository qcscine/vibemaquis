# FindNCCL
# --------
# NVIDIA's NCCL ships no CMake package. This module finds it through its pkg-config file
# (nccl.pc, as Spack and distribution packages install it) or, failing that, by its header and
# library under NCCL_ROOT (CMake's <Package>_ROOT convention), the CUDA toolkit or the system
# paths.
#
# Imported target: NCCL::nccl
# Result variables: NCCL_FOUND, NCCL_VERSION, NCCL_INCLUDE_DIR, NCCL_LIBRARY

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PC_NCCL QUIET nccl)
endif()

find_path(NCCL_INCLUDE_DIR nccl.h
    HINTS ${PC_NCCL_INCLUDEDIR} ${PC_NCCL_INCLUDE_DIRS} ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES include)
# The pip wheels (nvidia-nccl-cu*) ship only the versioned libnccl.so.2.
find_library(NCCL_LIBRARY NAMES nccl libnccl.so.2
    HINTS ${PC_NCCL_LIBDIR} ${PC_NCCL_LIBRARY_DIRS} ${CUDAToolkit_LIBRARY_DIR}
    PATH_SUFFIXES lib lib64)

if(NCCL_INCLUDE_DIR AND EXISTS "${NCCL_INCLUDE_DIR}/nccl.h")
    file(STRINGS "${NCCL_INCLUDE_DIR}/nccl.h" _nccl_version_lines
        REGEX "^#define NCCL_(MAJOR|MINOR|PATCH) [0-9]+")
    foreach(_nccl_part IN ITEMS MAJOR MINOR PATCH)
        string(REGEX REPLACE ".*#define NCCL_${_nccl_part} ([0-9]+).*" "\\1" _nccl_${_nccl_part}
            "${_nccl_version_lines}")
    endforeach()
    set(NCCL_VERSION "${_nccl_MAJOR}.${_nccl_MINOR}.${_nccl_PATCH}")
endif()

include(FindPackageHandleStandardArgs)
string(CONCAT _nccl_hint
    "Install NCCL with its headers (NVIDIA's CUDA apt or dnf repository: libnccl-dev or "
    "libnccl-devel, or pip install nvidia-nccl-cu13) and, if CMake still misses it, pass "
    "-DNCCL_ROOT=<prefix> (for the pip wheel: <site-packages>/nvidia/nccl).")
find_package_handle_standard_args(NCCL
    REQUIRED_VARS NCCL_LIBRARY NCCL_INCLUDE_DIR
    VERSION_VAR NCCL_VERSION
    REASON_FAILURE_MESSAGE "${_nccl_hint}")

if(NCCL_FOUND AND NOT TARGET NCCL::nccl)
    add_library(NCCL::nccl UNKNOWN IMPORTED)
    set_target_properties(NCCL::nccl PROPERTIES
        IMPORTED_LOCATION "${NCCL_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
endif()
mark_as_advanced(NCCL_INCLUDE_DIR NCCL_LIBRARY)

# Locate Intel oneAPI MKL through its single dynamic runtime.
#
# Defines compatibility variables MKL_INCLUDE_DIRS/MKL_LIBRARIES and the
# canonical imported target MKL::MKL. A static vibemaquis archive deliberately
# still uses mkl_rt; callers select threading/interface layers at runtime.

include(FindPackageHandleStandardArgs)

set(_mkl_search_paths)
if(DEFINED ENV{MKLROOT})
    list(APPEND _mkl_search_paths "$ENV{MKLROOT}")
endif()
list(APPEND _mkl_search_paths
    /opt/intel/oneapi/mkl/latest
    /opt/intel/mkl
    /usr/local/mkl
)

find_path(MKL_INCLUDE_DIR
    NAMES mkl.h
    HINTS ${_mkl_search_paths}
    PATH_SUFFIXES include
)
find_library(MKL_RT_LIBRARY
    NAMES mkl_rt
    HINTS ${_mkl_search_paths}
    PATH_SUFFIXES lib lib/intel64 lib64
)

find_package_handle_standard_args(MKL
    REQUIRED_VARS MKL_INCLUDE_DIR MKL_RT_LIBRARY
)

if(MKL_FOUND)
    set(MKL_INCLUDE_DIRS "${MKL_INCLUDE_DIR}")
    set(MKL_LIBRARIES "${MKL_RT_LIBRARY}")
    if(NOT TARGET MKL::MKL)
        add_library(MKL::MKL UNKNOWN IMPORTED)
        set_target_properties(MKL::MKL PROPERTIES
            IMPORTED_LOCATION "${MKL_RT_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${MKL_INCLUDE_DIR}"
        )
        if(UNIX)
            # LIBRARY_PATH from oneAPI/modules makes this directory an implicit
            # compiler search path, so CMake's automatic RPATH omits it. The
            # dynamic loader does not use LIBRARY_PATH. Carry the selected
            # runtime directory explicitly, also for installed static consumers.
            set_property(TARGET MKL::MKL PROPERTY INTERFACE_LINK_OPTIONS
                "LINKER:-rpath,$<TARGET_FILE_DIR:MKL::MKL>")
        endif()
    endif()
endif()

mark_as_advanced(MKL_INCLUDE_DIR MKL_RT_LIBRARY)

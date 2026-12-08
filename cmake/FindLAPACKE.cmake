# Locate a standalone LAPACKE implementation.
#
# Defines compatibility variables LAPACKE_INCLUDE_DIRS/LAPACKE_LIBRARIES and
# the canonical imported target LAPACKE::LAPACKE. Its direct LAPACK/BLAS
# unresolved-symbol closure is retained on the imported interface.

include(FindPackageHandleStandardArgs)

find_path(LAPACKE_INCLUDE_DIR
    NAMES lapacke.h
    PATH_SUFFIXES openblas x86_64-linux-gnu
)
find_library(LAPACKE_LIBRARY NAMES lapacke)

find_package_handle_standard_args(LAPACKE
    REQUIRED_VARS LAPACKE_INCLUDE_DIR LAPACKE_LIBRARY
)

if(LAPACKE_FOUND)
    set(LAPACKE_INCLUDE_DIRS "${LAPACKE_INCLUDE_DIR}")
    set(LAPACKE_LIBRARIES "${LAPACKE_LIBRARY}")
    if(NOT TARGET LAPACKE::LAPACKE)
        add_library(LAPACKE::LAPACKE UNKNOWN IMPORTED)
        set_target_properties(LAPACKE::LAPACKE PROPERTIES
            IMPORTED_LOCATION "${LAPACKE_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${LAPACKE_INCLUDE_DIR}"
        )
        find_package(LAPACK QUIET)
        if(TARGET LAPACK::LAPACK)
            set_property(TARGET LAPACKE::LAPACKE APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES LAPACK::LAPACK)
        elseif(TARGET BLAS::BLAS)
            set_property(TARGET LAPACKE::LAPACKE APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES BLAS::BLAS)
        endif()
    endif()
endif()

mark_as_advanced(LAPACKE_INCLUDE_DIR LAPACKE_LIBRARY)

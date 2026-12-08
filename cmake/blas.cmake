# Resolve a CBLAS/LAPACKE-capable LP64 provider behind vibemaquis::blas.

include(CheckCSourceCompiles)
include(CheckCXXSourceRuns)
include(CMakePushCheckState)

set(VM_BLAS "auto" CACHE STRING "BLAS provider (auto, mkl, openblas, generic, accelerate)")
set_property(CACHE VM_BLAS PROPERTY STRINGS auto mkl openblas generic accelerate)
if(DEFINED BLA_SIZEOF_INTEGER AND NOT BLA_SIZEOF_INTEGER STREQUAL "4")
    message(FATAL_ERROR
        "VibeMaquis supports only the LP64 BLAS/LAPACK ABI; set BLA_SIZEOF_INTEGER=4")
endif()

set(_vm_blas_resolved "")
set(_vm_blas_attempts "")

# Records why a provider was not used, for the error at the end, and leaves the calling function.
macro(_vm_blas_reject provider reason)
    list(APPEND _vm_blas_attempts "${provider}: ${reason}")
    set(_vm_blas_attempts "${_vm_blas_attempts}" PARENT_SCOPE)
    return()
endmacro()
set(_vm_blas_separate_lapacke FALSE)

# Homebrew keeps OpenBLAS keg-only on macOS, so FindBLAS cannot discover an
# installed default provider without its prefix.
if(APPLE)
    execute_process(
        COMMAND brew --prefix openblas
        RESULT_VARIABLE _vm_homebrew_openblas_status
        OUTPUT_VARIABLE _vm_homebrew_openblas_prefix
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_vm_homebrew_openblas_status STREQUAL "0" AND
       IS_DIRECTORY "${_vm_homebrew_openblas_prefix}/include")
        list(APPEND CMAKE_PREFIX_PATH "${_vm_homebrew_openblas_prefix}")
    endif()
endif()
set(_vm_blas_targets "")
set(_vm_blas_includes "")

set(_vm_blas_probe_source [[
#if defined(VM_PROBE_MKL)
#  include <mkl.h>
#else
#  include <cblas.h>
#  include <lapacke.h>
void dlassq_(const lapack_int*, const double*, const lapack_int*, double*, double*);
#endif
typedef char vm_require_four_byte_lapack_int[(sizeof(lapack_int) == 4) ? 1 : -1];
int main(void) {
    double a[1] = {1.0}, b[1] = {1.0}, c[1] = {0.0};
    double d[1] = {1.0}, e[1] = {0.0}, tau[1] = {0.0};
    double s[1] = {0.0}, u[1] = {0.0}, vt[1] = {0.0};
    double scale = 0.0, sumsq = 1.0, query = 0.0;
    lapack_int one = 1;
    lapack_int pivot = 0;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                1, 1, 1, 1.0, a, 1, b, 1, 0.0, c, 1);
    cblas_dgemv(CblasColMajor, CblasNoTrans, 1, 1, 1.0, a, 1, b, 1, 0.0, c, 1);
    c[0] += cblas_dnrm2(1, a, 1);
    cblas_dcopy(1, a, 1, c, 1);
    dlassq_(&one, a, &one, &scale, &sumsq);
    return LAPACKE_dsyev(LAPACK_COL_MAJOR, 'N', 'U', 1, a, 1, d)
         + LAPACKE_dstev(LAPACK_COL_MAJOR, 'N', 1, d, e, a, 1)
         + LAPACKE_dgeqrf(LAPACK_COL_MAJOR, 1, 1, a, 1, tau)
         + LAPACKE_dgeqp3(LAPACK_COL_MAJOR, 1, 1, a, 1, &pivot, tau)
         + LAPACKE_dgeqp3_work(LAPACK_COL_MAJOR, 1, 1, a, 1, &pivot, tau, &query, -1)
         + LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, 1, 1, 1, a, 1, tau, &query, -1)
         + LAPACKE_dorgqr(LAPACK_COL_MAJOR, 1, 1, 1, a, 1, tau)
         + LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'L', 1, a, 1)
         + LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'N', 1, 1, a, 1, s, u, 1, vt, 1);
}
]])

# PETSc-style semantic check: the same Fortran symbol may expose either ABI, so
# compiling and linking alone cannot distinguish LP64 from ILP64.
set(_vm_blas_lp64_probe_source [[
extern "C" double ddot_(const int*, const double*, const int*, const double*, const int*);
int main(void) {
    const int count = 2, stride = 1;
    const double values[2] = {3.0, 5.0};
    return ddot_(&count, values, &stride, values, &stride) == 34.0 ? 0 : 1;
}
]])

function(_vm_probe_lp64 key targets result)
    if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
        message(FATAL_ERROR
            "VibeMaquis cannot validate the required LP64 BLAS ABI while cross-compiling without CMAKE_CROSSCOMPILING_EMULATOR")
    endif()
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_QUIET ON)
    set(CMAKE_REQUIRED_LIBRARIES "${targets}")
    unset(${key} CACHE)
    check_cxx_source_runs("${_vm_blas_lp64_probe_source}" ${key})
    set(probe_result "${${key}}")
    unset(${key} CACHE)
    cmake_pop_check_state()
    set(${result} "${probe_result}" PARENT_SCOPE)
endfunction()

function(_vm_probe_blas key use_mkl includes targets result)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_QUIET ON)
    set(CMAKE_REQUIRED_INCLUDES "${includes}")
    set(CMAKE_REQUIRED_LIBRARIES "${targets}")
    if(use_mkl)
        set(CMAKE_REQUIRED_DEFINITIONS -DVM_PROBE_MKL=1)
    endif()
    unset(${key} CACHE)
    check_c_source_compiles("${_vm_blas_probe_source}" ${key})
    set(probe_result "${${key}}")
    unset(${key} CACHE)
    cmake_pop_check_state()
    if(probe_result)
        _vm_probe_lp64("${key}_LP64_RUNTIME" "${targets}" probe_result)
    endif()
    set(${result} "${probe_result}" PARENT_SCOPE)
endfunction()

function(_vm_candidate_header_hints output target)
    set(libraries ${ARGN})
    if(TARGET "${target}")
        foreach(property IN ITEMS IMPORTED_LOCATION IMPORTED_LOCATION_RELEASE
                                  IMPORTED_LOCATION_RELWITHDEBINFO IMPORTED_LOCATION_DEBUG)
            get_target_property(location "${target}" "${property}")
            if(location AND NOT location MATCHES "-NOTFOUND$")
                list(APPEND libraries "${location}")
            endif()
        endforeach()
        get_target_property(interface_libraries "${target}" INTERFACE_LINK_LIBRARIES)
        if(interface_libraries AND NOT interface_libraries MATCHES "-NOTFOUND$")
            foreach(library IN LISTS interface_libraries)
                if(IS_ABSOLUTE "${library}")
                    list(APPEND libraries "${library}")
                endif()
            endforeach()
        endif()
    endif()

    set(base_hints)
    foreach(library IN LISTS libraries)
        if(NOT IS_ABSOLUTE "${library}")
            continue()
        endif()
        get_filename_component(library_dir "${library}" DIRECTORY)
        get_filename_component(library_dir_name "${library_dir}" NAME)
        get_filename_component(parent_dir "${library_dir}" DIRECTORY)
        get_filename_component(parent_name "${parent_dir}" NAME)
        if(library_dir_name MATCHES "^lib(32|64)?$")
            list(APPEND base_hints "${parent_dir}/include")
        elseif(parent_name MATCHES "^lib(32|64)?$")
            get_filename_component(prefix "${parent_dir}" DIRECTORY)
            list(APPEND base_hints
                "${prefix}/include"
                "${prefix}/include/${library_dir_name}"
            )
        else()
            list(APPEND base_hints "${parent_dir}/include")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES base_hints)

    set(hints)
    foreach(base IN LISTS base_hints)
        list(APPEND hints
            "${base}"
            "${base}/openblas"
            "${base}/openblas-pthread"
        )
    endforeach()
    list(REMOVE_DUPLICATES hints)
    set(${output} "${hints}" PARENT_SCOPE)
endfunction()

function(_vm_find_candidate_header output target header)
    _vm_candidate_header_hints(header_hints "${target}" ${ARGN})
    unset(candidate_header)
    if(header_hints)
        find_path(candidate_header NAMES "${header}" HINTS ${header_hints}
            NO_DEFAULT_PATH NO_CACHE)
    endif()
    set(${output} "${candidate_header}" PARENT_SCOPE)
endfunction()

function(_vm_try_mkl reject_preexisting)
    if(reject_preexisting AND TARGET MKL::MKL)
        message(FATAL_ERROR
            "VM_BLAS=mkl: pre-existing MKL::MKL prevents validated provider resolution")
    endif()
    find_package(MKL QUIET)
    if(NOT TARGET MKL::MKL)
        _vm_blas_reject(mkl "not found")
    endif()
    _vm_find_candidate_header(mkl_include MKL::MKL mkl.h ${MKL_LIBRARIES})
    if(NOT mkl_include)
        _vm_blas_reject(mkl "found, but no mkl.h next to its libraries")
    endif()
    _vm_probe_blas(VM_MKL_POTRF_API_OK TRUE "${mkl_include}" "MKL::MKL" api_ok)
    if(NOT api_ok)
        _vm_blas_reject(mkl "found, but a CBLAS/LAPACKE test program did not build or run as LP64")
    endif()
    set(_vm_blas_resolved mkl PARENT_SCOPE)
    set(_vm_blas_targets MKL::MKL PARENT_SCOPE)
    set(_vm_blas_includes "${mkl_include}" PARENT_SCOPE)
    set(_vm_blas_separate_lapacke FALSE PARENT_SCOPE)
endfunction()

function(_vm_try_accelerate reject_preexisting)
    if(NOT APPLE)
        return()
    endif()
    # 15.0 is the floor for Accelerate's threading control (BLASSetThreading), not a default
    # target: an unset deployment target builds for the host, which the probe below validates.
    if(CMAKE_OSX_DEPLOYMENT_TARGET AND CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 15.0)
        message(FATAL_ERROR
            "VM_BLAS=accelerate requires CMAKE_OSX_DEPLOYMENT_TARGET 15.0 or newer")
    endif()
    if(reject_preexisting AND TARGET BLAS::BLAS)
        message(FATAL_ERROR
            "VM_BLAS=accelerate: pre-existing BLAS::BLAS prevents validated provider resolution")
    endif()
    find_library(accelerate_library Accelerate)
    if(NOT accelerate_library)
        _vm_blas_reject(accelerate "framework not found")
    endif()
    set(accelerate_probe [[
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
typedef char vm_require_four_byte_lapack_int[(sizeof(__LAPACK_int) == 4) ? 1 : -1];
int main(void) {
    __LAPACK_int n = 1, lwork = 1, info = 0, iwork = 0, pivot = 0, query = -1;
    char vectors = 'V', upper = 'U', lower = 'L', thin = 'S';
    double a[1] = {1.0}, d[1] = {1.0}, e[1] = {0.0}, tau[1] = {0.0};
    double work[1] = {0.0}, singular[1] = {0.0}, u[1] = {0.0}, vt[1] = {0.0};
    double scale = 0.0, sumsq = 1.0;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                1, 1, 1, 1.0, a, 1, a, 1, 0.0, a, 1);
    cblas_dgemv(CblasColMajor, CblasNoTrans, 1, 1, 1.0, a, 1, d, 1, 0.0, a, 1);
    a[0] += cblas_dnrm2(1, d, 1);
    cblas_dcopy(1, d, 1, a, 1);
    dlassq_(&n, d, &n, &scale, &sumsq);
    dsyev_(&vectors, &upper, &n, a, &n, d, work, &lwork, &info);
    dstev_(&vectors, &n, d, e, a, &n, work, &info);
    dgeqrf_(&n, &n, a, &n, tau, work, &lwork, &info);
    dgeqp3_(&n, &n, a, &n, &pivot, tau, work, &query, &info);
    dorgqr_(&n, &n, &n, a, &n, tau, work, &lwork, &info);
    dpotrf_(&lower, &n, a, &n, &info);
    dgesdd_(&thin, &n, &n, a, &n, singular, u, &n, vt, &n,
            work, &lwork, &iwork, &info);
    if (BLASSetThreading(BLASGetThreading()) != 0)
        return 1;
    return info;
}
]])
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_QUIET ON)
    set(CMAKE_REQUIRED_LIBRARIES "${accelerate_library}")
    # A deployment target below the threading calls' macOS 15 must fail here, not weak-link.
    set(CMAKE_REQUIRED_FLAGS "-Werror=unguarded-availability-new")
    unset(VM_ACCELERATE_POTRF_API_OK CACHE)
    check_c_source_compiles("${accelerate_probe}" VM_ACCELERATE_POTRF_API_OK)
    set(api_ok "${VM_ACCELERATE_POTRF_API_OK}")
    unset(VM_ACCELERATE_POTRF_API_OK CACHE)
    cmake_pop_check_state()
    if(api_ok)
        _vm_probe_lp64(VM_ACCELERATE_LP64_RUNTIME "${accelerate_library}" api_ok)
    endif()
    if(NOT api_ok)
        _vm_blas_reject(accelerate
            "a CBLAS/LAPACK test program did not build or run (needs the macOS 15 SDK)")
    endif()
    set(_vm_blas_resolved accelerate PARENT_SCOPE)
    set(_vm_blas_targets "-framework Accelerate" PARENT_SCOPE)
    set(_vm_blas_includes "" PARENT_SCOPE)
    set(_vm_blas_separate_lapacke FALSE PARENT_SCOPE)
endfunction()

function(_vm_try_standard provider vendor reject_preexisting)
    if(reject_preexisting AND TARGET BLAS::BLAS)
        message(FATAL_ERROR
            "VM_BLAS=${provider}: pre-existing BLAS::BLAS prevents validated provider resolution")
    endif()
    set(BLA_VENDOR "${vendor}")
    set(BLA_SIZEOF_INTEGER 4)
    find_package(BLAS QUIET)
    if(NOT BLAS_FOUND OR NOT TARGET BLAS::BLAS)
        _vm_blas_reject(${provider} "no ${vendor} BLAS library found")
    endif()
    string(REPLACE ";" ", " blas_libraries "${BLAS_LIBRARIES}")

    _vm_find_candidate_header(cblas_include BLAS::BLAS cblas.h ${BLAS_LIBRARIES})
    if(NOT cblas_include)
        _vm_blas_reject(${provider} "found ${blas_libraries}, but no cblas.h next to it")
    endif()
    _vm_find_candidate_header(integrated_lapacke_include BLAS::BLAS lapacke.h
        ${BLAS_LIBRARIES})
    set(integrated_includes "${cblas_include};${integrated_lapacke_include}")
    list(REMOVE_ITEM integrated_includes "")
    list(REMOVE_DUPLICATES integrated_includes)

    string(TOUPPER "${provider}" provider_upper)
    set(integrated_ok FALSE)
    if(integrated_lapacke_include)
        _vm_probe_blas("VM_${provider_upper}_INTEGRATED_POTRF_API_OK" FALSE
            "${integrated_includes}" "BLAS::BLAS" integrated_ok)
    endif()
    if(integrated_ok)
        set(targets BLAS::BLAS)
        set(includes "${integrated_includes}")
        set(separate FALSE)
    else()
        if(TARGET LAPACKE::LAPACKE)
            message(FATAL_ERROR
                "VM_BLAS=${provider}: pre-existing LAPACKE::LAPACKE prevents validated separate LAPACKE resolution")
        endif()
        find_package(LAPACKE QUIET)
        if(NOT TARGET LAPACKE::LAPACKE)
            _vm_blas_reject(${provider} "found ${blas_libraries}, but no LAPACKE library")
        endif()
        _vm_find_candidate_header(separate_lapacke_include LAPACKE::LAPACKE lapacke.h
            ${LAPACKE_LIBRARIES})
        if(NOT separate_lapacke_include)
            _vm_blas_reject(${provider} "found the LAPACKE library, but no lapacke.h next to it")
        endif()
        set(includes "${cblas_include};${separate_lapacke_include}")
        list(REMOVE_DUPLICATES includes)
        _vm_probe_blas("VM_${provider_upper}_SEPARATE_LAPACKE_POTRF_API_OK" FALSE
            "${includes}" "BLAS::BLAS;LAPACKE::LAPACKE" separate_ok)
        if(NOT separate_ok)
            _vm_blas_reject(${provider}
                "found ${blas_libraries} and LAPACKE, but a test program did not build or run as LP64")
        endif()
        set(targets BLAS::BLAS LAPACKE::LAPACKE)
        set(separate TRUE)
    endif()

    set(_vm_blas_resolved "${provider}" PARENT_SCOPE)
    set(_vm_blas_targets "${targets}" PARENT_SCOPE)
    set(_vm_blas_includes "${includes}" PARENT_SCOPE)
    set(_vm_blas_separate_lapacke "${separate}" PARENT_SCOPE)
endfunction()

if(VM_BLAS STREQUAL "mkl")
    _vm_try_mkl(TRUE)
elseif(VM_BLAS STREQUAL "openblas")
    _vm_try_standard(openblas OpenBLAS TRUE)
elseif(VM_BLAS STREQUAL "generic")
    _vm_try_standard(generic Generic TRUE)
elseif(VM_BLAS STREQUAL "accelerate")
    _vm_try_accelerate(TRUE)
elseif(VM_BLAS STREQUAL "auto")
    _vm_try_mkl(FALSE)
    if(NOT _vm_blas_resolved)
        _vm_try_standard(openblas OpenBLAS FALSE)
    endif()
    if(NOT _vm_blas_resolved AND NOT TARGET BLAS::BLAS)
        _vm_try_standard(generic Generic FALSE)
    endif()
    if(NOT _vm_blas_resolved)
        _vm_try_accelerate(FALSE)
    endif()
else()
    message(FATAL_ERROR
        "Unknown VM_BLAS value '${VM_BLAS}'. Expected auto, mkl, openblas, generic, or accelerate.")
endif()

if(NOT _vm_blas_resolved)
    list(JOIN _vm_blas_attempts "\n  " attempts)
    message(FATAL_ERROR
        "VM_BLAS=${VM_BLAS}: no usable CBLAS and LAPACKE (LP64) were found.\n  ${attempts}\n"
        "Install the libraries with their headers, for example:\n"
        "  Ubuntu/Debian: sudo apt install libopenblas-dev liblapacke-dev\n"
        "  Fedora:        sudo dnf install openblas-devel\n"
        "  macOS:         Accelerate is built in (macOS 15+), or brew install openblas\n"
        "or point CMake at an installation with -DCMAKE_PREFIX_PATH=<prefix>.")
endif()

add_library(vibemaquis_blas INTERFACE)
add_library(vibemaquis::blas ALIAS vibemaquis_blas)
set_target_properties(vibemaquis_blas PROPERTIES EXPORT_NAME blas)
target_link_libraries(vibemaquis_blas INTERFACE ${_vm_blas_targets})
target_include_directories(vibemaquis_blas SYSTEM INTERFACE ${_vm_blas_includes})
if(_vm_blas_resolved STREQUAL "mkl")
    target_compile_definitions(vibemaquis_blas INTERFACE VM_BLAS_USE_MKL_HEADERS=1)
elseif(_vm_blas_resolved STREQUAL "accelerate")
    target_compile_definitions(vibemaquis_blas INTERFACE VM_BLAS_USE_ACCELERATE_HEADERS=1)
elseif(_vm_blas_resolved STREQUAL "openblas")
    target_compile_definitions(vibemaquis_blas INTERFACE VM_BLAS_USE_OPENBLAS=1)
endif()

message(STATUS "vibemaquis BLAS: provider=${_vm_blas_resolved} "
    "separate_lapacke=${_vm_blas_separate_lapacke} targets=${_vm_blas_targets}")

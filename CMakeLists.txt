cmake_minimum_required(VERSION 3.25)

project(vibemaquis
    VERSION 0.1.0
    DESCRIPTION "Minimal symmetry-aware DMRG library"
    LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

get_property(_vm_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _vm_multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The C++20 this code uses: GCC 11+, or Clang 16+ with libstdc++ 11+ or libc++ 20+ (on macOS
# Xcode 16.3+ or Homebrew LLVM).
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#include <barrier>
#include <bit>
#include <charconv>
#include <thread>
#include <utility>
int main() {
    std::jthread worker([] {});
    std::barrier sync(1);
    char text[32];
    (void)std::to_chars(text, text + 32, 1.0, std::chars_format::general, 6);
    auto [a, b] = std::pair{1, 2};
    return [&] { return a + b; }() + static_cast<int>(std::bit_cast<unsigned long long>(0.0));
}" VM_HAVE_CXX20)
if(NOT VM_HAVE_CXX20)
    message(FATAL_ERROR "VibeMaquis needs C++20 with std::jthread, std::barrier, std::bit_cast, "
        "floating-point std::to_chars and lambda captures of structured bindings: GCC 11 or newer, "
        "or Clang 16 or newer with libstdc++ 11+ or libc++ 20+ (on macOS, Xcode 16.3 or newer, or "
        "Homebrew LLVM). CMakeFiles/CMakeConfigureLog.yaml shows the compiler's error.")
endif()
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Installed executables and shared libraries retain the absolute directories of
# their externally linked runtime dependencies (for example OpenBLAS).  This
# matters on module-based systems whose package modules expose CMake discovery
# paths but do not set the dynamic loader path.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(BUILD_TESTING "Build tests" OFF)
include(CTest)

option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
option(VM_BUILD_PYTHON "Build the vibemaquis Python bindings" OFF)
option(VM_PYTHON_STATIC_HDF5 "Statically link HDF5 into vibemaquis" OFF)
option(VM_ENABLE_CUDA "Enable the CUDA GPU backend" OFF)
option(VM_ENABLE_MPI "Distribute one run over MPI ranks, one per GPU" OFF)
# Off for users: a compiler newer than any we build with may add warnings. The presets (and so
# development and CI) turn it on.
option(VM_WARNINGS_AS_ERRORS "Treat compiler warnings in repository targets as errors" OFF)
option(VM_COVERAGE "Enable coverage instrumentation (Clang: llvm-cov; GCC: gcov)" OFF)

set(VM_SANITIZE "" CACHE STRING "Enable compiler sanitizer flags: address, undefined, address,undefined, or thread")
set_property(CACHE VM_SANITIZE PROPERTY STRINGS "" address undefined "address,undefined" thread)
if(VM_SANITIZE AND NOT VM_SANITIZE MATCHES "^(address|undefined|address,undefined|thread)$")
    message(FATAL_ERROR "Unsupported VM_SANITIZE='${VM_SANITIZE}'; use address, undefined, address,undefined, or thread")
endif()
if(VM_COVERAGE AND VM_SANITIZE)
    message(FATAL_ERROR "VM_COVERAGE and VM_SANITIZE require separate build directories")
endif()

include(cmake/cuda.cmake)
if(VM_ENABLE_MPI)
    # Only the CUDA backend distributes a run; its ranks exchange through NCCL.
    if(NOT VM_ENABLE_CUDA)
        message(FATAL_ERROR "VM_ENABLE_MPI requires VM_ENABLE_CUDA=ON")
    endif()
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

if(VM_BUILD_PYTHON)
    # Wheels use one statically linked solver payload inside the extension.
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
endif()

set(VM_INSTALL_ENABLED ON)
if(VM_ENABLE_CUDA AND NOT BUILD_SHARED_LIBS)
    set(VM_INSTALL_ENABLED OFF)
    file(REMOVE
        "${CMAKE_BINARY_DIR}/vibemaquisConfig.cmake"
        "${CMAKE_BINARY_DIR}/vibemaquisTargets.cmake"
    )
    message(STATUS "CUDA static installation/export is disabled; shared CUDA installation is supported first")
endif()

if(VM_SANITIZE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        message(FATAL_ERROR "VM_SANITIZE=${VM_SANITIZE} requires a Clang or GNU-like compiler")
    endif()
    add_compile_options(-fsanitize=${VM_SANITIZE} -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${VM_SANITIZE})
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND VM_SANITIZE MATCHES "undefined")
        add_compile_options(-fsanitize-ignorelist=${CMAKE_CURRENT_SOURCE_DIR}/cmake/ubsan-ignorelist.txt)
    endif()
endif()

# Configure dependencies before adding the repository warning policy so fetched
# targets do not inherit our warning flags.
include(cmake/deps.cmake)
include(cmake/blas.cmake)
# Coverage in the compiler's own format: Clang's source-based coverage (llvm-cov), or GCC's gcov
# (gcovr), which also covers the host code nvcc compiles with GCC.
if(VM_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        if(VM_ENABLE_CUDA)
            message(FATAL_ERROR "VM_COVERAGE with VM_ENABLE_CUDA needs GCC (gcov), nvcc's host compiler")
        endif()
        add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
        add_link_options(-fprofile-instr-generate -fcoverage-mapping)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # Atomic counters: the host engine's lanes run instrumented code concurrently.
        add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:--coverage>
                            $<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-update=atomic>
                            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=--coverage,-fprofile-update=atomic>)
        add_link_options(--coverage)
    else()
        message(FATAL_ERROR "VM_COVERAGE requires Clang (llvm-cov) or GCC (gcov)")
    endif()
endif()
include(CompilerWarnings)
vm_enable_project_warnings()

find_package(Threads REQUIRED)
include(cmake/hdf5.cmake)
add_subdirectory(src)
if(VM_BUILD_PYTHON)
    add_subdirectory(python/bindings)
endif()
add_subdirectory(src/app)

if(NOT VM_BUILD_PYTHON AND VM_INSTALL_ENABLED)
install(TARGETS vibemaquis
    EXPORT vibemaquisTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    FILE_SET public_headers DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/vibemaquis
)
install(DIRECTORY LICENSES/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/vibemaquis/licenses
)

configure_file(
    cmake/FindLAPACKE.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/FindLAPACKE.cmake
    COPYONLY
)
configure_file(
    cmake/FindMKL.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/FindMKL.cmake
    COPYONLY
)
configure_package_config_file(
    cmake/vibemaquisConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/vibemaquisConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vibemaquis
)
set(VM_PACKAGE_MODULES)
if(NOT BUILD_SHARED_LIBS AND _vm_blas_resolved STREQUAL "mkl")
    list(APPEND VM_PACKAGE_MODULES cmake/FindMKL.cmake)
elseif(NOT BUILD_SHARED_LIBS AND _vm_blas_separate_lapacke)
    list(APPEND VM_PACKAGE_MODULES cmake/FindLAPACKE.cmake)
endif()
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/vibemaquisConfigVersion.cmake
    COMPATIBILITY SameMinorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/vibemaquisConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/vibemaquisConfigVersion.cmake
    ${VM_PACKAGE_MODULES}
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vibemaquis
)
install(EXPORT vibemaquisTargets
    FILE vibemaquisTargets.cmake
    NAMESPACE vibemaquis::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vibemaquis
)
export(TARGETS vibemaquis vibemaquis_blas
    FILE ${CMAKE_CURRENT_BINARY_DIR}/vibemaquisTargets.cmake
    NAMESPACE vibemaquis::
)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

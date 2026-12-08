#include "base/cuda_check.hpp"
#include "base/nccl_check.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace cd = vibemaquis::cuda_detail;
using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::StartsWith;

TEST_CASE("CUDA checks name the failed call and its site, and out of memory names the device and "
          "its memory",
          "[cuda]") {
    REQUIRE_NOTHROW(cd::check(cudaSuccess, "launch"));
    REQUIRE_NOTHROW(cd::check(CUBLAS_STATUS_SUCCESS, "gemm"));
    REQUIRE_THROWS_WITH(
        cd::check(cudaErrorMemoryAllocation, "allocate"),
        StartsWith("allocate on CUDA device ") && ContainsSubstring(": out of GPU memory (free ") &&
            ContainsSubstring("; default pool reserves ") && ContainsSubstring(") at ") &&
            ContainsSubstring("test_cuda_check.cpp:"));
    REQUIRE_THROWS_WITH(cd::check(cudaErrorInvalidValue, "copy"),
                        StartsWith("copy: ") && ContainsSubstring("invalid argument") &&
                            ContainsSubstring(" at ") && ContainsSubstring("test_cuda_check.cpp:"));
    REQUIRE_THROWS_WITH(cd::check(CUBLAS_STATUS_ALLOC_FAILED, "gemm"),
                        ContainsSubstring(": out of GPU memory (free "));
    // Allocations name their request and the pool's high-water marks; pinned ones the host memory.
    REQUIRE_THROWS_WITH(cd::check_allocation(cudaErrorMemoryAllocation, "allocate", 3'000'000'000U),
                        ContainsSubstring(": out of GPU memory requesting 3.000 GB (free ") &&
                            ContainsSubstring(", high-water reserved ") &&
                            ContainsSubstring("test_cuda_check.cpp:"));
    REQUIRE_THROWS_WITH(
        cd::check_pinned(cudaErrorMemoryAllocation, "pin", 2'000'000'000U),
        StartsWith("pin: out of pinned host memory requesting 2.000 GB (resident ") &&
            ContainsSubstring("test_cuda_check.cpp:"));
    // Other cuBLAS failures report the status, its text and the current device's pending error,
    // without waiting for any device.
    REQUIRE_THROWS_WITH(cd::check(CUBLAS_STATUS_INVALID_VALUE, "gemm"),
                        StartsWith("gemm failed with cuBLAS status 7: ") &&
                            ContainsSubstring("(current device ") &&
                            ContainsSubstring("pending error: none) at ") &&
                            ContainsSubstring("test_cuda_check.cpp:"));
}

TEST_CASE("CUDA BLAS sizes stay within int, and the current device is restored", "[cuda]") {
    REQUIRE(cd::narrow(std::size_t{5}, "rows") == 5);
    REQUIRE_THROWS_AS(
        cd::narrow(static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U, "rows"),
        std::length_error);
    int before = -1;
    REQUIRE(cudaGetDevice(&before) == cudaSuccess);
    {
        const cd::CurrentDevice restore;
        REQUIRE(cudaSetDevice(0) == cudaSuccess);
    }
    int after = -1;
    REQUIRE(cudaGetDevice(&after) == cudaSuccess);
    REQUIRE(after == before);
}

TEST_CASE("NCCL checks report NCCL's own error and the call site", "[cuda]") {
    REQUIRE_NOTHROW(vibemaquis::nc(ncclSuccess, "init"));
    ncclUniqueId id{};
    vibemaquis::nc(ncclGetUniqueId(&id), "unique id");
    ncclComm_t comm = nullptr;
    // Rank 5 of a one-rank communicator: NCCL rejects it before touching a device.
    REQUIRE_THROWS_WITH(vibemaquis::nc(ncclCommInitRank(&comm, 1, id, 5), "init"),
                        StartsWith("NCCL init: invalid argument") && ContainsSubstring("rank") &&
                            ContainsSubstring(") at ") &&
                            ContainsSubstring("test_cuda_check.cpp:"));
}

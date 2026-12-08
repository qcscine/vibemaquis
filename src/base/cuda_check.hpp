#pragma once

#include "base/call_site.hpp"
#include "base/host_memory.hpp"
#include "base/timing.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

// Error and range checks of the CUDA backend's and the planners' CUDA runtime and cuBLAS calls.
namespace vibemaquis::cuda_detail {

using Clock = std::chrono::steady_clock;

using vm::base::seconds_since;

// The device's free and total memory and its default pool's reserved and used bytes (now and at
// their high-water marks), so that an allocation failure says whether the memory is in use or only
// held by the pool; `requested` (when known) is the failed request's size.
inline std::string out_of_memory_error(const char* operation, std::size_t requested = 0U) {
    using vm::base::gb;
    int device = -1;
    (void)cudaGetDevice(&device);
    std::string out = std::string(operation) + " on CUDA device " + std::to_string(device) +
                      ": out of GPU memory";
    if (requested != 0U)
        out += " requesting " + gb(requested);
    std::size_t free = 0U, total = 0U;
    if (cudaMemGetInfo(&free, &total) == cudaSuccess)
        out += " (free " + gb(free) + " of " + gb(total);
    cudaMemPool_t pool = nullptr;
    std::uint64_t reserved = 0U, used = 0U, reserved_high = 0U, used_high = 0U;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) ==
            cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved_high) ==
            cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_high) == cudaSuccess)
        out += "; default pool reserves " + gb(reserved) + ", uses " + gb(used) +
               ", high-water reserved " + gb(reserved_high) + ", used " + gb(used_high);
    if (total != 0U)
        out += ")";
    (void)cudaGetLastError(); // the queries' own errors are not the caller's
    return out;
}

inline void check(cudaError_t status, const char* operation,
                  const std::source_location& where = std::source_location::current()) {
    if (status == cudaErrorMemoryAllocation)
        throw std::runtime_error(out_of_memory_error(operation) + vm::base::call_site(where));
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status) +
                                 vm::base::call_site(where));
}

// `bytes` from the current device's default pool on `stream`. The pool keeps freed blocks (see
// gpu_node.hpp), so when that fails the stream's work is waited for, the pool's unused memory is
// returned to the device and the request is made once more. Only `stream` is waited for: another
// stream may be in a collective with a peer GPU that this thread's caller holds up. A capturing
// stream cannot be waited for, so its failure stands.
inline cudaError_t pool_allocate(void** p, std::size_t bytes, cudaStream_t stream) {
    const auto status = cudaMallocAsync(p, bytes, stream);
    if (status != cudaErrorMemoryAllocation)
        return status;
    (void)cudaGetLastError();
    int device = -1;
    cudaMemPool_t pool = nullptr;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone || cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess ||
        cudaMemPoolTrimTo(pool, 0U) != cudaSuccess)
        return status;
    return cudaMallocAsync(p, bytes, stream);
}

// A device allocation of `bytes`: a failure names its size.
inline void check_allocation(cudaError_t status, const char* operation, std::size_t bytes,
                             const std::source_location& where = std::source_location::current()) {
    if (status == cudaErrorMemoryAllocation)
        throw std::runtime_error(out_of_memory_error(operation, bytes) +
                                 vm::base::call_site(where));
    check(status, operation, where);
}

// A pinned host allocation of `bytes`: a failure names its size and the host's memory.
inline void check_pinned(cudaError_t status, const char* operation, std::size_t bytes,
                         const std::source_location& where = std::source_location::current()) {
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string(operation) +
                                 ": out of pinned host memory requesting " + vm::base::gb(bytes) +
                                 " (" + vm::base::host_memory() + ")" + vm::base::call_site(where));
    }
    check(status, operation, where);
}

// Restores the calling thread's current device when it goes out of scope.
class CurrentDevice {
public:
    CurrentDevice() { (void)cudaGetDevice(&device_); }
    CurrentDevice(const CurrentDevice&) = delete;
    CurrentDevice& operator=(const CurrentDevice&) = delete;
    ~CurrentDevice() { (void)cudaSetDevice(device_); }

private:
    int device_ = 0;
};

// After a failed library call: the calling thread's device and its pending error. It waits for
// no device: a peer may be blocked in a collective with this one, and the caller must reach its
// failure handling first.
inline std::string device_errors() {
    int current = -1;
    (void)cudaGetDevice(&current);
    const auto pending = cudaGetLastError();
    return "current device " + std::to_string(current) + "; pending error: " +
           (pending == cudaSuccess ? std::string("none") : cudaGetErrorString(pending));
}

inline void check(cublasStatus_t status, const char* operation,
                  const std::source_location& where = std::source_location::current()) {
    if (status == CUBLAS_STATUS_ALLOC_FAILED)
        throw std::runtime_error(out_of_memory_error(operation) + vm::base::call_site(where));
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)) + ": " +
                                 cublasGetStatusString(status) + " (" + device_errors() + ")" +
                                 vm::base::call_site(where));
}

inline int narrow(std::size_t value, const char* what) {
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(std::string(what) + " exceeds the BLAS integer range");
    return static_cast<int>(value);
}

} // namespace vibemaquis::cuda_detail

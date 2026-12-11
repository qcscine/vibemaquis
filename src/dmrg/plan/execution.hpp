#pragma once

#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cpp/execution_policy.h>

#if defined(__CUDACC__)
#include "base/cuda_check.hpp"

#include <cuda_runtime.h>
#define VM_PLAN_FN __host__ __device__
#else
#define VM_PLAN_FN
#endif

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Where the planners run. Each planner is written once against Thrust: an execution carries the
// Thrust policy (a CUDA stream, or the host) and the few memory operations its passes need;
// VM_PLAN_FN marks functions that run on either side; the atomics and round-to-nearest arithmetic
// below pick the device intrinsic or the host operation. Pointers a planner returns live where it
// ran.
namespace vibemaquis::plan {

using Word = std::uint64_t;
using Index = std::int64_t;
constexpr double flops_per_multiply_add = 2.0; // numeric-literal: flop count

#if defined(__CUDACC__)
// On a CUDA stream: device memory, stream-ordered; reads synchronize the stream.
struct DeviceExecution {
    cudaStream_t stream = nullptr;
    [[nodiscard]] auto policy() const { return thrust::cuda::par_nosync.on(stream); }
    void zero(void* to, Index bytes) const {
        if (bytes > 0)
            cuda_detail::check(cudaMemsetAsync(to, 0, static_cast<std::size_t>(bytes), stream),
                               "zero");
    }
    void copy(void* to, const void* from, Index bytes) const {
        if (bytes > 0)
            cuda_detail::check(cudaMemcpyAsync(to, from, static_cast<std::size_t>(bytes),
                                               cudaMemcpyDefault, stream),
                               "copy");
    }
    template <class T>
    [[nodiscard]] std::vector<T> read(const T* from, Index count) const {
        std::vector<T> out(count > 0 ? static_cast<std::size_t>(count) : 0U);
        copy(out.data(), from, count * static_cast<Index>(sizeof(T)));
        sync();
        return out;
    }
    template <class T>
    [[nodiscard]] T read(const T* from) const {
        return read(from, 1).front();
    }
    void sync() const { cuda_detail::check(cudaStreamSynchronize(stream), "synchronize"); }
};
#endif

// On the host: host memory, in program order.
struct HostExecution {
    [[nodiscard]] auto policy() const { return thrust::cpp::par; }
    void zero(void* to, Index bytes) const {
        if (bytes > 0)
            std::memset(to, 0, static_cast<std::size_t>(bytes));
    }
    void copy(void* to, const void* from, Index bytes) const {
        if (bytes > 0)
            std::memmove(to, from, static_cast<std::size_t>(bytes));
    }
    template <class T>
    [[nodiscard]] std::vector<T> read(const T* from, Index count) const {
        return count > 0 ? std::vector<T>(from, from + count) : std::vector<T>{};
    }
    template <class T>
    [[nodiscard]] T read(const T* from) const {
        return *from;
    }
    void sync() const {}
};

// Host memory for host planners: blocks kept until the arena goes.
struct HostArena {
    std::vector<std::unique_ptr<Word[]>> blocks;
    std::size_t bytes = 0U; // as the device arena counts them
    template <class T>
    T* get(Index count) {
        const auto b = static_cast<std::size_t>(count > 0 ? count : 1) * sizeof(T);
        bytes += b;
        blocks.push_back(
            std::make_unique_for_overwrite<Word[]>((b + sizeof(Word) - 1U) / sizeof(Word)));
        return reinterpret_cast<T*>(blocks.back().get());
    }
};

// f(i) for i in [0, count), where the execution runs.
template <class Execution, class F>
void each(const Execution& execution, Index count, F f) {
    if (count > 0)
        thrust::for_each(execution.policy(), thrust::counting_iterator<Index>(0),
                         thrust::counting_iterator<Index>(count), f);
}

// Accumulation into shared words (the host passes run in order under thrust::cpp).
VM_PLAN_FN inline void atomic_add(double* to, double value) {
#if defined(__CUDA_ARCH__)
    atomicAdd(to, value);
#else
    *to += value;
#endif
}
VM_PLAN_FN inline void atomic_add(Word* to, Word value) {
#if defined(__CUDA_ARCH__)
    atomicAdd(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(value));
#else
    *to += value;
#endif
}
VM_PLAN_FN inline void atomic_or(Word* to, Word value) {
#if defined(__CUDA_ARCH__)
    atomicOr(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(value));
#else
    *to |= value;
#endif
}
VM_PLAN_FN inline void atomic_max(Word* to, Word value) {
#if defined(__CUDA_ARCH__)
    atomicMax(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(value));
#else
    if (value > *to)
        *to = value;
#endif
}
VM_PLAN_FN inline void atomic_min(Word* to, Word value) {
#if defined(__CUDA_ARCH__)
    atomicMin(reinterpret_cast<unsigned long long*>(to), static_cast<unsigned long long>(value));
#else
    if (value < *to)
        *to = value;
#endif
}
// Round-to-nearest products and sums, never contracted into a fused multiply-add: the planners'
// structural arithmetic matches the host compiler bit for bit.
VM_PLAN_FN inline double product(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    volatile double result = a * b;
    return result;
#endif
}
VM_PLAN_FN inline double sum(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    volatile double result = a + b;
    return result;
#endif
}

VM_PLAN_FN inline double as_double(Word bits) {
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}
VM_PLAN_FN inline Word as_word(double value) {
    Word bits = 0U;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

} // namespace vibemaquis::plan

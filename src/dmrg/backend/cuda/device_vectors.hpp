#pragma once

#include "base/text.hpp"
#include "execution/communicator.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <string>

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// Every Davidson vector leases one row segment per owner from the configured solve arena.
namespace vibemaquis::cuda_detail {

// Terms one combination pass takes by value.
inline constexpr std::size_t combine_terms = 16U;

// Device and pinned host memory for DeviceOps::dots' results, for up to `capacity` vectors.
struct DotWorkspace {
    double* results = nullptr;      // device, capacity
    double* host_results = nullptr; // pinned
    std::size_t capacity = 0U;
};

// One contiguous row segment; all operations run on the device owning its data.
struct LocalVectorOps {
    int device = 0;
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    std::size_t offset = 0U, size = 0U;
    double* diagonal = nullptr;
    DotWorkspace dots;
};

class VectorPool;

struct DeviceVector {
    DeviceVector() = default;
    DeviceVector(std::span<double* const> segments, std::size_t size)
        : size(size), parts(segments.begin(), segments.end()) {}
    DeviceVector(const DeviceVector&) = delete;
    DeviceVector& operator=(const DeviceVector&) = delete;
    DeviceVector(DeviceVector&& other) noexcept
        : size(std::exchange(other.size, 0U)), pool(std::exchange(other.pool, nullptr)),
          slot(other.slot), parts(std::move(other.parts)) {}
    DeviceVector& operator=(DeviceVector&& other) noexcept;
    ~DeviceVector() { release(); }
    void release() noexcept;

    std::size_t size = 0U;
    VectorPool* pool = nullptr;
    std::size_t slot = 0U;
    std::vector<double*> parts;
};

class VectorPool {
public:
    VectorPool(std::span<double* const> storage, std::size_t vector_size, std::size_t shards = 1U)
        : storage_(storage), vector_size_(vector_size), shards_(shards),
          in_use_(storage.size() / shards, false) {}

    DeviceVector lease() {
        const auto found = std::find(in_use_.begin(), in_use_.end(), false);
        if (found == in_use_.end())
            throw std::runtime_error("batched engine Davidson vector pool exhausted: all " +
                                     vm::base::text(in_use_.size()) + " vectors of " +
                                     vm::base::text(vector_size_) + " elements are leased");
        *found = true;
        const auto slot = static_cast<std::size_t>(found - in_use_.begin());
        DeviceVector vector(storage_.subspan(slot * shards_, shards_), vector_size_);
        vector.pool = this;
        vector.slot = slot;
        return vector;
    }
    void release(std::size_t slot) noexcept { in_use_[slot] = false; }

private:
    std::span<double* const> storage_;
    std::size_t vector_size_;
    std::size_t shards_;
    std::vector<bool> in_use_;
};

inline void DeviceVector::release() noexcept {
    if (pool != nullptr)
        pool->release(slot);
    pool = nullptr;
    size = 0U;
    parts.clear();
}

inline DeviceVector& DeviceVector::operator=(DeviceVector&& other) noexcept {
    if (this != &other) {
        release();
        size = std::exchange(other.size, 0U);
        pool = std::exchange(other.pool, nullptr);
        slot = other.slot;
        parts = std::move(other.parts);
    }
    return *this;
}

class DeviceOps {
public:
    // `across`: the ranks holding the other rows (distributed), whose dots are summed in.
    DeviceOps(VectorPool& pool, std::span<const LocalVectorOps> local,
              vm::execution::Communicator* across = nullptr)
        : pool_(&pool), local_(local), across_(across) {}

    // Every inner product of `vectors` with `x`, with one host synchronization.
    void dots(std::span<const DeviceVector* const> vectors, const DeviceVector& x,
              std::span<double> out) const;
    [[nodiscard]] DeviceVector clone(const DeviceVector& source) const;
    [[nodiscard]] DeviceVector zero_like(const DeviceVector& source) const;
    [[nodiscard]] double dot(const DeviceVector& left, const DeviceVector& right) const;
    void scale(double alpha, DeviceVector& vector) const;
    void axpy(double alpha, const DeviceVector& x, DeviceVector& y) const;
    // y += sum_i coefficients[i] xs[i], the terms in order (as successive axpys), in one pass
    // over y per device for up to combine_terms terms.
    void combine(std::span<const double> coefficients, std::span<const DeviceVector* const> xs,
                 DeviceVector& y) const;
    [[nodiscard]] std::size_t storage_bytes(const DeviceVector& vector) const noexcept {
        return vector.size * sizeof(double);
    }
    [[nodiscard]] std::size_t scalar_size(const DeviceVector& vector) const noexcept {
        return vector.size;
    }
    [[nodiscard]] bool same_layout(const DeviceVector& left,
                                   const DeviceVector& right) const noexcept {
        return left.size == right.size;
    }
    [[nodiscard]] DeviceVector jacobi_correction(const DeviceVector& residual,
                                                 const DeviceVector& diagonal, double theta,
                                                 double absolute_floor,
                                                 double relative_floor) const;

private:
    VectorPool* pool_;
    std::span<const LocalVectorOps> local_;
    vm::execution::Communicator* across_;
};

} // namespace vibemaquis::cuda_detail

#include "base/text.hpp"
#include "dmrg/backend/cuda/device_vectors.hpp"
#include "solver/jacobi_denominator.hpp"

#include "base/cuda_check.hpp"
#include "dmrg/runtime/timeline.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <string>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

namespace vibemaquis::cuda_detail {
namespace {

// The Jacobi correction of one element.
struct Jacobi {
    double theta, absolute_floor, relative_floor;
    __host__ __device__ double operator()(double residual, double diagonal) const {
        return residual /
               solver::jacobi_denominator(theta, diagonal, absolute_floor, relative_floor);
    }
};
// y[i] += c_t x_t[i] for t in order, each a fused multiply-add as an axpy's.
struct Combine {
    const double* x[combine_terms];
    double c[combine_terms];
    unsigned count;
    double* y;
    __host__ __device__ void operator()(std::size_t i) const {
        double value = y[i];
        for (unsigned t = 0U; t < count; ++t)
            value = fma(c[t], x[t][i], value);
        y[i] = value;
    }
};

} // namespace

void DeviceOps::dots(std::span<const DeviceVector* const> vectors, const DeviceVector& x,
                     std::span<double> out) const {

    const CurrentDevice restore;
    const auto count = vectors.size();
    if (count == 0U)
        return;
    if (count > local_.front().dots.capacity) {
        for (std::size_t index = 0U; index < count; ++index)
            out[index] = dot(*vectors[index], x);
        return;
    }
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local dot device");
        const auto& work = part.dots;
        // The results stay on the device until one download: no synchronization per product.
        cuda_detail::check(cublasSetPointerMode(part.handle, CUBLAS_POINTER_MODE_DEVICE),
                           "device dot results");
        for (std::size_t i = 0U; i < count; ++i)
            cuda_detail::check(cublasDdot(part.handle, narrow(part.size, "local vector size"),
                                          vectors[i]->parts[d], 1, x.parts[d], 1, work.results + i),
                               "local dot");
        cuda_detail::check(cublasSetPointerMode(part.handle, CUBLAS_POINTER_MODE_HOST),
                           "host scalars");
        cuda_detail::check(cudaMemcpyAsync(work.host_results, work.results, count * sizeof(double),
                                           cudaMemcpyDeviceToHost, part.stream),
                           "download local dots");
    }
    std::fill(out.begin(), out.end(), 0.0);
    for (const auto& part : local_) {
        cuda_detail::check(cudaSetDevice(part.device), "select local dot completion device");
        cuda_detail::check(cudaStreamSynchronize(part.stream), "complete local dots");
        for (std::size_t i = 0U; i < count; ++i)
            out[i] += part.dots.host_results[i];
    }
    if (across_ != nullptr) {
        const dmrg_detail::Timeline::Scope timed(dmrg_detail::Segment::solve_sum);
        across_->sum(out.first(count));
    }
}

DeviceVector DeviceOps::clone(const DeviceVector& source) const {
    auto result = pool_->lease();

    const CurrentDevice restore;
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local clone device");
        cuda_detail::check(cudaMemcpyAsync(result.parts[d], source.parts[d],
                                           part.size * sizeof(double), cudaMemcpyDeviceToDevice,
                                           part.stream),
                           "clone local vector");
    }
    return result;
}

DeviceVector DeviceOps::zero_like(const DeviceVector&) const {
    auto result = pool_->lease();

    const CurrentDevice restore;
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local zero device");
        cuda_detail::check(
            cudaMemsetAsync(result.parts[d], 0, part.size * sizeof(double), part.stream),
            "zero local vector");
    }
    return result;
}

double DeviceOps::dot(const DeviceVector& left, const DeviceVector& right) const {

    const CurrentDevice restore;
    const std::array<const DeviceVector*, 1U> vectors{&left};
    std::array<double, 1U> result{};
    dots(vectors, right, result);
    return result.front();
}

void DeviceOps::scale(double alpha, DeviceVector& vector) const {

    const CurrentDevice restore;
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local scale device");
        cuda_detail::check(cublasDscal(part.handle, narrow(part.size, "local vector size"), &alpha,
                                       vector.parts[d], 1),
                           "scale local vector");
    }
    return;
}

void DeviceOps::axpy(double alpha, const DeviceVector& x, DeviceVector& y) const {

    const CurrentDevice restore;
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local axpy device");
        cuda_detail::check(cublasDaxpy(part.handle, narrow(part.size, "local vector size"), &alpha,
                                       x.parts[d], 1, y.parts[d], 1),
                           "update local vector");
    }
    return;
}

void DeviceOps::combine(std::span<const double> coefficients,
                        std::span<const DeviceVector* const> xs, DeviceVector& y) const {
    if (coefficients.size() != xs.size())
        throw std::invalid_argument(
            "vector combination terms differ: " + vm::base::text(coefficients.size()) +
            " coefficients for " + vm::base::text(xs.size()) + " vectors");
    const CurrentDevice restore;
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local combine device");
        for (std::size_t first = 0U; first < xs.size() && part.size != 0U; first += combine_terms) {
            Combine terms{};
            terms.count = static_cast<unsigned>(std::min(combine_terms, xs.size() - first));
            for (unsigned t = 0U; t < terms.count; ++t) {
                terms.x[t] = xs[first + t]->parts[d];
                terms.c[t] = coefficients[first + t];
            }
            terms.y = y.parts[d];
            thrust::for_each_n(thrust::cuda::par_nosync.on(part.stream),
                               thrust::counting_iterator<std::size_t>(0U), part.size, terms);
        }
    }
}

DeviceVector DeviceOps::jacobi_correction(const DeviceVector& residual,
                                          const DeviceVector& diagonal, double theta,
                                          double absolute_floor, double relative_floor) const {
    auto result = pool_->lease();
    const CurrentDevice restore;
    for (std::size_t d = 0U; d < local_.size(); ++d) {
        const auto& part = local_[d];
        cuda_detail::check(cudaSetDevice(part.device), "select local preconditioner device");
        if (part.size != 0U) // a rank's segment is empty when the vector has fewer rows than ranks
            thrust::transform(thrust::cuda::par_nosync.on(part.stream), residual.parts[d],
                              residual.parts[d] + part.size, diagonal.parts[d], result.parts[d],
                              Jacobi{theta, absolute_floor, relative_floor});
    }
    return result;
}

} // namespace vibemaquis::cuda_detail

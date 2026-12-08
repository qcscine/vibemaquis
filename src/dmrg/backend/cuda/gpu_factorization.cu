#include "base/text.hpp"
#include "dmrg/backend/cuda/gpu_factorization.hpp"

#include "base/call_site.hpp"
#include "base/cuda_check.hpp"

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

using cuda_detail::check;
void check(cusolverStatus_t status, const char* operation,
           const std::source_location& where = std::source_location::current()) {
    if (status == CUSOLVER_STATUS_ALLOC_FAILED)
        throw std::runtime_error(cuda_detail::out_of_memory_error(operation) +
                                 vm::base::call_site(where));
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuSOLVER status " +
                                 std::to_string(static_cast<int>(status)) +
                                 vm::base::call_site(where));
}

// Stream-ordered device buffers of one factorization; the stream is complete when they go, on
// every exit (host buffers declared before them outlive the copies that read or fill them).
class Buffers {
public:
    explicit Buffers(cudaStream_t stream) : stream_(stream) {}
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    ~Buffers() {
        for (void* p : blocks_)
            (void)cudaFreeAsync(p, stream_);
        (void)cudaStreamSynchronize(stream_);
    }
    template <class T>
    T* get(std::size_t count, const std::source_location& where = std::source_location::current()) {
        void* p = nullptr;
        const auto bytes = std::max<std::size_t>(count, 1U) * sizeof(T);
        cuda_detail::check_allocation(cuda_detail::pool_allocate(&p, bytes, stream_),
                                      "allocate factorization buffer", bytes, where);
        blocks_.push_back(p);
        return static_cast<T*>(p);
    }

private:
    cudaStream_t stream_;
    std::vector<void*> blocks_;
};

} // namespace

struct GpuFactorization::Impl {
    int device = 0;
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t handle = nullptr;
    gesvdjInfo_t params = nullptr;
    void destroy() noexcept {
        if (stream != nullptr)
            (void)cudaStreamSynchronize(stream);
        if (params != nullptr)
            (void)cusolverDnDestroyGesvdjInfo(params);
        if (handle != nullptr)
            (void)cusolverDnDestroy(handle);
        if (stream != nullptr)
            (void)cudaStreamDestroy(stream);
    }
};

GpuFactorization::GpuFactorization(int device) : impl_(std::make_unique<Impl>()) {
    auto& m = *impl_;
    m.device = device;
    // Each handle is recorded as soon as it exists, so a failure part-way releases them all.
    try {
        const cuda_detail::CurrentDevice restore;
        check(cudaSetDevice(device), "select device for factorizations");
        check(cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking),
              "create factorization stream");
        check(cusolverDnCreate(&m.handle), "create cuSOLVER handle");
        check(cusolverDnSetStream(m.handle, m.stream), "bind cuSOLVER stream");
        check(cusolverDnCreateGesvdjInfo(&m.params), "create cuSOLVER Jacobi parameters");
        check(cusolverDnXgesvdjSetSortEig(m.params, 1), "sort cuSOLVER singular values");
    } catch (...) {
        m.destroy();
        throw;
    }
}

GpuFactorization::~GpuFactorization() {
    impl_->destroy();
}

DenseSvd GpuFactorization::svd(const DenseMatrix<double>& input) const {
    const auto rows = input.rows(), cols = input.cols();
    const auto rank = std::min(rows, cols);
    if (!accepts(rows, cols))
        return dense_svd(input);
    const auto& m = *impl_;
    const cuda_detail::CurrentDevice restore;
    check(cudaSetDevice(m.device), "select device for split SVD");
    const auto r = static_cast<int>(rows), c = static_cast<int>(cols);
    int lwork = 0;
    check(cusolverDnDgesvdj_bufferSize(m.handle, CUSOLVER_EIG_MODE_VECTOR, 1, r, c, nullptr, r,
                                       nullptr, nullptr, r, nullptr, c, &lwork, m.params),
          "query cuSOLVER SVD workspace");
    DenseSvd result{DenseMatrix<double>(rows, rank), std::vector<double>(rank),
                    DenseMatrix<double>(rank, cols)};
    DenseMatrix<double> v(cols, rank);
    int info = 0;
    Buffers buffers(m.stream);
    auto* a = buffers.get<double>(rows * cols);
    auto* s = buffers.get<double>(rank);
    auto* u = buffers.get<double>(rows * rank);
    auto* v_device = buffers.get<double>(cols * rank);
    auto* info_device = buffers.get<int>(1U);
    auto* work = buffers.get<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    check(cudaMemcpyAsync(a, input.data(), input.size() * sizeof(double), cudaMemcpyHostToDevice,
                          m.stream),
          "upload split SVD block");
    check(cusolverDnDgesvdj(m.handle, CUSOLVER_EIG_MODE_VECTOR, 1, r, c, a, r, s, u, r, v_device, c,
                            work, lwork, info_device, m.params),
          "run cuSOLVER Jacobi SVD");
    check(cudaMemcpyAsync(&info, info_device, sizeof(int), cudaMemcpyDeviceToHost, m.stream),
          "download split SVD status");
    check(cudaMemcpyAsync(result.singular.data(), s, rank * sizeof(double), cudaMemcpyDeviceToHost,
                          m.stream),
          "download split singular values");
    check(cudaMemcpyAsync(result.u.data(), u, rows * rank * sizeof(double), cudaMemcpyDeviceToHost,
                          m.stream),
          "download split left vectors");
    check(cudaMemcpyAsync(v.data(), v_device, cols * rank * sizeof(double), cudaMemcpyDeviceToHost,
                          m.stream),
          "download split right vectors");
    check(cudaStreamSynchronize(m.stream), "complete split SVD");
    if (info < 0)
        throw std::runtime_error("cuSOLVER Jacobi SVD rejected argument " + vm::base::text(-info) +
                                 " for a " + vm::base::text(rows) + "x" + vm::base::text(cols) +
                                 " matrix");
    if (info > 0)
        return dense_svd(input); // Jacobi sweeps did not converge
    for (std::size_t column = 0U; column < cols; ++column)
        for (std::size_t k = 0U; k < rank; ++k)
            result.vt(k, column) = v(column, k);
    normalize_svd_signs(result);
    return result;
}

DenseEigen GpuFactorization::eigen(DenseMatrix<double> input) const {
    if (input.rows() != input.cols() || input.rows() == 0U)
        throw std::invalid_argument("symmetric eigensolve requires a nonempty square matrix: got " +
                                    vm::base::text(input.rows()) + "x" +
                                    vm::base::text(input.cols()));
    if (!accepts(input.rows(), input.cols()))
        return dense_eigen(std::move(input));
    const auto& m = *impl_;
    const cuda_detail::CurrentDevice restore;
    check(cudaSetDevice(m.device), "select device for density eigensolve");
    const int n = static_cast<int>(input.rows());
    int lwork = 0, info = 0;
    check(cusolverDnDsyevd_bufferSize(m.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n,
                                      nullptr, n, nullptr, &lwork),
          "query cuSOLVER symmetric eigen workspace");
    Buffers buffers(m.stream);
    auto* a = buffers.get<double>(input.size());
    auto* w = buffers.get<double>(input.rows());
    auto* status = buffers.get<int>(1U);
    auto* work = buffers.get<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    std::vector<double> values(input.rows());
    check(cudaMemcpyAsync(a, input.data(), input.size() * sizeof(double), cudaMemcpyHostToDevice,
                          m.stream),
          "upload density");
    check(cusolverDnDsyevd(m.handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, a, n, w,
                           work, lwork, status),
          "diagonalize density");
    check(cudaMemcpyAsync(input.data(), a, input.size() * sizeof(double), cudaMemcpyDeviceToHost,
                          m.stream),
          "download density eigenvectors");
    check(cudaMemcpyAsync(values.data(), w, values.size() * sizeof(double), cudaMemcpyDeviceToHost,
                          m.stream),
          "download density eigenvalues");
    check(cudaMemcpyAsync(&info, status, sizeof(int), cudaMemcpyDeviceToHost, m.stream),
          "download density eigen status");
    check(cudaStreamSynchronize(m.stream), "complete density eigensolve");
    if (info != 0)
        throw std::runtime_error("cuSOLVER symmetric eigensolve failed: " + vm::base::text(info) +
                                 " for a " + vm::base::text(input.rows()) + "x" +
                                 vm::base::text(input.cols()) + " matrix");
    return {std::move(input), std::move(values)};
}

DenseQr GpuFactorization::qr(DenseMatrix<double> input) const {
    const auto rows = input.rows(), cols = input.cols();
    const auto rank = std::min(rows, cols);
    if (!accepts(rows, cols))
        return dense_qr(std::move(input));
    const auto& m = *impl_;
    const cuda_detail::CurrentDevice restore;
    check(cudaSetDevice(m.device), "select device for gauge QR");
    const auto r = static_cast<int>(rows), c = static_cast<int>(cols), k = static_cast<int>(rank);
    int work_qr = 0, work_q = 0;
    check(cusolverDnDgeqrf_bufferSize(m.handle, r, c, nullptr, r, &work_qr),
          "query cuSOLVER QR workspace");
    check(cusolverDnDorgqr_bufferSize(m.handle, r, k, k, nullptr, r, nullptr, &work_q),
          "query cuSOLVER Q workspace");
    const int lwork = std::max({work_qr, work_q, 1});
    DenseQr result{DenseMatrix<double>(rows, rank), DenseMatrix<double>(rank, cols)};
    std::array<int, 2U> info{};
    Buffers buffers(m.stream);
    auto* a = buffers.get<double>(rows * cols);
    auto* tau = buffers.get<double>(rank);
    auto* info_device = buffers.get<int>(2U);
    auto* work = buffers.get<double>(static_cast<std::size_t>(lwork));
    check(cudaMemcpyAsync(a, input.data(), input.size() * sizeof(double), cudaMemcpyHostToDevice,
                          m.stream),
          "upload gauge QR block");
    check(cusolverDnDgeqrf(m.handle, r, c, a, r, tau, work, lwork, info_device), "run cuSOLVER QR");
    // R is the upper triangle of the first `rank` rows.
    check(cudaMemcpy2DAsync(result.r.data(), rank * sizeof(double), a, rows * sizeof(double),
                            rank * sizeof(double), cols, cudaMemcpyDeviceToHost, m.stream),
          "download gauge R");
    check(cusolverDnDorgqr(m.handle, r, k, k, a, r, tau, work, lwork, info_device + 1),
          "form cuSOLVER Q");
    check(cudaMemcpyAsync(result.q.data(), a, rows * rank * sizeof(double), cudaMemcpyDeviceToHost,
                          m.stream),
          "download gauge Q");
    check(cudaMemcpyAsync(info.data(), info_device, 2U * sizeof(int), cudaMemcpyDeviceToHost,
                          m.stream),
          "download gauge QR status");
    check(cudaStreamSynchronize(m.stream), "complete gauge QR");
    if (info[0] != 0)
        throw std::runtime_error("cuSOLVER QR rejected argument " + vm::base::text(-info[0]) +
                                 " for a " + vm::base::text(rows) + "x" + vm::base::text(cols) +
                                 " matrix");
    if (info[1] != 0)
        throw std::runtime_error("cuSOLVER Q formation rejected argument " +
                                 vm::base::text(-info[1]) + " for a " + vm::base::text(rows) + "x" +
                                 vm::base::text(cols) + " matrix");
    for (std::size_t column = 0U; column < cols; ++column)
        for (std::size_t row = column + 1U; row < rank; ++row)
            result.r(row, column) = 0.0;
    return result;
}

} // namespace vibemaquis

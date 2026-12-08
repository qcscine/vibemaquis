#include "base/call_site.hpp"
#include "base/checked_arithmetic.hpp"
#include "base/text.hpp"
#include "linalg/blas_threads.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
using lapack_int = __LAPACK_int;
#elif defined(VM_BLAS_USE_MKL_HEADERS)
#include <mkl.h>
#else
#include <lapack.h>
#include <lapacke.h>
#endif
#if defined(VM_BLAS_USE_OPENBLAS)
#include <dlfcn.h>

extern "C" {
// Some CBLAS providers omit these thread-control declarations.
// NOLINTBEGIN(readability-redundant-declaration)
void openblas_set_num_threads(int num_threads);
int openblas_get_num_threads(void);
int openblas_get_parallel(void);
// NOLINTEND(readability-redundant-declaration)
}
#endif

namespace vm::linalg {
namespace {

std::atomic<std::uint64_t> qr_retries{0U};

void check_lapack(lapack_int info, const std::string& message,
                  const std::source_location& where = std::source_location::current()) {
    if (info == 0)
        return;
    const auto report =
        message + " (info " + std::to_string(info) + ")" + vm::base::call_site(where);
#if !defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    if (info == LAPACK_WORK_MEMORY_ERROR || info == LAPACK_TRANSPOSE_MEMORY_ERROR)
        throw std::runtime_error(report);
#endif
    if (info > 0)
        throw std::runtime_error(report);
    throw std::invalid_argument(report);
}

std::string describe(MatrixView<double> m) {
    return vm::base::text(m.rows()) + "x" + vm::base::text(m.cols()) + " (strides " +
           vm::base::text(m.row_stride()) + ", " + vm::base::text(m.col_stride()) + ")";
}

void validate_matrix(MatrixView<double> matrix) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
    if (matrix.rows() > maximum || matrix.cols() > maximum || matrix.col_stride() > maximum)
        throw std::invalid_argument("linalg operand exceeds LAPACK integer range: matrix " +
                                    describe(matrix) + ", limit " + vm::base::text(maximum));
    if (!matrix.empty() && matrix.data() == nullptr)
        throw std::invalid_argument("linalg operand has null storage: matrix " + describe(matrix));
    if (matrix.row_stride() != 1U || matrix.col_stride() < std::max<std::size_t>(1U, matrix.rows()))
        throw std::invalid_argument("linalg operand has unsupported layout: matrix " +
                                    describe(matrix));
}

template <class T>
void validate_vector(VectorView<T> vector) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
    if (vector.size() > maximum)
        throw std::invalid_argument("linalg operand exceeds LAPACK integer range: vector size " +
                                    vm::base::text(vector.size()) + ", limit " +
                                    vm::base::text(maximum));
    if (!vector.empty() && vector.data() == nullptr)
        throw std::invalid_argument("linalg operand has null storage: vector size " +
                                    vm::base::text(vector.size()));
    if (vector.stride() != 1U)
        throw std::invalid_argument("linalg operand has unsupported layout: vector stride " +
                                    vm::base::text(vector.stride()) + ", expected 1");
}

#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
template <typename Value>
[[nodiscard]] std::unique_ptr<Value[]> allocate_workspace(std::size_t count) {
    try {
        return std::unique_ptr<Value[]>(new Value[count]);
    } catch (const std::bad_alloc&) {
        throw std::runtime_error(
            "linalg LAPACK workspace allocation failed: " + vm::base::text(count) + " elements");
    }
}

[[nodiscard]] std::unique_ptr<double[]> allocate_workspace(double requested, lapack_int& count) {
    if (!std::isfinite(requested) || requested < 1.0 ||
        requested > static_cast<double>(std::numeric_limits<lapack_int>::max()))
        throw std::runtime_error("linalg LAPACK workspace allocation failed: requested size " +
                                 vm::base::text(requested));
    const auto size = static_cast<std::size_t>(std::ceil(requested));
    count = static_cast<lapack_int>(size);
    return allocate_workspace<double>(size);
}

void accelerate_dsyev(MatrixView<double> matrix, VectorView<double> eigenvalues) {
    const auto n = static_cast<lapack_int>(matrix.rows());
    const auto workspace_size = std::max<std::size_t>(1U, 3U * matrix.rows() - 1U);
    if (workspace_size > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()))
        throw std::runtime_error("linalg LAPACK workspace allocation failed: dsyev workspace " +
                                 vm::base::text(workspace_size) + " elements for " +
                                 describe(matrix));
    auto workspace = allocate_workspace<double>(workspace_size);
    const auto leading_dimension = static_cast<lapack_int>(matrix.col_stride());
    const auto lwork = static_cast<lapack_int>(workspace_size);
    lapack_int info = 0;
    char vectors = 'V';
    char upper = 'U';
    dsyev_(&vectors, &upper, &n, matrix.data(), &leading_dimension, eigenvalues.data(),
           workspace.get(), &lwork, &info);
    check_lapack(info, "vibemaquis LAPACKE_dsyev failed");
}

void accelerate_dgeqrf(MatrixView<double> matrix, VectorView<double> tau) {
    const auto rows = static_cast<lapack_int>(matrix.rows());
    const auto columns = static_cast<lapack_int>(matrix.cols());
    const auto leading_dimension = static_cast<lapack_int>(matrix.col_stride());
    lapack_int lwork = -1;
    lapack_int info = 0;
    double query = 0.0;
    dgeqrf_(&rows, &columns, matrix.data(), &leading_dimension, tau.data(), &query, &lwork, &info);
    check_lapack(info, "vibemaquis LAPACKE_dgeqrf failed");
    auto workspace = allocate_workspace(query, lwork);
    dgeqrf_(&rows, &columns, matrix.data(), &leading_dimension, tau.data(), workspace.get(), &lwork,
            &info);
    check_lapack(info, "vibemaquis LAPACKE_dgeqrf failed");
}

void accelerate_dorgqr(MatrixView<double> matrix, VectorView<const double> tau) {
    const auto rows = static_cast<lapack_int>(matrix.rows());
    const auto columns = static_cast<lapack_int>(std::min(matrix.rows(), matrix.cols()));
    const auto leading_dimension = static_cast<lapack_int>(matrix.col_stride());
    lapack_int lwork = -1;
    lapack_int info = 0;
    double query = 0.0;
    dorgqr_(&rows, &columns, &columns, matrix.data(), &leading_dimension, tau.data(), &query,
            &lwork, &info);
    check_lapack(info, "vibemaquis LAPACKE_dorgqr failed");
    auto workspace = allocate_workspace(query, lwork);
    dorgqr_(&rows, &columns, &columns, matrix.data(), &leading_dimension, tau.data(),
            workspace.get(), &lwork, &info);
    check_lapack(info, "vibemaquis LAPACKE_dorgqr failed");
}

void accelerate_dgeqp3(MatrixView<double> matrix, VectorView<double> tau,
                       std::vector<lapack_int>& pivots) {
    const auto rows = static_cast<lapack_int>(matrix.rows());
    const auto columns = static_cast<lapack_int>(matrix.cols());
    const auto leading_dimension = static_cast<lapack_int>(matrix.col_stride());
    lapack_int lwork = -1, info = 0;
    double query = 0.0;
    dgeqp3_(&rows, &columns, matrix.data(), &leading_dimension, pivots.data(), tau.data(), &query,
            &lwork, &info);
    check_lapack(info, "vibemaquis LAPACK dgeqp3 workspace query failed");
    auto workspace = allocate_workspace(query, lwork);
    dgeqp3_(&rows, &columns, matrix.data(), &leading_dimension, pivots.data(), tau.data(),
            workspace.get(), &lwork, &info);
    check_lapack(info, "vibemaquis LAPACK dgeqp3 failed");
}

// The info code of dgesdd (divide and conquer) or, with `qr_iteration`, dgesvd on `matrix`.
lapack_int accelerate_svd(bool qr_iteration, MatrixView<double> matrix,
                          VectorView<double> singular_values, MatrixView<double> u,
                          MatrixView<double> vt) {
    const auto rows = static_cast<lapack_int>(matrix.rows());
    const auto columns = static_cast<lapack_int>(matrix.cols());
    const auto rank = std::min(matrix.rows(), matrix.cols());
    if (rank > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max() / 8))
        throw std::runtime_error("linalg LAPACK workspace allocation failed: svd rank " +
                                 vm::base::text(rank) + " for " + describe(matrix));
    auto iwork = allocate_workspace<lapack_int>(8U * rank);
    const auto leading_dimension = static_cast<lapack_int>(matrix.col_stride());
    const auto u_leading_dimension = static_cast<lapack_int>(u.col_stride());
    const auto vt_leading_dimension = static_cast<lapack_int>(vt.col_stride());
    char thin = 'S';
    const auto call = [&](double* work, lapack_int& lwork) {
        lapack_int info = 0;
        if (qr_iteration)
            dgesvd_(&thin, &thin, &rows, &columns, matrix.data(), &leading_dimension,
                    singular_values.data(), u.data(), &u_leading_dimension, vt.data(),
                    &vt_leading_dimension, work, &lwork, &info);
        else
            dgesdd_(&thin, &rows, &columns, matrix.data(), &leading_dimension,
                    singular_values.data(), u.data(), &u_leading_dimension, vt.data(),
                    &vt_leading_dimension, work, &lwork, iwork.get(), &info);
        return info;
    };
    lapack_int lwork = -1;
    double query = 0.0;
    check_lapack(call(&query, lwork), qr_iteration
                                          ? "vibemaquis LAPACK dgesvd workspace query failed"
                                          : "vibemaquis LAPACK dgesdd workspace query failed");
    auto workspace = allocate_workspace(query, lwork);
    return call(workspace.get(), lwork);
}
#endif

} // namespace

void symmetric_eigenvectors_upper(MatrixView<double> matrix, VectorView<double> eigenvalues) {
    if (matrix.rows() != matrix.cols() || eigenvalues.size() < matrix.rows())
        throw std::invalid_argument("linalg operand shapes differ: eigensolve matrix " +
                                    describe(matrix) + ", eigenvalues " +
                                    vm::base::text(eigenvalues.size()));
    if (matrix.rows() == 0U)
        return;
    validate_matrix(matrix);
    validate_vector(eigenvalues);
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    accelerate_dsyev(matrix, eigenvalues);
#else
    check_lapack(LAPACKE_dsyev(LAPACK_COL_MAJOR, 'V', 'U', static_cast<lapack_int>(matrix.rows()),
                               matrix.data(), static_cast<lapack_int>(matrix.col_stride()),
                               eigenvalues.data()),
                 "vibemaquis LAPACKE_dsyev failed");
#endif
}

int cholesky_factor_lower(MatrixView<double> matrix) {
    if (matrix.rows() != matrix.cols())
        throw std::invalid_argument("linalg operand shapes differ: Cholesky matrix " +
                                    describe(matrix));
    if (matrix.empty())
        return 0;
    validate_matrix(matrix);
    const auto n = static_cast<lapack_int>(matrix.rows());
    const auto lda = static_cast<lapack_int>(matrix.col_stride());
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    char lower = 'L';
    lapack_int info = 0;
    dpotrf_(&lower, &n, matrix.data(), &lda, &info);
#else
    const auto info = LAPACKE_dpotrf_work(LAPACK_COL_MAJOR, 'L', n, matrix.data(), lda);
#endif
    if (info < 0)
        check_lapack(info, "vibemaquis dpotrf failed");
    return info;
}

void qr_factor(MatrixView<double> matrix, VectorView<double> tau) {
    const std::size_t rank = std::min(matrix.rows(), matrix.cols());
    if (tau.size() < rank)
        throw std::invalid_argument("linalg operand shapes differ: QR factor matrix " +
                                    describe(matrix) + ", tau " + vm::base::text(tau.size()) +
                                    ", need " + vm::base::text(rank));
    if (rank == 0U)
        return;
    validate_matrix(matrix);
    validate_vector(tau);
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    accelerate_dgeqrf(matrix, tau);
#else
    check_lapack(LAPACKE_dgeqrf(LAPACK_COL_MAJOR, static_cast<lapack_int>(matrix.rows()),
                                static_cast<lapack_int>(matrix.cols()), matrix.data(),
                                static_cast<lapack_int>(matrix.col_stride()), tau.data()),
                 "vibemaquis LAPACKE_dgeqrf failed");
#endif
}

void qr_form_thin_q(MatrixView<double> matrix, VectorView<const double> tau) {
    const std::size_t rank = std::min(matrix.rows(), matrix.cols());
    if (tau.size() < rank)
        throw std::invalid_argument("linalg operand shapes differ: QR thin Q matrix " +
                                    describe(matrix) + ", tau " + vm::base::text(tau.size()) +
                                    ", need " + vm::base::text(rank));
    if (rank == 0U)
        return;
    validate_matrix(matrix);
    validate_vector(tau);
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    accelerate_dorgqr(matrix, tau);
#else
    check_lapack(LAPACKE_dorgqr(LAPACK_COL_MAJOR, static_cast<lapack_int>(matrix.rows()),
                                static_cast<lapack_int>(rank), static_cast<lapack_int>(rank),
                                matrix.data(), static_cast<lapack_int>(matrix.col_stride()),
                                tau.data()),
                 "vibemaquis LAPACKE_dorgqr failed");
#endif
}

std::size_t pivoted_qr_workspace_bytes(std::size_t rows, std::size_t cols) {
    if (rows == 0U || cols == 0U)
        return 0U;
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<lapack_int>::max());
    if (rows > maximum || cols > maximum)
        throw std::invalid_argument("pivoted QR workspace exceeds LAPACK integer range");
    const auto m = static_cast<lapack_int>(rows), n = static_cast<lapack_int>(cols);
    const auto rank = std::min(m, n);
    double factor = 0.0, form = 0.0;
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    lapack_int query = -1, info = 0;
    dgeqp3_(&m, &n, nullptr, &m, nullptr, nullptr, &factor, &query, &info);
    check_lapack(info, "pivoted QR workspace query failed");
    dorgqr_(&m, &rank, &rank, nullptr, &m, nullptr, &form, &query, &info);
    check_lapack(info, "QR thin Q workspace query failed");
#else
    check_lapack(
        LAPACKE_dgeqp3_work(LAPACK_COL_MAJOR, m, n, nullptr, m, nullptr, nullptr, &factor, -1),
        "pivoted QR workspace query failed");
    check_lapack(
        LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, m, rank, rank, nullptr, m, nullptr, &form, -1),
        "QR thin Q workspace query failed");
#endif
    const double work = std::max(factor, form);
    if (!std::isfinite(work) || work < 1.0 || work > static_cast<double>(maximum))
        throw std::runtime_error("invalid pivoted QR workspace size: " + vm::base::text(work));
    return vm::base::checked_add(
        vm::base::checked_multiply(cols, sizeof(lapack_int), "pivoted QR workspace overflows"),
        vm::base::checked_multiply(static_cast<std::size_t>(std::ceil(work)), sizeof(double),
                                   "pivoted QR workspace overflows"),
        "pivoted QR workspace overflows");
}

void qr_factor_pivoted(MatrixView<double> matrix, VectorView<double> tau,
                       std::span<std::size_t> pivots) {
    const auto rank = std::min(matrix.rows(), matrix.cols());
    if (tau.size() < rank || (!pivots.empty() && pivots.size() != matrix.cols()))
        throw std::invalid_argument("linalg operand shapes differ: pivoted QR matrix " +
                                    describe(matrix) + ", tau " + vm::base::text(tau.size()) +
                                    ", pivots " + vm::base::text(pivots.size()));
    if (rank == 0U) {
        std::iota(pivots.begin(), pivots.end(), std::size_t{0U});
        return;
    }
    validate_matrix(matrix);
    validate_vector(tau);
    std::vector<lapack_int> permutation(matrix.cols(), 0);
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    accelerate_dgeqp3(matrix, tau, permutation);
#else
    check_lapack(LAPACKE_dgeqp3(LAPACK_COL_MAJOR, static_cast<lapack_int>(matrix.rows()),
                                static_cast<lapack_int>(matrix.cols()), matrix.data(),
                                static_cast<lapack_int>(matrix.col_stride()), permutation.data(),
                                tau.data()),
                 "vibemaquis LAPACK dgeqp3 failed");
#endif
    for (std::size_t i = 0U; i < pivots.size(); ++i)
        pivots[i] = static_cast<std::size_t>(permutation[i] - 1);
}

std::uint64_t svd_qr_retries() noexcept {
    return qr_retries.load(std::memory_order_relaxed);
}

void svd_thin(MatrixView<double> matrix, VectorView<double> singular_values, MatrixView<double> u,
              MatrixView<double> vt) {
    const std::size_t rank = std::min(matrix.rows(), matrix.cols());
    if (singular_values.size() < rank || u.rows() != matrix.rows() || u.cols() != rank ||
        vt.rows() != rank || vt.cols() != matrix.cols())
        throw std::invalid_argument("linalg operand shapes differ: thin SVD matrix " +
                                    describe(matrix) + ", singular values " +
                                    vm::base::text(singular_values.size()) + ", u " + describe(u) +
                                    ", vt " + describe(vt) + ", rank " + vm::base::text(rank));
    if (rank == 0U)
        return;
    validate_matrix(matrix);
    validate_vector(singular_values);
    validate_matrix(u);
    validate_matrix(vt);
    // dgesdd's divide and conquer occasionally fails to converge (info > 0); QR iteration (dgesvd)
    // then factorizes the same matrix. Both overwrite their input, so it is kept for the retry.
    std::vector<double> input(matrix.rows() * matrix.cols());
    for (std::size_t column = 0U; column < matrix.cols(); ++column)
        std::copy_n(matrix.data() + column * matrix.col_stride(), matrix.rows(),
                    input.data() + column * matrix.rows());
    const auto factorize = [&](bool qr_iteration) -> lapack_int {
#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
        return accelerate_svd(qr_iteration, matrix, singular_values, u, vt);
#else
        const auto m = static_cast<lapack_int>(matrix.rows());
        const auto n = static_cast<lapack_int>(matrix.cols());
        const auto lda = static_cast<lapack_int>(matrix.col_stride());
        const auto ldu = static_cast<lapack_int>(u.col_stride());
        const auto ldvt = static_cast<lapack_int>(vt.col_stride());
        if (!qr_iteration)
            return LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', m, n, matrix.data(), lda,
                                  singular_values.data(), u.data(), ldu, vt.data(), ldvt);
        std::vector<double> superdiagonal(rank);
        return LAPACKE_dgesvd(LAPACK_COL_MAJOR, 'S', 'S', m, n, matrix.data(), lda,
                              singular_values.data(), u.data(), ldu, vt.data(), ldvt,
                              superdiagonal.data());
#endif
    };
    const auto shape =
        " on a " + std::to_string(matrix.rows()) + "x" + std::to_string(matrix.cols()) + " matrix";
    const auto info = factorize(false);
    if (info <= 0) {
        check_lapack(info, "vibemaquis dgesdd failed" + shape);
        return;
    }
    qr_retries.fetch_add(1U, std::memory_order_relaxed);
    for (std::size_t column = 0U; column < matrix.cols(); ++column)
        std::copy_n(input.data() + column * matrix.rows(), matrix.rows(),
                    matrix.data() + column * matrix.col_stride());
    check_lapack(factorize(true),
                 "vibemaquis dgesvd failed after dgesdd info " + std::to_string(info) + shape);
}

namespace {

#if defined(VM_BLAS_USE_OPENBLAS)
// The OpenMP runtime an OpenMP OpenBLAS loads. It is looked up at run time, in OpenBLAS's own
// library and its dependencies first (which also covers a Python extension loaded with local
// symbols), then globally: the runtime is OpenBLAS's dependency, not ours, so it need not be
// linked into this program, and a weak reference to it would not link on macOS.
struct OpenMpRuntime {
    int (*get_max_threads)() = nullptr;
    void (*set_num_threads)(int) = nullptr;
};

void* openmp_symbol(const char* name) noexcept {
    Dl_info info{};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): dladdr takes an address.
    if (dladdr(reinterpret_cast<void*>(&openblas_get_parallel), &info) != 0 &&
        info.dli_fname != nullptr) {
        if (void* openblas = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD)) {
            void* symbol = dlsym(openblas, name);
            dlclose(openblas);
            if (symbol != nullptr)
                return symbol;
        }
    }
    return dlsym(RTLD_DEFAULT, name);
}

const OpenMpRuntime& openmp_runtime() noexcept {
    static const OpenMpRuntime runtime{
        // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast): dlsym returns void*.
        reinterpret_cast<int (*)()>(openmp_symbol("omp_get_max_threads")),
        reinterpret_cast<void (*)(int)>(openmp_symbol("omp_set_num_threads")),
        // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
    };
    return runtime;
}

// An OpenMP OpenBLAS sizes each call by the calling thread's OpenMP count (and resets its
// own global count to it), so only omp_set_num_threads pins it; pthread and serial builds
// keep one global count, set by openblas_set_num_threads.
bool openblas_follows_openmp() noexcept {
    constexpr int openmp = 2;
    const auto& runtime = openmp_runtime();
    return openblas_get_parallel() == openmp && runtime.get_max_threads != nullptr &&
           runtime.set_num_threads != nullptr;
}

int openblas_threads() noexcept {
    return openblas_follows_openmp() ? openmp_runtime().get_max_threads()
                                     : openblas_get_num_threads();
}

void set_openblas_threads(int threads) noexcept {
    if (openblas_follows_openmp())
        openmp_runtime().set_num_threads(threads);
    else
        openblas_set_num_threads(threads);
}
#endif

#if defined(VM_BLAS_USE_OPENBLAS) || defined(VM_BLAS_USE_ACCELERATE_HEADERS)
// The global count is shared by every thread: the first guard to enter saves and pins it, the
// last to leave restores it, so concurrent runs never restore it under one another.
struct GlobalPin {
    std::mutex mutex;
    std::size_t holders = 0U;
    int saved = 1;
};
GlobalPin& global_pin() noexcept {
    // Static executors can create their first BLAS guard after their own
    // destruction is registered. Keep this process-wide lock alive through
    // their workers' shutdown, regardless of static destruction order.
    static auto* pin = new GlobalPin;
    return *pin;
}
#endif

} // namespace

SingleThreadedBlas::SingleThreadedBlas() noexcept {
#if defined(VM_BLAS_USE_MKL_HEADERS)
    previous_ = mkl_set_num_threads_local(1); // zero: this thread followed the global count
#elif defined(VM_BLAS_USE_OPENBLAS)
    if (!openblas_follows_openmp()) {
        auto& pin = global_pin();
        const std::lock_guard lock(pin.mutex);
        if (pin.holders++ == 0U) {
            pin.saved = openblas_get_num_threads();
            if (pin.saved != 1)
                openblas_set_num_threads(1);
        }
        previous_ = 0; // released through the shared pin
        return;
    }
    const int threads = openblas_threads();
    if (threads != 1) {
        set_openblas_threads(1);
        previous_ = threads;
    }
#elif defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    // Accelerate's threading mode is process-wide, shared like a pthread OpenBLAS's count.
    auto& pin = global_pin();
    const std::lock_guard lock(pin.mutex);
    if (pin.holders++ == 0U) {
        pin.saved = static_cast<int>(BLASGetThreading());
        if (pin.saved != static_cast<int>(BLAS_THREADING_SINGLE_THREADED))
            (void)BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    }
    previous_ = 0;
#endif
}

SingleThreadedBlas::~SingleThreadedBlas() {
#if defined(VM_BLAS_USE_MKL_HEADERS)
    if (previous_ >= 0)
        (void)mkl_set_num_threads_local(previous_);
#elif defined(VM_BLAS_USE_OPENBLAS)
    if (previous_ == 0) {
        auto& pin = global_pin();
        const std::lock_guard lock(pin.mutex);
        if (--pin.holders == 0U && pin.saved != 1)
            openblas_set_num_threads(pin.saved);
    } else if (previous_ > 0) {
        set_openblas_threads(previous_);
    }
#elif defined(VM_BLAS_USE_ACCELERATE_HEADERS)
    if (previous_ == 0) {
        auto& pin = global_pin();
        const std::lock_guard lock(pin.mutex);
        if (--pin.holders == 0U && pin.saved != static_cast<int>(BLAS_THREADING_SINGLE_THREADED))
            (void)BLASSetThreading(static_cast<BLAS_THREADING>(pin.saved));
    }
#endif
}

int blas_threads() noexcept {
#if defined(VM_BLAS_USE_MKL_HEADERS)
    return mkl_get_max_threads();
#elif defined(VM_BLAS_USE_OPENBLAS)
    return openblas_threads();
#else
    return 0;
#endif
}

} // namespace vm::linalg

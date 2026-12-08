#pragma once

#include "linalg/detail/host_blas.hpp"
#include "linalg/view.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace vm::linalg {

#if defined(__GNUC__) || defined(__clang__)
#define VM_LINALG_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define VM_LINALG_ALWAYS_INLINE __forceinline
#else
#define VM_LINALG_ALWAYS_INLINE inline
#endif

// A GEMM whose nonempty shape and leading dimensions are checked once. The owner supplies
// valid storage for those extents on every apply; offsets may change without rebuilding it.
class PreparedGemm {
public:
    PreparedGemm(std::size_t m, std::size_t n, std::size_t k, bool transpose_a, bool transpose_b,
                 std::size_t lda, std::size_t ldb, std::size_t ldc)
        : kernel_(m, n, k, transpose_a, transpose_b, lda, ldb, ldc) {}
    void apply(double alpha, const double* a, const double* b, double beta, double* c) const {
        kernel_.apply(alpha, a, b, beta, c);
    }

private:
    detail::PreparedHostGemm kernel_;
};

[[nodiscard]] constexpr bool use_level_one_blas(std::size_t size) noexcept {
    constexpr std::size_t threshold = 256U;
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    return size >= threshold && size <= maximum;
}

[[nodiscard]] constexpr std::size_t level_one_blas_chunk_size(std::size_t remaining) noexcept {
    return std::min(remaining, static_cast<std::size_t>(std::numeric_limits<int>::max()));
}

VM_LINALG_ALWAYS_INLINE void gemm(double alpha, MatrixView<const double> a,
                                  MatrixView<const double> b, double beta, MatrixView<double> c) {
    detail::host_gemm(alpha, a, b, beta, c);
}

[[nodiscard]] VM_LINALG_ALWAYS_INLINE double dot(VectorView<const double> lhs,
                                                 VectorView<const double> rhs) {
    return detail::host_dot(lhs, rhs);
}

[[nodiscard]] VM_LINALG_ALWAYS_INLINE double norm(VectorView<const double> x) {
    return detail::host_norm(x);
}

VM_LINALG_ALWAYS_INLINE void axpy(double alpha, VectorView<const double> x, VectorView<double> y) {
    detail::host_axpy(alpha, x, y);
}

VM_LINALG_ALWAYS_INLINE void scale(double alpha, VectorView<double> x) {
    detail::host_scale(alpha, x);
}

void symmetric_eigenvectors_upper(MatrixView<double> matrix, VectorView<double> eigenvalues);
// Returns the first nonpositive pivot (one-based), or zero on success; only the lower triangle.
[[nodiscard]] int cholesky_factor_lower(MatrixView<double> matrix);
void qr_factor(MatrixView<double> matrix, VectorView<double> tau);
// Temporary permutation plus the larger queried DGEQP3/DORGQR workspace (excludes matrix/tau).
[[nodiscard]] std::size_t pivoted_qr_workspace_bytes(std::size_t rows, std::size_t cols);
// Optional zero-based column permutation; an empty factorization writes the identity.
void qr_factor_pivoted(MatrixView<double> matrix, VectorView<double> tau,
                       std::span<std::size_t> pivots = {});
void qr_form_thin_q(MatrixView<double> matrix, VectorView<const double> tau);
void svd_thin(MatrixView<double> matrix, VectorView<double> singular_values, MatrixView<double> u,
              MatrixView<double> vt);
// SVDs this process has refactorized with dgesvd after dgesdd failed to converge.
[[nodiscard]] std::uint64_t svd_qr_retries() noexcept;

#undef VM_LINALG_ALWAYS_INLINE

} // namespace vm::linalg

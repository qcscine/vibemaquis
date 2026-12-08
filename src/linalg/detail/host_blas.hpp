#pragma once

#include "base/text.hpp"
#include "linalg/view.hpp"

#if defined(VM_BLAS_USE_ACCELERATE_HEADERS)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#elif defined(VM_BLAS_USE_MKL_HEADERS)
#include <mkl.h>
#else
#include <cblas.h>
#endif

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace vm::linalg::detail {

#if defined(__GNUC__) || defined(__clang__)
#define VM_LINALG_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define VM_LINALG_ALWAYS_INLINE __forceinline
#else
#define VM_LINALG_ALWAYS_INLINE inline
#endif

template <class T>
[[nodiscard]] inline std::string describe(MatrixView<T> m) {
    return vm::base::text(m.rows()) + "x" + vm::base::text(m.cols()) + " (strides " +
           vm::base::text(m.row_stride()) + ", " + vm::base::text(m.col_stride()) + ")";
}

template <class T>
[[nodiscard]] inline std::string describe(VectorView<T> v) {
    return vm::base::text(v.size()) + " (stride " + vm::base::text(v.stride()) + ")";
}

struct BlasOperand {
    CBLAS_TRANSPOSE transpose;
    int leading_dimension;
};

VM_LINALG_ALWAYS_INLINE void map_blas_operand(MatrixView<const double> matrix,
                                              BlasOperand& mapped) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (matrix.rows() > maximum || matrix.cols() > maximum)
        throw std::invalid_argument("linalg operand exceeds BLAS integer range: matrix " +
                                    describe(matrix) + ", limit " + vm::base::text(maximum));
    if (!matrix.empty() && matrix.data() == nullptr)
        throw std::invalid_argument("linalg operand has null storage or invalid stride: matrix " +
                                    describe(matrix));
    if (matrix.row_stride() == 1U && matrix.col_stride() <= maximum &&
        matrix.col_stride() >= std::max<std::size_t>(1U, matrix.rows())) {
        mapped = {CblasNoTrans, static_cast<int>(matrix.col_stride())};
        return;
    }
    if (matrix.col_stride() == 1U && matrix.row_stride() <= maximum &&
        matrix.row_stride() >= std::max<std::size_t>(1U, matrix.cols())) {
        mapped = {CblasTrans, static_cast<int>(matrix.row_stride())};
        return;
    }
    if (matrix.row_stride() > maximum || matrix.col_stride() > maximum)
        throw std::invalid_argument("linalg operand exceeds BLAS integer range: matrix " +
                                    describe(matrix) + ", limit " + vm::base::text(maximum));
    throw std::invalid_argument("linalg operand has unsupported layout: matrix " +
                                describe(matrix));
}

template <class T>
VM_LINALG_ALWAYS_INLINE void check_blas_vector(VectorView<T> vector) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (vector.size() > maximum || vector.stride() > maximum)
        throw std::invalid_argument("linalg operand exceeds BLAS integer range: vector " +
                                    describe(vector) + ", limit " + vm::base::text(maximum));
    if (vector.stride() == 0U || (!vector.empty() && vector.data() == nullptr))
        throw std::invalid_argument("linalg operand has null storage or invalid stride: vector " +
                                    describe(vector));
}

[[nodiscard]] VM_LINALG_ALWAYS_INLINE double host_dot(VectorView<const double> lhs,
                                                      VectorView<const double> rhs) {
    if (lhs.size() != rhs.size())
        throw std::invalid_argument("linalg operand shapes differ: dot of vectors " +
                                    describe(lhs) + " and " + describe(rhs));
    check_blas_vector(lhs);
    check_blas_vector(rhs);
    return lhs.empty() ? 0.0
                       : cblas_ddot(static_cast<int>(lhs.size()), lhs.data(),
                                    static_cast<int>(lhs.stride()), rhs.data(),
                                    static_cast<int>(rhs.stride()));
}

[[nodiscard]] VM_LINALG_ALWAYS_INLINE double host_norm(VectorView<const double> x) {
    check_blas_vector(x);
    return x.empty()
               ? 0.0
               : cblas_dnrm2(static_cast<int>(x.size()), x.data(), static_cast<int>(x.stride()));
}

VM_LINALG_ALWAYS_INLINE void host_axpy(double alpha, VectorView<const double> x,
                                       VectorView<double> y) {
    if (x.size() != y.size())
        throw std::invalid_argument("linalg operand shapes differ: axpy of vectors " + describe(x) +
                                    " and " + describe(y));
    check_blas_vector(x);
    check_blas_vector(y);
    if (!x.empty())
        cblas_daxpy(static_cast<int>(x.size()), alpha, x.data(), static_cast<int>(x.stride()),
                    y.data(), static_cast<int>(y.stride()));
}

VM_LINALG_ALWAYS_INLINE void host_scale(double alpha, VectorView<double> x) {
    check_blas_vector(x);
    if (!x.empty())
        cblas_dscal(static_cast<int>(x.size()), alpha, x.data(), static_cast<int>(x.stride()));
}

VM_LINALG_ALWAYS_INLINE void host_gemm(double alpha, MatrixView<const double> a,
                                       MatrixView<const double> b, double beta,
                                       MatrixView<double> c) {
    if (a.cols() != b.rows() || c.rows() != a.rows() || c.cols() != b.cols())
        throw std::invalid_argument("linalg operand shapes differ: gemm a " + describe(a) + ", b " +
                                    describe(b) + ", c " + describe(c));
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (c.rows() > maximum || c.cols() > maximum || a.cols() > maximum || c.col_stride() > maximum)
        throw std::invalid_argument("linalg operand exceeds BLAS integer range: gemm a " +
                                    describe(a) + ", c " + describe(c) + ", limit " +
                                    vm::base::text(maximum));
    if (!c.empty() && c.data() == nullptr)
        throw std::invalid_argument("linalg operand has null storage or invalid stride: gemm c " +
                                    describe(c));
    if (c.empty())
        return;
    if (c.row_stride() != 1U || c.col_stride() < std::max<std::size_t>(1U, c.rows()))
        throw std::invalid_argument("linalg operand has unsupported layout: gemm c " + describe(c));
    if (a.cols() == 0U) {
        for (std::size_t column = 0; column < c.cols(); ++column)
            for (std::size_t row = 0; row < c.rows(); ++row) {
                double& value = c.data()[row + column * c.col_stride()];
                value = beta == 0.0 ? 0.0 : beta * value;
            }
        return;
    }
    BlasOperand mapped_a{};
    BlasOperand mapped_b{};
    map_blas_operand(a, mapped_a);
    map_blas_operand(b, mapped_b);
    cblas_dgemm(CblasColMajor, mapped_a.transpose, mapped_b.transpose, static_cast<int>(c.rows()),
                static_cast<int>(c.cols()), static_cast<int>(a.cols()), alpha, a.data(),
                mapped_a.leading_dimension, b.data(), mapped_b.leading_dimension, beta, c.data(),
                static_cast<int>(c.col_stride()));
}

// Validated nonempty column-major GEMM shape. Data pointers may change between calls;
// the caller owns the storage and checks its extents when preparing the operation.
class PreparedHostGemm {
public:
    PreparedHostGemm(std::size_t m, std::size_t n, std::size_t k, bool transpose_a,
                     bool transpose_b, std::size_t lda, std::size_t ldb, std::size_t ldc)
        : transpose_a_(transpose_a ? CblasTrans : CblasNoTrans),
          transpose_b_(transpose_b ? CblasTrans : CblasNoTrans) {
        constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (m == 0U || n == 0U || k == 0U || std::max({m, n, k, lda, ldb, ldc}) > maximum ||
            lda < (transpose_a ? k : m) || ldb < (transpose_b ? n : k) || ldc < m)
            throw std::invalid_argument(
                "prepared linalg GEMM shape is invalid: m " + vm::base::text(m) + ", n " +
                vm::base::text(n) + ", k " + vm::base::text(k) + ", lda " + vm::base::text(lda) +
                ", ldb " + vm::base::text(ldb) + ", ldc " + vm::base::text(ldc) + ", transpose_a " +
                vm::base::text(transpose_a) + ", transpose_b " + vm::base::text(transpose_b) +
                ", limit " + vm::base::text(maximum));
        m_ = static_cast<int>(m);
        n_ = static_cast<int>(n);
        k_ = static_cast<int>(k);
        lda_ = static_cast<int>(lda);
        ldb_ = static_cast<int>(ldb);
        ldc_ = static_cast<int>(ldc);
    }
    void apply(double alpha, const double* a, const double* b, double beta, double* c) const {
        cblas_dgemm(CblasColMajor, transpose_a_, transpose_b_, m_, n_, k_, alpha, a, lda_, b, ldb_,
                    beta, c, ldc_);
    }

private:
    CBLAS_TRANSPOSE transpose_a_, transpose_b_;
    int m_ = 0, n_ = 0, k_ = 0, lda_ = 0, ldb_ = 0, ldc_ = 0;
};

#undef VM_LINALG_ALWAYS_INLINE

} // namespace vm::linalg::detail

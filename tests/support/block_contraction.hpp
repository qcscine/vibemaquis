#pragma once

#include "base/checked_arithmetic.hpp"
#include "base/invariant.hpp"
#include "linalg/dense_matrix.hpp"
#include "linalg/host.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace vibemaquis::detail {

#if defined(__GNUC__) || defined(__clang__)
#define VM_VIBEMAQUIS_CONTRACTION_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define VM_VIBEMAQUIS_CONTRACTION_ALWAYS_INLINE __forceinline
#else
#define VM_VIBEMAQUIS_CONTRACTION_ALWAYS_INLINE inline
#endif

[[nodiscard]] inline std::size_t checked_contraction_product(std::size_t left, std::size_t right) {
    return vm::base::checked_multiply(left, right, "vibemaquis contraction extent overflow");
}

[[nodiscard]] inline std::size_t checked_contraction_sum(std::size_t left, std::size_t right) {
    return vm::base::checked_add(left, right, "vibemaquis contraction cost overflow");
}

[[nodiscard]] inline std::size_t checked_contraction_cost(std::size_t first, std::size_t second,
                                                          std::size_t third) {
    return checked_contraction_product(checked_contraction_product(first, second), third);
}

[[nodiscard]] inline bool contraction_slice_fits(std::size_t offset, std::size_t extent,
                                                 std::size_t rows) noexcept {
    return offset <= rows && extent <= rows - offset;
}

[[nodiscard]] inline bool use_block_contraction_blas(std::size_t rows, std::size_t columns,
                                                     std::size_t inner) {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    return rows <= maximum && columns <= maximum && inner <= maximum &&
           checked_contraction_cost(rows, columns, inner) >= 256U;
}

template <class... Sizes>
[[nodiscard]] inline bool block_contraction_blas_dimensions_fit(Sizes... values) noexcept {
    constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
    return ((values <= maximum) && ...);
}

VM_VIBEMAQUIS_CONTRACTION_ALWAYS_INLINE void
block_contraction_gemm(double alpha, vm::linalg::MatrixView<const double> a,
                       vm::linalg::MatrixView<const double> b, double beta,
                       vm::linalg::MatrixView<double> c) {
    vm::linalg::gemm(alpha, a, b, beta, c);
}

// Accumulate the left-boundary recurrence
// D(kr,br) += alpha sum_kl,bl K(kl,kr) L(kl,bl) B(bl,br).
inline void contract_left_boundary(const DenseMatrix<double>& ket, std::size_t ket_row,
                                   const DenseMatrix<double>& old, const DenseMatrix<double>& bra,
                                   std::size_t bra_row, DenseMatrix<double>& destination,
                                   double alpha, std::span<double> scratch) {
    const std::size_t kl_size = old.rows();
    const std::size_t bl_size = old.cols();
    const std::size_t kr_size = ket.cols();
    const std::size_t br_size = bra.cols();
    VM_INVARIANT(contraction_slice_fits(ket_row, kl_size, ket.rows()) &&
                     contraction_slice_fits(bra_row, bl_size, bra.rows()) &&
                     destination.rows() == kr_size && destination.cols() == br_size,
                 "vibemaquis left boundary contraction has incompatible extents");
    const std::size_t left_cost =
        checked_contraction_sum(checked_contraction_cost(bl_size, kr_size, kl_size),
                                checked_contraction_cost(kr_size, br_size, bl_size));
    const std::size_t right_cost =
        checked_contraction_sum(checked_contraction_cost(kl_size, br_size, bl_size),
                                checked_contraction_cost(kr_size, br_size, kl_size));
    const bool old_times_bra = right_cost < left_cost;
    const std::size_t required = old_times_bra ? checked_contraction_product(kl_size, br_size)
                                               : checked_contraction_product(bl_size, kr_size);
    VM_INVARIANT(scratch.size() >= required, "vibemaquis left boundary scratch is too small");
    std::fill_n(scratch.data(), required, 0.0);
    const double* const k = ket.data() + ket_row;
    const double* const l = old.data();
    const double* const b = bra.data() + bra_row;
    double* const d = destination.data();
    if (!old_times_bra) {
        if (use_block_contraction_blas(bl_size, kr_size, kl_size) &&
            use_block_contraction_blas(kr_size, br_size, bl_size) &&
            block_contraction_blas_dimensions_fit(old.ld(), ket.ld(), bra.ld(), destination.ld())) {
            block_contraction_gemm(1.0, vm::linalg::transpose(vm::linalg::view(old)),
                                   vm::linalg::detail::submatrix_prevalidated(
                                       vm::linalg::view(ket), ket_row, 0U, kl_size, kr_size),
                                   0.0,
                                   vm::linalg::column_major_view(scratch.data(), bl_size, kr_size));
            block_contraction_gemm(alpha,
                                   vm::linalg::transpose(vm::linalg::column_major_view(
                                       scratch.data(), bl_size, kr_size)),
                                   vm::linalg::detail::submatrix_prevalidated(
                                       vm::linalg::view(bra), bra_row, 0U, bl_size, br_size),
                                   1.0, vm::linalg::view(destination));
            return;
        }
        // T(bl,kr) = sum_kl L(kl,bl) K(kl,kr).
        for (std::size_t kr = 0; kr < kr_size; ++kr)
            for (std::size_t kl = 0; kl < kl_size; ++kl) {
                const double value = k[kl + kr * ket.ld()];
                for (std::size_t bl = 0; bl < bl_size; ++bl) {
                    scratch[bl + kr * bl_size] += l[kl + bl * old.ld()] * value;
                }
            }
        for (std::size_t br = 0; br < br_size; ++br)
            for (std::size_t kr = 0; kr < kr_size; ++kr) {
                double accumulated = 0.0;
                for (std::size_t bl = 0; bl < bl_size; ++bl) {
                    accumulated += scratch[bl + kr * bl_size] * b[bl + br * bra.ld()];
                }
                d[kr + br * destination.ld()] += alpha * accumulated;
            }
        return;
    }
    if (use_block_contraction_blas(kl_size, br_size, bl_size) &&
        use_block_contraction_blas(kr_size, br_size, kl_size) &&
        block_contraction_blas_dimensions_fit(old.ld(), bra.ld(), ket.ld(), destination.ld())) {
        block_contraction_gemm(1.0, vm::linalg::view(old),
                               vm::linalg::detail::submatrix_prevalidated(
                                   vm::linalg::view(bra), bra_row, 0U, bl_size, br_size),
                               0.0,
                               vm::linalg::column_major_view(scratch.data(), kl_size, br_size));
        block_contraction_gemm(alpha,
                               vm::linalg::transpose(vm::linalg::detail::submatrix_prevalidated(
                                   vm::linalg::view(ket), ket_row, 0U, kl_size, kr_size)),
                               vm::linalg::column_major_view(scratch.data(), kl_size, br_size), 1.0,
                               vm::linalg::view(destination));
        return;
    }
    // T(kl,br) = sum_bl L(kl,bl) B(bl,br).
    for (std::size_t br = 0; br < br_size; ++br)
        for (std::size_t bl = 0; bl < bl_size; ++bl) {
            const double value = b[bl + br * bra.ld()];
            for (std::size_t kl = 0; kl < kl_size; ++kl) {
                scratch[kl + br * kl_size] += l[kl + bl * old.ld()] * value;
            }
        }
    for (std::size_t br = 0; br < br_size; ++br)
        for (std::size_t kr = 0; kr < kr_size; ++kr) {
            double accumulated = 0.0;
            for (std::size_t kl = 0; kl < kl_size; ++kl) {
                accumulated += k[kl + kr * ket.ld()] * scratch[kl + br * kl_size];
            }
            d[kr + br * destination.ld()] += alpha * accumulated;
        }
}

// Accumulate the right-boundary recurrence
// D(kl,bl) += alpha sum_kr,br K(kl,kr) R(kr,br) B(bl,br).
inline void contract_right_boundary(const DenseMatrix<double>& ket, std::size_t ket_row,
                                    const DenseMatrix<double>& old, const DenseMatrix<double>& bra,
                                    std::size_t bra_row, DenseMatrix<double>& destination,
                                    double alpha, std::span<double> scratch) {
    const std::size_t kl_size = destination.rows();
    const std::size_t bl_size = destination.cols();
    const std::size_t kr_size = old.rows();
    const std::size_t br_size = old.cols();
    VM_INVARIANT(contraction_slice_fits(ket_row, kl_size, ket.rows()) && ket.cols() == kr_size &&
                     contraction_slice_fits(bra_row, bl_size, bra.rows()) && bra.cols() == br_size,
                 "vibemaquis right boundary contraction has incompatible extents");
    const std::size_t left_cost =
        checked_contraction_sum(checked_contraction_cost(kl_size, br_size, kr_size),
                                checked_contraction_cost(kl_size, bl_size, br_size));
    const std::size_t right_cost =
        checked_contraction_sum(checked_contraction_cost(kr_size, bl_size, br_size),
                                checked_contraction_cost(kl_size, bl_size, kr_size));
    const bool old_times_bra = right_cost < left_cost;
    const std::size_t required = old_times_bra ? checked_contraction_product(kr_size, bl_size)
                                               : checked_contraction_product(kl_size, br_size);
    VM_INVARIANT(scratch.size() >= required, "vibemaquis right boundary scratch is too small");
    std::fill_n(scratch.data(), required, 0.0);
    const double* const k = ket.data() + ket_row;
    const double* const r = old.data();
    const double* const b = bra.data() + bra_row;
    double* const d = destination.data();
    if (!old_times_bra) {
        if (use_block_contraction_blas(kl_size, br_size, kr_size) &&
            use_block_contraction_blas(kl_size, bl_size, br_size) &&
            block_contraction_blas_dimensions_fit(ket.ld(), old.ld(), bra.ld(), destination.ld())) {
            block_contraction_gemm(1.0,
                                   vm::linalg::detail::submatrix_prevalidated(
                                       vm::linalg::view(ket), ket_row, 0U, kl_size, kr_size),
                                   vm::linalg::view(old), 0.0,
                                   vm::linalg::column_major_view(scratch.data(), kl_size, br_size));
            block_contraction_gemm(alpha,
                                   vm::linalg::column_major_view(scratch.data(), kl_size, br_size),
                                   vm::linalg::transpose(vm::linalg::detail::submatrix_prevalidated(
                                       vm::linalg::view(bra), bra_row, 0U, bl_size, br_size)),
                                   1.0, vm::linalg::view(destination));
            return;
        }
        // T(kl,br) = sum_kr K(kl,kr) R(kr,br).
        for (std::size_t br = 0; br < br_size; ++br)
            for (std::size_t kr = 0; kr < kr_size; ++kr) {
                const double value = r[kr + br * old.ld()];
                for (std::size_t kl = 0; kl < kl_size; ++kl) {
                    scratch[kl + br * kl_size] += k[kl + kr * ket.ld()] * value;
                }
            }
        for (std::size_t bl = 0; bl < bl_size; ++bl)
            for (std::size_t kl = 0; kl < kl_size; ++kl) {
                double accumulated = 0.0;
                for (std::size_t br = 0; br < br_size; ++br) {
                    accumulated += scratch[kl + br * kl_size] * b[bl + br * bra.ld()];
                }
                d[kl + bl * destination.ld()] += alpha * accumulated;
            }
        return;
    }
    if (use_block_contraction_blas(kr_size, bl_size, br_size) &&
        use_block_contraction_blas(kl_size, bl_size, kr_size) &&
        block_contraction_blas_dimensions_fit(old.ld(), bra.ld(), ket.ld(), destination.ld())) {
        block_contraction_gemm(1.0, vm::linalg::view(old),
                               vm::linalg::transpose(vm::linalg::detail::submatrix_prevalidated(
                                   vm::linalg::view(bra), bra_row, 0U, bl_size, br_size)),
                               0.0,
                               vm::linalg::column_major_view(scratch.data(), kr_size, bl_size));
        block_contraction_gemm(alpha,
                               vm::linalg::detail::submatrix_prevalidated(
                                   vm::linalg::view(ket), ket_row, 0U, kl_size, kr_size),
                               vm::linalg::column_major_view(scratch.data(), kr_size, bl_size), 1.0,
                               vm::linalg::view(destination));
        return;
    }
    // T(kr,bl) = sum_br R(kr,br) B(bl,br).
    for (std::size_t bl = 0; bl < bl_size; ++bl)
        for (std::size_t br = 0; br < br_size; ++br) {
            const double value = b[bl + br * bra.ld()];
            for (std::size_t kr = 0; kr < kr_size; ++kr) {
                scratch[kr + bl * kr_size] += r[kr + br * old.ld()] * value;
            }
        }
    for (std::size_t bl = 0; bl < bl_size; ++bl)
        for (std::size_t kl = 0; kl < kl_size; ++kl) {
            double accumulated = 0.0;
            for (std::size_t kr = 0; kr < kr_size; ++kr) {
                accumulated += k[kl + kr * ket.ld()] * scratch[kr + bl * kr_size];
            }
            d[kl + bl * destination.ld()] += alpha * accumulated;
        }
}

#undef VM_VIBEMAQUIS_CONTRACTION_ALWAYS_INLINE

} // namespace vibemaquis::detail

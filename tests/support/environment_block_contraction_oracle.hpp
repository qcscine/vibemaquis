#pragma once

#include "block_contraction.hpp"

namespace vibemaquis::detail {

enum class BlockContractionOrder { left_first, right_first };

[[nodiscard]] inline BlockContractionOrder choose_block_contraction_order(std::size_t ket_left,
                                                                          std::size_t ket_right,
                                                                          std::size_t bra_left,
                                                                          std::size_t bra_right) {
    const std::size_t left_cost =
        checked_contraction_sum(checked_contraction_cost(bra_left, ket_right, ket_left),
                                checked_contraction_cost(bra_left, bra_right, ket_right));
    const std::size_t right_cost =
        checked_contraction_sum(checked_contraction_cost(ket_left, bra_right, ket_right),
                                checked_contraction_cost(bra_left, bra_right, ket_left));
    return left_cost <= right_cost ? BlockContractionOrder::left_first
                                   : BlockContractionOrder::right_first;
}

[[nodiscard]] inline std::size_t
block_contraction_scratch_size(BlockContractionOrder order, std::size_t ket_left,
                               std::size_t ket_right, std::size_t bra_left, std::size_t bra_right) {
    return order == BlockContractionOrder::left_first
               ? checked_contraction_product(bra_left, ket_right)
               : checked_contraction_product(ket_left, bra_right);
}

// Compute the first stage of L^T X R. X may be a row slice of a larger
// column-major matrix, so its leading dimension comes from the owner.
template <class LeftMatrix, class RightMatrix>
inline void contract_blocks_first_stage(const LeftMatrix& left, const DenseMatrix<double>& input,
                                        std::size_t input_row, std::size_t input_column,
                                        const RightMatrix& right, BlockContractionOrder order,
                                        std::span<double> scratch) {
    const std::size_t ket_left = left.rows();
    const std::size_t bra_left = left.cols();
    const std::size_t ket_right = right.rows();
    const std::size_t bra_right = right.cols();
    VM_INVARIANT(contraction_slice_fits(input_row, ket_left, input.rows()) &&
                     contraction_slice_fits(input_column, ket_right, input.cols()),
                 "vibemaquis first-stage block contraction has incompatible extents");
    const std::size_t required =
        block_contraction_scratch_size(order, ket_left, ket_right, bra_left, bra_right);
    VM_INVARIANT(scratch.size() >= required,
                 "vibemaquis first-stage block contraction scratch is too small");
    std::fill_n(scratch.data(), required, 0.0);

    const double* const input_data = input.data() + input_row + input_column * input.ld();
    if (order == BlockContractionOrder::left_first) {
        const double* const left_data = left.data();
        if (use_block_contraction_blas(bra_left, ket_right, ket_left) &&
            block_contraction_blas_dimensions_fit(left.ld(), input.ld())) {
            block_contraction_gemm(
                1.0, vm::linalg::transpose(vm::linalg::view(left)),
                vm::linalg::detail::submatrix_prevalidated(vm::linalg::view(input), input_row,
                                                           input_column, ket_left, ket_right),
                0.0, vm::linalg::column_major_view(scratch.data(), bra_left, ket_right));
            return;
        }
        for (std::size_t kr = 0; kr < ket_right; ++kr)
            for (std::size_t kl = 0; kl < ket_left; ++kl) {
                const double value = input_data[kl + kr * input.ld()];
                for (std::size_t bl = 0; bl < bra_left; ++bl)
                    scratch[bl + kr * bra_left] += left_data[kl + bl * left.ld()] * value;
            }
        return;
    }

    if (use_block_contraction_blas(ket_left, bra_right, ket_right) &&
        block_contraction_blas_dimensions_fit(input.ld(), right.ld())) {
        block_contraction_gemm(1.0,
                               vm::linalg::detail::submatrix_prevalidated(vm::linalg::view(input),
                                                                          input_row, input_column,
                                                                          ket_left, ket_right),
                               vm::linalg::view(right), 0.0,
                               vm::linalg::column_major_view(scratch.data(), ket_left, bra_right));
        return;
    }
    const double* const right_data = right.data();
    for (std::size_t br = 0; br < bra_right; ++br)
        for (std::size_t kr = 0; kr < ket_right; ++kr) {
            const double value = right_data[kr + br * right.ld()];
            for (std::size_t kl = 0; kl < ket_left; ++kl)
                scratch[kl + br * ket_left] += input_data[kl + kr * input.ld()] * value;
        }
}

// Accumulate the second stage into Y. Y may also be a row slice.
template <class LeftMatrix, class RightMatrix>
inline void contract_blocks_second_stage(const LeftMatrix& left, const RightMatrix& right,
                                         DenseMatrix<double>& output, std::size_t output_row,
                                         std::size_t output_column, double alpha,
                                         BlockContractionOrder order,
                                         std::span<const double> scratch) {
    const std::size_t ket_left = left.rows();
    const std::size_t bra_left = left.cols();
    const std::size_t ket_right = right.rows();
    const std::size_t bra_right = right.cols();
    VM_INVARIANT(contraction_slice_fits(output_row, bra_left, output.rows()) &&
                     contraction_slice_fits(output_column, bra_right, output.cols()),
                 "vibemaquis second-stage block contraction has incompatible extents");
    const std::size_t required =
        block_contraction_scratch_size(order, ket_left, ket_right, bra_left, bra_right);
    VM_INVARIANT(scratch.size() >= required,
                 "vibemaquis second-stage block contraction scratch is too small");

    double* const output_data = output.data() + output_row + output_column * output.ld();
    if (order == BlockContractionOrder::left_first) {
        if (use_block_contraction_blas(bra_left, bra_right, ket_right) &&
            block_contraction_blas_dimensions_fit(right.ld(), output.ld())) {
            block_contraction_gemm(
                alpha, vm::linalg::column_major_view(scratch.data(), bra_left, ket_right),
                vm::linalg::view(right), 1.0,
                vm::linalg::detail::submatrix_prevalidated(vm::linalg::view(output), output_row,
                                                           output_column, bra_left, bra_right));
            return;
        }
        const double* const right_data = right.data();
        for (std::size_t br = 0; br < bra_right; ++br)
            for (std::size_t bl = 0; bl < bra_left; ++bl) {
                double accumulated = 0.0;
                for (std::size_t kr = 0; kr < ket_right; ++kr)
                    accumulated += scratch[bl + kr * bra_left] * right_data[kr + br * right.ld()];
                output_data[bl + br * output.ld()] += alpha * accumulated;
            }
        return;
    }

    const double* const left_data = left.data();
    if (use_block_contraction_blas(bra_left, bra_right, ket_left) &&
        block_contraction_blas_dimensions_fit(left.ld(), output.ld())) {
        block_contraction_gemm(
            alpha, vm::linalg::transpose(vm::linalg::view(left)),
            vm::linalg::column_major_view(scratch.data(), ket_left, bra_right), 1.0,
            vm::linalg::detail::submatrix_prevalidated(vm::linalg::view(output), output_row,
                                                       output_column, bra_left, bra_right));
        return;
    }
    for (std::size_t br = 0; br < bra_right; ++br)
        for (std::size_t bl = 0; bl < bra_left; ++bl) {
            double accumulated = 0.0;
            for (std::size_t kl = 0; kl < ket_left; ++kl)
                accumulated += left_data[kl + bl * left.ld()] * scratch[kl + br * ket_left];
            output_data[bl + br * output.ld()] += alpha * accumulated;
        }
}

// Accumulate Y += alpha * L^T * X * R. All symmetry and route discovery must
// happen before entering this numerical kernel.
template <class LeftMatrix, class RightMatrix>
inline void contract_blocks(const LeftMatrix& left, const DenseMatrix<double>& input,
                            std::size_t input_row, std::size_t input_column,
                            const RightMatrix& right, DenseMatrix<double>& output,
                            std::size_t output_row, std::size_t output_column, double alpha,
                            BlockContractionOrder order, std::span<double> scratch) {
    contract_blocks_first_stage(left, input, input_row, input_column, right, order, scratch);
    contract_blocks_second_stage(left, right, output, output_row, output_column, alpha, order,
                                 scratch);
}

} // namespace vibemaquis::detail

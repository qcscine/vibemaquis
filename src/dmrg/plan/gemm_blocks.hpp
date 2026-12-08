#pragma once

#include "dmrg/plan/execution.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace vibemaquis::plan {

// cuBLAS pointer-batched DGEMM uses an undocumented host loop for m/n >= 65535 * 16
// (the other extent > 1), which synchronizes and fails CUDA graph capture. Observed with
// cuBLAS 12.9, 13.1 and 13.2 (N2 D7000); N2 D6144 exposed the missing guard again.
// Keep a factor-2 margin for every GEMM kind. The GPU capture test at this maximum and its
// transpose fails if a future cuBLAS version lowers the threshold.
inline constexpr Word max_gemm_extent = Word{65535U} * 8U;

struct GemmBlock {
    Word row, column, m, n;
};

// Output rectangles retain the original leading dimensions and the complete contraction k.
struct GemmBlocks {
    Word m, n;
    VM_PLAN_FN Word row_blocks() const { return m / max_gemm_extent + (m % max_gemm_extent != 0U); }
    VM_PLAN_FN Word count() const {
        return row_blocks() * (n / max_gemm_extent + (n % max_gemm_extent != 0U));
    }
    VM_PLAN_FN GemmBlock operator[](Word index) const {
        const Word row = (index % row_blocks()) * max_gemm_extent;
        const Word column = (index / row_blocks()) * max_gemm_extent;
        return {row, column, m - row < max_gemm_extent ? m - row : max_gemm_extent,
                n - column < max_gemm_extent ? n - column : max_gemm_extent};
    }
};

// Host-only validation, before any narrowing or vendor call (including during capture).
inline void check_gemm(const char* caller, bool transpose_a, Word m, Word n, Word k, Word lda,
                       Word ldb, Word ldc, Word batch, Word stride_a = 0U, Word stride_b = 0U,
                       Word stride_c = 0U, bool transpose_b = false) {
    constexpr auto int_max = Word(std::numeric_limits<int>::max());
    constexpr auto stride_max = Word(std::numeric_limits<long long>::max());
    if (m > max_gemm_extent || n > max_gemm_extent || k > int_max || batch > int_max ||
        lda > int_max || ldb > int_max || ldc > int_max ||
        lda < std::max<Word>(1U, transpose_a ? k : m) ||
        ldb < std::max<Word>(1U, transpose_b ? n : k) || ldc < std::max<Word>(1U, m) ||
        stride_a > stride_max || stride_b > stride_max || stride_c > stride_max)
        throw std::logic_error(std::string(caller) + ": invalid GEMM " + std::to_string(m) + " x " +
                               std::to_string(n) + " x " + std::to_string(k) + ", batch " +
                               std::to_string(batch) + ", ld " + std::to_string(lda) + "/" +
                               std::to_string(ldb) + "/" + std::to_string(ldc) + ", strides " +
                               std::to_string(stride_a) + "/" + std::to_string(stride_b) + "/" +
                               std::to_string(stride_c));
}

} // namespace vibemaquis::plan

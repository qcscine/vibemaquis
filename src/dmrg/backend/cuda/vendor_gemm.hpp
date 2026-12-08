#pragma once

#include "base/cuda_check.hpp"
#include "dmrg/plan/gemm_blocks.hpp"

#include <cublas_v2.h>

// The CUDA backend's only vendor GEMM call site. Keep wide planner dimensions until checked.
namespace vibemaquis::plan_gpu {

inline void gemm(cublasHandle_t handle, bool transpose_a, plan::Word m, plan::Word n, plan::Word k,
                 const double* alpha, const double* a, plan::Word lda, const double* b,
                 plan::Word ldb, const double* beta, double* c, plan::Word ldc, const char* caller,
                 bool transpose_b = false) {
    plan::check_gemm(caller, transpose_a, m, n, k, lda, ldb, ldc, 1U, 0U, 0U, 0U, transpose_b);
    cuda_detail::check(cublasDgemm(handle, transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                   transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, int(m), int(n), int(k),
                                   alpha, a, int(lda), b, int(ldb), beta, c, int(ldc)),
                       caller);
}

inline void gemm_batched(cublasHandle_t handle, bool transpose_a, plan::Word m, plan::Word n,
                         plan::Word k, const double* alpha, const double* const* a, plan::Word lda,
                         const double* const* b, plan::Word ldb, const double* beta,
                         double* const* c, plan::Word ldc, plan::Word batch, const char* caller) {
    plan::check_gemm(caller, transpose_a, m, n, k, lda, ldb, ldc, batch);
    cuda_detail::check(cublasDgemmBatched(handle, transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                          CUBLAS_OP_N, int(m), int(n), int(k), alpha, a, int(lda),
                                          b, int(ldb), beta, c, int(ldc), int(batch)),
                       caller);
}

inline void gemm_strided_batched(cublasHandle_t handle, bool transpose_a, plan::Word m,
                                 plan::Word n, plan::Word k, const double* alpha, const double* a,
                                 plan::Word lda, plan::Word stride_a, const double* b,
                                 plan::Word ldb, plan::Word stride_b, const double* beta, double* c,
                                 plan::Word ldc, plan::Word stride_c, plan::Word batch,
                                 const char* caller) {
    plan::check_gemm(caller, transpose_a, m, n, k, lda, ldb, ldc, batch, stride_a, stride_b,
                     stride_c);
    cuda_detail::check(cublasDgemmStridedBatched(
                           handle, transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, int(m),
                           int(n), int(k), alpha, a, int(lda), static_cast<long long>(stride_a), b,
                           int(ldb), static_cast<long long>(stride_b), beta, c, int(ldc),
                           static_cast<long long>(stride_c), int(batch)),
                       caller);
}

} // namespace vibemaquis::plan_gpu

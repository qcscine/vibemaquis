#pragma once

#include "base/cuda_check.hpp"
#include "dmrg/plan/calls.hpp"
#include "dmrg/plan/gemm_blocks.hpp"

#include <cublas_v2.h>

// The CUDA backend's only vendor GEMM call site. Keep wide planner dimensions until checked.
namespace vibemaquis::plan_gpu {

// Prepare host descriptors once; independent shape classes share one library submission.
struct GroupedGemms {
    plan::Index first = 0;
    std::vector<cublasOperation_t> transa, transb;
    std::vector<int> m, n, k, lda, ldb, ldc, count;
    std::vector<double> alpha, beta;
    GroupedGemms(const plan::Calls& calls, std::size_t begin, std::size_t end) {
        if (begin >= end || end > calls.keys.size() || calls.first.size() != calls.keys.size() ||
            calls.count.size() != calls.keys.size() ||
            end - begin > std::size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("grouped GEMM call range is invalid");
        first = calls.first[begin];
        auto next = first;
        for (auto r = begin; r < end; ++r) {
            const auto* key = calls.keys[r].w;
            if (next < 0 || calls.first[r] != next || calls.count[r] <= 0 ||
                calls.count[r] > std::numeric_limits<plan::Index>::max() - next)
                throw std::invalid_argument("grouped GEMM pointer ranges are not contiguous");
            plan::check_gemm("grouped GEMMs", key[2] != 0, key[4], key[5], key[6], key[7], key[8],
                             key[9], plan::Word(calls.count[r]), 0, 0, 0, key[10] != 0);
            next += calls.count[r];
            transa.push_back(key[2] ? CUBLAS_OP_T : CUBLAS_OP_N);
            transb.push_back(key[10] ? CUBLAS_OP_T : CUBLAS_OP_N);
            m.push_back(int(key[4]));
            n.push_back(int(key[5]));
            k.push_back(int(key[6]));
            lda.push_back(int(key[7]));
            ldb.push_back(int(key[8]));
            ldc.push_back(int(key[9]));
            count.push_back(int(calls.count[r]));
            alpha.push_back(plan::as_double(key[11]));
            beta.push_back(key[3] ? 1.0 : 0.0);
        }
    }
    void launch(cublasHandle_t handle, const plan::Calls& calls) const {
        cuda_detail::check(cublasDgemmGroupedBatched(handle, transa.data(), transb.data(), m.data(),
                                                     n.data(), k.data(), alpha.data(),
                                                     calls.a + first, lda.data(), calls.b + first,
                                                     ldb.data(), beta.data(), calls.c + first,
                                                     ldc.data(), int(count.size()), count.data()),
                           "grouped GEMMs");
    }
};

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
                         double* const* c, plan::Word ldc, plan::Word batch, const char* caller,
                         bool transpose_b = false) {
    plan::check_gemm(caller, transpose_a, m, n, k, lda, ldb, ldc, batch, 0U, 0U, 0U, transpose_b);
    cuda_detail::check(cublasDgemmBatched(handle, transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                          transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, int(m), int(n),
                                          int(k), alpha, a, int(lda), b, int(ldb), beta, c,
                                          int(ldc), int(batch)),
                       caller);
}

inline void gemm_strided_batched(cublasHandle_t handle, bool transpose_a, plan::Word m,
                                 plan::Word n, plan::Word k, const double* alpha, const double* a,
                                 plan::Word lda, plan::Word stride_a, const double* b,
                                 plan::Word ldb, plan::Word stride_b, const double* beta, double* c,
                                 plan::Word ldc, plan::Word stride_c, plan::Word batch,
                                 const char* caller, bool transpose_b = false) {
    plan::check_gemm(caller, transpose_a, m, n, k, lda, ldb, ldc, batch, stride_a, stride_b,
                     stride_c, transpose_b);
    cuda_detail::check(
        cublasDgemmStridedBatched(handle, transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                  transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, int(m), int(n), int(k),
                                  alpha, a, int(lda), static_cast<long long>(stride_a), b, int(ldb),
                                  static_cast<long long>(stride_b), beta, c, int(ldc),
                                  static_cast<long long>(stride_c), int(batch)),
        caller);
}

} // namespace vibemaquis::plan_gpu

#pragma once

#include "dmrg/plan/execution.hpp"
#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"
#include "linalg/host.hpp"

#include <atomic>

// GEMMs of the planners' host executors.
namespace vibemaquis::plan {

// C = op(A) op(B), or C += op(A) op(B), column-major. Small products run in loops: below 1024
// multiply-adds (8192 with A transposed) the vendor's buffer lock costs more.
inline void host_gemm(bool transpose_a, Word m, Word n, Word k, const double* a, Word lda,
                      const double* b, Word ldb, bool accumulate, double* c, Word ldc,
                      double alpha = 1.0, bool transpose_b = false) {
    if (m == 0U || n == 0U)
        return;
    if (m * n * k <= (transpose_a ? 8192U : 1024U)) {
        for (Word j = 0; j < n; ++j)
            for (Word i = 0; i < m; ++i) {
                double value = 0.0;
                for (Word p = 0; p < k; ++p)
                    value += (transpose_a ? a[p + lda * i] : a[i + lda * p]) *
                             b[transpose_b ? j + ldb * p : p + ldb * j];
                double& out = c[i + ldc * j];
                out = accumulate ? out + alpha * value : alpha * value;
            }
        return;
    }
    vm::linalg::PreparedGemm(m, n, k, transpose_a, transpose_b, lda, ldb, ldc)
        .apply(alpha, a, b, accumulate ? 1.0 : 0.0, c);
}

// body(i) for every i below count over the executor's lanes, each taking the next index as it
// finishes one and calling BLAS on one thread; in order on this thread without an executor.
template <class Body>
void host_for(vm::execution::TaskExecutor* executor, Index count, const Body& body) {
    if (executor == nullptr || executor->nlanes() < 2U || count < 2) {
        for (Index i = 0; i < count; ++i)
            body(i);
        return;
    }
    std::atomic<Index> next{0};
    executor->execute([&](std::size_t) {
        const vm::linalg::SingleThreadedBlas one_thread;
        for (Index i = next.fetch_add(1, std::memory_order_relaxed); i < count;
             i = next.fetch_add(1, std::memory_order_relaxed))
            body(i);
    });
}

} // namespace vibemaquis::plan

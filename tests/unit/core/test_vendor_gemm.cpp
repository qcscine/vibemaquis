#include "dmrg/backend/cuda/vendor_gemm.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <vector>

namespace {
struct CaptureGemm {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    void* workspace = nullptr;
    double *a = nullptr, *b = nullptr, *c = nullptr;
    const double **ap = nullptr, **bp = nullptr;
    double** cp = nullptr;
    ~CaptureGemm() {
        (void)cudaStreamSynchronize(stream);
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGraphDestroy(graph);
        (void)cublasDestroy(blas);
        for (void* p :
             {workspace, static_cast<void*>(a), static_cast<void*>(b), static_cast<void*>(c),
              static_cast<void*>(ap), static_cast<void*>(bp), static_cast<void*>(cp)})
            (void)cudaFree(p);
        (void)cudaStreamDestroy(stream);
    }
};
} // namespace

TEST_CASE("vendor GEMMs capture at the allowed maximum extent and its transpose", "[cuda][gemm]") {
    using namespace vibemaquis;
    using plan::Word;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    for (const bool wide : {false, true})
        for (const bool transpose_a : {false, true})
            for (int kind = 0; kind < 3; ++kind) {
                CAPTURE(wide, transpose_a, kind);
                CaptureGemm g;
                REQUIRE(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking) == cudaSuccess);
                REQUIRE(cublasCreate(&g.blas) == CUBLAS_STATUS_SUCCESS);
                REQUIRE(cublasSetStream(g.blas, g.stream) == CUBLAS_STATUS_SUCCESS);
                constexpr std::size_t workspace_bytes = std::size_t{32U} << 20U;
                REQUIRE(cudaMalloc(&g.workspace, workspace_bytes) == cudaSuccess);
                REQUIRE(cublasSetWorkspace(g.blas, g.workspace, workspace_bytes) ==
                        CUBLAS_STATUS_SUCCESS);
                const Word m = wide ? 2U : plan::max_gemm_extent;
                const Word n = wide ? plan::max_gemm_extent : 2U;
                const Word k = 3U, lda = transpose_a ? k : m;
                const Word as = m * k, bs = k * n, cs = m * n;
                constexpr Word batch = 2U;
                std::vector<double> a(as * batch, 2.0), b(bs * batch, 3.0), c(cs * batch, 7.0);
                REQUIRE(cudaMalloc(&g.a, a.size() * sizeof(double)) == cudaSuccess);
                REQUIRE(cudaMalloc(&g.b, b.size() * sizeof(double)) == cudaSuccess);
                REQUIRE(cudaMalloc(&g.c, c.size() * sizeof(double)) == cudaSuccess);
                REQUIRE(cudaMemcpy(g.a, a.data(), a.size() * sizeof(double),
                                   cudaMemcpyHostToDevice) == cudaSuccess);
                REQUIRE(cudaMemcpy(g.b, b.data(), b.size() * sizeof(double),
                                   cudaMemcpyHostToDevice) == cudaSuccess);
                REQUIRE(cudaMemcpy(g.c, c.data(), c.size() * sizeof(double),
                                   cudaMemcpyHostToDevice) == cudaSuccess);
                const double* ap[]{g.a, g.a + as};
                const double* bp[]{g.b, g.b + bs};
                double* cp[]{g.c, g.c + cs};
                REQUIRE(cudaMalloc(&g.ap, sizeof(ap)) == cudaSuccess);
                REQUIRE(cudaMalloc(&g.bp, sizeof(bp)) == cudaSuccess);
                REQUIRE(cudaMalloc(&g.cp, sizeof(cp)) == cudaSuccess);
                REQUIRE(cudaMemcpy(g.ap, ap, sizeof(ap), cudaMemcpyHostToDevice) == cudaSuccess);
                REQUIRE(cudaMemcpy(g.bp, bp, sizeof(bp), cudaMemcpyHostToDevice) == cudaSuccess);
                REQUIRE(cudaMemcpy(g.cp, cp, sizeof(cp), cudaMemcpyHostToDevice) == cudaSuccess);
                const double one = 1.0;
                REQUIRE(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal) ==
                        cudaSuccess);
                if (kind == 0)
                    plan_gpu::gemm(g.blas, transpose_a, m, n, k, &one, g.a, lda, g.b, k, &one, g.c,
                                   m, "capture plain");
                else if (kind == 1)
                    plan_gpu::gemm_batched(g.blas, transpose_a, m, n, k, &one, g.ap, lda, g.bp, k,
                                           &one, g.cp, m, batch, "capture pointer-batched");
                else
                    plan_gpu::gemm_strided_batched(g.blas, transpose_a, m, n, k, &one, g.a, lda, as,
                                                   g.b, k, bs, &one, g.c, m, cs, batch,
                                                   "capture strided-batched");
                REQUIRE(cudaStreamEndCapture(g.stream, &g.graph) == cudaSuccess);
                REQUIRE(cudaGraphInstantiate(&g.exec, g.graph, 0) == cudaSuccess);
                REQUIRE(cudaGraphLaunch(g.exec, g.stream) == cudaSuccess);
                REQUIRE(cudaStreamSynchronize(g.stream) == cudaSuccess);
                REQUIRE(cudaMemcpy(c.data(), g.c, c.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost) == cudaSuccess);
                const auto end = c.begin() + std::ptrdiff_t(cs * (kind == 0 ? 1U : batch));
                CHECK(std::all_of(c.begin(), end, [](double x) { return x == 25.0; }));
                CHECK(std::all_of(end, c.end(), [](double x) { return x == 7.0; }));
            }
}

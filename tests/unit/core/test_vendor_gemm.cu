#include "dmrg/backend/cuda/planned_run.cuh"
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

TEST_CASE("action graph update rebinds pointers and scalars and retires unused graphs",
          "[cuda][gemm][graph]") {
    using namespace vibemaquis;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        SKIP("no CUDA device");
    CaptureGemm g;
    REQUIRE(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking) == cudaSuccess);
    REQUIRE(cublasCreate(&g.blas) == CUBLAS_STATUS_SUCCESS);
    REQUIRE(cublasSetStream(g.blas, g.stream) == CUBLAS_STATUS_SUCCESS);
    constexpr auto workspace_bytes = std::size_t{32} << 20U;
    REQUIRE(cudaMalloc(&g.workspace, workspace_bytes) == cudaSuccess);
    REQUIRE(cublasSetWorkspace(g.blas, g.workspace, workspace_bytes) == CUBLAS_STATUS_SUCCESS);
    const std::vector<double> a{1, 2, 3, 4, 5, 6, 7, 8}, b{2, 0, 0, 2, 3, 0, 0, 3};
    REQUIRE(cudaMalloc(&g.a, a.size() * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.b, b.size() * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.c, a.size() * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.a, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(g.b, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    const double* ap[]{g.a, g.a + 4, g.a + 4, g.a};
    const double* bp[]{g.b, g.b + 4, g.b + 4, g.b};
    double* cp[]{g.c, g.c + 4, g.c, g.c + 4};
    REQUIRE(cudaMalloc(&g.ap, sizeof(ap)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.bp, sizeof(bp)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.cp, sizeof(cp)) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.ap, ap, sizeof(ap), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.bp, bp, sizeof(bp), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.cp, cp, sizeof(cp), cudaMemcpyHostToDevice) == cudaSuccess);
    plan::Calls calls;
    calls.a = g.ap;
    calls.b = g.bp;
    calls.c = g.cp;
    calls.first = {0, 1};
    calls.count = {1, 1};
    calls.keys = {{{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 0, plan::as_word(1.)}},
                  {{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 0, plan::as_word(2.)}}};
    plan::ActionShare share;
    share.chunks = 1;
    plan_gpu::Lanes lanes;
    lanes.main = g.stream;
    lanes.main_blas = g.blas;
    plan_gpu::ActionGraphs graphs;
    for (unsigned pass = 0; pass < 2; ++pass) {
        if (pass) {
            calls.a = g.ap + 2;
            calls.b = g.bp + 2;
            calls.c = g.cp + 2;
            calls.keys[0].w[11] = plan::as_word(3.);
            calls.keys[1].w[11] = plan::as_word(4.);
            plan_gpu::ActionGraphs retained(std::move(graphs));
            graphs = std::move(retained);
        }
        graphs.capture(share, calls, lanes, true);
        CHECK(graphs.counts().captured == 1);
        CHECK(graphs.counts().updated == pass);
        CHECK(graphs.counts().instantiated == 1 - pass);
        CHECK(graphs.counts().retired == 0);
        graphs.launch(g.stream);
        REQUIRE(cudaStreamSynchronize(g.stream) == cudaSuccess);
        std::vector<double> actual(a.size());
        REQUIRE(cudaMemcpy(actual.data(), g.c, actual.size() * sizeof(double),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(actual[i] == (pass ? 9 * a[i + 4] : 2 * a[i]));
            CHECK(actual[i + 4] == (pass ? 8 * a[i] : 6 * a[i + 4]));
        }
    }
    share.chunks = 0;
    graphs.capture(share, calls, lanes, true);
    CHECK(graphs.counts().captured == 0);
    CHECK(graphs.counts().retired == 1);
    CHECK(graphs.stage1_submissions() == 0);
}

TEST_CASE("grouped vendor GEMMs preserve shapes transposes and coefficients", "[cuda][gemm]") {
    using namespace vibemaquis;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        SKIP("no CUDA device");
    CaptureGemm g;
    REQUIRE(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking) == cudaSuccess);
    REQUIRE(cublasCreate(&g.blas) == CUBLAS_STATUS_SUCCESS);
    REQUIRE(cublasSetStream(g.blas, g.stream) == CUBLAS_STATUS_SUCCESS);
    const std::vector<double> a{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, b{2, 1, 4, 3, 6, 5, 8, 7},
        initial(12, 3);
    REQUIRE(cudaMalloc(&g.a, a.size() * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.b, b.size() * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.c, initial.size() * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.a, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(g.b, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(g.c, initial.data(), initial.size() * sizeof(double),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    const double* ap[]{g.a, g.a + 6};
    const double* bp[]{g.b, g.b + 4};
    double* cp[]{g.c, g.c + 6};
    REQUIRE(cudaMalloc(&g.ap, sizeof(ap)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.bp, sizeof(bp)) == cudaSuccess);
    REQUIRE(cudaMalloc(&g.cp, sizeof(cp)) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.ap, ap, sizeof(ap), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.bp, bp, sizeof(bp), cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(g.cp, cp, sizeof(cp), cudaMemcpyHostToDevice) == cudaSuccess);
    plan::Calls calls;
    calls.a = g.ap;
    calls.b = g.bp;
    calls.c = g.cp;
    calls.first = {0, 1};
    calls.count = {1, 1};
    calls.keys = {{{0, 0, 0, 0, 3, 2, 2, 3, 2, 3, 0, plan::as_word(2.)}},
                  {{0, 0, 1, 1, 3, 2, 2, 2, 2, 3, 1, plan::as_word(-1.)}}};
    const plan_gpu::GroupedGemms groups(calls, 0, 2);
    for (const bool captured : {false, true}) {
        REQUIRE(cudaMemcpy(g.c, initial.data(), initial.size() * sizeof(double),
                           cudaMemcpyHostToDevice) == cudaSuccess);
        if (captured)
            REQUIRE(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal) ==
                    cudaSuccess);
        groups.launch(g.blas, calls);
        if (captured) {
            REQUIRE(cudaStreamEndCapture(g.stream, &g.graph) == cudaSuccess);
            REQUIRE(cudaGraphInstantiate(&g.exec, g.graph, 0) == cudaSuccess);
            REQUIRE(cudaGraphLaunch(g.exec, g.stream) == cudaSuccess);
        }
        REQUIRE(cudaStreamSynchronize(g.stream) == cudaSuccess);
        std::vector<double> actual(initial.size());
        REQUIRE(cudaMemcpy(actual.data(), g.c, actual.size() * sizeof(double),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        for (unsigned group = 0; group < 2; ++group)
            for (unsigned col = 0; col < 2; ++col)
                for (unsigned row = 0; row < 3; ++row) {
                    double sum = 0;
                    for (unsigned q = 0; q < 2; ++q)
                        sum += a[group * 6 + (group ? q + row * 2 : row + q * 3)] *
                               b[group * 4 + (group ? col + q * 2 : q + col * 2)];
                    CHECK(actual[group * 6 + row + col * 3] == (group ? 3 - sum : 2 * sum));
                }
    }
    calls.first[1] = 2;
    CHECK_THROWS_AS(plan_gpu::GroupedGemms(calls, 0, 2), std::invalid_argument);
    calls.first[1] = 1;
    calls.keys[1].w[6] = plan::Word(std::numeric_limits<int>::max()) + 1;
    CHECK_THROWS_AS(plan_gpu::GroupedGemms(calls, 0, 2), std::logic_error);
}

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

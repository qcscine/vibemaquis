// A planned step share and action share (src/dmrg/plan) run on a GPU with cuBLAS: the planners'
// tables live in device memory.
#pragma once

#include "base/cuda_check.hpp"
#include "dmrg/backend/cuda/vendor_gemm.hpp"
#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_values.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace vibemaquis::plan_gpu {

using plan::Index;
using plan::Word;

inline unsigned blocks(Index count) {
    return static_cast<unsigned>(std::max<Index>(count, 1));
}

// ---- step -----------------------------------------------------------------------------------
// One block per pack slice, operand or combination; its threads take the elements in turn
// (plan/step_values.hpp).
__global__ inline void pack_values(plan::StepValueTables t, const double* site, double* packs,
                            Index count) {
    const Index s = blockIdx.x;
    if (s >= count)
        return;
    for (Word q = threadIdx.x; q < plan::slice_elements(t, s); q += blockDim.x)
        plan::pack_value(t, site, packs, s, q);
}
__global__ inline void operand_values(plan::StepValueTables t, const double* site, double* operands,
                               Index count) {
    const Index o = blockIdx.x;
    if (o >= count)
        return;
    for (Word q = threadIdx.x; q < plan::operand_elements(t, o); q += blockDim.x)
        plan::operand_value(t, site, operands, o, q);
}
__global__ inline void combine(const Word* combos, const Word* terms, const double* in, double* out,
                        bool accumulate) {
    const Index c = blockIdx.x;
    for (Word q = threadIdx.x; q < plan::combination_elements(combos, c); q += blockDim.x)
        plan::combine_value(combos, terms, in, out, accumulate, c, q);
}

// The step's stage-1 packs from the site and stage-2 operands from `operand_site` (the site's,
// or a bra's of the same blocks: a transition step).
inline void step_values(const plan::StepPlan& p, const double* site, const double* operand_site,
                        double* packs, double* operands, cudaStream_t stream) {
    const auto t = plan::value_tables(p);
    if (p.slices_count != 0)
        pack_values<<<blocks(p.slices_count), 128, 0, stream>>>(t, site, packs, p.slices_count);
    if (p.operands != 0)
        operand_values<<<blocks(p.operands), 128, 0, stream>>>(t, operand_site, operands,
                                                               p.operands);
}
// Dense entries (host copies): per column out (rows x targets) (=|+=) in W, one strided-batched
// GEMM over the columns.
inline void dense_gemms(const std::vector<Word>& dense, Index first, Index count,
                        const double* weights, const double* in, double* out, cublasHandle_t blas) {
    for (Index e = first; e < first + count; ++e) {
        // destination, source, rows, columns, destination column stride, sources, targets,
        // weights, source column stride, accumulate, destination and source member strides
        plan::list_dense_gemms(
            dense.data() + e * plan::step_detail::dense_words, [&](const Word* d) {
                const double one = 1.0, beta = d[9] != 0U ? 1.0 : 0.0;
                if (d[3] != 0U)
                    gemm_strided_batched(blas, false, d[2], d[6], d[5], &one, in + d[1], d[11],
                                         d[8], weights + d[7], d[5], 0U, &beta, out + d[0], d[10],
                                         d[4], d[3], "dense step GEMMs");
            });
    }
}
// Call r of `c`: one pointer-batched GEMM per 65535 entries.
inline void batched(const plan::Calls& c, std::size_t r, cublasHandle_t blas, bool transpose_a,
                    bool accumulate, const char* caller, double alpha = 1.0) {
    const Word* k = c.keys[r].w;
    const double one = 1.0, zero = 0.0;
    for (Index s = 0; s < c.count[r]; s += 65535) {
        const Index at = c.first[r] + s, n = std::min<Index>(65535, c.count[r] - s);
        gemm_batched(blas, transpose_a, k[4], k[5], k[6], &alpha, c.a + at, k[7], c.b + at, k[8],
                     accumulate ? &one : &zero, c.c + at, k[9], Word(n), caller);
    }
}
// A step's calls of destination round `round` (keys: round, batch, stage, ...).
inline void launch_step(const plan::Calls& c, cublasHandle_t blas, Word round) {
    for (std::size_t r = 0; r < c.keys.size(); ++r)
        if (c.keys[r].w[0] == round)
            batched(c, r, blas, false,
                    c.keys[r].w[2] == plan::step_accumulate || c.keys[r].w[2] == plan::step_open,
                    "step GEMMs",
                    c.keys[r].w[2] == plan::step_open ? plan::as_double(c.keys[r].w[1]) : 1.0);
}

// ---- action ---------------------------------------------------------------------------------
// One block per diagonal term: its members' diagonals into the tile stacks (ActionShare::
// diagonal_gather): alpha L_m(i, i) at a + (k + m) + K i, R_m(j, j) at b + j + cols (k + m).
__global__ inline void diagonal_gather(const Word* terms, const Word* gather, plan::ActionArenas arenas,
                                double* a, double* b) {
    const Word* d = terms + blockIdx.x * plan::action_detail::diagonal_words;
    const Word* g = gather + blockIdx.x * 4;
    const Word rows = d[1], cols = d[2], members = d[10], k = g[2], depth = g[3];
    const double alpha = plan::as_double(d[3]);
    const double* l = arenas[d[4]] + d[5];
    const double* r = arenas[d[7]] + d[8];
    for (Word q = threadIdx.x; q < rows * members; q += blockDim.x) {
        const Word i = q / members, m = q % members;
        a[g[0] + (k + m) + depth * i] = alpha * l[i + i * d[6] + m * rows];
    }
    for (Word q = threadIdx.x; q < cols * members; q += blockDim.x) {
        const Word m = q / cols, j = q % cols;
        b[g[1] + j + cols * (k + m)] = r[j + j * d[9] + m * cols];
    }
}

// The apply's streams: the device's main stream and `apply_lanes` more, each with its cuBLAS
// handle and a fixed workspace (captured cuBLAS calls must not allocate).
inline constexpr int apply_lanes = 32;
inline constexpr std::size_t lane_workspace = std::size_t{32U} << 20U;
struct Lanes {
    cudaStream_t main = nullptr;
    cublasHandle_t main_blas = nullptr;
    std::vector<cudaStream_t> streams;
    std::vector<cublasHandle_t> blas;
    std::vector<cudaEvent_t> events; // [0] the fork, then one per lane
    std::vector<void*> workspaces;
};
inline void destroy_lanes(Lanes& l) noexcept {
    for (auto h : l.blas)
        if (h != nullptr)
            (void)cublasDestroy(h);
    for (auto s : l.streams)
        if (s != nullptr)
            (void)cudaStreamDestroy(s);
    for (auto e : l.events)
        if (e != nullptr)
            (void)cudaEventDestroy(e);
    for (void* w : l.workspaces)
        (void)cudaFree(w);
    l = Lanes{};
}
// Lanes beside `main` and its handle `main_blas`, on the current device.
inline Lanes make_lanes(cudaStream_t main, cublasHandle_t main_blas) {
    Lanes l;
    l.main = main;
    l.main_blas = main_blas;
    const auto workspace = [&](cublasHandle_t h) {
        void* w = nullptr;
        cuda_detail::check_allocation(cudaMalloc(&w, lane_workspace), "allocate cuBLAS workspace",
                                      lane_workspace);
        l.workspaces.push_back(w);
        cuda_detail::check(cublasSetWorkspace(h, w, lane_workspace), "set cuBLAS workspace");
    };
    try { // each resource is in `l` as soon as it exists, so a failure releases all made
        workspace(main_blas);
        l.events.assign(apply_lanes + 1, nullptr);
        for (auto& e : l.events)
            cuda_detail::check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
                               "create event");
        for (int q = 0; q < apply_lanes; ++q) {
            auto& s = l.streams.emplace_back(nullptr);
            cuda_detail::check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking),
                               "create stream");
            auto& h = l.blas.emplace_back(nullptr);
            cuda_detail::check(cublasCreate(&h), "create handle");
            cuda_detail::check(cublasSetStream(h, s), "bind stream");
            workspace(h);
        }
    } catch (...) {
        destroy_lanes(l);
        throw;
    }
    return l;
}
// The calls of (chunk, phase) (keys: chunk, phase, transpose A, beta, ...): one batched call per
// shape class, dealt round-robin over the lanes between a fork and a join on the main stream.
inline void fan_out(const plan::Calls& c, const Lanes& l, Word chunk, Word phase) {
    cuda_detail::check(cudaEventRecord(l.events[0], l.main), "fork");
    for (auto s : l.streams)
        cuda_detail::check(cudaStreamWaitEvent(s, l.events[0], 0), "fork");
    std::size_t x = 0;
    for (std::size_t r = 0; r < c.keys.size(); ++r)
        if (c.keys[r].w[0] == chunk && c.keys[r].w[1] == phase)
            batched(c, r, l.blas[x++ % l.blas.size()], c.keys[r].w[2] != 0U, c.keys[r].w[3] != 0U,
                    "action GEMMs");
    for (std::size_t q = 0; q < l.streams.size(); ++q) {
        cuda_detail::check(cudaEventRecord(l.events[q + 1], l.streams[q]), "join");
        cuda_detail::check(cudaStreamWaitEvent(l.main, l.events[q + 1], 0), "join");
    }
}
// A prepared action's apply: per chunk and phase one graph, its calls fanned out over the lanes (a
// grouped call per phase ran stage 2 at two thirds of this rate).
class ActionGraphs {
public:
    ActionGraphs() = default;
    ActionGraphs(const ActionGraphs&) = delete;
    ActionGraphs& operator=(const ActionGraphs&) = delete;
    ~ActionGraphs() {
        for (auto g : graphs_)
            (void)cudaGraphExecDestroy(g);
    }
    void capture(const plan::ActionShare& share, const plan::Calls& calls, const Lanes& l) {
        for (Index chunk = 0; chunk < share.chunks; ++chunk)
            for (Word phase = 1; phase <= 3; ++phase) {
                const bool any = std::any_of(calls.keys.begin(), calls.keys.end(), [&](auto& k) {
                    return k.w[0] == Word(chunk) && k.w[1] == phase;
                });
                if (!any)
                    continue;
                cuda_detail::check(cudaStreamBeginCapture(l.main, cudaStreamCaptureModeThreadLocal),
                                   "begin capture");
                fan_out(calls, l, Word(chunk), phase);
                cudaGraph_t graph = nullptr;
                cuda_detail::check(cudaStreamEndCapture(l.main, &graph), "end capture");
                cudaGraphExec_t exec = nullptr;
                const auto status = cudaGraphInstantiate(&exec, graph, 0);
                (void)cudaGraphDestroy(graph);
                cuda_detail::check(status, "instantiate apply graph");
                graphs_.push_back(exec);
                phases_.push_back(phase);
            }
    }
    // The graphs in order; `entering(phase)` before each whose phase differs from the last's.
    void launch(cudaStream_t stream, const std::function<void(Word)>& entering = {}) const {
        Word last = 0;
        for (std::size_t i = 0; i < graphs_.size(); ++i) {
            if (entering && phases_[i] != last)
                entering(last = phases_[i]);
            cuda_detail::check(cudaGraphLaunch(graphs_[i], stream), "launch apply graph");
        }
    }

private:
    std::vector<cudaGraphExec_t> graphs_;
    std::vector<Word> phases_; // per graph: 1 stage 1, 2 stage 2, 3 finals
};
// Preparation: the mixes over the lanes, then the diagonal (cleared by the caller) as gathered
// stacks and tile GEMMs over the lanes.
inline void prepare_action(const plan::ActionShare& share, const plan::Calls& calls,
                           const plan::ActionArenas& arenas, const plan::Calls& diagonal, double* a,
                           double* b, const Lanes& l) {
    fan_out(calls, l, 0U, 0U);
    if (share.diagonal_count != 0) {
        diagonal_gather<<<blocks(share.diagonal_count), 128, 0, l.main>>>(
            share.diagonal, share.diagonal_gather, arenas, a, b);
        fan_out(diagonal, l, 0U, 0U);
    }
}

} // namespace vibemaquis::plan_gpu

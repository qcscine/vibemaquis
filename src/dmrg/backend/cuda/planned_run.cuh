// A planned step share and action share (src/dmrg/plan) run on a GPU with cuBLAS: the planners'
// tables live in device memory.
#pragma once

#include "base/cuda_check.hpp"
#include "dmrg/backend/cuda/vendor_gemm.hpp"
#include "dmrg/plan/action_share.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_values.hpp"
#include "execution/task_executor.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <span>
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
// Call r of `c`: one pointer-batched GEMM per 65535 entries.
inline void batched(const plan::Calls& c, std::size_t r, cublasHandle_t blas, bool transpose_a,
                    bool accumulate, const char* caller) {
    const Word* k = c.keys[r].w;
    const double one = 1.0, zero = 0.0, coefficient = plan::as_double(k[11]);
    for (Index s = 0; s < c.count[r]; s += 65535) {
        const Index at = c.first[r] + s, n = std::min<Index>(65535, c.count[r] - s);
        gemm_batched(blas, transpose_a, k[4], k[5], k[6], &coefficient, c.a + at, k[7], c.b + at,
                     k[8], accumulate ? &one : &zero, c.c + at, k[9], Word(n), caller, k[10] != 0U);
    }
}
// ---- action ---------------------------------------------------------------------------------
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
inline Lanes make_lanes(cudaStream_t main, cublasHandle_t main_blas,
                        std::span<void* const> borrowed = {}) {
    if (!borrowed.empty() && borrowed.size() != apply_lanes + 1)
        throw std::invalid_argument("capture workspace count differs from GEMM lanes");
    std::size_t next_workspace = 0;
    Lanes l;
    l.main = main;
    l.main_blas = main_blas;
    const auto workspace = [&](cublasHandle_t h) {
        void* w = nullptr;
        if (borrowed.empty()) {
            cuda_detail::check_allocation(cudaMalloc(&w, lane_workspace),
                                          "allocate cuBLAS workspace", lane_workspace);
            l.workspaces.push_back(w);
        } else
            w = borrowed[next_workspace++];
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
// One graph per chunk and phase; home stage 1 groups private calls, stage 2 retains lane fan-out.
class ActionGraphs {
public:
    struct Counts {
        std::size_t captured = 0, updated = 0, instantiated = 0, retired = 0, nodes = 0;
    };
    ActionGraphs() = default;
    ActionGraphs(const ActionGraphs&) = delete;
    ActionGraphs& operator=(const ActionGraphs&) = delete;
    ActionGraphs(ActionGraphs&& other) noexcept { swap(other); }
    ActionGraphs& operator=(ActionGraphs&& other) noexcept {
        if (this != &other) {
            clear();
            swap(other);
        }
        return *this;
    }
    ~ActionGraphs() { clear(); }
    void clear() noexcept {
        for (auto g : graphs_)
            (void)cudaGraphExecDestroy(g);
        graphs_.clear();
        stage1_.clear();
        phases_.clear();
        counts_ = {};
    }
    const Counts& counts() const { return counts_; }
    std::size_t stage1_submissions() const { return stage1_.size(); }
    void capture(const plan::ActionShare& share, const plan::Calls& calls, const Lanes& l,
                 bool group_stage1 = false) {
        // Captured grouped calls can reference these host descriptors until every exec is rebound.
        const auto previous = std::move(stage1_);
        stage1_.clear();
        phases_.clear();
        counts_ = {};
        try {
            for (Index chunk = 0; chunk < share.chunks; ++chunk)
                for (Word phase = 1; phase <= 3; ++phase) {
                    const auto matches = [&](const auto& k) {
                        return k.w[0] == Word(chunk) && k.w[1] == phase;
                    };
                    const auto first = std::find_if(calls.keys.begin(), calls.keys.end(), matches);
                    if (first == calls.keys.end())
                        continue;
                    if (group_stage1 && phase == 1) {
                        const auto last = std::find_if_not(first, calls.keys.end(), matches);
                        stage1_.emplace_back(calls, std::size_t(first - calls.keys.begin()),
                                             std::size_t(last - calls.keys.begin()));
                    }
                    cuda_detail::check(
                        cudaStreamBeginCapture(l.main, cudaStreamCaptureModeThreadLocal),
                        "begin capture");
                    if (group_stage1 && phase == 1)
                        stage1_.back().launch(l.main_blas, calls);
                    else
                        fan_out(calls, l, Word(chunk), phase);
                    cudaGraph_t graph = nullptr;
                    cuda_detail::check(cudaStreamEndCapture(l.main, &graph), "end capture");
                    const auto destroy = [](cudaGraph_t g) { (void)cudaGraphDestroy(g); };
                    const std::unique_ptr<CUgraph_st, decltype(destroy)> owned(graph, destroy);
                    std::size_t nodes = 0;
                    cuda_detail::check(cudaGraphGetNodes(graph, nullptr, &nodes),
                                       "count apply nodes");
                    counts_.nodes += nodes;
                    const auto at = phases_.size();
                    bool updated = false;
                    if (at < graphs_.size()) {
                        cudaGraphExecUpdateResultInfo result{};
                        const auto status = cudaGraphExecUpdate(graphs_[at], graph, &result);
                        if (status == cudaSuccess && result.result == cudaGraphExecUpdateSuccess) {
                            updated = true;
                            ++counts_.updated;
                        } else {
                            if (status != cudaErrorGraphExecUpdateFailure)
                                cuda_detail::check(status, "update apply graph");
                            else
                                (void)cudaGetLastError();
                            cuda_detail::check(cudaGraphExecDestroy(graphs_[at]),
                                               "retire apply graph");
                            graphs_[at] = nullptr;
                            ++counts_.retired;
                        }
                    }
                    if (!updated) {
                        cudaGraphExec_t exec = nullptr;
                        cuda_detail::check(cudaGraphInstantiate(&exec, graph, 0),
                                           "instantiate apply graph");
                        if (at == graphs_.size())
                            graphs_.push_back(exec);
                        else
                            graphs_[at] = exec;
                        ++counts_.instantiated;
                    }
                    phases_.push_back(phase);
                    ++counts_.captured;
                }
            while (graphs_.size() > phases_.size()) {
                cuda_detail::check(cudaGraphExecDestroy(graphs_.back()),
                                   "retire unused apply graph");
                graphs_.pop_back();
                ++counts_.retired;
            }
        } catch (...) {
            clear();
            throw;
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
    void swap(ActionGraphs& other) noexcept {
        graphs_.swap(other.graphs_);
        stage1_.swap(other.stage1_);
        phases_.swap(other.phases_);
        std::swap(counts_, other.counts_);
    }
    std::vector<cudaGraphExec_t> graphs_;
    std::vector<GroupedGemms> stage1_;
    std::vector<Word> phases_; // per graph: 1 stage 1, 2 stage 2, 3 finals
    Counts counts_;
};

} // namespace vibemaquis::plan_gpu

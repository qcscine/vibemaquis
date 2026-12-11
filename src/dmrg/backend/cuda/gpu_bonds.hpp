// One rank's action: home-view inputs, release call grouping and graph execution.
#pragma once
#include "dmrg/backend/action_counts.hpp"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/plan/gpu_home_action_diagonal.hpp"
#include "dmrg/plan/gpu_home_action_memory.hpp"
#include "dmrg/plan/gpu_home_action_schedule.hpp"

namespace vibemaquis::gpu_run {
namespace gpu_home_action_detail {
struct DeviceSource;
}
using plan::GpuHomeActionPlanningMemory;
struct ActionBond {
    Node& node;
    Gpu& gpu;
    Arena arena;
    GpuHomeActionPlanningMemory planning;
    std::shared_ptr<gpu_home_action_detail::DeviceSource> source;
    plan::ActionShare share;
    double* storage[2] = {};
    double *input = nullptr, *output = nullptr, *partial = nullptr, *stage = nullptr,
           *weights = nullptr, *mix = nullptr, *cache = nullptr, *zero = nullptr,
           *cached_singles = nullptr;
    Word cached_single_elements = 0, cached_scalar_elements = 0, mix_elements = 0,
         zero_elements = 0, extent = 0;
    plan::Calls calls;
    plan_gpu::ActionGraphs graphs;
    std::array<Word, 6> capture_resources{};
    std::array<double, 4> flops{};
    PhaseClock &clock, &exchange_clock;
    ActionBond(Node& n, Gpu& d)
        : node(n), gpu(d), arena(d.stream), graphs(std::move(d.action_graphs)), clock(d.clock),
          exchange_clock(d.exchange_clock) {}
    ~ActionBond() { gpu.action_graphs = std::move(graphs); }
    void apply();
    [[nodiscard]] PlannedActionCounts counts() const;
};
// Assembly uses the same per-rank action objects as apply; no alternate executor is retained.
std::vector<std::unique_ptr<ActionBond>> prepare_actions(Node&, Workers&, std::span<const Word>,
                                                         std::span<const plan::GpuHomeLayoutView>,
                                                         std::span<const plan::GpuHomeLayoutView>,
                                                         std::span<double* const>,
                                                         std::span<double* const>, Word, Word);
} // namespace vibemaquis::gpu_run

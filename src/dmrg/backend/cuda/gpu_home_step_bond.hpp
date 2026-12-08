#pragma once

#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/gpu_home_tables.hpp"

#include <array>
#include <functional>
#include <span>
#include <vector>

namespace vibemaquis::gpu_run {
struct Node;
class Workers;

struct GpuHomeStepCounts {
    std::array<double, 3> gemm_flops{};
    std::size_t transient_bytes = 0;
    std::array<std::size_t, 3> program_memory_bytes{}; // device, used pool, reserved pool
    double planning_seconds = 0;
};
struct GpuHomeStepFinal {
    BatchedLayout canonical;
    plan::Word cut = 0;
    bool right = false;
    std::vector<plan::Word> classes, blocks, slabs;
};
struct GpuHomeStepLayout {
    plan::GpuHomeLayout host;
    // Canonical physical indexing, local GPU order; owned by persistent boundary metadata.
    std::vector<plan::GpuHomeLayoutView> device;
};

// Source views use canonical source_stored indexing; expanded aliases are bound by the step.
// Borrows the engine's workers and canonical home arenas. All outputs are complete before
// return, including S/H reductions, crossover PQ and phase-C combinations.
// At a crossover, release_source precedes allocate_final: only complete AB and compact O(K)
// nonpair outputs survive that point. allocate_final returns global home bases owned by Engine.
[[nodiscard]] std::vector<GpuHomeStepCounts>
gpu_home_step(Node& node, Workers& workers, std::span<const plan::Word> words,
              std::span<const double> site, std::span<const double> bra,
              const BatchedLayout& source_stored, const plan::GpuHomeLayout& source_layout,
              std::span<const plan::GpuHomeLayoutView> source_views,
              std::span<double* const> source_values, plan::Word orbitals,
              const std::function<void()>& release_source,
              const std::function<GpuHomeStepLayout(const GpuHomeStepFinal&)>& plan_final,
              const std::function<std::vector<double*>()>& allocate_final);
} // namespace vibemaquis::gpu_run

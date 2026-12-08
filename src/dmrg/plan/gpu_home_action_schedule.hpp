#pragma once

#include "dmrg/plan/gpu_home_action_bind.hpp"
#include "dmrg/plan/gpu_home_mixes.hpp"

namespace vibemaquis::plan {
struct GpuHomeActionRemote {
    Word side = 0, owner = 0, offset = 0, elements = 0, cache = 0;
    OperatorFamily family = OperatorFamily::normal_scalar;
};
struct GpuHomeActionScheduleView {
    const GpuHomeReadPlacement *placements_a = nullptr, *placements_b = nullptr;
    const GpuHomeActionRemote* remotes = nullptr;
    Word calls = 0, remote_count = 0, cached_single_elements = 0, cached_scalar_elements = 0;
};

struct GpuHomeMixShape {
    Word offset = 0, rows = 0, cols = 0;
};
struct GpuHomeMixWork {
    Word side = 0, rows = 0, cols = 0, members = 0, from = 0, column_stride = 0, to = 0, wave = 0;
    bool transposed = false, pairs = false;
    Word weight = 0, column = 0; // Global mixed-column ordinal.
};
struct GpuHomeMixBatchView {
    Word end = 0, elements = 0, shape_count = 0, work_count = 0, weight_count = 0;
    const GpuHomeMixShape* shapes = nullptr;
    const GpuHomeMixWork* work = nullptr;
    const double* weights = nullptr;
};

// Frame and deep-K pack capacity in doubles. A pack holds at least one K row, and a group's K
// depth (its distinct sources) never exceeds the batch's terms, which can outnumber the outputs
// of a small bond.
inline Word gpu_home_mix_capacity(const GpuHomeMixBatchView& batch, std::size_t frame_bytes) {
    const Word frame = frame_bytes / sizeof(double);
    return std::max(
        {Word{1}, std::min(batch.elements, frame), std::min(batch.weight_count, frame)});
}

struct GpuHomeMixInputs {
    ActionPlan action;
    GpuHomeMixPlanView mixes;
    GpuHomeLayoutView left, right;
};

} // namespace vibemaquis::plan

#include "dmrg/plan/gpu_home_action_reads.hpp"
#include "dmrg/plan/gpu_home_mix_batch.hpp"

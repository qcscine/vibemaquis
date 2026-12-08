#pragma once

#include <cstddef>

namespace vibemaquis::plan {
// Explicit arena bytes; device high-water marks also include Thrust and driver scratch.
struct GpuHomeActionPlanningMemory {
    std::size_t layouts_bytes = 0, action_bytes = 0, dispatch_bytes = 0, mixes_bytes = 0,
                native_bytes = 0, share_bytes = 0, scalar_plan_bytes = 0, emission_bytes = 0,
                schedule_bytes = 0, binding_bytes = 0, retained_bytes = 0, call_scope_bytes = 0,
                pointer_entries = 0, mix_scratch_bytes = 0, mix_batch_bytes = 0, mix_work_bytes = 0,
                mix_work_prepare_bytes = 0, mix_exchange_bytes = 0, diagonal_scratch_bytes = 0;
    bool operator==(const GpuHomeActionPlanningMemory&) const = default;
};
} // namespace vibemaquis::plan

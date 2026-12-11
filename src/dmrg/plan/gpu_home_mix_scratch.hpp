#pragma once

#include "dmrg/plan/gpu_home_action_schedule.hpp"

namespace vibemaquis::plan {
struct GpuHomeMixScratchPlan {
    struct Buffer {
        Word region = 0, offset = 0;
    };
    std::vector<Buffer> buffers;
    Word allocated = 0;
};
// H.v stage/partial arrays are idle until preparation completes; their addresses stay captured.
inline GpuHomeMixScratchPlan gpu_home_mix_scratch(Word stage, Word partial, Word capacity,
                                                  Word count) {
    if (!capacity)
        throw std::invalid_argument("home mixed scratch capacity is empty");
    GpuHomeMixScratchPlan plan;
    plan.buffers.resize(std::size_t(count));
    Word used[2] = {};
    for (auto& buffer : plan.buffers) {
        if (capacity <= stage - used[0]) {
            buffer = {0, used[0]};
            used[0] += capacity;
        } else if (capacity <= partial - used[1]) {
            buffer = {1, used[1]};
            used[1] += capacity;
        } else {
            if (capacity > gpu_home_none - plan.allocated)
                throw std::overflow_error("home mixed scratch size overflow");
            buffer = {2, plan.allocated};
            plan.allocated += capacity;
        }
    }
    return plan;
}
} // namespace vibemaquis::plan

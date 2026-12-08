#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/plan/calls.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace vibemaquis {

// One share's work per apply from its listed action calls (key: chunk, phase, ..., m, n, k);
// phase 0, the mixes, runs once at preparation and is not counted.
[[nodiscard]] inline PlannedActionCounts share_counts(const plan::Calls& calls) {
    PlannedActionCounts counts;
    std::vector<double> chunk;
    for (std::size_t r = 0; r < calls.keys.size(); ++r) {
        const auto* k = calls.keys[r].w;
        if (k[1] == 0U)
            continue;
        const double flops = plan::flops_per_multiply_add * static_cast<double>(k[4]) *
                             static_cast<double>(k[5]) * static_cast<double>(k[6]) *
                             static_cast<double>(calls.count[r]);
        (k[1] == 1U ? counts.stage1 : k[1] == 2U ? counts.stage2 : counts.finals) += flops;
        if (chunk.size() <= k[0])
            chunk.resize(static_cast<std::size_t>(k[0]) + 1U, 0.0);
        chunk[static_cast<std::size_t>(k[0])] += flops;
        if (k[1] == 3U)
            counts.outputs += static_cast<std::size_t>(calls.count[r]);
    }
    if (!chunk.empty())
        counts.largest_chunk = *std::max_element(chunk.begin(), chunk.end());
    counts.largest_device = counts.stage1 + counts.stage2 + counts.finals;
    return counts;
}

// Adds a share's counts: work and outputs sum, the largest chunk and share are maxima.
inline void merge_counts(PlannedActionCounts& into, const PlannedActionCounts& share) {
    into.stage1 += share.stage1;
    into.stage2 += share.stage2;
    into.finals += share.finals;
    into.outputs += share.outputs;
    into.largest_chunk = std::max(into.largest_chunk, share.largest_chunk);
    into.largest_device = std::max(into.largest_device, share.largest_device);
}

} // namespace vibemaquis

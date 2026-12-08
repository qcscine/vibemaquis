#pragma once

#include "base/text.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vm::execution {

// Deterministic longest-processing-time assignment: stable descending work,
// then the least-loaded lane with stable lane ties.
[[nodiscard]] inline std::vector<std::vector<std::size_t>>
lane_schedule(std::span<const std::size_t> costs, std::size_t lanes) {
    if (lanes == 0U)
        throw std::invalid_argument("RDM lane count must be positive: got 0 lanes for " +
                                    vm::base::text(costs.size()) + " tasks");
    std::vector<std::vector<std::size_t>> schedule(lanes);
    std::vector<std::size_t> order(costs.size()), loads(lanes, 0U);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        return costs[left] > costs[right];
    });
    for (const auto item : order) {
        const auto lane =
            static_cast<std::size_t>(std::min_element(loads.begin(), loads.end()) - loads.begin());
        schedule[lane].push_back(item);
        loads[lane] = costs[item] > std::numeric_limits<std::size_t>::max() - loads[lane]
                          ? std::numeric_limits<std::size_t>::max()
                          : loads[lane] + costs[item];
    }
    return schedule;
}

} // namespace vm::execution

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace vibemaquis::measurement_detail {

[[nodiscard]] constexpr std::array<std::size_t, 2>
rdm_rank_one_representative(std::array<std::size_t, 2> axes) noexcept {
    const std::array<std::size_t, 2> reversed{axes[1], axes[0]};
    return std::min(axes, reversed);
}

[[nodiscard]] constexpr std::array<std::size_t, 4>
rdm_rank_two_representative(const std::array<std::size_t, 4>& axes) noexcept {
    const std::array<std::array<std::size_t, 4>, 4> orbit{
        axes, std::array<std::size_t, 4>{axes[1], axes[0], axes[3], axes[2]},
        std::array<std::size_t, 4>{axes[2], axes[3], axes[0], axes[1]},
        std::array<std::size_t, 4>{axes[3], axes[2], axes[1], axes[0]}};
    return *std::min_element(orbit.begin(), orbit.end());
}

} // namespace vibemaquis::measurement_detail

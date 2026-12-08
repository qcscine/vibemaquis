#pragma once

#include "dmrg/tensor/mps.hpp"

#include <algorithm>

namespace vibemaquis::detail {

[[nodiscard]] static bool same_index(const ReducedIndex& lhs, const ReducedIndex& rhs) noexcept {
    return lhs.size() == rhs.size() &&
           std::equal(lhs.sectors().begin(), lhs.sectors().end(), rhs.sectors().begin(),
                      [](const ReducedSector& a, const ReducedSector& b) {
                          return a.charge == b.charge && a.reduced_dimension == b.reduced_dimension;
                      });
}

} // namespace vibemaquis::detail

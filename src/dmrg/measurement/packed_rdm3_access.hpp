#pragma once

#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <vector>

namespace vibemaquis::detail {

class PackedRDM3Access {
public:
    // Takes `PackedRDM3::packed_size(norbitals)` values in packed order.
    [[nodiscard]] static PackedRDM3 make(std::vector<double>&& values, std::size_t norbitals);
};

} // namespace vibemaquis::detail

#pragma once

#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vibemaquis::detail {

class DenseRDMTensorAccess {
public:
    [[nodiscard]] static DenseRDMTensor make(std::vector<double>&& values, std::size_t norbitals,
                                             std::uint8_t particle_rank);
};

} // namespace vibemaquis::detail

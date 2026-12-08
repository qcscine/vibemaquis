#pragma once
// Test support: a generic MPO tensor for the dense oracles (production runs the
// normal/complementary operators on the planned engine).

#include "dmrg/hamiltonian/model.hpp"

#include <cstddef>
#include <vector>

namespace vibemaquis {

struct MpoEntry {
    std::size_t left = 0;
    std::size_t right = 0;
    LocalOperatorKind kind = LocalOperatorKind::identity;
    double coefficient = 0.0;
};

struct MpoTensor {
    std::vector<SpinDescriptor> left_spins;
    std::vector<SpinDescriptor> right_spins;
    std::vector<MpoEntry> entries;

    [[nodiscard]] std::size_t left_dimension() const noexcept { return left_spins.size(); }
    [[nodiscard]] std::size_t right_dimension() const noexcept { return right_spins.size(); }
};

} // namespace vibemaquis

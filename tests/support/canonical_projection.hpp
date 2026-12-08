#pragma once

#include "dmrg/hamiltonian/model.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace vibemaquis {

struct CanonicalProjectedPath {
    int two_rank = 0;
    std::vector<int> left_path;
    std::vector<int> right_path;
    double weight = 0.0; // coefficient-free CAR/CG weight

    friend bool operator==(const CanonicalProjectedPath&, const CanonicalProjectedPath&) = default;
};

// Offline/host coefficient compiler. The input coefficient is deliberately not
// accepted, so no source scalar can enter a projection edge.
[[nodiscard]] std::vector<CanonicalProjectedPath>
project_canonical_tagged_path(const TaggedTerm& term, std::size_t spatial_cut,
                              std::span<const PG> orbital_irreps);

// Unitary change of coupling tree for three doubled ranks:
// ((a x b)_ab x c)_total -> (a x (b x c)_bc)_total.
[[nodiscard]] double canonical_three_factor_recoupling(int a, int b, int c, int ab, int bc,
                                                       int total);

} // namespace vibemaquis

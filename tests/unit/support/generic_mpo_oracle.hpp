#pragma once

// Independent generic MPO reference retained only for scientific agreement tests.
#include "dmrg/tensor/mps.hpp"
#include "mpo.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace vibemaquis {

struct TaggedMpo {
    std::size_t nsites = 0;
    std::vector<MpoTensor> tensors;

    [[nodiscard]] std::vector<std::size_t> bond_dimensions() const {
        std::vector<std::size_t> dimensions;
        if (!tensors.empty()) {
            dimensions.reserve(tensors.size() + 1U);
            dimensions.push_back(tensors.front().left_dimension());
            for (const auto& tensor : tensors)
                dimensions.push_back(tensor.right_dimension());
        }
        return dimensions;
    }
};

// Internal, non-installed graph seam used by the symbolic builder
// and its exhaustive tests. Vertex ordinals and returned lists are stable and
// increasing; the callable symbol is hidden from the library's dynamic surface.
namespace mpo_detail {

struct SymbolicGraphEdge {
    std::size_t left = 0;
    std::size_t right = 0;

    friend constexpr bool operator==(SymbolicGraphEdge, SymbolicGraphEdge) = default;
};

struct SymbolicGraphCover {
    std::vector<std::size_t> left_match;
    std::vector<std::size_t> right_match;
    std::vector<std::size_t> left_cover;
    std::vector<std::size_t> right_cover;
};

[[nodiscard]] SymbolicGraphCover minimum_vertex_cover(std::size_t left_nvertices,
                                                      std::size_t right_nvertices,
                                                      std::span<const SymbolicGraphEdge> edges);

} // namespace mpo_detail

// Independently implemented symbolic sparse residual factorization following
// Ren et al., J. Chem. Phys. 153, 084118 (2020). Lowering has already inserted
// the sole Jordan-Wigner carriers; this function transports them verbatim.
[[nodiscard]] TaggedMpo build_mpo(std::size_t nsites, std::span<const TaggedTerm> terms);

} // namespace vibemaquis

#pragma once

#include "dmrg/hamiltonian/model.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace vibemaquis {

struct ProjectedPath {
    int two_rank = 0;
    // Active-factor paths; an empty side keeps its scalar sentinel.
    std::vector<int> left_path;
    std::vector<int> right_path;
    double weight = 0.0;

    friend bool operator==(const ProjectedPath&, const ProjectedPath&) = default;
};

// Frozen coefficient-free lambda/xi/upsilon cut projection. Rank-zero active
// reductions are expanded around the proven four-factor lookup; gap sites are
// queried separately through factor_at. There is no numerical fallback.
[[nodiscard]] std::vector<ProjectedPath> project_tagged_path(const TaggedTerm& term,
                                                             std::size_t spatial_cut,
                                                             std::span<const PG> orbital_irreps);

// Coefficient-free scales that carry a complement from an inner cut to an outer cut.
// Each is an exact closed form in the frozen projection (and tree) values, keyed by the
// term's active ranks, source path and the two active cuts; see
// docs/developer/theory.md §3.5–3.6.
enum class ScaleFamily : int {
    left_single = 0,   // pair at the injection site -> single at the outer cut
    right_single = 1,  // pair after the injection site -> single at the outer cut
    left_scalar = 2,   // single at the injection site -> scalar at the outer cut
    left_closure = 3,  // public pair at the site -> closed single/scalar after it
    right_closure = 4, // public pair after the site -> closed single/scalar before it
    right_scalar = 5,  // single after the injection site -> scalar at the outer cut
};

// Basis of the closure's outside pair, which fixes its public normalization.
enum class OutsidePair : int { distinct = 0, onsite_neutral = 1, onsite_charge = 2 };

struct StructuralScale {
    int two_rank = 0; // projected rank of the consumed pair (closures: of the closed pair)
    double scale = 0.0;
};

// Frozen rows for one key, one per intermediate rank. An exact zero is an explicit row; a
// lookup miss is fatal.
[[nodiscard]] std::vector<StructuralScale>
structural_scales(ScaleFamily family, const TaggedTerm& term, std::size_t outer_cut,
                  std::size_t inner_cut, std::span<const PG> orbital_irreps,
                  OutsidePair outside = OutsidePair::distinct);

} // namespace vibemaquis

#pragma once

#include "base/text.hpp"
#include "dmrg/hamiltonian/model.hpp"

#include <array>
#include <stdexcept>
#include <string>

namespace vibemaquis {

// Adopted conventions of the boundary-operator route,
// docs/developer/theory.md §3. Both tables are
// generated exactly by tools/su2_local_oracle/generate_conventions.py.

// A pair-family member at coincident orbitals is one local operator kind times
// `factor`; coefficients written for that kind convert to the member with
// `reciprocal`. The kind differs by orientation only in its SpinDescriptor
// action (left recurrences couple up, right ones down).
struct OnsitePair {
    int particle_delta = 0;
    int two_rank = 0;
    LocalOperatorKind left_kind = LocalOperatorKind::identity;
    LocalOperatorKind right_kind = LocalOperatorKind::identity;
    double factor = 0.0;
    double reciprocal = 0.0;

    [[nodiscard]] constexpr LocalOperatorKind kind(bool right) const noexcept {
        return right ? right_kind : left_kind;
    }
};

inline constexpr auto onsite_pairs = std::to_array<OnsitePair>({
#include "dmrg/contraction/onsite_pair_table.inc"
});

// `particle_delta` is the pair's own flux: +2 creation, -2 annihilation, 0 neutral.
[[nodiscard]] inline const OnsitePair& onsite_pair_member(int particle_delta, int two_rank) {
    for (const auto& entry : onsite_pairs)
        if (entry.particle_delta == particle_delta && entry.two_rank == two_rank)
            return entry;
    throw std::logic_error("coincident pair member does not exist: particle delta " +
                           vm::base::text(particle_delta) + ", two-rank " +
                           vm::base::text(two_rank));
}

// A derived family member equals `scale` times the tensor adjoint of its stored
// member. Rows are keyed by the stored member's particle delta (+1 creation,
// +2 creation pair, 0 neutral pair), whether its two orbitals coincide, and rank.
struct AdjointScale {
    int stored_particle_delta = 0;
    bool coincident = false;
    int two_rank = 0;
    double scale = 0.0;
};

inline constexpr auto adjoint_scales = std::to_array<AdjointScale>({
#include "dmrg/contraction/adjoint_scale_table.inc"
});

[[nodiscard]] inline double adjoint_scale(int stored_particle_delta, bool coincident,
                                          int two_rank) {
    for (const auto& entry : adjoint_scales)
        if (entry.stored_particle_delta == stored_particle_delta &&
            entry.coincident == coincident && entry.two_rank == two_rank)
            return entry.scale;
    throw std::logic_error(
        "adjoint key scale is not derived for this member: stored particle delta " +
        vm::base::text(stored_particle_delta) + ", coincident " + vm::base::text(coincident) +
        ", two-rank " + vm::base::text(two_rank));
}

} // namespace vibemaquis

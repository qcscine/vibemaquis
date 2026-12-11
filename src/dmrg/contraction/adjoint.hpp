#pragma once

#include "dmrg/contraction/conventions.hpp"
#include "dmrg/contraction/symbolic_step.hpp"

#include <cmath>
#include <utility>

namespace vibemaquis {

// Canonical storage key and tensor-gauge multiplier of a logical operator. The
// sector-dependent reduced-adjoint factor is applied separately, to the stored
// block before swapping its source and target sectors. The multiplier is the
// generated adjoint key scale of the member's family; a pair complement takes
// the scale of the external family it closes with (Hermitian coefficient
// symmetry, docs/developer/theory.md §3.4).
struct AdjointKey {
    OperatorIdentity stored;
    bool transposed = false;
    double scale = 1.0;
};

[[nodiscard]] inline AdjointKey adjoint_key(OperatorIdentity identity) {
    using Family = OperatorFamily;
    const bool coincident = identity.first == identity.second;
    switch (identity.family) {
    case Family::annihilation:
        identity.family = Family::creation;
        return {identity, true, adjoint_scale(1, false, 1)};
    case Family::annihilation_pair:
        identity.family = Family::creation_pair;
        return {identity, true, adjoint_scale(2, coincident, identity.two_rank)};
    case Family::neutral_pair:
        if (identity.first > identity.second) {
            std::swap(identity.first, identity.second);
            return {identity, true, adjoint_scale(0, false, identity.two_rank)};
        }
        break;
    case Family::pair_complement:
        if (identity.external_particle_delta > 0) {
            identity.external_particle_delta = -identity.external_particle_delta;
            return {identity, true, adjoint_scale(2, coincident, identity.two_rank)};
        }
        if (identity.external_particle_delta == 0 && identity.first > identity.second) {
            std::swap(identity.first, identity.second);
            return {identity, true, adjoint_scale(0, false, identity.two_rank)};
        }
        break;
    default:
        break;
    }
    return {identity, false, 1.0};
}

// Reduced adjoint of a stored block, (1.9) of docs/developer/theory.md
// (Wouters thesis Eq. (3.48) takes the adjoint by hermitian conjugation):
// X'(t->s) = (-1)^(t-s+k) sqrt(d_t/d_s) X(s->t) for right storage (R) and
// (-1)^(t-s+k) sqrt(d_s/d_t) X(s->t) for left storage (L), X = sqrt(d_t/d_s) RME.
// Arguments name the STORED block; the closed form is checked against the
// generated reference for every doubled spin up to 32.
#if defined(__CUDACC__)
__host__ __device__
#endif
    inline double reduced_adjoint_factor(int two_rank, int source_spin, int target_spin,
                                         bool right) {
    const int twice_exponent = target_spin - source_spin + two_rank;
    // physics-literal: (2.6') phase, test against adjoint_factor_reference.inc
    const double phase = ((twice_exponent / 2) & 1) == 0 ? 1.0 : -1.0;
    const double ratio =
        static_cast<double>(target_spin + 1) / static_cast<double>(source_spin + 1);
    return phase * std::sqrt(right ? ratio : 1.0 / ratio);
}

[[nodiscard]] inline double adjoint_factor(int two_rank, ReducedCharge source, ReducedCharge target,
                                           bool right) {
    return reduced_adjoint_factor(two_rank, source.spin_twice, target.spin_twice, right);
}

} // namespace vibemaquis

#pragma once

#include "base/text.hpp"
#include "dmrg/contraction/conventions.hpp"
#include "dmrg/contraction/operator_boundary.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis {

// Finite centre continuations of a resident weighted pair family. The
// corresponding bare pair on the opposite block is selected by the same key.
[[nodiscard]] inline std::size_t pair_count_at(const PairComplementKey& key,
                                               std::size_t site) noexcept {
    return static_cast<std::size_t>(key.first == site) +
           static_cast<std::size_t>(key.second == site);
}

[[nodiscard]] inline int pair_delta_at(const PairComplementKey& key, std::size_t site) {
    if (pair_count_at(key, site) != 1U)
        throw std::logic_error("pair site is not a single source: site " + vm::base::text(site) +
                               " occurs " + vm::base::text(pair_count_at(key, site)) +
                               " times in pair (" + vm::base::text(key.first) + ", " +
                               vm::base::text(key.second) + ")");
    if (key.external_particle_delta > 0)
        return 1;
    if (key.external_particle_delta < 0)
        return -1;
    return key.first == site ? 1 : -1;
}

[[nodiscard]] inline int rank_for_pair_count(std::size_t count, int pair_rank) {
    if (count == 0U)
        return 0;
    if (count == 1U)
        return 1;
    if (count == 2U)
        return pair_rank;
    throw std::logic_error("pair count exceeds two: count " + vm::base::text(count) +
                           ", pair rank " + vm::base::text(pair_rank));
}

struct PairLocalStep {
    LocalOperatorKind kind = LocalOperatorKind::identity;
    double scale = 1.0;
};

// The bare pair keyed like `key` at coincident orbitals; closing runs right to
// left (right orientation), opening left to right.
[[nodiscard]] inline PairLocalStep onsite_pair_step(const PairComplementKey& key, bool right) {
    const int flux = key.external_particle_delta > 0 ? 2 : key.external_particle_delta < 0 ? -2 : 0;
    const auto& member = onsite_pair_member(flux, key.two_rank);
    return {member.kind(right), member.factor};
}

[[nodiscard]] inline PairLocalStep close_pair_at(const PairComplementKey& key, std::size_t site,
                                                 std::size_t remaining_before) {
    const std::size_t count = pair_count_at(key, site);
    if (count == 0U)
        return {remaining_before == 1U ? LocalOperatorKind::fill : LocalOperatorKind::identity,
                1.0};
    if (count == 2U)
        return onsite_pair_step(key, true);
    const int delta = pair_delta_at(key, site);
    const std::size_t remaining_after = remaining_before - 1U;
    if (remaining_after == 0U)
        return {delta > 0 ? LocalOperatorKind::create : LocalOperatorKind::destroy, 1.0};
    if (key.two_rank == 0)
        return {delta > 0 ? LocalOperatorKind::create_fill : LocalOperatorKind::destroy_fill, 1.0};
    return {delta > 0 ? LocalOperatorKind::create_fill_couple_down
                      : LocalOperatorKind::destroy_fill_couple_down,
            1.0};
}

[[nodiscard]] inline PairLocalStep open_pair_at(const PairComplementKey& key, std::size_t site,
                                                std::size_t processed_before) {
    const std::size_t count = pair_count_at(key, site);
    if (count == 0U)
        return {processed_before == 1U ? LocalOperatorKind::fill : LocalOperatorKind::identity,
                1.0};
    if (count == 2U)
        return onsite_pair_step(key, false);
    const int delta = pair_delta_at(key, site);
    if (processed_before == 0U)
        return {delta > 0 ? LocalOperatorKind::create_fill : LocalOperatorKind::destroy_fill, 1.0};
    if (key.two_rank == 0)
        return {delta > 0 ? LocalOperatorKind::create : LocalOperatorKind::destroy, 1.0};
    return {delta > 0 ? LocalOperatorKind::create_couple_up : LocalOperatorKind::destroy_couple_up,
            1.0};
}

} // namespace vibemaquis

#pragma once

#include "dmrg/measurement/su2_rdm_operator.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vibemaquis::su2_rdm {

struct SelectedProbe {
    std::uint8_t particle_rank = 0;
    std::uint8_t naxes = 0;
    std::array<std::size_t, max_leaves> paired_axes{};
};
struct PlanLocalIdentity {
    std::uint8_t nleaves = 0, reduction_ordinal = 0;
    std::array<std::int8_t, 4> internal_path{};
    std::array<std::uint8_t, 4> written_ordinals{};
    std::array<LeafAction, 4> actions{};
    bool source_parity = false;
    friend constexpr auto operator<=>(const PlanLocalIdentity&, const PlanLocalIdentity&) = default;
};
struct PlanStep {
    std::size_t site = 0, run_length = 1;
    std::string_view family;
    PlanLocalIdentity local_identity;
    LocalOperatorKind carrier = LocalOperatorKind::identity;
    bool explicit_carrier = false;
    std::int8_t incoming_spin_twice = 0, outgoing_spin_twice = 0;
    PG point_group_delta{}, incoming_point_group{}, outgoing_point_group{};
    std::int8_t particle_delta = 0, incoming_particle = 0, outgoing_particle = 0;
    std::uint8_t grade = 0;
    // Steps order by every field in declaration order; candidates merge equal step lists.
    friend constexpr auto operator<=>(const PlanStep&, const PlanStep&) = default;
};
// One scalar channel of one RDM element: site-ordered local steps and explicit carrier runs
// covering every site, with running quantum numbers and a total scalar flux.
struct PlanCandidate {
    std::uint8_t channel = 0;
    double coefficient = 0.0;
    std::vector<PlanStep> steps;
};
// Every nonzero candidate of one element (axes in internal orbital order); empty when the
// element is a point-group or structural zero.
[[nodiscard]] std::vector<PlanCandidate> element_candidates(std::span<const PG> internal_irreps,
                                                            const SelectedProbe&);
// The runtime local operator of a step and the scale its generated family carries.
struct LocalStepKind {
    LocalOperatorKind kind = LocalOperatorKind::identity;
    double scale = 1.0;
};
[[nodiscard]] LocalStepKind local_step_kind(const PlanStep&);

} // namespace vibemaquis::su2_rdm

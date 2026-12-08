#pragma once

#include "dmrg/contraction/operator_boundary.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis {

// Family and key of one boundary operator, independent of its values.
enum class OperatorFamily : std::uint8_t {
    creation,
    annihilation,
    creation_pair,
    annihilation_pair,
    neutral_pair,
    normal_scalar,
    pair_complement,
    four_body_single,
    one_body_single,
    scalar_complement,
    // A measurement operator string (see measurement/rdm_sweep): `first` numbers the string,
    // `second` its component (0 plain, 1 Fock-weighted). Never a Hamiltonian member.
    rdm_string,
};

struct OperatorIdentity {
    OperatorFamily family = OperatorFamily::creation;
    std::size_t first = 0U;
    std::size_t second = 0U;
    int two_rank = 0;
    // External particle delta of complements; continuation kind of singles in `second`.
    int external_particle_delta = 0;

    friend auto operator<=>(const OperatorIdentity&, const OperatorIdentity&) = default;
};

// Quantum numbers every member of an operator class shares.
struct OperatorClass {
    int two_rank = 0;
    int particle_delta = 0;
    PG point_group_flux{};

    friend auto operator<=>(const OperatorClass& lhs, const OperatorClass& rhs) noexcept {
        if (const auto order = lhs.two_rank <=> rhs.two_rank; order != 0)
            return order;
        if (const auto order = lhs.particle_delta <=> rhs.particle_delta; order != 0)
            return order;
        return lhs.point_group_flux.irrep <=> rhs.point_group_flux.irrep;
    }
    friend bool operator==(const OperatorClass& lhs, const OperatorClass& rhs) noexcept {
        return lhs.two_rank == rhs.two_rank && lhs.particle_delta == rhs.particle_delta &&
               lhs.point_group_flux == rhs.point_group_flux;
    }
};

struct SymbolicMember {
    OperatorIdentity identity;
    OperatorClass quantum;
};

// A value-free operator: its quantum numbers and the graph node that defines it.
struct SymbolicOperator {
    int two_rank = 0;
    int particle_delta = 0;
    PG point_group_flux{};
    std::uint32_t node = 0U;
};

// One node of a recorded step: a member of the consumed state, one boundary kernel
// applied to a node, or a linear combination of nodes.
struct SymbolicNode {
    enum class Kind : std::uint8_t { state, apply, combination };
    Kind kind = Kind::state;
    OperatorClass quantum;
    std::uint32_t state = 0U;  // state: index into the consumed state
    std::uint32_t source = 0U; // apply
    LocalOperatorKind local_kind = LocalOperatorKind::identity;
    // apply: the local operator times the occupation number of its ket state, (o n)(t,s) =
    // o(t,s) N(s). Only the batched step compiler accepts it.
    bool occupation = false;
    std::vector<std::pair<std::uint32_t, double>> terms; // combination
    bool read = false;
};

// The accepted recurrence of one step over value-free operators: every final member
// of the produced state and the node that defines it.
struct RecordedStep {
    bool ownership_crossover = false;
    std::vector<SymbolicNode> nodes;
    std::vector<std::pair<SymbolicMember, std::uint32_t>> finals;
    // AB after renormalisation, before the crossover's PQ combinations. Terms index `bare`.
    struct PairConversion {
        std::vector<std::pair<SymbolicMember, std::uint32_t>> bare;
        struct Row {
            OperatorIdentity target;
            std::vector<std::pair<std::uint32_t, double>> terms;
        };
        std::vector<Row> rows;
    };
    PairConversion pair_conversion;
};

// The same recorded transport/birth nodes, with only renormalised AB as destinations.
// S/H must finish reading the old source before the home executor releases that source.
[[nodiscard]] RecordedStep crossover_bare_step(const RecordedStep& step);

// The order of a boundary layout's members: by operator class, then from the block's end
// (see the batched layout). A state recorded in this order is the layout's own.
[[nodiscard]] bool layout_order(const SymbolicMember& lhs, const SymbolicMember& rhs, bool right);

// A sweep's vacuum state: each member is the bond identity times its scale.
[[nodiscard]] std::vector<std::pair<SymbolicMember, double>>
vacuum_state(const BoundaryCoefficientPlan& plan, bool right);

// Records the step that absorbs site `cut` (left) or site `cut - 1` (right) from a
// state with the given members.
[[nodiscard]] RecordedStep record_step(const BoundaryCoefficientPlan& plan, bool right,
                                       std::size_t cut, std::span<const SymbolicMember> state);

} // namespace vibemaquis

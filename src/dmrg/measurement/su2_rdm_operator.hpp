#pragma once

#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/su2/fusion.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace vibemaquis::su2_rdm {

enum class LeafAction : std::uint8_t { create, destroy };

struct OperatorLeaf {
    std::size_t site = 0;
    PG orbital_irrep{};
    LeafAction action = LeafAction::create;
    std::uint8_t written_ordinal = 0;

    friend constexpr bool operator==(OperatorLeaf, OperatorLeaf) = default;
};

struct BoundedOperator {
    std::uint8_t particle_rank = 0;
    std::uint8_t nleaves = 0;
    std::array<OperatorLeaf, max_leaves> leaves{};
};

struct LocalReductionTerm {
    std::string_view family;
    double coefficient = 0.0;

    friend constexpr bool operator==(const LocalReductionTerm&,
                                     const LocalReductionTerm&) = default;
};

struct ReducedLocalWord {
    std::size_t site = 0;
    PG point_group_delta{};
    std::int8_t particle_delta = 0;
    std::uint8_t grade = 0;
    std::uint8_t nleaves = 0;
    std::int8_t incoming_spin_twice = 0;
    std::int8_t outgoing_spin_twice = 0;
    std::array<std::int8_t, 4> internal_path{};
    std::array<std::uint8_t, max_leaves> written_ordinals{};
    std::array<LeafAction, max_leaves> actions{};
    bool source_parity = false;
    std::uint8_t nreductions = 0;
    std::array<LocalReductionTerm, 3> reductions{};

    friend constexpr bool operator==(const ReducedLocalWord&, const ReducedLocalWord&) = default;
};

struct CompiledFactor {
    std::size_t site = 0;
    std::int8_t local_word = -1;
    LocalOperatorKind carrier = LocalOperatorKind::identity;
    bool explicit_carrier = false;
    std::size_t run_length = 1;
    std::int8_t incoming_spin_twice = 0;
    std::int8_t outgoing_spin_twice = 0;
    PG point_group_delta{};
    std::int8_t particle_delta = 0;
    std::uint8_t grade = 0;

    friend constexpr bool operator==(CompiledFactor, CompiledFactor) = default;
};

struct CompiledOperatorTerm {
    double coefficient = 0.0;
    std::uint8_t scalar_channel = 0;
    std::uint8_t nlocal_words = 0;
    std::uint8_t nfactors = 0;
    std::array<ReducedLocalWord, max_leaves> local_words{};
    std::array<CompiledFactor, 2 * max_leaves - 1> factors{};

    friend constexpr bool operator==(const CompiledOperatorTerm&,
                                     const CompiledOperatorTerm&) = default;
};

struct CompiledOperator {
    std::uint8_t particle_rank = 0;
    std::uint8_t nterms = 0;
    bool structural_zero = false;
    std::array<CompiledOperatorTerm, max_scalar_channels> terms{};

    friend constexpr bool operator==(const CompiledOperator&, const CompiledOperator&) = default;
};

[[nodiscard]] BoundedOperator make_particle_rdm_operator(std::uint8_t particle_rank,
                                                         std::span<const std::size_t> paired_axes,
                                                         std::span<const PG> orbital_irreps);
[[nodiscard]] bool valid(const BoundedOperator& word, std::size_t nsites) noexcept;
[[nodiscard]] CompiledOperator compile_operator(const BoundedOperator& word, std::size_t nsites);

} // namespace vibemaquis::su2_rdm

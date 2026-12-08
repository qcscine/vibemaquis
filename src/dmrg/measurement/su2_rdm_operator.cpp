#include "dmrg/measurement/su2_rdm_operator.hpp"
#include "base/text.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/su2/fusion.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace vibemaquis::su2_rdm {
namespace {

int prefix_spin_twice(const FusionTree& tree, std::size_t nleaves) noexcept {
    if (nleaves == 0U)
        return 0;
    if (nleaves == 1U)
        return 1;
    return tree.internal[nleaves - 2U];
}

void normalize_active_zeros(CompiledOperatorTerm& term) noexcept {
    if (term.coefficient == 0.0)
        term.coefficient = 0.0;
    for (std::size_t local = 0; local < term.nlocal_words; ++local)
        for (std::size_t reduced = 0; reduced < term.local_words[local].nreductions; ++reduced)
            if (term.local_words[local].reductions[reduced].coefficient == 0.0)
                term.local_words[local].reductions[reduced].coefficient = 0.0;
}

bool same_local(const ReducedLocalWord& lhs, const ReducedLocalWord& rhs) noexcept {
    if (lhs.site != rhs.site || lhs.point_group_delta != rhs.point_group_delta ||
        lhs.particle_delta != rhs.particle_delta || lhs.grade != rhs.grade ||
        lhs.nleaves != rhs.nleaves || lhs.incoming_spin_twice != rhs.incoming_spin_twice ||
        lhs.outgoing_spin_twice != rhs.outgoing_spin_twice ||
        lhs.source_parity != rhs.source_parity || lhs.nreductions != rhs.nreductions)
        return false;
    for (std::size_t leaf = 0; leaf < lhs.nleaves; ++leaf)
        if (lhs.internal_path[leaf] != rhs.internal_path[leaf] ||
            lhs.written_ordinals[leaf] != rhs.written_ordinals[leaf] ||
            lhs.actions[leaf] != rhs.actions[leaf])
            return false;
    for (std::size_t reduced = 0; reduced < lhs.nreductions; ++reduced)
        if (lhs.reductions[reduced] != rhs.reductions[reduced])
            return false;
    return true;
}

bool same_term_structure(const CompiledOperatorTerm& lhs,
                         const CompiledOperatorTerm& rhs) noexcept {
    if (lhs.nlocal_words != rhs.nlocal_words || lhs.nfactors != rhs.nfactors)
        return false;
    for (std::size_t local = 0; local < lhs.nlocal_words; ++local)
        if (!same_local(lhs.local_words[local], rhs.local_words[local]))
            return false;
    for (std::size_t factor = 0; factor < lhs.nfactors; ++factor)
        if (lhs.factors[factor] != rhs.factors[factor])
            return false;
    return true;
}

void append_or_merge(CompiledOperator& result, CompiledOperatorTerm term) {
    normalize_active_zeros(term);
    for (std::size_t index = 0; index < result.nterms; ++index) {
        if (!same_term_structure(result.terms[index], term))
            continue;
        const double combined = result.terms[index].coefficient + term.coefficient;
        if (!std::isfinite(combined))
            throw std::overflow_error("generic SU2 RDM coefficient merge overflow: term " +
                                      vm::base::text(index) + " coefficient " +
                                      vm::base::text(result.terms[index].coefficient) + " plus " +
                                      vm::base::text(term.coefficient));
        result.terms[index].coefficient = combined == 0.0 ? 0.0 : combined;
        if (result.terms[index].coefficient == 0.0) {
            for (std::size_t move = index + 1U; move < result.nterms; ++move)
                result.terms[move - 1U] = result.terms[move];
            result.terms[--result.nterms] = {};
        }
        return;
    }
    if (result.nterms >= result.terms.size())
        throw std::logic_error(
            "generic SU2 RDM term capacity exceeded: " + vm::base::text(result.nterms) +
            " terms of capacity " + vm::base::text(result.terms.size()));
    result.terms[result.nterms++] = term;
}

} // namespace

BoundedOperator make_particle_rdm_operator(std::uint8_t particle_rank,
                                           std::span<const std::size_t> paired_axes,
                                           std::span<const PG> orbital_irreps) {
    if (particle_rank == 0 || particle_rank > max_particle_rank ||
        paired_axes.size() != std::size_t{2} * particle_rank)
        throw std::invalid_argument("generic SU2 RDM axes do not match rank: particle rank " +
                                    vm::base::text(particle_rank) + " (expected 1 to " +
                                    vm::base::text(max_particle_rank) + ") with " +
                                    vm::base::text(paired_axes.size()) + " axes, expected " +
                                    vm::base::text(std::size_t{2} * particle_rank));
    BoundedOperator result;
    result.particle_rank = particle_rank;
    result.nleaves = static_cast<std::uint8_t>(2U * particle_rank);
    for (std::size_t pair = 0; pair < particle_rank; ++pair) {
        const auto site = paired_axes[2U * pair];
        if (site >= orbital_irreps.size())
            throw std::out_of_range("generic SU2 RDM creator orbital: pair " +
                                    vm::base::text(pair) + " names site " + vm::base::text(site) +
                                    " of " + vm::base::text(orbital_irreps.size()) + " sites");
        result.leaves[pair] = {site, orbital_irreps[site], LeafAction::create,
                               static_cast<std::uint8_t>(pair)};
    }
    for (std::size_t reversed = 0; reversed < particle_rank; ++reversed) {
        const std::size_t pair = particle_rank - 1U - reversed;
        const auto site = paired_axes[2U * pair + 1U];
        if (site >= orbital_irreps.size())
            throw std::out_of_range("generic SU2 RDM annihilator orbital: pair " +
                                    vm::base::text(pair) + " names site " + vm::base::text(site) +
                                    " of " + vm::base::text(orbital_irreps.size()) + " sites");
        const std::size_t ordinal = particle_rank + reversed;
        result.leaves[ordinal] = {site, orbital_irreps[site], LeafAction::destroy,
                                  static_cast<std::uint8_t>(ordinal)};
    }
    return result;
}

bool valid(const BoundedOperator& word, std::size_t nsites) noexcept {
    if (word.particle_rank == 0 || word.particle_rank > max_particle_rank ||
        word.nleaves != 2U * word.particle_rank || nsites == 0)
        return false;
    for (std::size_t leaf = 0; leaf < word.nleaves; ++leaf) {
        const auto& item = word.leaves[leaf];
        const auto expected = leaf < word.particle_rank ? LeafAction::create : LeafAction::destroy;
        if (item.site >= nsites || item.written_ordinal != leaf || item.action != expected)
            return false;
    }
    return true;
}

CompiledOperator compile_operator(const BoundedOperator& word, std::size_t nsites) {
    if (!valid(word, nsites))
        throw std::invalid_argument("malformed generic SU2 RDM operator word: particle rank " +
                                    vm::base::text(word.particle_rank) + ", " +
                                    vm::base::text(word.nleaves) + " leaves, " +
                                    vm::base::text(nsites) + " sites");
    CompiledOperator result;
    result.particle_rank = word.particle_rank;

    PG total_pg{};
    std::array<std::size_t, max_leaves> sites{};
    for (std::size_t leaf = 0; leaf < word.nleaves; ++leaf) {
        total_pg = total_pg + word.leaves[leaf].orbital_irrep;
        sites[leaf] = word.leaves[leaf].site;
    }
    if (total_pg != PG{}) {
        result.structural_zero = true;
        return result;
    }

    FusionTree ordering = scalar_tree(word.particle_rank, 0U);
    ChannelExpansion expansion = physical_spin_trace(word.particle_rank);
    stable_site_order(ordering, expansion,
                      std::span<const std::size_t>(sites.data(), word.nleaves));

    for (std::size_t channel = 0; channel < expansion.size; ++channel) {
        const double coefficient = expansion.coefficient[channel];
        if (coefficient == 0.0)
            continue;
        CompiledOperatorTerm term;
        term.coefficient = coefficient;
        term.scalar_channel = static_cast<std::uint8_t>(channel);
        FusionTree channel_tree =
            scalar_tree(word.particle_rank, static_cast<std::uint8_t>(channel));
        channel_tree.leaf_order = ordering.leaf_order;
        channel_tree.grades = ordering.grades;

        std::size_t begin = 0;
        unsigned processed_grade = word.nleaves & 1U;
        bool term_zero = false;
        while (begin < word.nleaves) {
            const auto first_ordinal = ordering.leaf_order[begin];
            const std::size_t site = word.leaves[first_ordinal].site;
            std::size_t end = begin + 1U;
            while (end < word.nleaves && word.leaves[ordering.leaf_order[end]].site == site)
                ++end;
            auto& local = term.local_words[term.nlocal_words];
            local.site = site;
            local.nleaves = static_cast<std::uint8_t>(end - begin);
            if (local.nleaves > 4U) {
                term_zero = true; // exact two-mode nilpotency
                ++term.nlocal_words;
                begin = end;
                continue;
            }
            local.incoming_spin_twice =
                static_cast<std::int8_t>(prefix_spin_twice(channel_tree, begin));
            local.outgoing_spin_twice =
                static_cast<std::int8_t>(prefix_spin_twice(channel_tree, end));
            std::array<std::int8_t, 4> actions{};
            for (std::size_t position = begin; position < end; ++position) {
                const auto ordinal = ordering.leaf_order[position];
                const auto& leaf = word.leaves[ordinal];
                const auto local_position = position - begin;
                local.written_ordinals[local_position] = leaf.written_ordinal;
                local.actions[local_position] = leaf.action;
                actions[local_position] = leaf.action == LeafAction::create ? 1 : -1;
                local.internal_path[local_position] =
                    static_cast<std::int8_t>(prefix_spin_twice(channel_tree, position + 1U));
                local.particle_delta =
                    static_cast<std::int8_t>(local.particle_delta + actions[local_position]);
                local.point_group_delta = local.point_group_delta + leaf.orbital_irrep;
                local.grade ^= 1U;
            }
            processed_grade ^= local.grade;
            local.source_parity = processed_grade != 0U;
            unsigned creators = 0U;
            unsigned destroyers = 0U;
            for (std::size_t position = 0; position < local.nleaves; ++position)
                actions[position] == 1 ? ++creators : ++destroyers;
            if (creators > 2U || destroyers > 2U || local.nleaves > 4U) {
                term_zero = true; // exact two-mode nilpotency, before table lookup
            } else {
                const auto reduction = generated_local_reduction(
                    std::span(actions.data(), local.nleaves), local.incoming_spin_twice,
                    std::span(local.internal_path.data(), local.nleaves), local.source_parity);
                local.nreductions = reduction.count;
                for (std::size_t reduced = 0; reduced < reduction.count; ++reduced)
                    local.reductions[reduced] = {reduction.terms[reduced].family,
                                                 reduction.terms[reduced].coefficient};
                term_zero = term_zero || reduction.count == 0U;
            }
            ++term.nlocal_words;
            begin = end;
        }
        if (term_zero)
            continue;

        unsigned remaining_grade = word.nleaves & 1U;
        for (std::size_t local_index = 0; local_index < term.nlocal_words; ++local_index) {
            const auto& local = term.local_words[local_index];
            remaining_grade ^= local.grade;
            term.factors[term.nfactors++] = {local.site,
                                             static_cast<std::int8_t>(local_index),
                                             LocalOperatorKind::identity,
                                             false,
                                             1U,
                                             local.incoming_spin_twice,
                                             local.outgoing_spin_twice,
                                             local.point_group_delta,
                                             local.particle_delta,
                                             local.grade};
            if (local_index + 1U == term.nlocal_words)
                continue;
            const auto& next = term.local_words[local_index + 1U];
            if (next.site == local.site + 1U)
                continue;
            const auto carrier =
                remaining_grade ? LocalOperatorKind::fill
                                : (local.outgoing_spin_twice > 1 ? LocalOperatorKind::identity_full
                                                                 : LocalOperatorKind::identity);
            term.factors[term.nfactors++] = {local.site + 1U,
                                             -1,
                                             carrier,
                                             true,
                                             next.site - local.site - 1U,
                                             local.outgoing_spin_twice,
                                             local.outgoing_spin_twice,
                                             PG{},
                                             0,
                                             0};
        }
        append_or_merge(result, term);
    }
    result.structural_zero = result.nterms == 0U;
    return result;
}

} // namespace vibemaquis::su2_rdm

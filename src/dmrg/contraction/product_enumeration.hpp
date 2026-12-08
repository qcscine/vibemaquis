#pragma once

#include "base/text.hpp"
#include "dmrg/contraction/operator_boundary.hpp"
#include "dmrg/contraction/pair_family_semantics.hpp"
#include "dmrg/contraction/symbolic_step.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace vibemaquis::boundary_detail {

[[nodiscard]] inline bool is_carrier(LocalOperatorKind kind) noexcept {
    return kind == LocalOperatorKind::identity || kind == LocalOperatorKind::identity_full ||
           kind == LocalOperatorKind::fill;
}

[[nodiscard]] inline std::vector<std::size_t> source_sites(const TaggedTerm& term,
                                                           std::size_t begin, std::size_t end) {
    std::vector<std::size_t> result;
    for (const int site : term.source_indices)
        if (site >= 0 && static_cast<std::size_t>(site) >= begin &&
            static_cast<std::size_t>(site) < end)
            result.push_back(static_cast<std::size_t>(site));
    std::sort(result.begin(), result.end());
    return result;
}

[[nodiscard]] inline int side_particle_delta(const TaggedTerm& term, std::size_t begin,
                                             std::size_t end, std::span<const PG> orbital_irreps) {
    int result = 0;
    for (const auto& factor : term.active_factors())
        if (!is_carrier(factor.kind) && factor.site >= begin && factor.site < end)
            result += shared_local_algebra(orbital_irreps[factor.site])[factor.kind].particle_delta;
    return result;
}

// For every bond `first`, the terms its centre sites (first, first + 1) work out themselves (the
// rest the boundaries hold as complements), in term order: support 2 or 4 with at most one source
// left of the pair, at most one right of it and at least two on it. One pass over the terms.
[[nodiscard]] inline std::vector<std::vector<const TaggedTerm*>>
centre_residuals(std::span<const TaggedTerm> terms, std::size_t nsites) {
    std::vector<std::vector<const TaggedTerm*>> result(nsites < 2U ? 0U : nsites - 1U);
    std::vector<std::size_t> sites;
    std::vector<std::size_t> candidates;
    for (const auto& term : terms) {
        sites = source_sites(term, 0U, nsites);
        if (sites.size() != 2U && sites.size() != 4U)
            continue;
        candidates.clear();
        for (const auto site : sites) {
            if (site + 1U < nsites)
                candidates.push_back(site);
            if (site > 0U)
                candidates.push_back(site - 1U);
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        for (const auto first : candidates) {
            std::size_t left = 0U, local = 0U, right = 0U;
            for (const auto site : sites)
                (site < first ? left : site < first + 2U ? local : right) += 1U;
            if (left <= 1U && right <= 1U && local >= 2U)
                result[first].push_back(&term);
        }
    }
    return result;
}

struct ProductPartition {
    bool switched = false;
    std::span<const NormalPairExpansion> left_expansion;
    std::span<const NormalPairExpansion> right_expansion;
    std::span<const SymbolicMember> left;
    std::span<const SymbolicMember> right;

    // With a plan, the structural choices below count the global members of the bond's cuts,
    // reads makes the same choices as the whole state.
    explicit ProductPartition(const BoundaryCoefficientPlan* plan = nullptr,
                              std::size_t first = 0U) {
        if (plan == nullptr)
            return;
        switched = true;
        left_expansion = plan->normal_pair_expansions(false, first);
        right_expansion = plan->normal_pair_expansions(true, first);
        left = plan->global_members(false, first);
        right = plan->global_members(true, first + 2U);
    }
    [[nodiscard]] bool global() const noexcept { return !left.empty() || !right.empty(); }
};

// The accepted two-site product list of one bond (first, first + 1), over any operator
// representation. A Side provides scalar(), scalar_complement(), single(site, delta),
// bare_pair(complement key), pairs(), four_body() and one_body(); `merge(four_body,
// one_body, include)` returns (a reference to caller-owned storage of) the left single
// complements the action consumes, the one-body family filtered by `include`. `append(left,
// first_kind, middle, second_kind, right, coefficient, direct_scalar_pair)` receives every
// product in order.
template <class Side, class Merge, class Append>
void enumerate_two_site_products(const Side& left, const Side& right,
                                 std::span<const PG> orbital_irreps, std::size_t nsites,
                                 std::size_t first, std::span<const TaggedTerm* const> residual,
                                 Merge&& merge, Append&& append,
                                 const ProductPartition& partition = ProductPartition{}) {
    const std::size_t second = first + 1U;
    const std::size_t after = second + 1U;
    const auto& left_four_body = left.four_body();
    const auto& left_one_body = left.one_body();
    const auto& right_single = right.four_body();
    const auto& right_one_body = right.one_body();
    auto left_new_singles =
        std::count_if(left_one_body.begin(), left_one_body.end(), [&](const auto& entry) {
            return entry.first.site >= after && !left_four_body.contains(entry.first);
        });
    auto right_new_singles =
        std::count_if(right_one_body.begin(), right_one_body.end(),
                      [&](const auto& entry) { return entry.first.site < first; });
    if (partition.global()) {
        std::set<std::tuple<std::size_t, std::size_t, int>> four_body_keys;
        for (const auto& member : partition.left)
            if (member.identity.family == OperatorFamily::four_body_single)
                four_body_keys.emplace(member.identity.first, member.identity.second,
                                       member.identity.external_particle_delta);
        left_new_singles =
            std::count_if(partition.left.begin(), partition.left.end(), [&](const auto& member) {
                const auto& id = member.identity;
                return id.family == OperatorFamily::one_body_single && id.first >= after &&
                       !four_body_keys.contains({id.first, id.second, id.external_particle_delta});
            });
        right_new_singles =
            std::count_if(partition.right.begin(), partition.right.end(), [&](const auto& member) {
                return member.identity.family == OperatorFamily::one_body_single &&
                       member.identity.first < first;
            });
    }
    // Left one-body complements can share an action channel with a four-body
    // single complement of the same key; right one-body paths are separate.
    const bool right_owns_crossing_one_body =
        right_new_singles != 0 && right_new_singles < left_new_singles;
    const auto include_left_one_body = [&](const SingleComplementKey& key) {
        return !right_owns_crossing_one_body || key.site < after;
    };
    const auto& left_singles = merge(left_four_body, left_one_body, include_left_one_body);
    const auto& left_pair = left.pairs();
    const auto& right_pair = right.pairs();
    auto left_two_block_pairs =
        std::count_if(left_pair.begin(), left_pair.end(), [&](const auto& entry) {
            return entry.first.first > second && entry.first.second > second;
        });
    auto right_two_block_pairs =
        std::count_if(right_pair.begin(), right_pair.end(), [&](const auto& entry) {
            return entry.first.first < first && entry.first.second < first;
        });
    if (partition.global()) {
        left_two_block_pairs =
            std::count_if(partition.left.begin(), partition.left.end(), [&](const auto& member) {
                const auto& id = member.identity;
                return id.family == OperatorFamily::pair_complement && id.first > second &&
                       id.second > second;
            });
        right_two_block_pairs =
            std::count_if(partition.right.begin(), partition.right.end(), [&](const auto& member) {
                const auto& id = member.identity;
                return id.family == OperatorFamily::pair_complement && id.first < first &&
                       id.second < first;
            });
    }
    if (!partition.switched && (left_two_block_pairs == 0) != (right_two_block_pairs == 0))
        throw std::logic_error("two-block pair representations are incomplete: bond " +
                               vm::base::text(first) + ", left two-block pairs " +
                               vm::base::text(left_two_block_pairs) + ", right two-block pairs " +
                               vm::base::text(right_two_block_pairs));
    // Each weighted pair is keyed by its external pair. Minimize the actual
    // resident key count, using the smaller external block only for ties.
    const bool right_owns_two_block_pairs =
        partition.switched
            ? stores_pair_complements(nsites, true, after)
            : right_two_block_pairs < left_two_block_pairs ||
                  (right_two_block_pairs == left_two_block_pairs && first <= nsites - after);

    const LocalAlgebra first_algebra(orbital_irreps[first]);
    const LocalAlgebra second_algebra(orbital_irreps[second]);
    const auto emit = [&](const auto& left_op, LocalOperatorKind first_kind, int middle_two_rank,
                          LocalOperatorKind second_kind, const auto& right_op,
                          double coefficient = 1.0, bool direct_scalar_pair = false) {
        const auto& first_local = first_algebra[first_kind];
        const auto& second_local = second_algebra[second_kind];
        if (couple({left_op.two_rank, 0}, first_local.spin).two_rank != middle_two_rank ||
            couple({middle_two_rank, 0}, second_local.spin).two_rank != right_op.two_rank ||
            left_op.particle_delta + first_local.particle_delta + second_local.particle_delta +
                    right_op.particle_delta !=
                0 ||
            !(left_op.point_group_flux + first_local.point_group_delta +
                  second_local.point_group_delta + right_op.point_group_flux ==
              PG{}))
            throw std::logic_error("two-site contribution violates a selection rule: bond " +
                                   vm::base::text(first) + ", left two-rank " +
                                   vm::base::text(left_op.two_rank) + ", middle two-rank " +
                                   vm::base::text(middle_two_rank) + ", right two-rank " +
                                   vm::base::text(right_op.two_rank));
        append(left_op, first_kind, middle_two_rank, second_kind, right_op, coefficient,
               direct_scalar_pair);
    };

    if (left.scalar_complement())
        emit(*left.scalar_complement(), LocalOperatorKind::identity, 0, LocalOperatorKind::identity,
             right.scalar());
    if (right.scalar_complement())
        emit(left.scalar(), LocalOperatorKind::identity, 0, LocalOperatorKind::identity,
             *right.scalar_complement());

    const auto append_left_single = [&](const SingleComplementKey& key, const auto& complement) {
        if (key.site == first) {
            emit(complement, key.continuation_kind, 0, LocalOperatorKind::identity, right.scalar());
        } else if (key.site == second) {
            emit(complement, LocalOperatorKind::fill, 1, key.continuation_kind, right.scalar());
        } else {
            emit(complement, LocalOperatorKind::fill, 1, LocalOperatorKind::fill,
                 right.single(key.site, key.external_particle_delta));
        }
    };
    for (const auto& [key, complement] : left_singles)
        append_left_single(key, complement);
    const auto append_right_single = [&](const SingleComplementKey& key, const auto& complement) {
        if (key.site == second) {
            emit(left.scalar(), LocalOperatorKind::identity, 0, key.continuation_kind, complement);
        } else if (key.site == first) {
            emit(left.scalar(), key.continuation_kind, 1, LocalOperatorKind::fill, complement);
        } else {
            emit(left.single(key.site, key.external_particle_delta), LocalOperatorKind::fill, 1,
                 LocalOperatorKind::fill, complement);
        }
    };
    for (const auto& [key, complement] : right_single)
        append_right_single(key, complement);
    for (const auto& [key, complement] : right_one_body)
        if (key.site >= first || right_owns_crossing_one_body)
            append_right_single(key, complement);

    const auto append_left_pair = [&](const auto& key, const auto& complement, double weight) {
        // Chan et al., arXiv:1605.02611, Eq. (30) and text after Eq. (35):
        // use right-weighted pairs before the left block crosses its complement threshold.
        if (right_owns_two_block_pairs && key.first > second && key.second > second)
            return;
        const std::size_t before = 2U;
        const auto first_step = close_pair_at(key, first, before);
        const std::size_t after_first = before - pair_count_at(key, first);
        const auto second_step = close_pair_at(key, second, after_first);
        const std::size_t remaining = after_first - pair_count_at(key, second);
        const auto* right_op = &right.scalar();
        if (remaining == 2U)
            right_op = &right.bare_pair(key);
        else if (remaining == 1U) {
            const std::size_t site = key.first > second ? key.first : key.second;
            right_op = &right.single(site, pair_delta_at(key, site));
        }
        emit(complement, first_step.kind, rank_for_pair_count(after_first, key.two_rank),
             second_step.kind, *right_op, weight * first_step.scale * second_step.scale,
             weight == 1.0 && remaining == 2U && key.two_rank == 0 &&
                 key.external_particle_delta != 0 && key.first > second);
    };
    for (const auto& [key, complement] : left_pair)
        append_left_pair(key, complement, 1.0);
    for (const auto& expansion : partition.left_expansion) {
        const auto& key = expansion.internal;
        const auto& normal = left.bare_pair(
            {key.first, key.second, key.two_rank, -expansion.external.external_particle_delta});
        append_left_pair(expansion.external, normal, expansion.coefficient);
    }

    const auto append_right_pair = [&](const auto& key, const auto& complement, double weight) {
        // After the crossover, use the resident left-weighted pairs.
        if (!right_owns_two_block_pairs && key.first < first && key.second < first)
            return;
        const std::size_t processed = static_cast<std::size_t>(key.first < first) +
                                      static_cast<std::size_t>(key.second < first);
        const auto* left_op = &left.scalar();
        if (processed == 2U)
            left_op = &left.bare_pair(key);
        else if (processed == 1U) {
            const std::size_t site = key.first < first ? key.first : key.second;
            left_op = &left.single(site, pair_delta_at(key, site));
        }
        const auto first_step = open_pair_at(key, first, processed);
        const std::size_t after_first = processed + pair_count_at(key, first);
        const auto second_step = open_pair_at(key, second, after_first);
        emit(*left_op, first_step.kind, rank_for_pair_count(after_first, key.two_rank),
             second_step.kind, complement, weight * first_step.scale * second_step.scale,
             weight == 1.0 && processed == 2U && key.two_rank == 0 &&
                 key.external_particle_delta != 0 && key.second < first);
    };
    for (const auto& [key, complement] : right_pair)
        append_right_pair(key, complement, 1.0);
    for (const auto& expansion : partition.right_expansion) {
        const auto& key = expansion.internal;
        const auto& normal = right.bare_pair(
            {key.first, key.second, key.two_rank, -expansion.external.external_particle_delta});
        append_right_pair(expansion.external, normal, expansion.coefficient);
    }

    for (const auto* residual_term : residual) {
        const auto& term = *residual_term;
        const auto left_sites = source_sites(term, 0U, first);
        const auto right_sites = source_sites(term, after, nsites);
        if (left_sites.size() > 1U || right_sites.size() > 1U)
            throw std::logic_error("two-site residual has a nonlocal pair: bond " +
                                   vm::base::text(first) + ", left sources " +
                                   vm::base::text(left_sites.size()) + ", right sources " +
                                   vm::base::text(right_sites.size()));
        const auto* left_op = &left.scalar();
        const auto* right_op = &right.scalar();
        if (!left_sites.empty())
            left_op = &left.single(left_sites.front(),
                                   side_particle_delta(term, 0U, first, orbital_irreps));
        if (!right_sites.empty())
            right_op = &right.single(right_sites.front(),
                                     side_particle_delta(term, after, nsites, orbital_irreps));
        const auto first_kind = factor_at(term, first).kind;
        const auto second_kind = factor_at(term, second).kind;
        const int middle = couple({left_op->two_rank, 0}, first_algebra[first_kind].spin).two_rank;
        emit(*left_op, first_kind, middle, second_kind, *right_op, term.coefficient);
    }
}

} // namespace vibemaquis::boundary_detail

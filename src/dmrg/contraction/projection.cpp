#include "dmrg/contraction/projection.hpp"
#include "base/text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>

namespace vibemaquis {
namespace {

constexpr std::size_t maximum_active_factors = 4U;
constexpr int maximum_local_two_rank = 2;

struct ProjectionKey {
    std::size_t rank_count = 0U;
    std::array<int, maximum_active_factors> ranks{};
    std::array<int, maximum_active_factors> source_path{};
    std::size_t cut = 0U;

    friend constexpr bool operator==(ProjectionKey, ProjectionKey) = default;
    friend constexpr auto operator<=>(ProjectionKey, ProjectionKey) = default;
};

struct ProjectionValue {
    int two_rank = 0;
    std::size_t left_count = 0U;
    std::array<int, maximum_active_factors> left_path{};
    std::size_t right_count = 0U;
    std::array<int, maximum_active_factors> right_path{};
    double weight = 0.0;
};

struct ProjectionEntry {
    ProjectionKey key;
    ProjectionValue value;
};

#define VM_PROJECTION_ROWS
constexpr auto projection_table = std::to_array<ProjectionEntry>({
#include "dmrg/contraction/projection_table.inc"
});
#undef VM_PROJECTION_ROWS

static_assert(std::is_sorted(projection_table.begin(), projection_table.end(),
                             [](const auto& lhs, const auto& rhs) { return lhs.key < rhs.key; }));

struct ScaleKey {
    int family = 0;
    std::size_t rank_count = 0U;
    std::array<int, maximum_active_factors> ranks{};
    std::array<int, maximum_active_factors> source_path{};
    std::size_t outer_cut = 0U;
    std::size_t inner_cut = 0U;
    int outside = 0;

    friend constexpr bool operator==(ScaleKey, ScaleKey) = default;
    friend constexpr auto operator<=>(ScaleKey, ScaleKey) = default;
};

struct ScaleEntry {
    ScaleKey key;
    StructuralScale value;
};

struct ScaleKeyLess {
    bool operator()(const ScaleEntry& entry, const ScaleKey& key) const noexcept {
        return entry.key < key;
    }
    bool operator()(const ScaleKey& key, const ScaleEntry& entry) const noexcept {
        return key < entry.key;
    }
};

constexpr auto scale_table = std::to_array<ScaleEntry>({
#include "dmrg/contraction/transition_table.inc"
});

static_assert(std::is_sorted(scale_table.begin(), scale_table.end(),
                             [](const auto& lhs, const auto& rhs) {
                                 return std::tuple{lhs.key, lhs.value.two_rank} <
                                        std::tuple{rhs.key, rhs.value.two_rank};
                             }));
static_assert(std::adjacent_find(scale_table.begin(), scale_table.end(),
                                 [](const auto& lhs, const auto& rhs) {
                                     return lhs.key == rhs.key &&
                                            lhs.value.two_rank == rhs.value.two_rank;
                                 }) == scale_table.end());

std::vector<int> expand_path(std::span<const int> ranks, std::span<const int> active_path) {
    if (ranks.empty())
        return {0};
    std::vector<int> result;
    result.reserve(ranks.size());
    int running = 0;
    std::size_t active = 0U;
    for (const int rank : ranks) {
        if (rank != 0) {
            if (active >= active_path.size())
                throw std::logic_error("projection table path is truncated: ranks " +
                                       vm::base::text(ranks.size()) + ", active path length " +
                                       vm::base::text(active_path.size()));
            running = active_path[active++];
        }
        result.push_back(running);
    }
    if (active != active_path.size())
        throw std::logic_error("projection table path has unused ranks: used " +
                               vm::base::text(active) + " of " +
                               vm::base::text(active_path.size()) + " active path entries");
    return result;
}

// Active-factor key of a scalar TaggedTerm path at one spatial cut. Rank-zero local
// factors are recorded in the side rank lists but do not enter the key.
ProjectionKey tagged_projection_key(const TaggedTerm& term, std::size_t spatial_cut,
                                    std::span<const PG> orbital_irreps,
                                    std::vector<int>* left_ranks = nullptr,
                                    std::vector<int>* right_ranks = nullptr) {
    if (spatial_cut > orbital_irreps.size())
        throw std::out_of_range("projection cut is outside the lattice: cut " +
                                vm::base::text(spatial_cut) + ", orbitals " +
                                vm::base::text(orbital_irreps.size()));
    if (term.active_factors().empty() || term.bond_spins.front().two_rank != 0 ||
        term.bond_spins[term.factor_count].two_rank != 0)
        throw std::invalid_argument(
            "projection requires one scalar TaggedTerm path: " +
            vm::base::text(term.active_factors().size()) + " active factors, first bond two-rank " +
            vm::base::text(term.bond_spins.front().two_rank) + ", last bond two-rank " +
            vm::base::text(term.bond_spins[term.factor_count].two_rank));

    ProjectionKey key;
    int running = 0;
    std::size_t previous_site = 0U;
    for (std::size_t factor = 0U; factor < term.active_factors().size(); ++factor) {
        const auto& tagged = term.active_factors()[factor];
        if (tagged.site >= orbital_irreps.size())
            throw std::out_of_range("projection factor is outside the lattice: site " +
                                    vm::base::text(tagged.site) + ", orbitals " +
                                    vm::base::text(orbital_irreps.size()));
        if (factor != 0U && tagged.site <= previous_site)
            throw std::invalid_argument("projection requires ordered active factors: factor " +
                                        vm::base::text(factor) + " at site " +
                                        vm::base::text(tagged.site) + " follows site " +
                                        vm::base::text(previous_site));
        previous_site = tagged.site;
        const int rank =
            shared_local_algebra(orbital_irreps[tagged.site])[tagged.kind].spin.two_rank;
        const int target = term.bond_spins[factor + 1U].two_rank;
        if (!triangle(running, rank, target))
            throw std::invalid_argument("projection source path violates a spin triangle: factor " +
                                        vm::base::text(factor) + ", incoming two-rank " +
                                        vm::base::text(running) + ", local two-rank " +
                                        vm::base::text(rank) + ", outgoing two-rank " +
                                        vm::base::text(target));
        running = target;
        if (auto* side = tagged.site < spatial_cut ? left_ranks : right_ranks)
            side->push_back(rank);
        if (rank == 0)
            continue;
        if (rank > maximum_local_two_rank)
            throw std::out_of_range("projection local rank exceeds the proven domain: two-rank " +
                                    vm::base::text(rank) + " at site " +
                                    vm::base::text(tagged.site) + ", maximum " +
                                    vm::base::text(maximum_local_two_rank));
        if (key.rank_count == maximum_active_factors)
            throw std::out_of_range("projection support exceeds four active factors: factor " +
                                    vm::base::text(factor) + " at site " +
                                    vm::base::text(tagged.site) + " is the fifth nonscalar one");
        key.ranks[key.rank_count] = rank;
        key.source_path[key.rank_count] = target;
        ++key.rank_count;
        if (tagged.site < spatial_cut)
            ++key.cut;
    }
    if (running != 0)
        throw std::invalid_argument("projection source path is not scalar: final two-rank " +
                                    vm::base::text(running));
    return key;
}

} // namespace

std::vector<ProjectedPath> project_tagged_path(const TaggedTerm& term, std::size_t spatial_cut,
                                               std::span<const PG> orbital_irreps) {
    std::vector<int> left_ranks;
    std::vector<int> right_ranks;
    left_ranks.reserve(term.active_factors().size());
    right_ranks.reserve(term.active_factors().size());
    const auto key =
        tagged_projection_key(term, spatial_cut, orbital_irreps, &left_ranks, &right_ranks);

    const auto first = std::lower_bound(projection_table.begin(), projection_table.end(), key,
                                        [](const ProjectionEntry& entry, ProjectionKey candidate) {
                                            return entry.key < candidate;
                                        });
    if (first == projection_table.end() || !(first->key == key))
        throw std::logic_error("admissible projection is absent from the frozen table: cut " +
                               vm::base::text(spatial_cut) + ", active factors " +
                               vm::base::text(key.rank_count) + ", factors left of cut " +
                               vm::base::text(key.cut));

    std::vector<ProjectedPath> result;
    for (auto where = first; where != projection_table.end() && where->key == key; ++where) {
        const auto& value = where->value;
        result.push_back(
            {value.two_rank,
             expand_path(left_ranks, std::span<const int>{value.left_path}.first(value.left_count)),
             expand_path(right_ranks,
                         std::span<const int>{value.right_path}.first(value.right_count)),
             value.weight});
    }
    return result;
}

std::vector<StructuralScale> structural_scales(ScaleFamily family, const TaggedTerm& term,
                                               std::size_t outer_cut, std::size_t inner_cut,
                                               std::span<const PG> orbital_irreps,
                                               OutsidePair outside) {
    const auto outer = tagged_projection_key(term, outer_cut, orbital_irreps);
    const auto inner = tagged_projection_key(term, inner_cut, orbital_irreps);
    const ScaleKey key{static_cast<int>(family), outer.rank_count, outer.ranks,
                       outer.source_path,        outer.cut,        inner.cut,
                       static_cast<int>(outside)};
    const auto [first, last] =
        std::equal_range(scale_table.begin(), scale_table.end(), key, ScaleKeyLess{});
    if (first == last)
        throw std::logic_error("structural scale is absent from the frozen table: family " +
                               vm::base::text(static_cast<int>(family)) + ", outer cut " +
                               vm::base::text(outer_cut) + ", inner cut " +
                               vm::base::text(inner_cut) + ", outside pair " +
                               vm::base::text(static_cast<int>(outside)) + ", active factors " +
                               vm::base::text(outer.rank_count));
    std::vector<StructuralScale> result;
    result.reserve(static_cast<std::size_t>(last - first));
    for (auto where = first; where != last; ++where)
        result.push_back(where->value);
    return result;
}

} // namespace vibemaquis

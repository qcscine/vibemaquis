#include "dmrg/run/root_projections.hpp"
#include "base/text.hpp"

#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"
#include "dmrg/tensor/two_site.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace vibemaquis::dmrg_detail {

Su2RootProjections::Su2RootProjections(PlannedBackend& engine,
                                       std::span<const std::span<const MpsTensor>> references,
                                       std::span<const MpsTensor> current,
                                       std::span<const LocalAlgebra> algebra,
                                       std::span<const PG> irreps, bool first_rightward)
    : engine_(engine), references_(references), algebra_(algebra), irreps_(irreps) {
    const auto k = current.size();
    for (std::size_t r = 0U; r < references.size(); ++r)
        if (references[r].size() != k)
            throw std::invalid_argument(
                "SU2 root projection reference differs in length: reference " + vm::base::text(r) +
                " has " + vm::base::text(references[r].size()) + " sites, current " +
                vm::base::text(k));
    left_.assign(references.size(), std::vector<std::optional<PlannedState>>(k + 1U));
    right_.assign(references.size(), std::vector<std::optional<PlannedState>>(k + 1U));
    for (std::size_t r = 0; r < references.size(); ++r) {
        const auto& reference = references[r];
        left_[r][0].emplace(load_state(
            engine_,
            string_vacuum(union_index(current.front().left_index(), reference.front().left_index()),
                          0U, false),
            k));
        right_[r][k].emplace(load_state(
            engine_,
            string_vacuum(union_index(current.back().right_index(), reference.back().right_index()),
                          k, true),
            k));
        if (first_rightward)
            for (std::size_t site = k; site-- > 2U;)
                step_right(r, site, current);
        else
            for (std::size_t site = 0; site + 2U < k; ++site)
                step_left(r, site, current);
    }
}

// Both states' site `site` padded to the union of their bonds on either side.
namespace {
std::pair<MpsTensor, MpsTensor> padded_sites(const MpsTensor& current, const MpsTensor& reference) {
    const auto left = union_index(current.left_index(), reference.left_index());
    const auto right = union_index(current.right_index(), reference.right_index());
    return {pad(current, left, right), pad(reference, left, right)};
}
} // namespace

void Su2RootProjections::step_left(std::size_t r, std::size_t site,
                                   std::span<const MpsTensor> current) {
    const auto& source = *left_[r][site];
    const auto [bra, ket] = padded_sites(current[site], references_[r][site]);
    left_[r][site + 1U].emplace(step_state(engine_, carry_root(source.layout), source, ket, &bra,
                                           algebra_[site], site, false));
}

void Su2RootProjections::step_right(std::size_t r, std::size_t site,
                                    std::span<const MpsTensor> current) {
    const auto& source = *right_[r][site + 1U];
    const auto [bra, ket] = padded_sites(current[site], references_[r][site]);
    right_[r][site].emplace(step_state(engine_, carry_root(source.layout), source, ket, &bra,
                                       algebra_[site], site, true));
}

void Su2RootProjections::advanced(std::size_t first, bool rightward,
                                  std::span<const MpsTensor> current) {
    for (std::size_t r = 0; r < references_.size(); ++r)
        if (rightward)
            step_left(r, first, current);
        else
            step_right(r, first + 1U, current);
}

std::vector<std::vector<double>> Su2RootProjections::vectors(std::size_t first,
                                                             std::span<const MpsTensor> current,
                                                             const Su2PairCoupledBasis& basis) {
    std::vector<std::vector<double>> out;
    out.reserve(references_.size());
    for (std::size_t r = 0; r < references_.size(); ++r) {
        const auto& reference = references_[r];
        const auto& left = left_[r][first];
        const auto& right = right_[r][first + 2U];
        if (!left || !right)
            throw std::logic_error("SU2 root projection boundary is absent: reference " +
                                   vm::base::text(r) + ", bond " + vm::base::text(first) +
                                   (left ? ", right boundary" : ", left boundary") + " missing");
        // Both pairs padded to the union bonds, their centre too, so the reference pair joins
        // into the current pair's padded basis exactly.
        const auto outer_left =
            union_index(current[first].left_index(), reference[first].left_index());
        const auto centre =
            union_index(current[first].right_index(), reference[first].right_index());
        const auto outer_right =
            union_index(current[first + 1U].right_index(), reference[first + 1U].right_index());
        const Su2PairCoupledBasis padded(
            TwoSiteTensor::shape_for(pad(current[first], outer_left, centre),
                                     pad(current[first + 1U], centre, outer_right)));
        std::vector<double> x(padded.scalar_size()), y(padded.scalar_size());
        padded.join(pad(reference[first], outer_left, centre),
                    pad(reference[first + 1U], centre, outer_right), x);
        const auto member = string_identity(root_string);
        const std::array canonical{plan::gpu_home_canonical_layout(left->layout),
                                   plan::gpu_home_canonical_layout(right->layout)};
        const std::array<const BatchedLayout*, 2> stored =
            engine_.gpu_homes() ? std::array{&canonical[0], &canonical[1]}
                                : std::array<const BatchedLayout*, 2>{};
        engine_.prepare(batched_action_planner_words(
                            plan_identity_action_templates(left->layout, right->layout, member,
                                                           engine_.gpu_homes()),
                            left->layout, right->layout, padded, irreps_, first,
                            engine_.chunk_elements(), engine_.devices(), stored),
                        left->values, right->values, padded);
        engine_.apply(x, y);
        // The current basis's part: every tile's leading rows and columns (padding appends).
        std::map<std::tuple<ReducedCharge, ReducedCharge, ReducedCharge, ReducedCharge,
                            std::uint32_t, std::uint32_t, int>,
                 const Su2PairCoupledTile*>
            tiles;
        for (const auto& tile : padded.tiles()) {
            const auto& k = tile.key;
            tiles.emplace(std::tuple{k.left_bond, k.physical_left, k.physical_right, k.right_bond,
                                     k.physical_left_ordinal, k.physical_right_ordinal,
                                     k.pair_spin_twice},
                          &tile);
        }
        auto& v = out.emplace_back(basis.scalar_size(), 0.0);
        for (const auto& tile : basis.tiles()) {
            const auto& k = tile.key;
            const auto found = tiles.find(std::tuple{k.left_bond, k.physical_left, k.physical_right,
                                                     k.right_bond, k.physical_left_ordinal,
                                                     k.physical_right_ordinal, k.pair_spin_twice});
            if (found == tiles.end())
                continue;
            const auto& p = *found->second;
            for (std::uint32_t c = 0; c < tile.columns; ++c)
                for (std::uint32_t i = 0; i < tile.rows; ++i)
                    v[tile.arena_offset + i + std::size_t(tile.rows) * c] =
                        y[p.arena_offset + i + std::size_t(p.rows) * c];
        }
    }
    return out;
}

} // namespace vibemaquis::dmrg_detail

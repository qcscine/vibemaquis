#include "dmrg/measurement/su2/fusion.hpp"
#include "base/text.hpp"

#include "dmrg/measurement/su2/su2_rdm_tables.inc"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vibemaquis::su2_rdm {
namespace generated = generated_su2_rdm;

namespace {
constexpr std::array<std::size_t, 5> channel_counts{0, 1, 2, 5, 14};

const generated::ScalarChannel* find_channel(std::uint8_t rank, std::uint8_t channel) noexcept {
    for (const auto& entry : generated::scalar_channels)
        if (entry.rank == rank && entry.index == channel)
            return &entry;
    return nullptr;
}

void require_rank(std::uint8_t rank) {
    if (rank == 0 || rank > max_particle_rank)
        throw std::invalid_argument("generic SU2 RDM particle rank must be one through four: got " +
                                    vm::base::text(rank));
}

} // namespace

std::size_t nscalar_channels(std::uint8_t particle_rank) noexcept {
    return particle_rank < channel_counts.size() ? channel_counts[particle_rank] : 0;
}

FusionTree scalar_tree(std::uint8_t particle_rank, std::uint8_t channel) {
    require_rank(particle_rank);
    const auto* source = find_channel(particle_rank, channel);
    if (source == nullptr)
        throw std::invalid_argument("generic SU2 RDM scalar channel is out of range: channel " +
                                    vm::base::text(channel) + " for particle rank " +
                                    vm::base::text(particle_rank) + ", which has " +
                                    vm::base::text(nscalar_channels(particle_rank)) + " channels");
    FusionTree result;
    result.particle_rank = particle_rank;
    result.channel = channel;
    result.nleaves = static_cast<std::uint8_t>(2U * particle_rank);
    result.nvertices = static_cast<std::uint8_t>(result.nleaves - 1U);
    result.internal.fill(-1);
    result.leaf_order.fill(0xFFU);
    result.grades.fill(0U);
    std::copy_n(source->internal.begin(), source->length, result.internal.begin());
    for (std::size_t leaf = 0; leaf < result.nleaves; ++leaf) {
        result.leaf_order[leaf] = static_cast<std::uint8_t>(leaf);
        result.grades[leaf] = 1U;
    }
    if (!valid(result))
        throw std::logic_error(
            "generated generic SU2 RDM scalar channel is invalid: particle rank " +
            vm::base::text(particle_rank) + ", channel " + vm::base::text(channel));
    return result;
}

bool valid(const FusionTree& tree) noexcept {
    const auto expected_leaves = static_cast<std::size_t>(2U * tree.particle_rank);
    if (tree.particle_rank == 0 || tree.particle_rank > max_particle_rank ||
        tree.nleaves != expected_leaves || tree.nvertices + 1U != tree.nleaves ||
        tree.channel >= nscalar_channels(tree.particle_rank))
        return false;
    std::array<bool, max_leaves> seen{};
    for (std::size_t leaf = 0; leaf < tree.nleaves; ++leaf) {
        if (tree.leaf_order[leaf] >= tree.nleaves || seen[tree.leaf_order[leaf]] ||
            tree.grades[leaf] > 1U)
            return false;
        seen[tree.leaf_order[leaf]] = true;
    }
    int running = 1;
    for (std::size_t vertex = 0; vertex < tree.nvertices; ++vertex) {
        const int target = static_cast<int>(static_cast<std::uint8_t>(tree.internal[vertex]));
        if (!triangle_allowed(running, 1, target))
            return false;
        running = target;
    }
    if (running != 0)
        return false;
    const auto* generated_channel = find_channel(tree.particle_rank, tree.channel);
    if (generated_channel == nullptr || generated_channel->length != tree.nvertices)
        return false;
    return std::equal(tree.internal.begin(), tree.internal.begin() + tree.nvertices,
                      generated_channel->internal.begin());
}

ChannelExpansion physical_spin_trace(std::uint8_t particle_rank) {
    require_rank(particle_rank);
    ChannelExpansion result;
    result.particle_rank = particle_rank;
    result.size = static_cast<std::uint8_t>(nscalar_channels(particle_rank));
    for (const auto& channel : generated::scalar_channels)
        if (channel.rank == particle_rank)
            result.coefficient[channel.index] = channel.coefficient;
    return result;
}

void apply_adjacent_braid(FusionTree& tree, ChannelExpansion& expansion, std::size_t position) {
    if (!valid(tree) || expansion.particle_rank != tree.particle_rank ||
        expansion.size != nscalar_channels(tree.particle_rank) || position + 1U >= tree.nleaves)
        throw std::invalid_argument("invalid generic SU2 RDM adjacent braid: tree rank " +
                                    vm::base::text(tree.particle_rank) + " with " +
                                    vm::base::text(tree.nleaves) + " leaves, expansion rank " +
                                    vm::base::text(expansion.particle_rank) + " size " +
                                    vm::base::text(expansion.size) + " (expected " +
                                    vm::base::text(nscalar_channels(tree.particle_rank)) +
                                    "), position " + vm::base::text(position));
    std::array<double, max_scalar_channels> transformed{};
    bool found = false;
    for (const auto& entry : generated::braid_entries) {
        if (entry.rank != tree.particle_rank || entry.position != position)
            continue;
        found = true;
        double coefficient = entry.coefficient;
        // Generated entries contain the odd/odd Koszul sign (-1)^(g1 g2); any other grade
        // pair has none (GENERIC_SU2_RDM_CONVENTIONS.md section 3).
        if (!(tree.grades[position] && tree.grades[position + 1U]))
            coefficient = -coefficient;
        transformed[entry.row] += coefficient * expansion.coefficient[entry.column];
    }
    if (!found)
        throw std::logic_error("missing generated generic SU2 RDM braid table: particle rank " +
                               vm::base::text(tree.particle_rank) + ", position " +
                               vm::base::text(position));
    for (std::size_t channel = 0; channel < expansion.size; ++channel) {
        if (!std::isfinite(transformed[channel]))
            throw std::runtime_error("nonfinite generic SU2 RDM braid coefficient: channel " +
                                     vm::base::text(channel) + " is " +
                                     vm::base::text(transformed[channel]) + " at position " +
                                     vm::base::text(position));
        expansion.coefficient[channel] = transformed[channel] == 0.0 ? 0.0 : transformed[channel];
    }
    std::swap(tree.leaf_order[position], tree.leaf_order[position + 1U]);
    std::swap(tree.grades[position], tree.grades[position + 1U]);
}

void stable_site_order(FusionTree& tree, ChannelExpansion& expansion,
                       std::span<const std::size_t> sites) {
    if (!valid(tree) || sites.size() != tree.nleaves ||
        expansion.particle_rank != tree.particle_rank ||
        expansion.size != nscalar_channels(tree.particle_rank) ||
        expansion.size > expansion.coefficient.size())
        throw std::invalid_argument(
            "invalid generic SU2 RDM stable site order: " + vm::base::text(sites.size()) +
            " sites for a tree of " + vm::base::text(tree.nleaves) + " leaves, tree rank " +
            vm::base::text(tree.particle_rank) + ", expansion rank " +
            vm::base::text(expansion.particle_rank) + " size " + vm::base::text(expansion.size) +
            " (expected " + vm::base::text(nscalar_channels(tree.particle_rank)) + ", capacity " +
            vm::base::text(expansion.coefficient.size()) + ")");
    for (std::size_t channel = 0; channel < expansion.size; ++channel)
        if (!std::isfinite(expansion.coefficient[channel]))
            throw std::invalid_argument("nonfinite generic SU2 RDM channel expansion: channel " +
                                        vm::base::text(channel) + " coefficient " +
                                        vm::base::text(expansion.coefficient[channel]));
    std::array<std::size_t, max_leaves> current{};
    std::copy(sites.begin(), sites.end(), current.begin());
    for (std::size_t right = 1; right < tree.nleaves; ++right) {
        std::size_t position = right;
        while (position != 0U && current[position] < current[position - 1U]) {
            apply_adjacent_braid(tree, expansion, position - 1U);
            std::swap(current[position], current[position - 1U]);
            --position;
        }
    }
}

GeneratedLocalReduction generated_local_reduction(std::span<const std::int8_t> actions,
                                                  int incoming_spin_twice,
                                                  std::span<const std::int8_t> outgoing_path,
                                                  bool source_parity) {
    if (actions.empty() || actions.size() > 4U || actions.size() != outgoing_path.size())
        throw std::invalid_argument(
            "invalid generic SU2 RDM local reduction key: " + vm::base::text(actions.size()) +
            " actions and " + vm::base::text(outgoing_path.size()) +
            " path entries (expected equal counts from 1 to 4)");
    unsigned action_mask = 0U;
    for (std::size_t index = 0; index < actions.size(); ++index) {
        if (actions[index] != 1 && actions[index] != -1)
            throw std::invalid_argument("generic SU2 RDM local action must be +/-1: action " +
                                        vm::base::text(index) + " is " +
                                        vm::base::text(static_cast<int>(actions[index])));
        if (actions[index] == 1)
            action_mask |= 1U << index;
    }
    for (const auto& row : generated::local_reductions) {
        if (row.length != actions.size() || row.action_mask != action_mask ||
            row.source_parity != source_parity || row.incoming != incoming_spin_twice)
            continue;
        if (!std::equal(outgoing_path.begin(), outgoing_path.end(), row.path.begin()))
            continue;
        GeneratedLocalReduction result;
        result.count = row.count;
        for (std::size_t term = 0; term < row.count; ++term)
            result.terms[term] = {generated::local_family_names[row.family[term]],
                                  row.coefficient[term]};
        return result;
    }
    throw std::invalid_argument(
        "unreachable generic SU2 RDM local reduction key: " + vm::base::text(actions.size()) +
        " actions, action mask " + vm::base::text(action_mask) + ", incoming twice-spin " +
        vm::base::text(incoming_spin_twice) + ", source parity " + vm::base::text(source_parity));
}

} // namespace vibemaquis::su2_rdm

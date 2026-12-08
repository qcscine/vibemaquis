#pragma once

#include "dmrg/plan/gpu_home_action_program.hpp"
#include "dmrg/plan/gpu_home_aliases.hpp"

namespace vibemaquis::plan {
inline constexpr Word gpu_home_input_section = 28;

[[nodiscard]] std::vector<Word> gpu_home_action_alias_keys(const BatchedLayout& left,
                                                           const BatchedLayout& right);

// Coefficients and live source shapes; numerical geometry is planned at Execution's location.
void gpu_home_action_input_words(std::vector<Word>& words, const BatchedLayout& stored_left,
                                 const BatchedLayout& left, const BatchedLayout& stored_right,
                                 const BatchedLayout& right, Word orbitals, Word devices,
                                 Word elements, Word chunk, std::span<const Word> aliases);

struct GpuHomeActionInput {
    ActionPlan action;
    ActionParts parts;
    std::array<GpuHomeLayoutView, 2> layouts;
    GpuHomeMixPlanView mixes;
};

template <class Execution, class Arena>
GpuHomeActionInput gpu_home_action_input(const Execution& x, std::span<const Word> words,
                                         GpuHomeLayoutView left, GpuHomeLayoutView right,
                                         std::span<const Word> nodes, Arena& arena) {
    const auto payload = gpu_home_word_section(words, gpu_home_input_section);
    const GpuHomeProgramView program(payload);
    const auto sizes = program.table(0);
    const auto geometry = gpu_home_word_section(words, 1);
    if (sizes.size() != 5 || sizes[0] != nodes.size() || left.devices != nodes.size() ||
        right.devices != nodes.size() || !sizes[4] || geometry.size() != 6 ||
        geometry[3] != sizes[0] || geometry[4] != sizes[2])
        throw std::invalid_argument("home action input topology differs");
    GpuHomeActionInput result;
    result.action = plan_action(x, words.data(), Index(words.size()), arena, {}, false);
    const auto* uploaded = result.action.template_words;
    const auto table = [&](std::span<const Word> host, Word width) {
        if (!width || host.size() % width)
            throw std::invalid_argument("home action source table width differs");
        return Table{uploaded + (host.data() - words.data()), Index(host.size() / width),
                     Index(width)};
    };
    const auto aliases = program.table(3, 7);
    Word first_alias = 0;
    const auto prefix = [&](Table classes) {
        auto* begin = arena.template get<Word>(classes.count + 1);
        each(x, classes.count + 1, [=] VM_PLAN_FN(Index i) {
            begin[i] = i < classes.count ? classes.rows[i * 4 + 3] : 0;
        });
        thrust::exclusive_scan(x.policy(), begin, begin + classes.count + 1, begin);
        return begin;
    };
    const std::array physical{left, right};
    for (unsigned side = 0; side < 2; ++side) {
        const GpuHomeProgramView shape(program.table(1 + side));
        if (shape.words[0] != 4)
            throw std::invalid_argument("home action stored shape differs");
        GpuHomeShapeView stored{table(shape.table(0, 4), 4), table(shape.table(1, 2), 2),
                                table(shape.table(2, 6), 6), table(shape.table(3, 5), 5), nullptr};
        stored.class_begin = prefix(stored.classes);
        GpuHomeShapeView logical{table(gpu_home_word_section(words, 8 + side * 3), 4),
                                 table(gpu_home_word_section(words, 9 + side * 3), 2),
                                 result.action.slabs[side], result.action.identities[side]};
        logical.class_begin = prefix(logical.classes);
        const Word members = Word(logical.identities.count);
        if (first_alias > aliases.size() / 7 || members > aliases.size() / 7 - first_alias)
            throw std::invalid_argument("home action source aliases are truncated");
        const Table keys{table(aliases, 7).rows + first_alias * 7, Index(members), 7};
        const auto* mappings = gpu_home_alias_members(x, stored, logical, keys, arena);
        auto live = physical[side];
        live.locations = nullptr;
        live = gpu_home_logical_layout(x, stored, logical, live, mappings, bool(side), sizes[4],
                                       arena);
        auto* locations = arena.template get<GpuHomeBlockLocation>(Index(live.member_count));
        each(x, Index(live.member_count), [=] VM_PLAN_FN(Index i) {
            locations[i] = gpu_home_physical_block(live, live.members[i]);
        });
        live.locations = locations;
        result.layouts[side] = live;
        first_alias += members;
    }
    if (first_alias != aliases.size() / 7)
        throw std::invalid_argument("home action source aliases have trailing members");
    auto* node_of = arena.template get<Word>(Index(nodes.size()));
    x.copy(node_of, nodes.data(), Index(nodes.size_bytes()));
    result.parts =
        gpu_home_action_parts(x, result.action, result.layouts[0], result.layouts[1], arena);
    result.mixes = gpu_home_mixes(x, result.action, result.parts, result.layouts[0],
                                  result.layouts[1], node_of, Word(nodes.size()), arena);
    return result;
}
} // namespace vibemaquis::plan

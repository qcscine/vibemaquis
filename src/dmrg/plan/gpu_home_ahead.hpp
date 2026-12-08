#pragma once

#include "dmrg/plan/gpu_home_geometry.hpp"

namespace vibemaquis::plan {
BatchedLayout gpu_home_canonical_layout(const BatchedLayout& logical);
inline constexpr Word gpu_home_members_section = 36;

[[nodiscard]] std::vector<Word> gpu_home_member_words(const BatchedLayout& members, Word orbitals,
                                                      Word devices);
[[nodiscard]] std::span<const Word> gpu_home_member_section(std::span<const Word> words);
// The same member-only sort runs on the ahead thread or, for a cold/raw plan, on its
// execution stream. Prepared identities are checked before using their physical ordering.
template <class Execution, class Arena>
GpuHomeMemberPlan gpu_home_prepared_members(const Execution& execution, GpuHomeShapeView source,
                                            std::span<const Word> prepared, Word orbitals,
                                            Word devices, Arena& arena) {
    if (!orbitals || !devices || !source.class_begin || source.classes.width != 4 ||
        source.identities.width != 5 || source.classes.count < 0 || source.identities.count < 0)
        throw std::invalid_argument("prepared home members have invalid source metadata");
    if (prepared.empty())
        return gpu_home_member_plan(execution, source.identities, source.class_begin,
                                    Word(source.classes.count), orbitals, devices, arena);
    if (prepared.size() < 5 || prepared[0] != orbitals || prepared[1] != devices ||
        prepared[2] != Word(source.classes.count) || prepared[3] != Word(source.identities.count))
        throw std::invalid_argument("prepared home members have different dimensions");
    const Word classes = prepared[2], members = prepared[3], groups = prepared[4];
    Word remaining = Word(prepared.size() - 5);
    if (members > remaining / 7)
        throw std::invalid_argument("prepared home member tables are truncated");
    remaining -= 7 * members;
    if (classes >= remaining)
        throw std::invalid_argument("prepared home member tables are truncated");
    remaining -= classes + 1;
    if (remaining % 6 || groups != remaining / 6)
        throw std::invalid_argument("prepared home member tables are truncated");
    auto* data = arena.template get<Word>(Index(prepared.size()));
    execution.copy(data, prepared.data(), Index(prepared.size_bytes()));
    const auto *ids = data + 5, *first = ids + 5 * members, *owners = first + classes + 1,
               *order = owners + members;
    static_assert(sizeof(GpuHomeMemberGroup) == 6 * sizeof(Word));
    const auto* grouped = reinterpret_cast<const GpuHomeMemberGroup*>(order + members);
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    each(execution, Index(classes + 1), [=] VM_PLAN_FN(Index i) {
        if (first[i] != source.class_begin[i])
            atomic_max(error, Word{1});
    });
    each(execution, Index(members), [=] VM_PLAN_FN(Index i) {
        for (Word j = 0; j < 5; ++j)
            if (ids[Word(i) * 5 + j] != source.identities.rows[Word(i) * 5 + j])
                atomic_max(error, Word{1});
        const auto* id = ids + Word(i) * 5;
        if (owners[i] != gpu_home_index(id[0], id[1], id[2], orbitals, devices) ||
            order[i] >= members)
            atomic_max(error, Word{1});
    });
    if (execution.read(error))
        throw std::invalid_argument("prepared home member identities differ");
    const gpu_home_detail::MemberLess less{source.identities, first, owners, classes, orbitals};
    each(execution, Index(members), [=] VM_PLAN_FN(Index i) {
        if (i && !less(order[i - 1], order[i]))
            atomic_max(error, Word{1});
    });
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto g = grouped[i];
        if (g.cls >= classes || g.owner >= devices || !g.count || g.first > members ||
            g.count > members - g.first ||
            g.first != (i ? grouped[i - 1].first + grouped[i - 1].count : 0) ||
            (Word(i) + 1 == groups && g.first + g.count != members)) {
            atomic_max(error, Word{1});
            return;
        }
        for (Word j = g.first; j < g.first + g.count; ++j) {
            const auto key =
                gpu_home_detail::member_key(order[j], source.identities, first, classes, owners);
            if (key.cls != g.cls || key.owner != g.owner || key.pairs != g.pairs ||
                key.self != g.self_adjoint)
                atomic_max(error, Word{1});
        }
    });
    if ((members && !groups) || execution.read(error))
        throw std::invalid_argument("prepared home member order or groups differ");
    return {owners, order, first, grouped, classes, members, groups};
}
extern template GpuHomeMemberPlan gpu_home_prepared_members(const HostExecution&, GpuHomeShapeView,
                                                            std::span<const Word>, Word, Word,
                                                            HostArena&);
} // namespace vibemaquis::plan

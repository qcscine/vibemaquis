#include "dmrg/plan/gpu_home_ahead.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/batched_action.hpp"

#include <set>

namespace vibemaquis::plan {
BatchedLayout gpu_home_canonical_layout(const BatchedLayout& logical) {
    std::set<OperatorIdentity> identities;
    for (const auto& member : logical.members())
        identities.insert(adjoint_key(member.identity).stored);
    for (const auto& identity : identities)
        if (!logical.find(identity))
            throw std::logic_error("moving boundary lacks a canonical member");
    return trim_batched_layout(logical,
                               std::vector<OperatorIdentity>(identities.begin(), identities.end()));
}
template GpuHomeMemberPlan gpu_home_prepared_members(const HostExecution&, GpuHomeShapeView,
                                                     std::span<const Word>, Word, Word, HostArena&);

std::vector<Word> gpu_home_member_words(const BatchedLayout& members, Word orbitals, Word devices) {
    const HostExecution execution;
    HostArena arena;
    const auto source = copy_gpu_home_shape(execution, members, arena);
    const auto plan = gpu_home_member_plan(execution, source.identities, source.class_begin,
                                           Word(source.classes.count), orbitals, devices, arena);
    std::vector<Word> result{orbitals, devices, plan.classes, plan.members, plan.group_count};
    result.insert(result.end(), source.identities.rows, source.identities.rows + plan.members * 5);
    result.insert(result.end(), plan.class_begin, plan.class_begin + plan.classes + 1);
    result.insert(result.end(), plan.owners, plan.owners + plan.members);
    result.insert(result.end(), plan.order, plan.order + plan.members);
    for (Word i = 0; i < plan.group_count; ++i) {
        const auto g = plan.groups[i];
        result.insert(result.end(), {g.cls, g.owner, g.pairs, g.self_adjoint, g.first, g.count});
    }
    return result;
}

std::span<const Word> gpu_home_member_section(std::span<const Word> words) {
    for (std::size_t i = !words.empty() && words[0] == 0x564d535445503031ULL ? 1 : 0;
         i < words.size();) {
        if (words.size() - i < 3 || !words[i + 2] ||
            words[i + 1] > (words.size() - i - 3) / words[i + 2])
            throw std::invalid_argument("home step metadata section is truncated");
        const auto size = std::size_t(words[i + 1] * words[i + 2]);
        if (words[i] == gpu_home_members_section) {
            if (words[i + 2] != 1)
                throw std::invalid_argument("home step member section has an invalid width");
            return words.subspan(i + 3, size);
        }
        i += 3 + size;
    }
    return {};
}
} // namespace vibemaquis::plan

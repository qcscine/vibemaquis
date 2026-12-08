#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/gpu_home_action_layout.hpp"
#include "dmrg/plan/gpu_home_aliases.hpp"
#include "dmrg/plan/gpu_home_mixes.hpp"
#include "dmrg/plan/gpu_home_tables.hpp"

#include "dmrg/contraction/adjoint.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace vibemaquis::plan {

template ActionPlan plan_action(const HostExecution&, const Word*, Index, HostArena&,
                                std::span<const unsigned>, bool);
template ActionParts action_parts(const HostExecution&, const ActionPlan&, Word, HostArena&);
template ActionShare action_share(const HostExecution&, const ActionPlan&, const ActionParts&, Word,
                                  Word, bool, HostArena&, bool);
template Calls action_calls(const HostExecution&, const ActionShare&, const ActionArenas&,
                            HostArena&);
template Calls diagonal_calls(const HostExecution&, const ActionShare&, double*, double*, double*,
                              HostArena&);

namespace {

void check_home(Word owner, Word devices) {
    if (devices == 0 || owner >= devices)
        throw std::invalid_argument("home plan has an invalid device");
}

} // namespace

bool pair_operator(OperatorFamily family) noexcept {
    return gpu_home_pair_family(Word(family));
}

bool single_operator(OperatorFamily family) noexcept {
    return gpu_home_single_family(Word(family));
}

Word operator_home(const OperatorIdentity& identity, Word orbitals, Word devices) {
    check_home(0, devices);
    if (orbitals == 0)
        throw std::invalid_argument("home plan needs an orbital count");
    if (Word(identity.family) > Word(OperatorFamily::rdm_string))
        throw std::invalid_argument("home plan has an unknown operator family");
    if (identity.family == OperatorFamily::normal_scalar ||
        identity.family == OperatorFamily::scalar_complement)
        return 0;
    // RDM string numbers are not orbital indices and have their own distribution.
    if (identity.family == OperatorFamily::rdm_string)
        return identity.first % devices;
    if (identity.first >= orbitals ||
        (pair_operator(identity.family) && identity.second >= orbitals))
        throw std::invalid_argument("home plan operator index exceeds active space");
    const Word result =
        gpu_home_index(Word(identity.family), identity.first, identity.second, orbitals, devices);
    if (result == gpu_home_none)
        throw std::overflow_error("home plan pair ordinal overflow");
    return result;
}

const MemberView& GpuHomeLayout::member(Word slab, Word row) const {
    if (slab >= slab_begin.size() || slab + 1 >= slab_begin.size() ||
        row >= slab_begin[slab + 1] - slab_begin[slab])
        throw std::out_of_range("home plan member is outside the slab");
    return members.at(slab_begin[slab] + row);
}

GpuHomeLayout gpu_home_layout(const BatchedLayout& stored, const BatchedLayout& logical, bool right,
                              Word orbitals, Word devices) {
    HostArena arena;
    return read_gpu_home_layout(
        HostExecution{},
        gpu_home_layout(HostExecution{}, stored, logical, right, orbitals, devices, {}, arena));
}

ActionParts gpu_home_action_parts(const ActionPlan& action, const GpuHomeLayout& left,
                                  const GpuHomeLayout& right, HostArena& arena) {
    const auto l = copy_gpu_home_layout(HostExecution{}, left, arena);
    const auto r = copy_gpu_home_layout(HostExecution{}, right, arena);
    return gpu_home_action_parts(HostExecution{}, action, l, r, arena);
}

ActionPlan gpu_home_action_members(const ActionPlan& action, ActionParts& parts, HostArena& arena) {
    return gpu_home_action_members(HostExecution{}, action, parts, arena);
}

} // namespace vibemaquis::plan

#pragma once

#include "dmrg/plan/calls.hpp"

namespace vibemaquis::plan::gpu_home_call_detail {
VM_PLAN_FN inline bool equal(const CallKey& a, const CallKey& b) {
    return !call_detail::key_before(a, b) && !call_detail::key_before(b, a);
}
struct Order {
    Index* indices;
    CallKey* keys;
};
template <class Execution, class KeyAt, class Arena>
Order order(const Execution& execution, Index entries, KeyAt key_at, Arena& arena) {
    auto* indices = arena.template get<Index>(entries);
    auto* keys = arena.template get<CallKey>(entries);
    thrust::sequence(execution.policy(), indices, indices + entries);
    each(execution, entries, [=] VM_PLAN_FN(Index i) { keys[i] = key_at(i); });
    // The existing lexicographic comparator needs no host maximum or packed-key width.
    thrust::stable_sort(execution.policy(), indices, indices + entries,
                        call_detail::KeyBefore{keys});
    return {indices, keys};
}
} // namespace vibemaquis::plan::gpu_home_call_detail

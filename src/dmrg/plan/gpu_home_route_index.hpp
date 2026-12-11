#pragma once
#include "dmrg/plan/execution.hpp"
#include <thrust/binary_search.h>

namespace vibemaquis::plan {
// Packet bases are row prefixes, computed once rather than rescanned for each route.
template <class Execution>
void gpu_home_route_offsets(const Execution& x, const Word* totals, Word kinds, Word ranks,
                            Word* send, Word* receive, Word* error) {
    each(x, Index(kinds * ranks), [=] VM_PLAN_FN(Index row) {
        const Word kind = Word(row) / ranks, rank = Word(row) % ranks;
        Word sent = 0, received = 0;
        for (Word peer = 0; peer < ranks; ++peer) {
            const Word out = (kind * ranks + rank) * ranks + peer;
            const Word in = (kind * ranks + peer) * ranks + rank;
            send[out] = sent;
            receive[in] = received;
            if (totals[out] > ~Word{0} - sent || totals[in] > ~Word{0} - received)
                atomic_max(error, Word{1});
            sent += totals[out];
            received += totals[in];
        }
    });
}
struct GpuHomeRouteIndex {
    const Word *receive_order = nullptr, *send_first = nullptr, *receive_first = nullptr;
};
// Sorted (kind, source, target) keys delimit each packet. Receive rows keep send offsets.
template <class Execution, class Scratch, class Arena>
GpuHomeRouteIndex gpu_home_route_index(const Execution& x, const Word* keys, Word entries,
                                       Word kinds, Word ranks, Word* row_counts, Scratch& scratch,
                                       Arena& arena) {
    const Word count = kinds * ranks * ranks;
    auto* receive_keys = scratch.template get<Word>(Index(entries));
    auto* order = arena.template get<Word>(Index(entries));
    auto* send_first = arena.template get<Word>(Index(count + 1));
    auto* receive_first = arena.template get<Word>(Index(count + 1));
    each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        const Word key = keys[i];
        receive_keys[i] = key < count ? (key / (ranks * ranks) * ranks + key % ranks) * ranks +
                                            key / ranks % ranks
                                      : count;
        order[i] = Word(i);
    });
    thrust::stable_sort_by_key(x.policy(), receive_keys, receive_keys + entries, order);
    const auto queries = thrust::make_counting_iterator<Word>(0);
    thrust::lower_bound(x.policy(), keys, keys + entries, queries, queries + count + 1, send_first);
    thrust::lower_bound(x.policy(), receive_keys, receive_keys + entries, queries,
                        queries + count + 1, receive_first);
    each(x, Index(count),
         [=] VM_PLAN_FN(Index i) { row_counts[i] = send_first[i + 1] - send_first[i]; });
    return {order, send_first, receive_first};
}
} // namespace vibemaquis::plan

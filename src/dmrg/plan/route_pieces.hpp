#pragma once
#include "dmrg/plan/execution.hpp"
#include <thrust/binary_search.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace vibemaquis::plan {
struct RoutePiece {
    Word from = 0, size = 0, to = 0;
};
struct RoutePieces {
    Word* keys = nullptr;
    RoutePiece* rows = nullptr;
    Index count = 0;
    const Word* error = nullptr;
};
struct JoinRoutePieces {
    VM_PLAN_FN RoutePiece operator()(RoutePiece a, RoutePiece b) const {
        return {a.from, a.size + b.size, a.to};
    }
};
// Stable grouping preserves each peer's traversal order, including its copy coalescing rule.
template <class Execution, class Arena>
RoutePieces group_routes(const Execution& x, RoutePieces in, Word invalid, bool coalesce,
                         Arena& scratch) {
    thrust::stable_sort_by_key(x.policy(), in.keys, in.keys + in.count, in.rows);
    in.count = thrust::lower_bound(x.policy(), in.keys, in.keys + in.count, invalid) - in.keys;
    if (!coalesce || in.count == 0)
        return in;
    auto* run = scratch.template get<Word>(in.count);
    const auto rows = in.rows;
    const auto keys = in.keys;
    each(x, in.count, [=] VM_PLAN_FN(Index i) {
        run[i] = i == 0 || keys[i] != keys[i - 1] ||
                 rows[i - 1].from + rows[i - 1].size != rows[i].from ||
                 rows[i - 1].to + rows[i - 1].size != rows[i].to;
    });
    thrust::inclusive_scan(x.policy(), run, run + in.count, run);
    auto* ids = scratch.template get<Word>(in.count);
    auto* out = scratch.template get<RoutePiece>(in.count);
    const Index n = thrust::reduce_by_key(x.policy(), run, run + in.count, rows, ids, out,
                                          thrust::equal_to<Word>{}, JoinRoutePieces{})
                        .first -
                    ids;
    each(x, in.count, [=] VM_PLAN_FN(Index i) {
        if (i == 0 || run[i] != run[i - 1])
            ids[run[i] - 1] = keys[i];
    });
    return {ids, out, n};
}

template <class Execution, class Arena>
RoutePieces route_storage(const Execution&, Index n, Arena& scratch) {
    return {scratch.template get<Word>(n), scratch.template get<RoutePiece>(n), n};
}

VM_PLAN_FN inline Index route_row(const Word* first, Index n, Word at) {
    return thrust::upper_bound(thrust::seq, first, first + n + 1, at) - first - 1;
}
} // namespace vibemaquis::plan

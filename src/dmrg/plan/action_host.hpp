#pragma once

#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/host_gemm.hpp"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

// An action share run on the host from its listed calls (planned with HostExecution): preparation
// runs the mixes (chunk 0, phase 0) and adds the diagonal terms; an apply runs the chunks in order,
// each its stage 1, stage 2 and finals.
namespace vibemaquis::plan {

// The calls of (chunk, phase).
inline void run_action_calls_host(const Calls& calls, Word chunk, Word phase,
                                  vm::execution::TaskExecutor* executor) {
    // One phase's calls write disjoint outputs (the GPU runs them concurrently): all at once,
    // the largest products first.
    std::vector<std::size_t> runs;
    for (std::size_t r = 0; r < calls.keys.size(); ++r)
        if (calls.keys[r].w[0] == chunk && calls.keys[r].w[1] == phase)
            runs.push_back(r);
    const auto size = [&](std::size_t r) {
        const Word* k = calls.keys[r].w;
        return k[4] * k[5] * k[6];
    };
    std::stable_sort(runs.begin(), runs.end(),
                     [&](std::size_t a, std::size_t b) { return size(a) > size(b); });
    std::vector<std::pair<std::size_t, Index>> entries;
    for (const auto r : runs)
        for (Index e = calls.first[r]; e < calls.first[r] + calls.count[r]; ++e)
            entries.emplace_back(r, e);
    host_for(executor, static_cast<Index>(entries.size()), [&](Index i) {
        const auto [r, e] = entries[static_cast<std::size_t>(i)];
        const Word* k = calls.keys[r].w;
        host_gemm(k[2] != 0U, k[4], k[5], k[6], calls.a[e], k[7], calls.b[e], k[8], k[3] != 0U,
                  calls.c[e], k[9]);
    });
}

// A packed share's packs out of the canonical left and right states.
inline void pack_operands_host(const ActionShare& share, const ActionPlan& plan, const double* left,
                               const double* right, double* packed_left, double* packed_right) {
    for (Index b = 0; b < share.pack_count; ++b) {
        const Word* x = share.packs + b * 5;
        const auto d = action_detail::slab_dims(plan, x[0], x[1]);
        const double* from = x[0] == 0U ? left : right;
        double* to = x[0] == 0U ? packed_left : packed_right;
        for (Word c = 0; c < d.cols; ++c)
            std::memcpy(to + x[4] + d.rows * x[3] * c,
                        from + d.offset + d.rows * (x[2] + d.members * c),
                        d.rows * x[3] * sizeof(double));
    }
}

// The mixes, then the diagonal terms added to `diagonal` (the vector's layout).
inline void prepare_action_host(const ActionShare& share, const Calls& calls,
                                const ActionArenas& arenas, double* diagonal,
                                vm::execution::TaskExecutor* executor) {
    run_action_calls_host(calls, 0U, 0U, executor);
    for (Index t = 0; t < share.diagonal_count; ++t) {
        const Word* d = share.diagonal + t * action_detail::diagonal_words;
        const double alpha = as_double(d[3]);
        for (Word m = 0; m < d[10]; ++m) {
            const double* l = arenas[d[4]] + d[5] + m * d[1];
            const double* r = arenas[d[7]] + d[8] + m * d[2];
            for (Word i = 0; i < d[1]; ++i)
                for (Word j = 0; j < d[2]; ++j)
                    diagonal[d[0] + j + d[2] * i] += alpha * l[i + i * d[6]] * r[j + j * d[9]];
        }
    }
}

// The output arena += the share's action on the input arena.
inline void apply_action_host(const ActionShare& share, const Calls& calls,
                              vm::execution::TaskExecutor* executor) {
    for (Index c = 0; c < share.chunks; ++c)
        for (Word phase = 1U; phase <= 3U; ++phase)
            run_action_calls_host(calls, static_cast<Word>(c), phase, executor);
}

} // namespace vibemaquis::plan

#pragma once

#include "base/text.hpp"
#include "dmrg/plan/execution.hpp"
#include "dmrg/plan/gemm_blocks.hpp"

#include <string>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Batched calls from listed single GEMMs: the entries sorted by key, their A, B, C pointers in
// that order, and the runs of equal keys (one batched call each), read back once.
namespace vibemaquis::plan {

struct CallKey {
    Word w[12]; // Existing shape key, transpose-B, alpha bits.
};

// Per entry its A, B, C pointers in call order; per call its key, first entry and entries.
struct Calls {
    const double **a = nullptr, **b = nullptr;
    double** c = nullptr;
    std::vector<CallKey> keys;
    std::vector<Index> first, count;
};

namespace call_detail {
struct Run {
    CallKey key;
    Index first = 0, count = 0;
};
VM_PLAN_FN inline bool key_before(const CallKey& a, const CallKey& b) {
    for (Index i = 0; i < 12; ++i)
        if (a.w[i] != b.w[i])
            return a.w[i] < b.w[i];
    return false;
}
struct KeyBefore {
    const CallKey* keys;
    VM_PLAN_FN bool operator()(Index x, Index y) const { return key_before(keys[x], keys[y]); }
};
struct SameKey {
    const CallKey* keys;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        return !key_before(keys[a], keys[b]) && !key_before(keys[b], keys[a]);
    }
};
} // namespace call_detail

template <class Execution, class Arena>
void list_calls(const Execution& execution, const CallKey* keys, const double* const* a,
                const double* const* b, double* const* c, Index entries, Calls& out, Arena& arena,
                bool transpose_in_key) {
    using namespace call_detail;
    const auto policy = execution.policy();
    Index* call = arena.template get<Index>(entries);
    thrust::sequence(policy, call, call + entries);
    thrust::sort(policy, call, call + entries, KeyBefore{keys});
    out.a = reinterpret_cast<const double**>(arena.template get<Word>(entries));
    out.b = reinterpret_cast<const double**>(arena.template get<Word>(entries));
    out.c = reinterpret_cast<double**>(arena.template get<Word>(entries));
    {
        const double** oa = out.a;
        const double** ob = out.b;
        double** oc = out.c;
        each(execution, entries, [=] VM_PLAN_FN(Index j) {
            oa[j] = a[call[j]];
            ob[j] = b[call[j]];
            oc[j] = c[call[j]];
        });
    }
    auto* heads = arena.template get<Word>(entries + 1);
    auto* ids = arena.template get<Word>(entries + 1);
    execution.zero(heads, sizeof(Word));
    each(execution, entries,
         [=] VM_PLAN_FN(Index i) { heads[i + 1] = !i || !SameKey{keys}(call[i - 1], call[i]); });
    thrust::inclusive_scan(policy, heads, heads + entries + 1, ids);
    auto* run = arena.template get<Run>(entries);
    each(execution, entries, [=] VM_PLAN_FN(Index i) {
        if (heads[i + 1])
            run[ids[i + 1] - 1] = {keys[call[i]], i, 0};
    });
    each(execution, entries, [=] VM_PLAN_FN(Index i) {
        if (Word(i) < ids[entries])
            run[i].count = (Word(i + 1) < ids[entries] ? run[i + 1].first : entries) - run[i].first;
    });
    // Vendor submissions require one descriptor per class; all compaction stays on device.
    const auto runs = execution.read(ids + entries);
    const auto descriptors = execution.read(run, Index(runs));
    out.keys.clear();
    out.count.clear();
    out.first.clear();
    for (const auto& row : descriptors) {
        out.keys.push_back(row.key);
        out.count.push_back(row.count);
        out.first.push_back(row.first);
    }
    if (std::none_of(out.keys.begin(), out.keys.end(), [](const auto& key) {
            return key.w[4] > max_gemm_extent || key.w[5] > max_gemm_extent;
        }))
        return;
    Index blocked_entries = 0;
    for (std::size_t r = 0; r < out.keys.size(); ++r) {
        const auto blocks = GemmBlocks{out.keys[r].w[4], out.keys[r].w[5]}.count();
        if (blocks > Word((std::numeric_limits<Index>::max() - blocked_entries) / out.count[r]))
            throw std::logic_error(
                "GEMM block list exceeds the index range: run " + vm::base::text(r) + " needs " +
                vm::base::text(blocks) + " blocks for " + vm::base::text(out.count[r]) +
                " entries after " + vm::base::text(blocked_entries) + " blocked entries");
        blocked_entries += Index(blocks) * out.count[r];
    }
    Calls blocked;
    blocked.a = reinterpret_cast<const double**>(arena.template get<Word>(blocked_entries));
    blocked.b = reinterpret_cast<const double**>(arena.template get<Word>(blocked_entries));
    blocked.c = reinterpret_cast<double**>(arena.template get<Word>(blocked_entries));
    Index next = 0;
    for (std::size_t r = 0; r < out.keys.size(); ++r) {
        const auto key = out.keys[r];
        const auto* k = key.w;
        const GemmBlocks blocks{k[4], k[5]};
        for (Word q = 0; q < blocks.count(); ++q) {
            const auto block = blocks[q];
            auto subkey = key;
            subkey.w[4] = block.m;
            subkey.w[5] = block.n;
            blocked.keys.push_back(subkey);
            blocked.first.push_back(next);
            blocked.count.push_back(out.count[r]);
            const Index from = out.first[r], to = next;
            const Word da = transpose_in_key && k[2] != 0U ? block.row * k[7] : block.row;
            const Word db = k[10] != 0U ? block.column : block.column * k[8],
                       dc = block.row + block.column * k[9];
            const double** oa = out.a;
            const double** ob = out.b;
            double** oc = out.c;
            const double** ba = blocked.a;
            const double** bb = blocked.b;
            double** bc = blocked.c;
            each(execution, out.count[r], [=] VM_PLAN_FN(Index i) {
                ba[to + i] = oa[from + i] + da;
                bb[to + i] = ob[from + i] + db;
                bc[to + i] = oc[from + i] + dc;
            });
            next += out.count[r];
        }
    }
    out = std::move(blocked);
}

} // namespace vibemaquis::plan

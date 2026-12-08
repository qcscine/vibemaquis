#pragma once

#include "dmrg/plan/execution.hpp"

#include <thrust/copy.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>

// A batched layout built by the planner from block entries, as BatchedLayout's constructor
// builds it: each class's blocks by sorted (source, target) key, empty extents or classes left
// out, slabs by sorted key with members stacked in class order, offsets in slab order.
namespace vibemaquis::plan {

// A reduced charge packed as spin | (particles + 32768) << 16 | irrep << 32 and its sort key,
// ReducedCharge's order (spin, particles, irrep).
VM_PLAN_FN inline Word charge_order(Word charge) {
    return (charge & 0xffffU) << 40U | ((charge >> 16U) & 0xffffU) << 8U |
           ((charge >> 32U) & 0xffU);
}

// A layout's tables: classes (members, first block, blocks), blocks (slab, run), slabs (source,
// target, rows, cols, members, offset).
struct LayoutTables {
    Word* classes = nullptr;
    Word* blocks = nullptr;
    Word* slabs = nullptr;
    Index class_count = 0, block_count = 0, slab_count = 0;
    Word elements = 0U;
};

namespace layout_detail {
// Block entries are five words: class, source, target, rows, cols.
constexpr Index entry_words = 5;
struct ByClassKey {
    const Word* entries;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        const Word* x = entries + a * entry_words;
        const Word* y = entries + b * entry_words;
        if (x[0] != y[0])
            return x[0] < y[0];
        if (charge_order(x[1]) != charge_order(y[1]))
            return charge_order(x[1]) < charge_order(y[1]);
        return charge_order(x[2]) < charge_order(y[2]);
    }
};
struct SameClassKey {
    const Word* entries;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        const Word* x = entries + a * entry_words;
        const Word* y = entries + b * entry_words;
        return x[0] == y[0] && x[1] == y[1] && x[2] == y[2];
    }
};
struct ByKey {
    const Word* entries;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        const Word* x = entries + a * entry_words;
        const Word* y = entries + b * entry_words;
        if (charge_order(x[1]) != charge_order(y[1]))
            return charge_order(x[1]) < charge_order(y[1]);
        return charge_order(x[2]) < charge_order(y[2]);
    }
};
struct Kept {
    const Word* entries;
    const Word* members;
    VM_PLAN_FN bool operator()(Index a) const {
        const Word* x = entries + a * entry_words;
        return x[3] != 0U && x[4] != 0U && members[x[0]] != 0U;
    }
};
} // namespace layout_detail

// The layout of `class_count` classes (`members` per class) from `count` block entries in any
// order (repeats of one (class, source, target) agree). Tables are allocated from `arena`.
template <class Execution, class Arena>
LayoutTables build_layout(const Execution& execution, const Word* entries, Index count,
                          const Word* members, Index class_count, Arena& arena) {
    using namespace layout_detail;
    const auto policy = execution.policy();
    LayoutTables out;
    out.class_count = class_count;
    // 1. Entries by (class, key), one per (class, key), the empty ones left out.
    Index* order = arena.template get<Index>(count);
    thrust::sequence(policy, order, order + count);
    thrust::sort(policy, order, order + count, ByClassKey{entries});
    const Index unique =
        thrust::unique(policy, order, order + count, SameClassKey{entries}) - order;
    Index* kept = arena.template get<Index>(std::max<Index>(unique, 1));
    const Index kept_count =
        thrust::copy_if(policy, order, order + unique, kept, Kept{entries, members}) - kept;
    out.block_count = kept_count;
    // 2. Slabs: the kept entries by key (stable, so class order within a key); each entry's run is
    // the members of the entries before it in its slab.
    Index* by_key = arena.template get<Index>(std::max<Index>(kept_count, 1));
    execution.copy(by_key, kept, kept_count * static_cast<Index>(sizeof(Index)));
    thrust::stable_sort(policy, by_key, by_key + kept_count, ByKey{entries});
    Word* head = arena.template get<Word>(kept_count + 1);
    Word* slab_of = arena.template get<Word>(kept_count + 1);
    Word* counts = arena.template get<Word>(kept_count + 1);
    Word* run = arena.template get<Word>(kept_count + 1);
    each(execution, kept_count, [=] VM_PLAN_FN(Index j) {
        const Word* x = entries + by_key[j] * entry_words;
        const Word* previous = j > 0 ? entries + by_key[j - 1] * entry_words : nullptr;
        head[j] = previous == nullptr || previous[1] != x[1] || previous[2] != x[2] ? 1U : 0U;
        counts[j] = members[x[0]];
    });
    execution.zero(head + kept_count, sizeof(Word));
    thrust::exclusive_scan(policy, head, head + kept_count + 1, slab_of);
    // An entry's slab: the heads up to and including it, minus one.
    each(execution, kept_count,
         [=] VM_PLAN_FN(Index j) { slab_of[j] = slab_of[j] + head[j] - 1U; });
    thrust::exclusive_scan_by_key(policy, slab_of, slab_of + kept_count, counts, run);
    const Word slab_count = kept_count > 0 ? execution.read(slab_of + kept_count - 1) + 1U : 0U;
    out.slab_count = static_cast<Index>(slab_count);
    // Slab rows (source, target, rows, cols, members, offset), offsets by their sizes in slab
    // order.
    out.slabs = arena.template get<Word>(out.slab_count * 6);
    Word* size = arena.template get<Word>(out.slab_count + 1);
    Word* offset = arena.template get<Word>(out.slab_count + 1);
    execution.zero(size, (out.slab_count + 1) * static_cast<Index>(sizeof(Word)));
    Word* slabs = out.slabs;
    each(execution, kept_count, [=] VM_PLAN_FN(Index j) {
        const Word* x = entries + by_key[j] * entry_words;
        Word* slab = slabs + slab_of[j] * 6;
        if (head[j] != 0U) {
            slab[0] = x[1];
            slab[1] = x[2];
            slab[2] = x[3];
            slab[3] = x[4];
        }
        if (j + 1 == kept_count || slab_of[j + 1] != slab_of[j]) {
            slab[4] = run[j] + counts[j];
            size[slab_of[j]] = x[3] * x[4] * (run[j] + counts[j]);
        }
    });
    thrust::exclusive_scan(policy, size, size + out.slab_count + 1, offset);
    each(execution, out.slab_count, [=] VM_PLAN_FN(Index s) { slabs[s * 6 + 5] = offset[s]; });
    out.elements = execution.read(offset + out.slab_count);
    // 3. Blocks in (class, key) order: each kept entry's slab and run; classes from their counts.
    Index* where = arena.template get<Index>(std::max<Index>(count, 1));
    each(execution, kept_count, [=] VM_PLAN_FN(Index j) { where[by_key[j]] = j; });
    out.blocks = arena.template get<Word>(kept_count * 2);
    Word* per_class = arena.template get<Word>(class_count + 1);
    Word* first = arena.template get<Word>(class_count + 1);
    execution.zero(per_class, (class_count + 1) * static_cast<Index>(sizeof(Word)));
    Word* blocks = out.blocks;
    each(execution, kept_count, [=] VM_PLAN_FN(Index j) {
        const Index at = where[kept[j]];
        blocks[j * 2] = slab_of[at];
        blocks[j * 2 + 1] = run[at];
        atomic_add(per_class + entries[kept[j] * entry_words], Word{1});
    });
    thrust::exclusive_scan(policy, per_class, per_class + class_count + 1, first);
    out.classes = arena.template get<Word>(class_count * 3);
    Word* classes = out.classes;
    each(execution, class_count, [=] VM_PLAN_FN(Index c) {
        classes[c * 3] = members[c];
        classes[c * 3 + 1] = first[c];
        classes[c * 3 + 2] = per_class[c];
    });
    return out;
}

} // namespace vibemaquis::plan

#pragma once
#include "dmrg/plan/gpu_home_mix_frames.hpp"
#include <thrust/binary_search.h>

namespace vibemaquis::plan {
struct GpuHomeSparseMixRun {
    Word column = 0, columns = 0, source = 0, frame = 0, offset = 0, position = 0, concurrent = 0;
};
struct GpuHomeSparseMix {
    const GpuHomeSparseMixRun* runs = nullptr;
    const Word *positions = nullptr, *packet_sizes = nullptr;
    const Word *order = nullptr, *first = nullptr, *zero_prefix = nullptr;
    Word count = 0;
    std::vector<Word> packets, zeros;
};
// Only existing partials travel, directly to their reader; no inactive slots or relay hops.
template <class Execution, class Scratch, class Arena>
GpuHomeSparseMix gpu_home_sparse_mix(const Execution& x, GpuHomeMixPlanView mixes,
                                     GpuHomeMixFrames frames, const Word* active, Scratch& scratch,
                                     Arena& arena) {
    const Word n = mixes.column_count, ranks = mixes.devices;
    if (!ranks || (n && !frames.count) ||
        n > (Word(std::numeric_limits<Index>::max()) - 1) / ranks ||
        frames.count > (Word(std::numeric_limits<Index>::max()) - 1) / ranks / ranks)
        throw std::invalid_argument("sparse mixed geometry exceeds its index range");
    const Word entries = n * ranks, packets = frames.count * ranks * ranks;
    const Word summary_count = packets + ranks + 1;
    auto* sizes = arena.template get<Word>(Index(summary_count));
    x.zero(sizes, Index(summary_count * sizeof(Word)));
    if (!n)
        return {};
    const auto* columns = mixes.columns;
    const auto* frame_of = frames.columns;
    auto* order = scratch.template get<Word>(Index(entries));
    each(x, Index(entries), [=] VM_PLAN_FN(Index i) { order[i] = Word(i); });
    thrust::stable_sort(x.policy(), order, order + entries, [=] VM_PLAN_FN(Word a, Word b) {
        if (a / n != b / n)
            return a / n < b / n;
        if (bool(active[a]) != bool(active[b]))
            return active[a] != 0;
        if (!active[a])
            return a < b;
        const Word ai = a % n, bi = b % n;
        const auto ca = columns[ai], cb = columns[bi];
        if (frame_of[ai] != frame_of[bi])
            return frame_of[ai] < frame_of[bi];
        if (ca.block != cb.block)
            return ca.block < cb.block;
        if (ca.reader != cb.reader)
            return ca.reader < cb.reader;
        return ca.offset < cb.offset;
    });
    auto* writers = scratch.template get<Word>(Index(n));
    each(x, Index(n), [=] VM_PLAN_FN(Index i) {
        Word count = 0;
        for (Word rank = 0; rank < ranks; ++rank)
            count += rank != columns[i].reader && active[rank * n + Word(i)] != 0;
        writers[i] = count;
    });
    auto* heads = scratch.template get<Word>(Index(entries + 1));
    auto* ids = scratch.template get<Word>(Index(entries + 1));
    x.zero(heads + entries, sizeof(Word));
    each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        const Word a = order[i], col = a % n;
        bool head = active[a];
        if (head && i) {
            const Word b = order[i - 1], prev = b % n;
            const auto c = columns[col], p = columns[prev];
            head = !active[b] || a / n != b / n || frame_of[col] != frame_of[prev] ||
                   c.block != p.block || c.reader != p.reader || c.rows != p.rows ||
                   c.cols != p.cols || c.leading_dimension != p.leading_dimension ||
                   c.offset != p.offset + p.rows;
        }
        heads[i] = head;
    });
    thrust::exclusive_scan(x.policy(), heads, heads + entries + 1, ids);
    const Word count = x.read(ids + entries);
    auto* runs = arena.template get<GpuHomeSparseMixRun>(Index(count));
    auto* positions = arena.template get<Word>(Index(entries));
    each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        const Word a = order[i], col = a % n;
        positions[a] = active[a] ? Word(i) - (a / n) * n : gpu_home_none;
        if (!heads[i])
            return;
        Word end = Word(i) + 1;
        while (end < entries && !heads[end] && active[order[end]])
            ++end;
        Word concurrent = 0;
        for (Word j = Word(i); j < end; ++j) {
            const Word member = order[j] % n;
            concurrent |= writers[member] > 1;
        }
        runs[ids[i]] = {col, end - Word(i),         a / n,     frame_of[col],
                        0,   Word(i) - (a / n) * n, concurrent};
    });
    auto* keys = scratch.template get<Word>(Index(count));
    auto* run_order = arena.template get<Word>(Index(count));
    auto* lengths = scratch.template get<Word>(Index(count));
    auto* offsets = scratch.template get<Word>(Index(count));
    each(x, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto r = runs[i];
        const auto c = columns[r.column];
        keys[i] = (r.frame * ranks + r.source) * ranks + c.reader;
        run_order[i] = Word(i);
    });
    thrust::stable_sort_by_key(x.policy(), keys, keys + count, run_order);
    each(x, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto r = runs[run_order[i]];
        const auto c = columns[r.column];
        lengths[i] = c.reader == r.source ? 0 : c.rows * c.cols * r.columns;
    });
    thrust::exclusive_scan_by_key(x.policy(), keys, keys + count, lengths, offsets, Word{0});
    each(x, Index(count), [=] VM_PLAN_FN(Index i) {
        runs[run_order[i]].offset = offsets[i];
        atomic_max(sizes + keys[i], offsets[i] + lengths[i]);
    });
    auto* first = arena.template get<Word>(Index(packets + 1));
    const auto queries = thrust::make_counting_iterator<Word>(0);
    thrust::lower_bound(x.policy(), keys, keys + count, queries, queries + Index(packets) + 1,
                        first);
    auto* zero_sizes = scratch.template get<Word>(Index(entries + 1));
    auto* zero_prefix = arena.template get<Word>(Index(entries + 1));
    x.zero(zero_sizes + entries, sizeof(Word));
    each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        const auto c = columns[Word(i) % n];
        zero_sizes[i] = c.reader == Word(i) / n && !active[i] ? c.rows * c.cols : 0;
    });
    thrust::exclusive_scan(x.policy(), zero_sizes, zero_sizes + entries + 1, zero_prefix);
    each(x, Index(ranks), [=] VM_PLAN_FN(Index i) {
        const Word base = Word(i) * n;
        sizes[packets + Word(i)] = zero_prefix[base + n] - zero_prefix[base];
    });
    auto* filled = scratch.template get<Word>(Index(entries));
    x.copy(filled, active, Index(entries * sizeof(Word)));
    const auto* transfers = mixes.transfers;
    each(x, Index(n), [=] VM_PLAN_FN(Index i) {
        const auto c = columns[i];
        Word before = 0;
        const Word after = writers[i] * c.rows * c.cols;
        for (Word round = 0; round < c.transfer_count; ++round) {
            const auto t = transfers[c.transfer_begin + round];
            if (t.elements && filled[t.source * n + Word(i)]) {
                before += t.elements;
                filled[t.destination * n + Word(i)] = 1;
            }
        }
        if (after > before)
            atomic_max(sizes + summary_count - 1, Word{1});
    });
    auto host = x.read(sizes, Index(summary_count));
    if (host.back())
        throw std::logic_error("sparse pre-sum payload exceeds sparse reduction traffic");
    std::vector<Word> zeros(host.begin() + packets, host.end() - 1);
    host.resize(std::size_t(packets));
    return {runs,        positions, sizes,           run_order,       first,
            zero_prefix, count,     std::move(host), std::move(zeros)};
}
VM_PLAN_FN inline Word gpu_home_sparse_run(const GpuHomeSparseMixRun* runs, const Word* order,
                                           Word begin, Word end, Word element) {
    while (begin + 1 < end) {
        const Word mid = begin + (end - begin) / 2;
        if (runs[order[mid]].offset <= element)
            begin = mid;
        else
            end = mid;
    }
    return order[begin];
}
VM_PLAN_FN inline Word gpu_home_sparse_target(GpuHomeMixColumnView column, Word width,
                                              Word element) {
    return column.offset + element % width + (element / width) * column.leading_dimension;
}
} // namespace vibemaquis::plan

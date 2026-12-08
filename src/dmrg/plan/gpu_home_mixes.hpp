#pragma once

#include "dmrg/plan/gpu_home_tables.hpp"

#include <thrust/scan.h>
#include <thrust/unique.h>

#include <cmath>

namespace vibemaquis::plan {
struct GpuHomeMixColumnView {
    Word block = 0, column = 0, reader = 0, offset = 0, rows = 0, cols = 0, leading_dimension = 0,
         term_begin = 0, term_count = 0, transfer_begin = 0, transfer_count = 0;
};
struct GpuHomeMixTermView {
    Word member = 0;
    double coefficient = 0;
};
static_assert(sizeof(GpuHomeMixTermView) == 2 * sizeof(Word));
struct GpuHomeMixPlanView {
    const Word* elements = nullptr;
    const GpuHomeMixColumnView* columns = nullptr;
    const GpuHomeMixTermView* terms = nullptr;
    const GpuHomeTransfer* transfers = nullptr;
    Table reader_columns, mixed_columns;
    Word devices = 0, column_count = 0, term_count = 0, transfer_count = 0;
};

// Required reader columns, coefficient pruning, physical placement and two-level reductions
// are the same passes for the production stream and the host dry run.
template <class Execution, class Arena>
GpuHomeMixPlanView gpu_home_mixes(const Execution& execution, const ActionPlan& action,
                                  const ActionParts& parts, GpuHomeLayoutView left,
                                  GpuHomeLayoutView right, const Word* node_of, Word devices,
                                  Arena& arena) {
    if (!devices || !node_of || left.devices != devices || right.devices != devices ||
        parts.count < 0)
        throw std::invalid_argument("home mixes have inconsistent dimensions");
    const auto policy = execution.policy();
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    auto* counts = arena.template get<Word>(parts.count + 1);
    auto* first = arena.template get<Word>(parts.count + 1);
    execution.zero(counts + parts.count, sizeof(Word));
    each(execution, parts.count, [=] VM_PLAN_FN(Index i) {
        const auto* p = parts.parts + i * action_detail::part_words;
        counts[i] = p[4] & 3U ? p[2] : 0;
    });
    thrust::exclusive_scan(policy, counts, counts + parts.count + 1, first);
    const Word candidates = execution.read(first + parts.count);
    auto* columns = arena.template get<GpuHomeMixColumnView>(Index(candidates));
    each(execution, parts.count, [=] VM_PLAN_FN(Index i) {
        const auto* p = parts.parts + i * action_detail::part_words;
        for (Word j = 0; j < counts[i]; ++j)
            columns[first[i] + j] = {p[5], p[6] + j, p[8]};
    });
    thrust::sort(policy, columns, columns + candidates,
                 [] VM_PLAN_FN(const GpuHomeMixColumnView& a, const GpuHomeMixColumnView& b) {
                     if (a.block != b.block)
                         return a.block < b.block;
                     if (a.column != b.column)
                         return a.column < b.column;
                     return a.reader < b.reader;
                 });
    const Word count = Word(
        thrust::unique(policy, columns, columns + candidates,
                       [] VM_PLAN_FN(const GpuHomeMixColumnView& a, const GpuHomeMixColumnView& b) {
                           return a.block == b.block && a.column == b.column &&
                                  a.reader == b.reader;
                       }) -
        columns);
    auto* term_counts = arena.template get<Word>(Index(count + 1));
    auto* term_first = arena.template get<Word>(Index(count + 1));
    execution.zero(term_counts + count, sizeof(Word));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        auto& out = columns[i];
        term_counts[i] = 0;
        if (out.reader >= devices || out.block >= Word(action.mix_blocks_count)) {
            atomic_max(error, Word{1});
            return;
        }
        const auto* b = action.mix_blocks + out.block * action_detail::mix_block_words;
        if (out.column >= b[3]) {
            atomic_max(error, Word{1});
            return;
        }
        const unsigned side = b[0] ? 0 : 1;
        const auto shape = action_detail::slab_dims(action, side, b[1]);
        out.rows = shape.rows;
        out.cols = shape.cols;
        if (out.rows && out.cols > gpu_home_none / out.rows) {
            atomic_max(error, Word{1});
            return;
        }
        const auto* c = action.columns + (b[7] + out.column) * action_detail::column_words;
        for (Word raw = c[1]; raw <= c[2]; ++raw) {
            if (raw < b[5] || raw - b[5] >= b[2]) {
                atomic_max(error, Word{1});
                return;
            }
            const Word w = b[6] + raw - b[5] + out.column * b[2];
            if (w >= Word(action.weights_count) || !::isfinite(action.weights[w])) {
                atomic_max(error, Word{1});
                return;
            }
            const auto& source = (side ? right : left).member(b[1], b[4] + raw);
            term_counts[i] += action.weights[w] != 0.0 && source.present;
            if (source.present && source.owner >= devices)
                atomic_max(error, Word{1});
        }
    });
    if (execution.read(error))
        throw std::invalid_argument("home mix column, source range or coefficient is invalid");
    thrust::exclusive_scan(policy, term_counts, term_counts + count + 1, term_first);
    const Word terms_count = execution.read(term_first + count);
    auto* terms = arena.template get<GpuHomeMixTermView>(Index(terms_count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        auto& out = columns[i];
        out.term_begin = term_first[i];
        out.term_count = term_counts[i];
        const auto* b = action.mix_blocks + out.block * action_detail::mix_block_words;
        const auto* c = action.columns + (b[7] + out.column) * action_detail::column_words;
        const auto layout = b[0] ? left : right;
        Word at = out.term_begin;
        for (Word raw = c[1]; raw <= c[2]; ++raw) {
            const Word w = b[6] + raw - b[5] + out.column * b[2];
            const auto source = layout.member(b[1], b[4] + raw);
            if (action.weights[w] != 0.0 && source.present)
                terms[at++] = {b[4] + raw, product(action.weights[w], source.scale)};
        }
    });
    auto* order = arena.template get<Word>(Index(count));
    thrust::sequence(policy, order, order + count);
    thrust::sort(policy, order, order + count, [=] VM_PLAN_FN(Word a, Word b) {
        const auto x = columns[a], y = columns[b];
        if (x.reader != y.reader)
            return x.reader < y.reader;
        if (x.block != y.block)
            return x.block < y.block;
        return x.column < y.column;
    });
    auto* readers = arena.template get<Word>(Index(count));
    auto* sizes = arena.template get<Word>(Index(count));
    auto* offsets = arena.template get<Word>(Index(count));
    auto* group_first = arena.template get<Word>(Index(count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto c = columns[order[i]];
        Word lo = 0, hi = Word(i);
        while (lo < hi) {
            const Word mid = lo + (hi - lo) / 2;
            const auto x = columns[order[mid]];
            if (x.reader < c.reader || (x.reader == c.reader && x.block < c.block))
                lo = mid + 1;
            else
                hi = mid;
        }
        group_first[i] = lo;
        Word end = Word(i) + 1;
        if (lo == Word(i)) {
            while (end < count && columns[order[end]].reader == c.reader &&
                   columns[order[end]].block == c.block)
                ++end;
        }
        readers[i] = c.reader;
        const Word area = c.rows * c.cols, members = end - Word(i);
        sizes[i] = lo == Word(i) ? area * members : 0;
        if (lo == Word(i) && ((area && members > gpu_home_none / area) ||
                              (c.rows && members > gpu_home_none / c.rows)))
            atomic_max(error, Word{1});
    });
    thrust::exclusive_scan_by_key(policy, readers, readers + count, sizes, offsets, Word{0});
    auto* elements = arena.template get<Word>(Index(devices));
    execution.zero(elements, Index(devices * sizeof(Word)));
    auto* reader_columns = arena.template get<Word>(Index(count * 3));
    auto* mixed_columns = arena.template get<Word>(Index(count * 5));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        auto& c = columns[order[i]];
        const Word begin = group_first[i];
        Word end = Word(i) + 1;
        while (end < count && columns[order[end]].reader == c.reader &&
               columns[order[end]].block == c.block)
            ++end;
        const Word stride = c.rows * (end - begin);
        c.offset = offsets[begin] + c.rows * (Word(i) - begin);
        c.leading_dimension = stride;
        const Word last = offsets[i] + sizes[i];
        if (last < offsets[i])
            atomic_max(error, Word{1});
        atomic_max(elements + c.reader, last);
        reader_columns[i * 3] = mixed_columns[i * 5] = c.reader;
        reader_columns[i * 3 + 1] = mixed_columns[i * 5 + 1] = c.block;
        reader_columns[i * 3 + 2] = mixed_columns[i * 5 + 2] = c.column;
        mixed_columns[i * 5 + 3] = c.offset;
        mixed_columns[i * 5 + 4] = c.leading_dimension;
    });
    if (execution.read(error))
        throw std::overflow_error("home mix allocation size overflow");
    if (count > Word(std::numeric_limits<Index>::max()) / devices)
        throw std::overflow_error("home mix contributor table size overflow");
    const Word slots = count * devices;
    auto* populated = arena.template get<Word>(Index(slots));
    auto* contributors = arena.template get<Word>(Index(slots));
    auto* raw_transfers = arena.template get<GpuHomeTransfer>(Index(slots));
    auto* transfer_counts = arena.template get<Word>(Index(count + 1));
    auto* transfer_first = arena.template get<Word>(Index(count + 1));
    auto* node_order = arena.template get<Word>(Index(devices));
    thrust::sequence(policy, node_order, node_order + devices);
    thrust::sort(policy, node_order, node_order + devices, [=] VM_PLAN_FN(Word a, Word b) {
        return node_of[a] < node_of[b] || (node_of[a] == node_of[b] && a < b);
    });
    execution.zero(contributors, Index(slots * sizeof(Word)));
    execution.zero(transfer_counts + count, sizeof(Word));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto c = columns[i];
        auto* active = contributors + Word(i) * devices;
        auto* filled = populated + Word(i) * devices;
        auto* output = raw_transfers + Word(i) * devices;
        const Word area = c.rows * c.cols;
        const auto* b = action.mix_blocks + c.block * action_detail::mix_block_words;
        const auto layout = b[0] ? left : right;
        for (Word t = c.term_begin; t < c.term_begin + c.term_count; ++t)
            if (area) {
                const auto source = layout.member(b[1], terms[t].member);
                active[gpu_home_replicated(Word(source.identity.family)) ? c.reader
                                                                         : source.owner] = 1;
            }
        for (Word owner = 0; owner < devices; ++owner)
            filled[owner] = active[owner];
        Word emitted = 0;
        // Local-node transfers precede every inter-node transfer.
        for (unsigned level = 0; level < 2; ++level)
            for (Word first_node = 0; first_node < devices;) {
                const Word node = node_of[node_order[first_node]];
                Word end = first_node, contributors = 0;
                while (end < devices && node_of[node_order[end]] == node) {
                    const Word owner = node_order[end++];
                    contributors += active[owner] != 0;
                }
                if (contributors) {
                    Word choice = (c.block + c.column) % contributors, leader = gpu_home_none;
                    for (Word j = first_node; j < end; ++j)
                        if (active[node_order[j]] && choice-- == 0) {
                            leader = node_order[j];
                            break;
                        }
                    const Word aggregate = node == node_of[c.reader] ? c.reader : leader;
                    if (!level) {
                        for (Word j = first_node; j < end; ++j) {
                            const Word source = node_order[j];
                            if (active[source] && source != aggregate) {
                                output[emitted++] = {source, aggregate, 0,
                                                     area,   0,         bool(filled[aggregate])};
                                filled[aggregate] = 1;
                            }
                        }
                    } else if (aggregate != c.reader) {
                        output[emitted++] = {aggregate, c.reader, 0,
                                             area,      1,        bool(filled[c.reader])};
                        filled[c.reader] = 1;
                    }
                }
                first_node = end;
            }
        transfer_counts[i] = emitted;
    });
    thrust::exclusive_scan(policy, transfer_counts, transfer_counts + count + 1, transfer_first);
    const Word transfers_count = execution.read(transfer_first + count);

    auto* transfers = arena.template get<GpuHomeTransfer>(Index(transfers_count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        auto& c = columns[i];
        c.transfer_begin = transfer_first[i];
        c.transfer_count = transfer_counts[i];
        for (Word j = 0; j < c.transfer_count; ++j)
            transfers[c.transfer_begin + j] = raw_transfers[Word(i) * devices + j];
    });
    return {elements,
            columns,
            terms,
            transfers,
            {reader_columns, Index(count), 3},
            {mixed_columns, Index(count), 5},
            devices,
            count,
            terms_count,
            transfers_count};
}
extern template GpuHomeMixPlanView gpu_home_mixes(const HostExecution&, const ActionPlan&,
                                                  const ActionParts&, GpuHomeLayoutView,
                                                  GpuHomeLayoutView, const Word*, Word, HostArena&);
} // namespace vibemaquis::plan

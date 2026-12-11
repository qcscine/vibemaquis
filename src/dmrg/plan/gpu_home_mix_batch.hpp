#pragma once

namespace vibemaquis::plan {
namespace gpu_home_mix_batch_detail {
struct Contribution {
    Word column = 0, block = gpu_home_none, member = 0, transposed = 0, ordinal = 0;
    double coefficient = 0;
};
VM_PLAN_FN inline bool same(Contribution a, Contribution b) {
    return a.column == b.column && a.block == b.block && a.transposed == b.transposed;
}
} // namespace gpu_home_mix_batch_detail

template <class Execution, class Arena>
std::array<Word, 2> gpu_home_mix_window(const Execution& execution, GpuHomeMixPlanView mixes,
                                        Word begin, Word capacity, Arena& arena) {
    if (!capacity || begin >= mixes.column_count)
        throw std::invalid_argument("home mix batch has inconsistent dimensions");
    auto* window = arena.template get<Word>(2);
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        Word end = begin, elements = 0;
        while (end < mixes.column_count) {
            const auto c = mixes.columns[end];
            if (c.rows && c.cols > gpu_home_none / c.rows) {
                atomic_max(error, Word{1});
                break;
            }
            const Word n = c.rows * c.cols;
            if (n > capacity) {
                atomic_max(error, Word{1});
                break;
            }
            if (n > capacity - elements)
                break;
            elements += n;
            ++end;
        }
        window[0] = end;
        window[1] = elements;
    });
    const auto extent = execution.read(window, 2);
    if (execution.read(error))
        throw std::invalid_argument("mixed sector exceeds bounded input batch");
    return {extent[0], extent[1]};
}

template <class Execution, class Arena>
GpuHomeMixBatchView
gpu_home_mix_batch(const Execution& execution, const ActionPlan& action, GpuHomeMixPlanView mixes,
                   GpuHomeLayoutView left, GpuHomeLayoutView right, Word begin, Word rank,
                   Arena& arena, Word batch_bytes = single_batch_bytes,
                   const GpuHomeActionRemote* remotes = nullptr, Word remote_count = 0) {
    using namespace gpu_home_mix_batch_detail;
    if (!mixes.devices || rank >= mixes.devices || left.devices != mixes.devices ||
        right.devices != mixes.devices)
        throw std::invalid_argument("home mix batch has inconsistent dimensions");
    const bool whole = begin == 0 && batch_bytes == gpu_home_none;
    const auto extent =
        whole ? std::array<Word, 2>{mixes.column_count, 0}
              : gpu_home_mix_window(execution, mixes, begin, batch_bytes / sizeof(double), arena);
    const auto policy = execution.policy();
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    const Word end = extent[0], elements = extent[1], count = end - begin;
    const Word physical_blocks =
        left.block_count > right.block_count ? left.block_count : right.block_count;
    auto* shapes = arena.template get<GpuHomeMixShape>(Index(count));
    auto* sizes = arena.template get<Word>(Index(count));
    auto* offsets = arena.template get<Word>(Index(count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto c = mixes.columns[begin + Word(i)];
        sizes[i] = c.rows * c.cols;
    });
    thrust::exclusive_scan(policy, sizes, sizes + count, offsets);
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const Word limit = gpu_home_none / sizeof(double);
        if (whole && (sizes[i] > limit || offsets[i] > limit - sizes[i]))
            atomic_max(error, Word{1});
        shapes[i].offset = offsets[i];
        shapes[i].rows = mixes.columns[begin + Word(i)].rows;
        shapes[i].cols = mixes.columns[begin + Word(i)].cols;
    });
    std::array<Word, 2> range{0, mixes.term_count};
    if (!whole) {
        auto* bounds = arena.template get<Word>(2);
        each(execution, 1, [=] VM_PLAN_FN(Index) {
            const auto last = mixes.columns[end - 1];
            bounds[0] = mixes.columns[begin].term_begin;
            bounds[1] = last.term_begin + last.term_count;
        });
        const auto exact = execution.read(bounds, 2);
        range = {exact[0], exact[1]};
    }
    const Word term_begin = range[0], terms = range[1] - term_begin;
    auto* contributions = arena.template get<Contribution>(Index(terms));
    each(execution, Index(terms), [=] VM_PLAN_FN(Index i) {
        const Word t = term_begin + Word(i);
        Word lo = begin, hi = end;
        while (lo < hi) {
            const Word mid = lo + (hi - lo) / 2;
            const auto c = mixes.columns[mid];
            if (c.term_begin + c.term_count <= t)
                lo = mid + 1;
            else
                hi = mid;
        }
        const auto c = mixes.columns[lo];
        const auto term = mixes.terms[t];
        const auto* block = action.mix_blocks + c.block * action_detail::mix_block_words;
        const Word side = block[0] ? 0 : 1;
        const auto layout = side ? right : left;
        const auto source = layout.member(block[1], term.member);
        Contribution result;
        const bool local = gpu_home_replicated(Word(source.identity.family));
        if (local && c.reader != rank) {
            contributions[i] = result;
            return;
        }
        if (source.owner == rank) {
            const auto location = gpu_home_physical_block(layout, block[1], term.member);
            if (location.block == gpu_home_none)
                atomic_max(error, Word{1});
            result = {lo,      location.block,  location.member, Word(source.transposed),
                      Word(i), term.coefficient};
        }
        if (local && c.reader == rank && source.owner != rank) {
            Word remote = 0;
            for (; remote < remote_count; ++remote)
                if (remotes[remote].side == side && remotes[remote].owner == source.owner &&
                    remotes[remote].offset == source.offset)
                    break;
            if (remote == remote_count || !gpu_home_replicated(Word(source.identity.family)))
                atomic_max(error, Word{1});
            else
                result = {lo,      physical_blocks + remote, 0, Word(source.transposed),
                          Word(i), term.coefficient};
        }
        contributions[i] = result;
    });
    // Terms bound contributions; the distinct canonical source groups bound group/work tables.
    // Invalid tails have a maximal sort key and never enter the device prefixes.
    const Word valid = terms;
    const Word blocks = physical_blocks + remote_count + 1;
    if (!blocks || mixes.column_count > (gpu_home_none / 2) / blocks)
        throw std::overflow_error("home mix grouping exceeds one word");
    auto* keys = arena.template get<Word>(Index(valid));
    each(execution, Index(valid), [=] VM_PLAN_FN(Index i) {
        const auto c = contributions[i];
        keys[i] = c.block == gpu_home_none ? gpu_home_none
                                           : (c.column * blocks + c.block) * 2 + c.transposed;
    });
    auto* order = arena.template get<Word>(Index(valid));
    thrust::sequence(policy, order, order + valid);
    thrust::stable_sort_by_key(policy, keys, keys + valid, order);
    auto* sorted = arena.template get<Contribution>(Index(valid));
    each(execution, Index(valid), [=] VM_PLAN_FN(Index i) { sorted[i] = contributions[order[i]]; });
    contributions = sorted;
    auto* group_heads = arena.template get<Word>(Index(valid + 1));
    auto* group_ids = arena.template get<Word>(Index(valid + 1));
    execution.zero(group_heads, sizeof(Word));
    each(execution, Index(valid), [=] VM_PLAN_FN(Index i) {
        group_heads[i + 1] = contributions[i].block != gpu_home_none &&
                             (!i || !same(contributions[i - 1], contributions[i]));
    });
    thrust::inclusive_scan(policy, group_heads, group_heads + valid + 1, group_ids);
    const auto* group_count = group_ids + valid;
    const Word groups = execution.read(group_count);
    auto* first = arena.template get<Word>(Index(groups + 1));
    each(execution, Index(valid), [=] VM_PLAN_FN(Index i) {
        if (group_heads[i + 1]) {
            first[group_ids[i + 1] - 1] = Word(i);
        }
        if (contributions[i].block != gpu_home_none &&
            (Word(i + 1) == valid || contributions[i + 1].block == gpu_home_none)) {
            first[*group_count] = Word(i + 1);
        }
    });
    auto* dense_sizes = arena.template get<Word>(Index(groups + 1));
    auto* dense_first = arena.template get<Word>(Index(groups + 1));
    execution.zero(dense_sizes, Index((groups + 1) * sizeof(Word)));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto c = contributions[first[i]];
        const Word side = action.mix_blocks[mixes.columns[c.column].block * 8] ? 0 : 1;
        dense_sizes[i] =
            c.block >= physical_blocks ? 1 : (side ? right : left).blocks[c.block].members;
    });
    thrust::exclusive_scan(policy, dense_sizes, dense_sizes + groups + 1, dense_first);
    auto* allocation = arena.template get<Word>(2);
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        allocation[0] = dense_first[groups];
        allocation[1] = *error;
    });
    const auto dimensions = execution.read(allocation, 2);
    if (dimensions[1])
        throw std::logic_error("mixed canonical source block or extent is invalid");
    const Word dense_count = dimensions[0];
    auto* dense_weights = arena.template get<double>(Index(dense_count));
    execution.zero(dense_weights, Index(dense_count * sizeof(double)));
    auto* active = arena.template get<Word>(Index(groups + 1));
    auto* selected_sizes = arena.template get<Word>(Index(groups + 1));
    auto* selected_first = arena.template get<Word>(Index(groups + 1));
    auto* selected_ids = arena.template get<Word>(Index(groups + 1));
    execution.zero(active, Index((groups + 1) * sizeof(Word)));
    execution.zero(selected_sizes, Index((groups + 1) * sizeof(Word)));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        if (Word(i) >= *group_count)
            return;
        auto* weights = dense_weights + dense_first[i];
        for (Word t = first[i]; t < first[i + 1]; ++t) {
            const auto c = contributions[t];
            weights[c.member] = sum(weights[c.member], c.coefficient);
        }
        Word nonzero = 0;
        for (Word m = 0; m < dense_sizes[i]; ++m)
            nonzero |= weights[m] != 0.0;
        active[i] = nonzero;
        selected_sizes[i] = nonzero ? dense_sizes[i] : 0;
    });
    thrust::exclusive_scan(policy, active, active + groups + 1, selected_ids);
    thrust::exclusive_scan(policy, selected_sizes, selected_sizes + groups + 1, selected_first);
    auto* work = arena.template get<GpuHomeMixWork>(Index(groups));
    auto* weights = arena.template get<double>(Index(dense_count));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        if (!active[i])
            return;
        const auto c = contributions[first[i]];
        const Word side = action.mix_blocks[mixes.columns[c.column].block * 8] ? 0 : 1;
        const bool cached = c.block >= physical_blocks;
        GpuHomeBlockView block;
        Word input_side = side;
        if (cached) {
            const auto remote = remotes[c.block - physical_blocks];
            const auto shape = shapes[c.column - begin];
            block.rows = c.transposed ? shape.cols : shape.rows;
            block.cols = c.transposed ? shape.rows : shape.cols;
            block.members = 1;
            block.offset = remote.cache;
            block.column_stride = block.rows;
            input_side = gpu_home_single_family(Word(remote.family)) ? 2 : 3;
        } else
            block = (side ? right : left).blocks[c.block];
        Word wave = 0;
        for (Index g = i; g > 0;) {
            const auto before = contributions[first[--g]];
            if (before.column != c.column)
                break;
            wave += active[g] && before.transposed == c.transposed;
        }
        work[selected_ids[i]] = {input_side,
                                 block.rows,
                                 block.cols,
                                 block.members,
                                 block.offset,
                                 block.column_stride,
                                 shapes[c.column - begin].offset,
                                 wave,
                                 bool(c.transposed),
                                 block.member_stride == block.rows,
                                 selected_first[i],
                                 c.column};
        for (Word m = 0; m < block.members; ++m)
            weights[selected_first[i] + m] = dense_weights[dense_first[i] + m];
    });
    auto* summary = arena.template get<Word>(3);
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        summary[0] = selected_ids[groups];
        summary[1] = selected_first[groups];
        summary[2] = count ? offsets[count - 1] + sizes[count - 1] : 0;
    });
    const auto actual = execution.read(summary, 3);
    return {end, whole ? actual[2] : elements, count, actual[0], actual[1], shapes, work, weights};
}
template <class Execution, class Arena>
Word* gpu_home_mix_active(const Execution& execution, GpuHomeMixBatchView whole, Word columns,
                          Arena& arena) {
    auto* active = arena.template get<Word>(Index(columns));
    auto* error = arena.template get<Word>(1);
    execution.zero(active, Index(columns * sizeof(Word)));
    execution.zero(error, sizeof(Word));
    each(execution, Index(whole.work_count), [=] VM_PLAN_FN(Index i) {
        const auto column = whole.work[i].column;
        if (column >= columns)
            atomic_max(error, Word{1});
        else
            atomic_max(active + column, Word{1});
    });
    if (execution.read(error))
        throw std::invalid_argument("home mixed work column is out of range");
    return active;
}
extern template Word* gpu_home_mix_active(const HostExecution&, GpuHomeMixBatchView, Word,
                                          HostArena&);

inline constexpr Word mix_frame_bytes = Word{256} << 20U;

template <class Execution, class Arena>
GpuHomeMixBatchView retain_gpu_home_mix_work(const Execution& execution, GpuHomeMixBatchView source,
                                             Arena& arena) {
    auto* shapes = arena.template get<GpuHomeMixShape>(Index(source.shape_count));
    auto* work = arena.template get<GpuHomeMixWork>(Index(source.work_count));
    auto* weights = arena.template get<double>(Index(source.weight_count));
    execution.copy(shapes, source.shapes, Index(source.shape_count * sizeof(GpuHomeMixShape)));
    execution.copy(work, source.work, Index(source.work_count * sizeof(GpuHomeMixWork)));
    execution.copy(weights, source.weights, Index(source.weight_count * sizeof(double)));
    source.shapes = shapes;
    source.work = work;
    source.weights = weights;
    return source;
}

extern template GpuHomeMixBatchView retain_gpu_home_mix_work(const HostExecution&,
                                                             GpuHomeMixBatchView, HostArena&);
extern template GpuHomeMixBatchView gpu_home_mix_batch(const HostExecution&, const ActionPlan&,
                                                       GpuHomeMixPlanView, GpuHomeLayoutView,
                                                       GpuHomeLayoutView, Word, Word, HostArena&,
                                                       Word, const GpuHomeActionRemote*, Word);
} // namespace vibemaquis::plan

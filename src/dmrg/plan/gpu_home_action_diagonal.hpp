#pragma once

#include "dmrg/plan/gpu_home_action_bind.hpp"
#include "dmrg/plan/gpu_home_action_census.hpp"

#include <thrust/remove.h>

namespace vibemaquis::plan {
struct GpuHomeDiagonalRead {
    Word side = 0, owner = gpu_home_none, offset = 0, count = 0, stride = 0, cache = 0;
};
struct GpuHomeDiagonalPlan {
    GpuHomeDiagonalTerm* terms = nullptr;
    GpuHomeDiagonalRead* reads = nullptr;
    double* scalar_diagonals = nullptr;
    Word term_count = 0, read_count = 0, scalar_elements = 0;
};
namespace gpu_home_diagonal_detail {
VM_PLAN_FN inline bool before(const GpuHomeDiagonalRead& a, const GpuHomeDiagonalRead& b) {
    if (a.side != b.side)
        return a.side < b.side;
    if (a.owner != b.owner)
        return a.owner < b.owner;
    return a.offset < b.offset;
}
VM_PLAN_FN inline GpuHomeDiagonalRead read(const NativeActionView& native, const ActionArenas& at,
                                           const double* pointer, Word count, Word rank,
                                           Word* error) {
    const auto op = gpu_home_operand(native, at, pointer, error);
    if (!op.present)
        return {};
    const auto view = native.layout[op.side].member(op.slab, op.member);
    if (!view.present || view.owner == rank || gpu_home_single_family(Word(view.identity.family)))
        return {};
    if (op.column || gpu_home_pair_family(Word(view.identity.family)) || count > view.rows ||
        count > view.cols) {
        atomic_max(error, Word{1});
        return {};
    }
    return {Word(op.side), view.owner, view.offset, count, view.leading_dimension + 1, 0};
}
VM_PLAN_FN inline GpuHomeReadPlacement placement(const NativeActionView& native,
                                                 const ActionArenas& at, const double* pointer,
                                                 Word rank, const GpuHomeActionRemote* remotes,
                                                 Word count, Word scalar, Word* error) {
    const auto op = gpu_home_operand(native, at, pointer, error);
    if (!op.present)
        return {};
    const auto view = native.layout[op.side].member(op.slab, op.member);
    if (!view.present || view.owner == rank)
        return {};
    if (scalar != gpu_home_none)
        return {2, scalar};
    const GpuHomeActionRemote key{Word(op.side), view.owner, view.offset};
    Word lo = 0, hi = count;
    while (lo < hi) {
        const Word mid = lo + (hi - lo) / 2;
        if (gpu_home_cache_detail::before(remotes[mid], key))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < count && gpu_home_cache_detail::same(remotes[lo], key) &&
        gpu_home_single_family(Word(remotes[lo].family)))
        return {1, remotes[lo].cache};
    atomic_max(error, Word{2});
    return {};
}
} // namespace gpu_home_diagonal_detail

// Only canonical scalar diagonals move; complete mixed operators are already on their reader.
template <class Execution, class Arena>
GpuHomeDiagonalPlan
gpu_home_diagonal_plan(const Execution& execution, const NativeActionView& native,
                       const ActionShare& share, const ActionArenas& at, GpuHomeCallBinding binding,
                       const GpuHomeActionRemote* remotes, Word remote_count, Arena& arena) {
    const Index rows = share.diagonal_count;
    const auto policy = execution.policy();
    auto* sizes = arena.template get<Word>(rows + 1);
    auto* first = arena.template get<Word>(rows + 1);
    execution.zero(sizes + rows, sizeof(Word));
    each(execution, rows, [=] VM_PLAN_FN(Index i) {
        sizes[i] = share.diagonal[i * action_detail::diagonal_words + 10];
    });
    thrust::exclusive_scan(policy, sizes, sizes + rows + 1, first);
    const Word count = execution.read(first + rows);
    auto* errors = arena.template get<Word>(1);
    execution.zero(errors, sizeof(Word));
    auto* requests = arena.template get<GpuHomeDiagonalRead>(Index(2 * count));
    auto* pointers = arena.template get<const double*>(Index(2 * count));
    auto* source_row = arena.template get<Word>(Index(count));
    each(execution, Index(2 * count),
         [=] VM_PLAN_FN(Index i) { requests[i] = GpuHomeDiagonalRead{}; });
    each(execution, rows, [=] VM_PLAN_FN(Index i) {
        const auto* d = share.diagonal + i * action_detail::diagonal_words;
        for (Word m = 0; m < d[10]; ++m) {
            const Word t = first[i] + m;
            source_row[t] = Word(i);
            for (Word side = 0; side < 2; ++side) {
                const Word a = d[side ? 7 : 4];
                if (a != action_detail::left_arena && a != action_detail::right_arena &&
                    a != action_detail::mix_arena) {
                    atomic_max(errors, Word{3});
                    continue;
                }
                const double* p = at[a] + d[side ? 8 : 5] + m * d[side ? 2 : 1];
                pointers[2 * t + side] = p;
                requests[2 * t + side] = gpu_home_diagonal_detail::read(
                    native, at, p, d[side ? 2 : 1], binding.rank, errors);
            }
        }
    });
    const Word capacity = 2 * count;
    auto* order = arena.template get<Word>(Index(capacity));
    thrust::sequence(policy, order, order + capacity);
    thrust::sort(policy, order, order + capacity, [=] VM_PLAN_FN(Word a, Word b) {
        if (requests[a].owner == gpu_home_none || requests[b].owner == gpu_home_none)
            return requests[a].owner < requests[b].owner;
        return gpu_home_diagonal_detail::before(requests[a], requests[b]);
    });
    auto* heads = arena.template get<Word>(Index(capacity + 1));
    auto* ids = arena.template get<Word>(Index(capacity + 1));
    execution.zero(heads, sizeof(Word));
    each(execution, Index(capacity), [=] VM_PLAN_FN(Index i) {
        const auto r = requests[order[i]];
        heads[i + 1] = r.owner != gpu_home_none &&
                       (!i || gpu_home_diagonal_detail::before(requests[order[i - 1]], r));
        if (r.owner != gpu_home_none && i && !heads[i + 1] &&
            (r.count != requests[order[i - 1]].count || r.stride != requests[order[i - 1]].stride))
            atomic_max(errors, Word{4});
    });
    thrust::inclusive_scan(policy, heads, heads + capacity + 1, ids);
    auto* reads = arena.template get<GpuHomeDiagonalRead>(Index(capacity));
    auto* lengths = arena.template get<Word>(Index(capacity + 1));
    auto* offsets = arena.template get<Word>(Index(capacity + 1));
    auto* request_id = arena.template get<Word>(Index(capacity));
    thrust::fill(policy, request_id, request_id + capacity, gpu_home_none);
    execution.zero(lengths, Index((capacity + 1) * sizeof(Word)));
    each(execution, Index(capacity), [=] VM_PLAN_FN(Index i) {
        if (requests[order[i]].owner == gpu_home_none)
            return;
        const Word id = ids[i + 1] - 1;
        request_id[order[i]] = id;
        if (heads[i + 1]) {
            reads[id] = requests[order[i]];
            lengths[id] = requests[order[i]].count;
        }
    });
    thrust::exclusive_scan(policy, lengths, lengths + capacity + 1, offsets);
    each(execution, Index(capacity), [=] VM_PLAN_FN(Index i) {
        if (offsets[i + 1] < offsets[i])
            atomic_max(errors, Word{4});
        if (Word(i) < ids[capacity])
            reads[i].cache = offsets[i];
    });
    auto* summary = arena.template get<Word>(3);
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        summary[0] = ids[capacity];
        summary[1] = offsets[capacity];
        summary[2] = *errors;
    });
    const auto dimensions = execution.read(summary, 3);
    if (dimensions[2])
        throw std::logic_error("invalid home diagonal operand or remote extent");
    const Word read_count = dimensions[0], scalar_elements = dimensions[1];
    auto* buffer = arena.template get<double>(Index(scalar_elements));
    binding.cached_scalars = buffer;
    binding.scalar_elements = scalar_elements;
    // Keep first-use cache offsets, but search an ordered copy once per diagonal operand.
    auto* ordered_remotes = arena.template get<GpuHomeActionRemote>(Index(remote_count));
    execution.copy(ordered_remotes, remotes, Index(remote_count * sizeof(GpuHomeActionRemote)));
    thrust::sort(policy, ordered_remotes, ordered_remotes + remote_count,
                 [] VM_PLAN_FN(const GpuHomeActionRemote& a, const GpuHomeActionRemote& b) {
                     return gpu_home_cache_detail::before(a, b);
                 });
    auto* terms = arena.template get<GpuHomeDiagonalTerm>(Index(count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index t) {
        const Word row = source_row[t];
        const auto* d = share.diagonal + row * action_detail::diagonal_words;
        const auto* g = share.diagonal_gather + row * 4;
        const Word m = Word(t) - first[row];
        GpuHomeGemm call;
        call.key.w[11] = as_word(1.0);
        call.a = pointers[2 * t];
        call.b = pointers[2 * t + 1];
        for (unsigned i = 0; i < 2; ++i) {
            const auto operand = gpu_home_operand(native, at, i ? call.b : call.a, errors);
            call.slabs[i] =
                operand.present ? (Word(operand.side) << 63) | operand.slab : gpu_home_none;
        }
        const Word ra = request_id[2 * t], rb = request_id[2 * t + 1];
        const auto a = gpu_home_diagonal_detail::placement(
            native, at, call.a, binding.rank, ordered_remotes, remote_count,
            ra == gpu_home_none ? gpu_home_none : offsets[ra], errors);
        const auto b = gpu_home_diagonal_detail::placement(
            native, at, call.b, binding.rank, ordered_remotes, remote_count,
            rb == gpu_home_none ? gpu_home_none : offsets[rb], errors);
        const Word left_ld =
            gpu_home_bind_detail::operand(call, true, native, share, at, binding, a, errors);
        const Word right_ld =
            gpu_home_bind_detail::operand(call, false, native, share, at, binding, b, errors);
        terms[t] = {call.a,
                    call.b,
                    ra == gpu_home_none ? left_ld + 1 : 1,
                    rb == gpu_home_none ? right_ld + 1 : 1,
                    g[0],
                    g[1],
                    g[2] + m,
                    g[3],
                    d[1],
                    d[2],
                    as_double(d[3]) * as_double(call.key.w[11])};
    });
    if (execution.read(errors))
        throw std::logic_error("home diagonal cache or scalar source is inconsistent");
    return {terms, reads, buffer, count, read_count, scalar_elements};
}
extern template GpuHomeDiagonalPlan
gpu_home_diagonal_plan(const HostExecution&, const NativeActionView&, const ActionShare&,
                       const ActionArenas&, GpuHomeCallBinding, const GpuHomeActionRemote*, Word,
                       HostArena&);
} // namespace vibemaquis::plan

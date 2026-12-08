#pragma once

#include <thrust/iterator/transform_iterator.h>
#include <thrust/remove.h>
#include <thrust/unique.h>

namespace vibemaquis::plan {
namespace gpu_home_cache_detail {
struct Read {
    GpuHomeActionRemote source;
    Word first = gpu_home_none;
};
VM_PLAN_FN inline bool before(const GpuHomeActionRemote& a, const GpuHomeActionRemote& b) {
    if (a.side != b.side)
        return a.side < b.side;
    if (a.owner != b.owner)
        return a.owner < b.owner;
    return a.offset < b.offset;
}
VM_PLAN_FN inline bool same(const GpuHomeActionRemote& a, const GpuHomeActionRemote& b) {
    return !before(a, b) && !before(b, a);
}
VM_PLAN_FN inline Read read(NativeActionView native, const ActionArenas& arenas,
                            const double* pointer, Word code, Word rank, Word first, Word* error) {
    const auto input = gpu_home_operand_at(native, arenas, pointer, code, error);
    if (!input.present)
        return {};
    const auto& view = native.layout[input.side].member(input.slab, input.member);
    if (!view.present || view.owner == rank)
        return {};
    if (view.owner >= native.layout[0].devices ||
        gpu_home_pair_family(Word(view.identity.family))) {
        atomic_max(error, Word{1});
        return {};
    }
    if (view.rows && view.cols > gpu_home_none / view.rows) {
        atomic_max(error, Word{1});
        return {};
    }
    return {
        {Word(input.side), view.owner, view.offset, view.rows * view.cols, 0, view.identity.family},
        first};
}
} // namespace gpu_home_cache_detail

// Actual reads determine a once-per-bond nonpair cache; canonical aliases share one slot.
template <class Execution, class Arena>
GpuHomeActionScheduleView
gpu_home_action_schedule(const Execution& execution, NativeActionView native,
                         GpuHomeActionCalls calls, const ActionArenas& arenas, Word rank,
                         Arena& arena, GpuHomeMixInputs mix = {}) {
    using namespace gpu_home_cache_detail;
    const Word devices = native.layout[0].devices;
    if (!devices || rank >= devices || native.layout[1].devices != devices || calls.count < 0 ||
        Word(calls.count) > Word(std::numeric_limits<Index>::max()) / 2)
        throw std::invalid_argument("home action cache has inconsistent dimensions");
    const auto policy = execution.policy();
    const Word count = Word(calls.count), call_requests = 2 * count;
    const Word mix_requests = mix.mixes.devices > 1 ? mix.mixes.term_count : 0;
    if (mix_requests > Word(std::numeric_limits<Index>::max()) - call_requests)
        throw std::overflow_error("home mixed cache requests exceed index range");
    const Word requests = call_requests + mix_requests;
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    auto* possible_reads = arena.template get<unsigned>(calls.rows);
    each(execution, calls.rows, [=] VM_PLAN_FN(Index i) {
        unsigned mask = 0;
        for (unsigned input = 0; input < 2; ++input) {
            const Word code = calls.blocks[i].call.slabs[input];
            if (code == gpu_home_none)
                continue;
            const auto layout = native.layout[code >> 63];
            const Word slab = code & (gpu_home_none >> 1);
            if (!layout.aliases || slab < layout.alias_slabs ||
                layout.aliases[slab - layout.alias_slabs].uniform_home != rank)
                mask |= 1u << input;
        }
        possible_reads[i] = mask;
    });
    const auto request = [=] VM_PLAN_FN(Index i) {
        if (Word(i) >= call_requests) {
            const Word t = Word(i) - call_requests;
            Word lo = 0, hi = mix.mixes.column_count;
            while (lo < hi) {
                const Word mid = lo + (hi - lo) / 2;
                const auto c = mix.mixes.columns[mid];
                if (c.term_begin + c.term_count <= t)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            const auto c = mix.mixes.columns[lo];
            if (c.reader != rank)
                return Read{};
            const auto* b = mix.action.mix_blocks + c.block * 8;
            const Word side = b[0] ? 0 : 1;
            const auto v = (side ? mix.right : mix.left).member(b[1], mix.mixes.terms[t].member);
            if (!v.present || v.owner == rank)
                return Read{};
            if (!gpu_home_replicated(Word(v.identity.family)))
                return Read{};
            return Read{{side, v.owner, v.offset, v.rows * v.cols, 0, v.identity.family}, Word(i)};
        }
        if (!(possible_reads[calls.row_of[i / 2]] & (1u << (i % 2))))
            return Read{};
        const auto call = calls.at(i / 2, native, arenas, error);
        return read(native, arenas, i % 2 ? call.b : call.a, call.slabs[Word(i) % 2], rank, Word(i),
                    error);
    };
    // Request capacity is fixed by the ahead call/term bounds. Prefix sums and the unique
    // remote list remain on the device; only the final cache allocation summary is returned.
    auto* reads = arena.template get<Read>(Index(requests));
    each(execution, Index(requests), [=] VM_PLAN_FN(Index i) { reads[i] = request(i); });
    thrust::sort(policy, reads, reads + requests, [] VM_PLAN_FN(const Read& a, const Read& b) {
        if (a.first == gpu_home_none || b.first == gpu_home_none)
            return a.first < b.first;
        return before(a.source, b.source) || (same(a.source, b.source) && a.first < b.first);
    });
    auto* heads = arena.template get<Word>(Index(requests + 1));
    auto* ids = arena.template get<Word>(Index(requests + 1));
    execution.zero(heads, sizeof(Word));
    each(execution, Index(requests), [=] VM_PLAN_FN(Index i) {
        heads[i + 1] =
            reads[i].first != gpu_home_none && (!i || !same(reads[i - 1].source, reads[i].source));
    });
    thrust::inclusive_scan(policy, heads, heads + requests + 1, ids);
    const auto* remotes = ids + requests;
    auto* unique = arena.template get<Read>(Index(requests));
    each(execution, Index(requests), [=] VM_PLAN_FN(Index i) { unique[i] = Read{}; });
    each(execution, Index(requests), [=] VM_PLAN_FN(Index i) {
        if (heads[i + 1])
            unique[ids[i + 1] - 1] = reads[i];
    });
    thrust::sort(policy, unique, unique + requests,
                 [] VM_PLAN_FN(const Read& a, const Read& b) { return a.first < b.first; });
    auto* sources = arena.template get<GpuHomeActionRemote>(Index(requests));
    auto* single_sizes = arena.template get<Word>(Index(requests + 1));
    auto* scalar_sizes = arena.template get<Word>(Index(requests + 1));
    auto* single_offsets = arena.template get<Word>(Index(requests + 1));
    auto* scalar_offsets = arena.template get<Word>(Index(requests + 1));
    execution.zero(single_sizes, Index((requests + 1) * sizeof(Word)));
    execution.zero(scalar_sizes, Index((requests + 1) * sizeof(Word)));
    each(execution, Index(requests), [=] VM_PLAN_FN(Index i) {
        if (Word(i) >= *remotes)
            return;
        sources[i] = unique[i].source;
        (gpu_home_single_family(Word(sources[i].family)) ? single_sizes : scalar_sizes)[i] =
            sources[i].elements;
    });
    thrust::exclusive_scan(policy, single_sizes, single_sizes + requests + 1, single_offsets);
    thrust::exclusive_scan(policy, scalar_sizes, scalar_sizes + requests + 1, scalar_offsets);
    each(execution, Index(requests), [=] VM_PLAN_FN(Index i) {
        if (single_offsets[i + 1] < single_offsets[i] || scalar_offsets[i + 1] < scalar_offsets[i])
            atomic_max(error, Word{1});
        if (Word(i) < *remotes)
            sources[i].cache = gpu_home_single_family(Word(sources[i].family)) ? single_offsets[i]
                                                                               : scalar_offsets[i];
    });
    auto* order = arena.template get<Word>(Index(requests));
    thrust::sequence(policy, order, order + requests);
    thrust::sort(policy, order, order + requests, [=] VM_PLAN_FN(Word a, Word b) {
        if (a >= *remotes || b >= *remotes)
            return a < b;
        return before(sources[a], sources[b]);
    });
    auto* pa = arena.template get<GpuHomeReadPlacement>(Index(count));
    auto* pb = arena.template get<GpuHomeReadPlacement>(Index(count));
    each(execution, Index(call_requests), [=] VM_PLAN_FN(Index i) {
        const auto r = request(i);
        Index remote = -1;
        if (r.first != gpu_home_none) {
            Word lo = 0, hi = *remotes;
            while (lo < hi) {
                const Word mid = lo + (hi - lo) / 2;
                if (before(sources[order[mid]], r.source))
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo == *remotes || !same(sources[order[lo]], r.source))
                atomic_max(error, Word{1});
            else
                remote = Index(order[lo]);
        }
        GpuHomeReadPlacement placement;
        if (remote >= 0) {
            const auto source = sources[remote];
            placement = {gpu_home_single_family(Word(source.family)) ? Word{1} : Word{2},
                         source.cache};
        }
        (i % 2 ? pb : pa)[Word(i) / 2] = placement;
    });
    auto* summary = arena.template get<Word>(4);
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        summary[0] = *remotes;
        summary[1] = single_offsets[requests];
        summary[2] = scalar_offsets[requests];
        summary[3] = *error;
    });
    const auto sizes = execution.read(summary, 4);
    if (sizes[3])
        throw std::invalid_argument("home action cache operand, remote or extent is invalid");
    return {pa, pb, sources, count, sizes[0], sizes[1], sizes[2]};
}
extern template GpuHomeActionScheduleView
gpu_home_action_schedule(const HostExecution&, NativeActionView, GpuHomeActionCalls,
                         const ActionArenas&, Word, HostArena&, GpuHomeMixInputs);
} // namespace vibemaquis::plan

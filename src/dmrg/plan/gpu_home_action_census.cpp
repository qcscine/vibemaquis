#include "dmrg/plan/gpu_home_action_census.hpp"
#include "dmrg/plan/gpu_home_mix_deep.hpp"
#include "dmrg/plan/gpu_home_mix_routes.hpp"

#include "dmrg/plan/gpu_home_action_diagonal.hpp"
#include "dmrg/plan/gpu_home_action_input.hpp"
#include "dmrg/plan/gpu_home_action_program.hpp"
#include "dmrg/plan/gpu_home_mix_scratch.hpp"

#include <map>
#include <set>

#include <optional>

namespace vibemaquis::plan {
namespace {
Word doubles(Word count) {
    return std::max<Word>(count, 1) * sizeof(double);
}
double* address(Word region) {
    // Symbolic disjoint arenas; only pointer relocation is counted, no values are read.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<double*>((region + 1) << 43U);
}
} // namespace

GpuHomeActionCensus gpu_home_action_census(std::span<const Word> words, const GpuHomeLayout& left,
                                           const GpuHomeLayout& right, std::span<const Word> nodes,
                                           Word chunk, Word frame_bytes) {
    GpuHomeActionCensus result;
    if (words.empty() || nodes.empty() || !chunk || frame_bytes < sizeof(double) ||
        left.elements.size() != nodes.size() || right.elements.size() != nodes.size())
        throw std::invalid_argument("home action census has inconsistent dimensions");
    result.devices.resize(nodes.size());
    const HostExecution x;
    HostArena layouts, source;
    auto l = copy_gpu_home_layout(x, left, layouts), r = copy_gpu_home_layout(x, right, layouts);
    GpuHomeActionPlanningMemory common;
    common.layouts_bytes = source.bytes;
    auto previous = source.bytes;
    const auto input = gpu_home_action_input(x, words, l, r, nodes, source);
    l = input.layouts[0];
    r = input.layouts[1];
    const auto action = input.action;
    const auto parts = input.parts;
    const auto mixes = input.mixes;
    common.action_bytes = source.bytes - previous;
    Word zero = 1;
    for (unsigned side = 0; side < 2; ++side)
        for (Index q = 0; q < action.slabs[side].count; ++q) {
            const auto d = action_detail::slab_dims(action, side, Word(q));
            zero = std::max(zero, d.rows * d.cols);
        }
    for (Index q = 0; q < action.supers.count; ++q) {
        const auto d = action_detail::super_dims(action, Word(q));
        result.vector_elements =
            std::max(result.vector_elements, d.offset + d.elements() * d.tiles);
    }
    result.segment_elements = (result.vector_elements + nodes.size() - 1) / nodes.size();
    const Word extent = result.segment_elements * nodes.size();
    std::vector<Word> packed_diagonals(nodes.size());
    std::vector<std::vector<GpuHomeActionRemote>> mix_remotes(nodes.size());
    std::vector<std::array<Word, 2>> action_scratch(nodes.size());
    for (Word rank = 0; rank < nodes.size(); ++rank) {
        auto& counted = result.devices[rank];
        auto& memory = counted.planning;
        memory = common;
        HostArena calls, metadata;
        std::size_t previous_calls = 0, previous_metadata = 0;
        const auto record = [&](std::size_t& field) {
            field += calls.bytes - previous_calls + metadata.bytes - previous_metadata;
            previous_calls = calls.bytes;
            previous_metadata = metadata.bytes;
        };
        const auto native =
            native_action(x, action, parts, l, r, rank, mixes.reader_columns, calls);
        record(memory.native_bytes);
        const auto share =
            action_share(x, native.action, native.parts, rank, chunk, false, calls, true);
        record(memory.share_bytes);
        ActionArenas at;
        for (Word i = 0; i < 8; ++i)
            at[i] = address(i);
        const auto emitted = gpu_home_action_calls(x, native, share, at, calls);
        record(memory.emission_bytes);
        const auto schedule =
            gpu_home_action_schedule(x, native, emitted, at, rank, calls, {action, mixes, l, r});
        record(memory.schedule_bytes);
        mix_remotes[rank].assign(schedule.remotes, schedule.remotes + schedule.remote_count);
        for (const auto& remote : std::span(schedule.remotes, schedule.remote_count))
            result.transfers.push_back({single_operator(remote.family)
                                            ? GpuHomeActionTraffic::single_cache
                                            : GpuHomeActionTraffic::scalar_cache,
                                        remote.owner, rank, remote.elements});
        GpuHomeCallBinding binding;
        binding.a = schedule.placements_a;
        binding.b = schedule.placements_b;
        binding.storage[0] = address(8);
        binding.storage[1] = address(9);
        binding.mix = address(10);
        binding.cached_singles = address(11);
        binding.cached_scalars = address(12);
        binding.zero = address(13);
        binding.rank = rank;
        binding.vector_elements = extent;
        binding.mix_elements = mixes.elements[rank];
        binding.single_elements = schedule.cached_single_elements;
        binding.scalar_elements = schedule.cached_scalar_elements;
        binding.zero_elements = zero;
        binding.mixed_columns = mixes.mixed_columns;
        const auto bound = gpu_home_bind_calls(x, native, share, at, emitted, binding, calls);
        record(memory.binding_bytes);
        counted.call_group_count = Word(bound.keys.size());
        std::set<std::pair<Word, Word>> graph_ids;
        std::set<Word> stage1_chunks;
        for (std::size_t i = 0; i < bound.keys.size(); ++i) {
            const auto& key = bound.keys[i];
            const Word phase = key.w[1];
            ++counted.call_classes.at(phase);
            if (phase == 1)
                stage1_chunks.insert(key.w[0]);
            else
                counted.submissions.at(phase) += (Word(bound.count[i]) + 65534) / 65535;
            if (phase)
                graph_ids.emplace(key.w[0], phase);
        }
        counted.submissions[1] = stage1_chunks.size();
        counted.graph_count = Word(graph_ids.size());
        const auto diagonal = gpu_home_diagonal_plan(
            x, native, share, at, binding, schedule.remotes, schedule.remote_count, metadata);
        ActionShare diagonal_share;
        diagonal_share.diagonal_tile_count = share.diagonal_tile_count;
        std::copy_n(share.diagonal_scratch, 2, diagonal_share.diagonal_scratch);
        diagonal_share.diagonal_gemms =
            metadata.get<Word>(share.diagonal_tile_count * action_detail::gemm_words);
        x.copy(diagonal_share.diagonal_gemms, share.diagonal_gemms,
               share.diagonal_tile_count * action_detail::gemm_words * Index(sizeof(Word)));
        record(memory.scalar_plan_bytes);
        memory.retained_bytes = source.bytes + metadata.bytes;
        memory.call_scope_bytes = calls.bytes;
        memory.pointer_entries =
            bound.first.empty() ? 0 : std::size_t(bound.first.back() + bound.count.back());
        std::map<Word, double> chunks;
        for (Index i = 0; i < emitted.count; ++i) {
            const auto call = emitted.at(i, native, at);
            const double flops =
                2.0 * double(call.key.w[4]) * double(call.key.w[5]) * double(call.key.w[6]);
            counted.flops.at(call.key.w[1]) += flops;
            if (call.key.w[1])
                chunks[call.key.w[0]] += flops;
            counted.outputs += call.key.w[1] == 3;
        }
        for (const auto& [id, flops] : chunks) {
            static_cast<void>(id);
            counted.largest_chunk = std::max(counted.largest_chunk, flops);
        }
        counted.stored_bytes = doubles(left.elements[rank]) + doubles(right.elements[rank]);
        counted.mix_bytes = doubles(mixes.elements[rank]);
        action_scratch[rank] = {share.stage_elements, share.partial_elements};
        counted.stage_bytes = doubles(share.stage_elements);
        counted.partial_bytes = doubles(share.partial_elements);
        counted.weights_bytes = doubles(Word(share.weights_count));
        counted.single_cache_bytes = doubles(schedule.cached_single_elements);
        counted.scalar_cache_bytes = doubles(schedule.cached_scalar_elements);
        counted.zero_bytes = doubles(zero);
        counted.vector_bytes = 2 * doubles(extent);
        counted.pointer_bytes = std::max<Word>(memory.pointer_entries, 1) * 3 * sizeof(double*);
        counted.resident_bytes = counted.mix_bytes + counted.stage_bytes + counted.partial_bytes +
                                 counted.weights_bytes + counted.single_cache_bytes +
                                 counted.scalar_cache_bytes + counted.zero_bytes +
                                 counted.vector_bytes + counted.pointer_bytes;
        for (const auto& read : std::span(diagonal.reads, diagonal.read_count)) {
            result.transfers.push_back(
                {GpuHomeActionTraffic::diagonal, read.owner, rank, read.count});
            packed_diagonals[read.owner] += doubles(read.count);
        }
        for (const auto& term : std::span(diagonal.terms, diagonal.term_count))
            counted.diagonal_flops += double(term.rows);
        HostArena scratch;
        auto* a = scratch.get<double>(Index(diagonal_share.diagonal_scratch[0]));
        auto* b = scratch.get<double>(Index(diagonal_share.diagonal_scratch[1]));
        const auto diagonal_calls =
            plan::diagonal_calls(x, diagonal_share, a, b, address(1), scratch);
        for (std::size_t i = 0; i < diagonal_calls.keys.size(); ++i) {
            const auto* key = diagonal_calls.keys[i].w;
            counted.diagonal_flops += 2.0 * double(key[4]) * double(key[5]) * double(key[6]) *
                                      double(diagonal_calls.count[i]);
        }
        memory.diagonal_scratch_bytes += scratch.bytes;
    }
    std::vector<Word> active(nodes.size() * mixes.column_count);

    Word capacity = 1;
    for (Word rank = 0; rank < nodes.size() && mixes.column_count; ++rank) {
        HostArena temporary;
        const auto whole =
            gpu_home_mix_batch(x, action, mixes, l, r, 0, rank, temporary, gpu_home_none,
                               mix_remotes[rank].data(), Word(mix_remotes[rank].size()));
        capacity = std::max(capacity, gpu_home_mix_capacity(whole, frame_bytes));
        const auto* mask = gpu_home_mix_active(x, whole, mixes.column_count, temporary);
        std::copy_n(mask, mixes.column_count, active.data() + rank * mixes.column_count);
    }
    for (Word rank = 0; rank < nodes.size() && mixes.column_count; ++rank) {
        auto& counted = result.devices[rank];
        auto& memory = counted.planning;
        HostArena work;
        GpuHomeMixBatchView whole;
        {
            HostArena temporary;
            whole = gpu_home_mix_batch(x, action, mixes, l, r, 0, rank, temporary, gpu_home_none,
                                       mix_remotes[rank].data(), Word(mix_remotes[rank].size()));
            if (whole.end != mixes.column_count)
                throw std::overflow_error("home mixed work exceeds addressable size");
            whole = retain_gpu_home_mix_work(x, whole, work);
            const auto* mask = gpu_home_mix_active(x, whole, mixes.column_count, work);
            std::copy_n(mask, mixes.column_count, active.data() + rank * mixes.column_count);
            memory.mix_work_bytes = work.bytes;
            memory.mix_work_prepare_bytes = work.bytes + temporary.bytes;
        }
        const auto placement =
            gpu_home_mix_scratch(action_scratch[rank][0], action_scratch[rank][1], capacity, 7);
        memory.mix_scratch_bytes = placement.allocated ? doubles(placement.allocated) : 0;
        HostArena frame;
        const auto frames = gpu_home_mix_frames(x, whole, capacity, frame);
        GpuHomeSparseMix sparse;
        Word sparse_scratch = 0;
        {
            HostArena scratch;
            sparse = gpu_home_sparse_mix(x, mixes, frames, active.data(), scratch, frame);
            sparse_scratch = scratch.bytes;
        }
        const auto exchange = gpu_home_mix_exchange(
            std::span(mixes.columns, mixes.column_count),
            std::span(whole.shapes, whole.shape_count), std::span(frames.rows, frames.count),
            std::span(mixes.transfers, mixes.transfer_count), nodes, active, capacity);
        (void)frame.get<GpuHomeMixColumnView>(Index(exchange.columns.size()));
        (void)frame.get<GpuHomeSparseMixRun>(Index(exchange.runs.size()));
        (void)frame.get<Word>(Index(exchange.first.size()));
        (void)frame.get<Word>(Index(exchange.runs.size()));
        const auto copies = gpu_home_mix_routes(
            exchange, {mixes.columns, mixes.column_count}, {sparse.runs, sparse.count},
            {sparse.positions + rank * mixes.column_count, mixes.column_count}, sparse.packets,
            rank, Word(nodes.size()));
        (void)frame.get<GpuHomeMatrixRoute>(Index(copies.copies.rows.size()));
        (void)frame.get<Word>(Index(copies.copies.first.size()));
        for (const auto packet : exchange.packets) {
            if (!rank)
                result.transfers.push_back(
                    {GpuHomeActionTraffic::mix, packet.source, packet.target, packet.elements});
            if (packet.target == rank)
                counted.mix_flops += double(packet.elements);
        }
        HostArena call_scratch;
        const auto calls =
            gpu_home_deep_mix_calls(x, whole, mixes, frames, sparse, rank, address(14), address(11),
                                    address(10), capacity, call_scratch, frame)
                .calls;
        for (std::size_t i = 0; i < calls.keys.size(); ++i) {
            const auto* key = calls.keys[i].w;
            counted.mix_flops +=
                2.0 * double(key[4]) * double(key[5]) * double(key[6]) * double(calls.count[i]);
        }
        memory.mix_batch_bytes = frame.bytes + std::max<Word>(call_scratch.bytes, sparse_scratch);
    }
    for (Word rank = 0; rank < nodes.size(); ++rank) {
        auto& counted = result.devices[rank];
        auto& memory = counted.planning;
        memory.diagonal_scratch_bytes += packed_diagonals[rank];
        const Word retained = Word(memory.retained_bytes);
        counted.mix_prepare_bytes =
            retained + Word(std::max(memory.mix_work_prepare_bytes,
                                     memory.mix_work_bytes + memory.mix_scratch_bytes +
                                         memory.mix_batch_bytes + memory.mix_exchange_bytes));
        counted.diagonal_prepare_bytes = retained + Word(memory.diagonal_scratch_bytes);
        counted.call_prepare_bytes = retained + Word(memory.call_scope_bytes);
    }
    return result;
}
} // namespace vibemaquis::plan

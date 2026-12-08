#include "dmrg/plan/gpu_home_step_census.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"
#include "dmrg/plan/step_linear_geometry.hpp"
#include "dmrg/plan/step_reduce_exchange.hpp"
#include "dmrg/plan/step_reuse_glue.hpp"
#include <bit>

#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/batched_action.hpp"

namespace vibemaquis::plan {
namespace {
Word doubles(Word n) {
    return std::max<Word>(n, 1) * sizeof(double);
}
GpuHomeStepPhaseCensus
phase(std::span<const Word> words, GpuHomeStepPhase kind, const BatchedLayout& source_stored,
      const BatchedLayout& source_logical, const GpuHomeLayout& source_physical,
      const BatchedLayout& destination_stored, const BatchedLayout& destination_logical,
      const GpuHomeLayout& destination_physical, Word orbitals, bool bra, bool compact,
      bool temporary_source, bool temporary_destination) {
    const HostExecution x;
    const bool linear =
        kind == GpuHomeStepPhase::conversion || kind == GpuHomeStepPhase::completion;
    const Word devices = Word(source_physical.elements.size());
    HostArena words_arena, arena, borrowed;
    auto p = linear ? gpu_home_step_metadata(x, words, words_arena)
                    : plan_step(x, words.data(), Index(words.size()), 1, step_batch_cap,
                                words_arena, true);
    const auto physical_input =
        temporary_source ? gpu_home_layout(x, source_stored, source_stored, p.in.right != 0,
                                           orbitals, devices, {}, words_arena)
                               .layout
                         : copy_gpu_home_layout(x, source_physical, borrowed);
    const auto physical_output =
        temporary_destination ? gpu_home_layout(x, destination_stored, destination_stored,
                                                p.in.right != 0, orbitals, devices, {}, words_arena)
                                    .layout
                              : copy_gpu_home_layout(x, destination_physical, borrowed);
    if (!linear && !p.source_identities.count) {
        std::vector<Word> identities;
        for (const auto& cls : source_logical.classes())
            for (const auto& id : cls.members)
                identities.insert(identities.end(),
                                  {Word(id.family), id.first, id.second, Word(Index(id.two_rank)),
                                   Word(Index(id.external_particle_delta))});
        auto* uploaded = arena.get<Word>(Index(identities.size()));
        x.copy(uploaded, identities.data(), Index(identities.size() * sizeof(Word)));
        p.source_identities = {uploaded, Index(identities.size() / 5), 5};
    }
    const auto stored_input = copy_gpu_home_shape(x, source_stored, arena);
    const auto logical_input = copy_gpu_home_shape(x, source_logical, arena);
    const auto input_keys = copy_gpu_home_alias_keys(x, source_logical, arena);
    const auto input =
        gpu_home_step_logical_layout(x, stored_input, logical_input, physical_input, input_keys,
                                     p.in.right != 0, orbitals, false, arena);
    const auto stored_output = copy_gpu_home_shape(x, destination_stored, arena);
    const auto logical_output = copy_gpu_home_shape(x, destination_logical, arena);
    const auto output_keys = copy_gpu_home_alias_keys(x, destination_logical, arena);
    const auto output =
        gpu_home_step_logical_layout(x, stored_output, logical_output, physical_output, output_keys,
                                     p.in.right != 0, orbitals, compact, arena);
    GpuHomeStepPhaseCensus result;
    result.phase = kind;
    result.source_live = kind == GpuHomeStepPhase::renormalize || kind == GpuHomeStepPhase::bare;
    result.devices.resize(devices);
    for (Word rank = 0; rank < devices; ++rank) {
        HostArena scratch, retained;
        GpuHomeStepMembers members;
        StepGeometry geometry;
        StepCompleteOutputs outputs;
        if (linear) {
            geometry = step_linear_geometry(x, p, logical_input, logical_output, input, output,
                                            kind == GpuHomeStepPhase::conversion, orbitals, rank,
                                            single_batch_bytes / 8, outputs, scratch);
            members = step_linear_coefficients(x, geometry, rank, retained);
        } else {
            const auto local = step_local_geometry(x, p, input, output, orbitals, rank,
                                                   single_batch_bytes / 8, scratch, retained);
            geometry = local.geometry;
            members = geometry.members;
            outputs = local.outputs;
        }
        const auto tiles =
            step_consumer_tiles(x, geometry, single_batch_bytes / 8, outputs, scratch);
        Word cache_elements = 0;
        for (const auto read : std::span(geometry.dispatch.reads, geometry.dispatch.read_count)) {
            if (!rank) {
                const auto& block = source_physical.blocks[read.block];
                const auto id = source_stored.classes()[block.cls].members[block.members.front()];
                const auto traffic =
                    single_operator(id.family)
                        ? GpuHomeStepTraffic::singles
                        : (id.family == OperatorFamily::rdm_string ? GpuHomeStepTraffic::strings
                                                                   : GpuHomeStepTraffic::scalars);
                result.transfers.push_back({traffic, block.owner, read.reader, read.elements});
            }
        }
        for (const auto b : std::span(geometry.dispatch.batches, geometry.dispatch.batch_count))
            if (b.reader == rank)
                cache_elements = std::max(cache_elements, b.cache_offset + b.elements);
        auto runtime = step_runtime_geometry(x, geometry, tiles, retained);
        runtime.source = retain_gpu_home_layout(x, input, retained);
        runtime.destination = retain_gpu_home_layout(x, output, retained);
        const auto reductions = step_reuse_reductions(x, tiles, devices, scratch, retained);
        const auto reuse =
            step_reuse_tables(x, geometry, tiles, reductions, rank, scratch, retained);
        const auto* sizes = step_reuse_resources(x, geometry, tiles, reuse, scratch);
        StepEmitBindings bindings;
        // Symbolic disjoint buffers; the census never dereferences tensor data.
        // NOLINTBEGIN(performance-no-int-to-ptr)
        for (Word b = 0; b < 12; ++b)
            for (Word slot = 0; slot < 2; ++slot)
                bindings.base[b][slot] = reinterpret_cast<double*>((b * 2 + slot + 1) << 48U);
        // NOLINTEND(performance-no-int-to-ptr)
        const auto calls = step_direct_calls(
            x, tiles.count, StepReuseEmitter{geometry, tiles, reuse, bindings}, scratch, retained);
        (void)step_reuse_glue(x, geometry, tiles, reuse, bindings, scratch, retained);
        const std::vector<Word> nodes(devices, 0);
        const auto exchange =
            step_reduction_exchange(std::span(reductions.routes, tiles.outputs.count),
                                    std::span(reductions.order, reductions.output_count),
                                    std::span(reductions.frames, reductions.frame_count),
                                    std::span(reductions.active, reductions.active_words), nodes);
        const auto local =
            step_local_reduction(exchange, std::span(reductions.routes, tiles.outputs.count),
                                 std::span(reductions.order, reductions.output_count),
                                 std::span(reductions.round, tiles.outputs.count),
                                 std::span(reductions.offset, tiles.outputs.count),
                                 std::span(reductions.frames, reductions.frame_count), rank);
        (void)retained.get<StepOutputRoute>(Index(local.outputs.size()));
        (void)retained.get<GpuHomeMixColumnView>(Index(local.columns.size()));
        (void)retained.get<GpuHomeSparseMixRun>(Index(local.runs.size()));
        (void)retained.get<Word>(Index(local.order.size()));
        (void)retained.get<Word>(Index(local.first.size()));
        auto& count = result.devices[rank];
        for (std::size_t i = 0; i < calls.calls.keys.size(); ++i) {
            const auto* k = calls.calls.keys[i].w;
            const auto variant = calls.variants[k[2]];
            count.flops[variant.stage] +=
                2. * double(k[4]) * double(k[5]) * double(k[6]) * double(calls.calls.count[i]);
        }
        for (const auto packet : exchange.wire.packets)
            if (packet.source == rank)
                result.transfers.push_back(
                    {GpuHomeStepTraffic::reduction, rank, packet.target, packet.elements});
        auto& r = count.resources;
        r[0] = doubles(cache_elements);
        r[4] = doubles(linear ? 0 : p.site_elements);
        r[5] = doubles(linear ? 0 : p.pack_elements);
        r[6] = doubles(linear ? 0 : p.operand_elements);
        r[7] = bra && !linear ? doubles(p.bra_elements) : 0;
        const Word early = r[0] + r[4] + r[5] + r[6] + r[7];
        const Word construction =
            words_arena.bytes + arena.bytes + scratch.bytes + retained.bytes + early;
        const auto extent = [&](Word b, Word slot = 0) { return doubles(sizes[b * 2 + slot]); };
        r[1] = extent(StepOperandRef::x) + extent(StepOperandRef::x, 1) +
               extent(StepOperandRef::xt) + extent(StepOperandRef::weights);
        r[8] = extent(StepOperandRef::t) + extent(StepOperandRef::z) + extent(StepOperandRef::z, 1);
        for (Word slot = 0; slot < 2; ++slot) {
            r[2] += doubles(local.partial[slot]);
            r[3] += doubles(local.receive[slot]);
        }
        r[9] = doubles(local.send);
        const Word execution = retained.bytes + early + r[1] + r[2] + r[3] + r[8] + r[9];
        if (construction >= execution) {
            r[1] = r[2] = r[3] = r[8] = r[9] = 0;
            count.metadata_bytes = words_arena.bytes + arena.bytes + scratch.bytes + retained.bytes;
            count.payload_bytes = construction;
        } else {
            count.metadata_bytes = retained.bytes;
            count.payload_bytes = execution;
        }
        count.scratch_bytes = count.payload_bytes - count.metadata_bytes;
    }
    return result;
}
} // namespace

GpuHomeStepCensus gpu_home_step_census(std::span<const Word> words, const BatchedLayout& stored,
                                       const GpuHomeLayout& physical, Word orbitals, bool bra) {
    if (words.empty() || !orbitals || physical.elements.empty())
        throw std::invalid_argument(
            "home step census requires words, orbitals and physical owners");
    const HostExecution x;
    HostArena headers, shape;
    const auto metadata = gpu_home_step_metadata(x, words, headers);
    const auto p = plan_step(x, words.data(), Index(words.size()), 1, step_round_cap, shape, false);
    auto snapshot = gpu_home_step_destination_snapshot(x, p);
    GpuHomeStepCensus result;
    result.destination_plan_bytes = shape.bytes;
    result.logical = snapshot.kept;
    result.canonical = bra ? result.logical : gpu_home_canonical_layout(result.logical);
    result.cut = p.in.site + Word(!p.in.right);
    result.right = p.in.right != 0;
    result.crossover = metadata.in.crossover && metadata.crossover_terms.count;
    result.classes = std::move(snapshot.classes);
    result.blocks = std::move(snapshot.blocks);
    result.slabs = std::move(snapshot.slabs);
    const Word devices = Word(physical.elements.size());
    const auto final =
        gpu_home_layout(result.canonical, result.canonical, result.right, orbitals, devices);
    const auto logical_source = gpu_home_step_source(metadata, stored);
    std::vector<OperatorIdentity> nonpairs;
    for (const auto& member : result.canonical.members())
        if (!pair_operator(member.identity.family))
            nonpairs.push_back(member.identity);
    std::sort(nonpairs.begin(), nonpairs.end());
    const auto compact =
        result.crossover ? trim_batched_layout(result.canonical, nonpairs) : result.canonical;
    const auto compact_physical =
        result.crossover ? gpu_home_layout(compact, compact, result.right, orbitals, devices)
                         : final;
    result.phases.push_back(phase(words, GpuHomeStepPhase::renormalize, stored, logical_source,
                                  physical, compact, result.logical, compact_physical, orbitals,
                                  bra, result.crossover, false, result.crossover));
    GpuHomeLayout bare_physical;
    BatchedLayout bare_stored, bare_logical;
    if (result.crossover) {
        const std::span bare_words(
            metadata.crossover_words.rows,
            std::size_t(metadata.crossover_words.count * metadata.crossover_words.width));
        HostArena bare_shape;
        const auto bp = plan_step(x, bare_words.data(), Index(bare_words.size()), 1, step_round_cap,
                                  bare_shape, false);
        bare_logical = gpu_home_step_destination_snapshot(x, bp).kept;
        bare_stored = bra ? bare_logical : gpu_home_canonical_layout(bare_logical);
        bare_physical = gpu_home_layout(bare_stored, bare_stored, result.right, orbitals, devices);
        result.phases.push_back(phase(bare_words, GpuHomeStepPhase::bare, stored, logical_source,
                                      physical, bare_stored, bare_logical, bare_physical, orbitals,
                                      bra, false, false, true));
        const auto conversion_source = gpu_home_step_bare_layout(bare_stored, metadata);
        result.phases.push_back(phase(words, GpuHomeStepPhase::conversion, bare_stored,
                                      conversion_source, bare_physical, result.canonical,
                                      result.logical, final, orbitals, false, false, true, false));
    }
    if (metadata.in.phase_c.count)
        result.phases.push_back(phase(words, GpuHomeStepPhase::completion, result.canonical,
                                      result.logical, final, result.canonical, result.logical,
                                      final, orbitals, false, false, false, false));
    for (auto& row : result.phases)
        for (Word rank = 0; rank < devices; ++rank) {
            const Word output =
                row.phase == GpuHomeStepPhase::renormalize
                    ? doubles(compact_physical.elements[rank])
                : row.phase == GpuHomeStepPhase::bare
                    ? doubles(compact_physical.elements[rank]) +
                          doubles(bare_physical.elements[rank])
                    : doubles(final.elements[rank]) + (row.phase == GpuHomeStepPhase::conversion
                                                           ? doubles(bare_physical.elements[rank])
                                                           : 0);
            row.devices[rank].payload_bytes += output;
        }
    return result;
}
} // namespace vibemaquis::plan

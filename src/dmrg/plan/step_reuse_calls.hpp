#pragma once
#include "dmrg/plan/step_primitives.hpp"
namespace vibemaquis::plan {
struct StepReuseTables {
    const StepReuseRow* rows = nullptr;
    const StepConsumerRow* consumers = nullptr;
    const Word* consumer_begin = nullptr;
    const Word *offsets = nullptr, *leaders = nullptr, *columns = nullptr, *chunks = nullptr;
    const StepWorkRange* work = nullptr;
    Word units = 0, consumer_count = 0, work_count = 0, owner = 0;
};
namespace step_reuse_detail {
struct SizePrimitives {
    StepGeometry plan;
    StepConsumerTiles units;
    Word owner;
    Word* needed;
    Word linear = 0;
    bool nonlinear = false, present = false;
    VM_PLAN_FN void operator()(StepPrimitive c) {
        if (c.owner != owner)
            return;
        present = true;
        const auto sizes = call_extents(plan, units, c);
        const StepOperandRef refs[]{c.a, c.b, c.c};
        for (Word b = 0; b < 3; ++b) {
            const Word q = private_buffer(refs[b].buffer);
            if (q != gpu_home_none && sizes[b])
                needed[q] =
                    needed[q] > refs[b].offset + sizes[b] ? needed[q] : refs[b].offset + sizes[b];
        }
        if ((c.kind == StepPrimitive::gemm || c.kind == StepPrimitive::strided) && c.stage < 2)
            nonlinear = true;
        const bool scatter =
            c.kind == StepPrimitive::scatter || c.kind == StepPrimitive::partial_scatter;
        if (!nonlinear && !scatter)
            ++linear;
    }
};
struct ReuseBefore {
    const WorkKey* keys;
    const TransformKey* transforms;
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        const auto x = keys[a], y = keys[b];
        if (x.kind != y.kind)
            return x.kind < y.kind;
        if (x.reference != y.reference)
            return x.reference < y.reference;
        const int compare = compare_transform(transforms[a], transforms[b]);
        return compare ? compare < 0 : a < b;
    }
};
} // namespace step_reuse_detail
// No numerical command array: re-visit the semantic rows in each count/fill pass.
template <class Execution, class Scratch, class Arena>
StepReuseTables step_reuse_tables(const Execution& x, StepGeometry plan, StepConsumerTiles units,
                                  StepOutputSchedule outputs, Word owner, Scratch& scratch,
                                  Arena& arena) {
    if (owner >= plan.source.devices)
        throw std::invalid_argument("step reuse home is invalid");
    const Word n = units.count;
    auto* needed = scratch.template get<Word>(Index(n * 5));
    auto* prefix = scratch.template get<Word>(Index(n));
    x.zero(needed, Index(n * 5 * sizeof(Word)));
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        step_reuse_detail::SizePrimitives sink{plan, units, owner, needed + p * 5};
        step_reuse_detail::visit_step_math(plan, units, Word(p), sink);
        prefix[p] = sink.present ? sink.linear : gpu_home_none;
    });
    auto* order = scratch.template get<Word>(Index(n));
    auto* keys = scratch.template get<step_reuse_detail::WorkKey>(Index(n));
    auto* transforms = scratch.template get<step_reuse_detail::TransformKey>(Index(n));
    thrust::sequence(x.policy(), order, order + n);
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        keys[p] = step_reuse_detail::work_key(units, Word(p));
        transforms[p] = step_reuse_detail::transform_key(plan, units.rows[p], Word(p));
    });
    thrust::sort(x.policy(), order, order + n, step_reuse_detail::ReuseBefore{keys, transforms});
    auto* offsets = arena.template get<Word>(Index(n * 5));
    auto* leaders = arena.template get<Word>(Index(n));
    auto* columns = arena.template get<Word>(Index(n));
    auto* chunks = arena.template get<Word>(Index(n));
    auto* work_temp = scratch.template get<StepWorkRange>(Index(n));
    auto* total = scratch.template get<Word>(1);
    x.zero(offsets, Index(n * 5 * sizeof(Word)));
    x.zero(leaders, Index(n * sizeof(Word)));
    x.zero(columns, Index(n * sizeof(Word)));
    thrust::fill(x.policy(), chunks, chunks + n, gpu_home_none);
    each(x, 1, [=] VM_PLAN_FN(Index) {
        Word count = 0, used[5]{};
        step_reuse_detail::WorkKey previous{gpu_home_none, gpu_home_none};
        Word previous_unit = gpu_home_none;
        for (Word j = 0; j < n; ++j) {
            const Word p = order[j];
            if (prefix[p] == gpu_home_none)
                continue;
            const auto key = keys[p];
            bool reuse =
                previous_unit != gpu_home_none &&
                (units.rows[p].kind == StepConsumerTile::cached_single ||
                 units.rows[p].kind == StepConsumerTile::direct) &&
                units.rows[p].kind == units.rows[previous_unit].kind &&
                step_reuse_detail::compare_transform(transforms[p], transforms[previous_unit]) == 0;
            if (reuse && units.rows[p].kind == StepConsumerTile::cached_single &&
                columns[leaders[previous_unit]] + units.rows[p].count > max_gemm_extent)
                reuse = false;
            bool split = key.kind != previous.kind || key.reference != previous.reference;
            for (Word b = 0; b < 5; ++b)
                split |= used[b] + (reuse && b < 2 ? 0 : needed[p * 5 + b]) > step_batch_cap;
            if (split) {
                reuse = false;
                for (auto& v : used)
                    v = 0;
                work_temp[count] = {owner, key.kind, key.reference, 0, count};
                ++count;
            }
            auto& w = work_temp[count - 1];
            w.depth = w.depth > prefix[p] ? w.depth : prefix[p];
            chunks[p] = count - 1;
            leaders[p] = reuse ? leaders[previous_unit] : p;
            if (reuse)
                columns[leaders[p]] += units.rows[p].count;
            else
                columns[p] = units.rows[p].count;
            for (Word b = 0; b < 5; ++b) {
                if (reuse && b < 2)
                    offsets[p * 5 + b] = offsets[leaders[p] * 5 + b];
                else {
                    offsets[p * 5 + b] = used[b];
                    used[b] += needed[p * 5 + b];
                }
            }
            previous = key;
            previous_unit = p;
        }
        total[0] = count;
    });
    // Repack complete transform/consumer lifetimes; never split an established reuse leader.
    auto* low = scratch.template get<Word>(Index(n * 5));
    auto* high = scratch.template get<Word>(Index(n * 5));
    auto* bases = scratch.template get<Word>(Index(n * 5));
    auto* remap = scratch.template get<Word>(Index(n));
    auto* by_frame = scratch.template get<Word>(Index(n));
    auto* frames = scratch.template get<Word>(Index(n));
    thrust::fill(x.policy(), low, low + n * 5, gpu_home_none);
    x.zero(high, Index(n * 5 * sizeof(Word)));
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        if (chunks[p] != gpu_home_none) {
            const Word leader = leaders[p];
            for (Word b = 0; b < 5; ++b)
                if (needed[p * 5 + b]) {
                    atomic_min(low + leader * 5 + b, offsets[p * 5 + b]);
                    atomic_max(high + leader * 5 + b, offsets[p * 5 + b] + needed[p * 5 + b]);
                }
        }
    });
    const auto stop = thrust::copy_if(
        x.policy(), thrust::counting_iterator<Word>(0), thrust::counting_iterator<Word>(n),
        by_frame, [=] VM_PLAN_FN(Word p) { return chunks[p] != gpu_home_none && leaders[p] == p; });
    const Word lifetimes = Word(stop - by_frame);
    each(x, Index(lifetimes), [=] VM_PLAN_FN(Index i) {
        const Word p = by_frame[i];
        const Word frame = step_reuse_detail::work_frame(units, outputs, work_temp[chunks[p]]);
        frames[p] = frame == gpu_home_none ? 0 : frame + 1;
    });
    thrust::stable_sort(x.policy(), by_frame, by_frame + lifetimes, [=] VM_PLAN_FN(Word a, Word b) {
        if (frames[a] != frames[b])
            return frames[a] < frames[b];
        const auto x = plan.groups[units.rows[a].group], y = plan.groups[units.rows[b].group];
        const Word ax[]{x.rows, x.input_rows, x.input_cols, x.cols, x.pack_ld, x.transposed},
            by[]{y.rows, y.input_rows, y.input_cols, y.cols, y.pack_ld, y.transposed};
        for (Word k = 0; k < 6; ++k)
            if (ax[k] != by[k])
                return ax[k] < by[k];
        return a < b;
    });
    auto* merged = scratch.template get<StepWorkRange>(Index(lifetimes));
    each(x, 1, [=] VM_PLAN_FN(Index) {
        Word count = 0, previous = gpu_home_none, used[5]{};
        for (Word j = 0; j < lifetimes; ++j) {
            const Word p = by_frame[j], frame = frames[p];
            bool split = frame != previous;
            for (Word b = 0; b < 5; ++b)
                split |= low[p * 5 + b] != gpu_home_none &&
                         used[b] + high[p * 5 + b] - low[p * 5 + b] > step_batch_cap;
            if (split) {
                for (auto& v : used)
                    v = 0;
                merged[count] = {owner, frame ? StepWorkRange::reduction : StepWorkRange::local,
                                 frame ? frame - 1 : 0, 0, count};
                ++count;
            }
            auto& out = merged[count - 1];
            out.depth =
                out.depth > work_temp[chunks[p]].depth ? out.depth : work_temp[chunks[p]].depth;
            remap[p] = count - 1;
            for (Word b = 0; b < 5; ++b) {
                bases[p * 5 + b] = used[b];
                if (low[p * 5 + b] != gpu_home_none)
                    used[b] += high[p * 5 + b] - low[p * 5 + b];
            }
            previous = frame;
        }
        total[0] = count;
    });
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        if (chunks[p] != gpu_home_none) {
            const Word leader = leaders[p];
            for (Word b = 0; b < 5; ++b)
                if (needed[p * 5 + b])
                    offsets[p * 5 + b] =
                        offsets[p * 5 + b] - low[leader * 5 + b] + bases[leader * 5 + b];
            chunks[p] = remap[leader];
        }
    });
    const Word work_count = x.read(total);
    auto* work = arena.template get<StepWorkRange>(Index(work_count));
    x.copy(work, merged, Index(work_count * sizeof(StepWorkRange)));
    auto* sizes = scratch.template get<Word>(Index(n + 1));
    auto* begin = arena.template get<Word>(Index(n + 1));
    x.zero(sizes + n, sizeof(Word));
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        sizes[p] = chunks[p] == gpu_home_none ? 0 : units.rows[p].count;
    });
    thrust::exclusive_scan(x.policy(), sizes, sizes + n + 1, begin);
    const Word consumers = x.read(begin + n);
    auto* rows = arena.template get<StepReuseRow>(Index(n));
    auto* out = arena.template get<StepConsumerRow>(Index(consumers));
    x.zero(rows, Index(n * sizeof(StepReuseRow)));
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        if (chunks[p] == gpu_home_none)
            return;
        const auto tile = units.rows[p];
        const auto group = plan.groups[tile.group];
        StepReuseRow row;
        row.cached = transforms[p].values[0] != gpu_home_none;
        row.source_first = transforms[p].values[10];
        row.sources = transforms[p].values[11];
        row.input = tile.group;
        row.consumer_first = begin[p];
        row.consumer_count = tile.count;
        rows[p] = row;
        for (Word c = 0; c < tile.count; ++c) {
            const auto target = plan.columns[tile.first + c];
            out[begin[p] + c] = {target.target_index, group.output_column,
                                 plan.linear.kind ? target.first : tile.first + c,
                                 group.direct_block == gpu_home_none ? c : target.source_ordinal};
        }
    });
    return {rows,   out,  begin, offsets,   leaders,    columns,
            chunks, work, n,     consumers, work_count, owner};
}
struct StepEmitBindings {
    double* base[12][2]{};
};
namespace step_reuse_detail {
template <class Sink>
struct FinalPrimitives {
    StepGeometry plan;
    StepConsumerTiles units;
    StepReuseTables table;
    Word unit;
    Sink& sink;
    Word linear = 0;
    bool nonlinear = false;
    VM_PLAN_FN void operator()(StepPrimitive c) {
        if (c.owner != table.owner)
            return;
        const bool gemm = c.kind == StepPrimitive::gemm || c.kind == StepPrimitive::strided;
        if (gemm && c.stage < 2)
            nonlinear = true;
        const bool scatter =
            c.kind == StepPrimitive::scatter || c.kind == StepPrimitive::partial_scatter;
        c.chunk = table.chunks[unit];
        c.depth = nonlinear || scatter
                      ? table.work[c.chunk].depth + (gemm ? (c.stage == 2 ? 2 : c.stage) : 3)
                      : linear++;
        if (gemm && table.leaders[unit] != unit &&
            (units.rows[unit].kind == StepConsumerTile::cached_single ||
             (units.rows[unit].kind == StepConsumerTile::direct && c.stage == 0)))
            return;
        const auto extents = call_extents(plan, units, c);
        StepOperandRef* refs[]{&c.a, &c.b, &c.c};
        for (Word b = 0; b < 3; ++b) {
            const Word q = private_buffer(refs[b]->buffer);
            if (q != gpu_home_none && extents[b])
                refs[b]->offset += table.offsets[unit * 5 + q];
        }
        if (gemm && units.rows[unit].kind == StepConsumerTile::cached_single && c.stage == 2 &&
            c.kind == StepPrimitive::gemm)
            c.n = table.columns[unit];
        if (c.b.buffer == StepOperandRef::cache && units.rows[unit].batch != gpu_home_none)
            c.b.offset += plan.dispatch.batches[units.rows[unit].batch].cache_offset;
        sink(c);
    }
};
template <class Sink>
struct EmitGemms {
    StepEmitBindings bindings;
    Sink& sink;
    VM_PLAN_FN void operator()(const StepPrimitive& c) {
        if (c.kind != StepPrimitive::gemm && c.kind != StepPrimitive::strided)
            return;
        StepGemmEmission g;
        g.variant = {c.stage, 0,          c.transpose_b, c.alpha,
                     c.beta,  c.stride_a, c.stride_b,    c.stride_c};
        g.round = c.chunk;
        g.batch = c.depth;
        g.m = c.m;
        g.n = c.n;
        g.k = c.k;
        g.lda = c.lda;
        g.ldb = c.ldb;
        g.ldc = c.ldc;
        g.multiplicity = c.batch;
        g.a = bindings.base[c.a.buffer][c.a.slot] + c.a.offset;
        g.b = bindings.base[c.b.buffer][c.b.slot] + c.b.offset;
        g.c = bindings.base[c.c.buffer][c.c.slot] + c.c.offset;
        sink(g);
    }
};
struct ResourceSizes {
    StepGeometry plan;
    StepConsumerTiles units;
    Word* sizes;
    VM_PLAN_FN void operator()(const StepPrimitive& c) {
        const auto extent = call_extents(plan, units, c);
        const StepOperandRef refs[]{c.a, c.b, c.c};
        for (Word i = 0; i < 3; ++i)
            if (extent[i])
                atomic_max(sizes + refs[i].buffer * 2 + refs[i].slot, refs[i].offset + extent[i]);
    }
};
} // namespace step_reuse_detail
struct StepReuseEmitter {
    StepGeometry plan;
    StepConsumerTiles units;
    StepReuseTables tables;
    StepEmitBindings bindings;
    template <class Sink>
    VM_PLAN_FN void operator()(Word p, Sink& sink) const {
        if (tables.chunks[p] == gpu_home_none)
            return;
        step_reuse_detail::EmitGemms<Sink> emit{bindings, sink};
        step_reuse_detail::FinalPrimitives<decltype(emit)> visitor{plan, units, tables, p, emit};
        step_reuse_detail::visit_step_math(plan, units, p, visitor);
    }
};
template <class Execution, class Arena>
const Word* step_reuse_resources(const Execution& x, StepGeometry plan, StepConsumerTiles units,
                                 StepReuseTables tables, Arena& arena) {
    auto* sizes = arena.template get<Word>(24);
    x.zero(sizes, 24 * Index(sizeof(Word)));
    each(x, Index(units.count), [=] VM_PLAN_FN(Index p) {
        if (tables.chunks[p] == gpu_home_none)
            return;
        step_reuse_detail::ResourceSizes target{plan, units, sizes};
        step_reuse_detail::FinalPrimitives<decltype(target)> visitor{plan, units, tables, Word(p),
                                                                     target};
        step_reuse_detail::visit_step_math(plan, units, Word(p), visitor);
    });
    return sizes;
}
template <class Execution, class Arena>
GpuHomeStepMembers step_linear_coefficients(const Execution& x, StepGeometry g, Word rank,
                                            Arena& arena) {
    const auto d = g.linear;
    const Word count =
        d.kind == 2 ? d.completion.combinations.row_count : d.conversion.target_count;
    auto* used = arena.template get<Word>(Index(count));
    x.zero(used, Index(count * sizeof(Word)));
    each(x, Index(g.column_count),
         [=] VM_PLAN_FN(Index c) { atomic_max(used + g.columns[c].first, Word{1}); });
    auto* sizes = arena.template get<Word>(Index(count + 1));
    auto* first = arena.template get<Word>(Index(count + 1));
    x.zero(sizes + count, sizeof(Word));
    each(x, Index(count), [=] VM_PLAN_FN(Index r) {
        Word n = 0;
        const Word begin =
            d.kind == 2 ? d.completion.combinations.rows[r].first : d.conversion.first[r];
        const Word end = d.kind == 2 ? begin + d.completion.combinations.rows[r].count
                                     : d.conversion.first[r + 1];
        if (used[r])
            for (Word t = begin; t < end; ++t)
                n += (d.kind == 2 ? d.completion.combinations.terms[t].owner
                                  : d.conversion.terms[t].owner) == rank;
        sizes[r] = n;
    });
    thrust::exclusive_scan(x.policy(), sizes, sizes + count + 1, first);
    const Word total = x.read(first + count);
    auto* rows = arena.template get<GpuHomeStepMixRow>(Index(count));
    auto* terms = arena.template get<GpuHomeStepMixTerm>(Index(total));
    each(x, Index(count), [=] VM_PLAN_FN(Index r) {
        const Word begin =
            d.kind == 2 ? d.completion.combinations.rows[r].first : d.conversion.first[r];
        const Word end = d.kind == 2 ? begin + d.completion.combinations.rows[r].count
                                     : d.conversion.first[r + 1];
        auto row = d.kind == 2 ? d.completion.combinations.rows[r] : GpuHomeStepMixRow{0, Word(r)};
        row.first = first[r];
        row.count = sizes[r];
        rows[r] = row;
        Word at = first[r];
        if (used[r])
            for (Word t = begin; t < end; ++t) {
                GpuHomeStepMixTerm term;
                if (d.kind == 2)
                    term = d.completion.combinations.terms[t];
                else {
                    const auto value = d.conversion.terms[t];
                    term = {value.source, value.owner, 2, value.coefficient};
                }
                if (term.owner == rank)
                    terms[at++] = term;
            }
    });
    return {nullptr, nullptr, rows, terms, count, total};
}

struct StepWeightSource {
    Word slab = 0, first = 0, mix = gpu_home_none;
    bool operator==(const StepWeightSource&) const = default;
};
struct StepRuntimeGeometry {
    const StepGeometryGroup* groups = nullptr;
    const StepWeightSource* weights = nullptr;
    const Word *column_begin = nullptr, *source_spans = nullptr, *output_by_member = nullptr;
    const StepSourceSpan* spans = nullptr;
    const GpuHomeBlockLocation* locations = nullptr;
    Word group_count = 0, column_count = 0, weight_count = 0, span_count = 0, source_span_count = 0;
    GpuHomeLayoutView source, destination;
    Word linear_kind = 0;
    const Word *source_class = nullptr, *source_member = nullptr, *source_member_base = nullptr,
               *completion_class = nullptr;
};
// Only coefficient CSR, affine geometry and view indices survive call construction.
template <class Execution, class Arena>
StepRuntimeGeometry step_runtime_geometry(const Execution& x, StepGeometry g,
                                          StepConsumerTiles units, Arena& arena) {
    auto* groups = arena.template get<StepGeometryGroup>(Index(g.group_count));
    x.copy(groups, g.groups, Index(g.group_count * sizeof(StepGeometryGroup)));
    const Word n = g.linear.kind ? 0 : g.dispatch.row_count;
    auto* weights = arena.template get<StepWeightSource>(Index(n));
    auto* first = arena.template get<Word>(Index(g.linear.kind ? 1 : g.column_count + 1));
    each(x, Index(n), [=] VM_PLAN_FN(Index i) {
        // nvcc's host pass reports this device-lambda local as unused (#177).
        [[maybe_unused]] const auto r = g.dispatch.rows[g.order[i]];
        weights[i] = {r.source_slab, r.source_begin, r.mix_row};
    });
    if (!g.linear.kind) {
        each(x, Index(g.column_count), [=] VM_PLAN_FN(Index c) { first[c] = g.columns[c].first; });
        x.copy(first + g.column_count, &n, sizeof(Word));
    }
    auto* sources = arena.template get<Word>(Index(units.source_count));
    x.copy(sources, units.sources, Index(units.source_count * sizeof(Word)));
    auto* spans = arena.template get<StepSourceSpan>(Index(g.span_count));
    x.copy(spans, g.spans, Index(g.span_count * sizeof(StepSourceSpan)));
    auto* locations = arena.template get<GpuHomeBlockLocation>(Index(g.source.member_count));
    x.copy(locations, g.source_locations,
           Index(g.source.member_count * sizeof(GpuHomeBlockLocation)));
    auto* outputs = arena.template get<Word>(Index(g.destination.member_count));
    x.zero(outputs, Index(g.destination.member_count * sizeof(Word)));
    each(x, Index(g.column_count), [=] VM_PLAN_FN(Index c) {
        if (units.outputs.columns[c] == gpu_home_none)
            return;
        atomic_max(outputs + g.columns[c].target_index, units.outputs.columns[c] + 1);
    });
    StepRuntimeGeometry result{
        groups,    weights,       first,          sources, outputs,      spans,
        locations, g.group_count, g.column_count, n,       g.span_count, units.source_count,
        g.source,  g.destination};
    result.linear_kind = g.linear.kind;
    if (g.linear.kind) {
        const auto copy = [&](const Word* data, Word count) {
            auto* out = arena.template get<Word>(Index(count));
            x.copy(out, data, Index(count * sizeof(Word)));
            return out;
        };
        result.source_member_base =
            copy(g.linear.source_member_base,
                 Word(g.linear.source_shape.classes.count * g.linear.source_shape.slabs.count));
        if (g.linear.kind == 1) {
            result.source_class = copy(g.linear.source_class, g.linear.source_count);
            result.source_member = copy(g.linear.source_member, g.linear.source_count);
        } else {
            const auto c = g.linear.completion.combinations;
            auto* cls = arena.template get<Word>(Index(c.row_count));
            const auto phase = g.linear.input.phase_c;
            each(x, Index(c.row_count),
                 [=] VM_PLAN_FN(Index i) { cls[i] = phase.rows[c.rows[i].item * 8]; });
            result.completion_class = cls;
        }
    }
    return result;
}
// Output batching is derived from the producer's own contributor sets.
template <class Execution, class Scratch, class Arena>
StepOutputSchedule step_reuse_reductions(const Execution& x, StepConsumerTiles units, Word owners,
                                         Scratch& scratch, Arena& arena) {
    auto* routes = arena.template get<StepOutputRoute>(Index(units.outputs.count));
    each(x, Index(units.outputs.count), [=] VM_PLAN_FN(Index i) {
        StepOutputRoute r;
        r.target = units.outputs.rows[i].target;
        r.active = units.outputs.rows[i].active;
        routes[i] = r;
    });
    auto* active = arena.template get<Word>(Index(units.outputs.active_words));
    x.copy(active, units.outputs.active, Index(units.outputs.active_words * sizeof(Word)));
    return step_output_schedule(x, routes, units.outputs.count, owners, active,
                                units.outputs.active_words, single_batch_bytes / 8,
                                step_batch_cap / 5, units.outputs.rounds, units.outputs.round_count,
                                scratch, arena);
}
} // namespace vibemaquis::plan

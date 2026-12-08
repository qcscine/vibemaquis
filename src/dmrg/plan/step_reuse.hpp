#pragma once
#include "dmrg/plan/step_geometry.hpp"
namespace vibemaquis::plan {
struct StepCompleteOutput {
    MemberView target;
    StepRankSet active{};
    Word round = 0, offset = 0;
    bool operator==(const StepCompleteOutput& other) const {
        const auto fields = [](const StepCompleteOutput& x) {
            return std::tie(x.target.owner, x.target.offset, x.target.rows, x.target.cols,
                            x.target.leading_dimension, x.target.transposed, x.target.scale,
                            x.target.present, x.target.identity.family, x.target.identity.first,
                            x.target.identity.second, x.target.identity.two_rank,
                            x.target.identity.external_particle_delta, x.active, x.round, x.offset);
        };
        return fields(*this) == fields(other);
    }
};
struct StepCompleteOutputs {
    const StepCompleteOutput* rows = nullptr;
    const Word* columns = nullptr;
    const StepCompleteRound* rounds = nullptr;
    Word count = 0, round_count = 0;
    const Word* active = nullptr;
    Word active_words = 0;
};
struct StepConsumerTile {
    enum Kind : Word { direct, local, cached_single, reduction };
    Word group = 0, first = 0, count = 0, kind = local, span = gpu_home_none;
    Word source_first = 0, sources = 0, batch = gpu_home_none, slot = 0;
    bool operator==(const StepConsumerTile&) const = default;
};
struct StepConsumerTiles {
    const StepConsumerTile* rows = nullptr;
    const Word *source_begin = nullptr, *sources = nullptr;
    Word count = 0, source_count = 0;
    StepCompleteOutputs outputs;
};
namespace step_reuse_detail {
template <class Visitor>
VM_PLAN_FN void visit_column(StepGeometry plan, Word c, Visitor& visitor) {
    const auto& column = plan.columns[c];
    const auto& group = plan.groups[column.group];
    if (plan.linear.kind) {
        Word first = 0, count = 0, cls = 0;
        if (plan.linear.kind == 1) {
            first = plan.linear.conversion.first[column.first];
            count = plan.linear.conversion.first[column.first + 1] - first;
        } else {
            const auto row = plan.linear.completion.combinations.rows[column.first];
            first = row.first;
            count = row.count;
            cls = plan.linear.input.phase_c.rows[row.item * 8];
        }
        for (Word i = first; i < first + count; ++i) {
            Word member = 0;
            double coefficient = 0;
            if (plan.linear.kind == 1) {
                const auto term = plan.linear.conversion.terms[i];
                cls = plan.linear.source_class[term.source];
                member = plan.linear.source_member[term.source];
                coefficient = term.coefficient;
            } else {
                const auto term = plan.linear.completion.combinations.terms[i];
                member = term.member;
                coefficient = term.coefficient;
            }
            const Word base =
                plan.linear.source_member_base[cls * plan.source.slabs + group.source_slab];
            if (base != gpu_home_none) {
                const Word at = plan.source.slab_begin[group.source_slab] + base + member;
                visitor(
                    plan.source.members[at], coefficient,
                    (plan.source_locations ? plan.source_locations[at] : GpuHomeBlockLocation{}));
            }
        }
        return;
    }
    for (Word i = column.first; i < column.first + column.count; ++i) {
        const auto& row = plan.dispatch.rows[plan.order[i]];
        if (row.mix_row == gpu_home_none) {
            const Word at = plan.source.slab_begin[row.source_slab] + row.source_begin;
            visitor(plan.source.members[at], 1.,
                    (plan.source_locations ? plan.source_locations[at] : GpuHomeBlockLocation{}));
        } else {
            const auto& mix = plan.members.rows[row.mix_row];
            for (Word t = mix.first; t < mix.first + mix.count; ++t) {
                const auto& term = plan.members.terms[t];
                if (term.pairs == row.pairs) {
                    const Word at =
                        plan.source.slab_begin[row.source_slab] + row.source_begin + term.member;
                    visitor(plan.source.members[at], term.coefficient,
                            (plan.source_locations ? plan.source_locations[at]
                                                   : GpuHomeBlockLocation{}));
                }
            }
        }
    }
}
struct ColumnGpuHomes {
    Word* bits;
    Word devices;
    Word* error;
    VM_PLAN_FN void operator()(const MemberView& view, double coefficient, GpuHomeBlockLocation) {
        if (view.present && coefficient != 0 && view.scale != 0) {
            if (view.owner >= devices)
                atomic_max(error, Word{1});
            else
                atomic_or(bits + view.owner / 64, Word{1} << (view.owner % 64));
        }
    }
};
VM_PLAN_FN inline bool reduced_group(const StepGeometryGroup& group) {
    return group.operation || !gpu_home_pair_family(group.family);
}
VM_PLAN_FN inline Word output_base(StepGeometry plan, Word column) {
    const auto& c = plan.columns[column];
    return c.target.offset - plan.groups[c.group].output_column * c.target.leading_dimension;
}
struct OutputColumnLess {
    StepGeometry plan;
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        const auto &x = plan.columns[a].target, &y = plan.columns[b].target;
        if (x.owner != y.owner)
            return x.owner < y.owner;
        const Word ax = output_base(plan, a), by = output_base(plan, b);
        return ax != by ? ax < by : a < b;
    }
};
struct OutputLess {
    const StepCompleteOutput* rows;
    const Word* active;
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        const auto &x = rows[a], &y = rows[b];
        if (x.target.owner != y.target.owner)
            return x.target.owner < y.target.owner;
        const int comparison = x.active.compare(active, y.active);
        if (comparison)
            return comparison < 0;
        return x.target.offset < y.target.offset;
    }
};
} // namespace step_reuse_detail

template <class Execution, class Arena>
StepCompleteOutputs step_complete_outputs(const Execution& execution, StepGeometry plan, Word cap,
                                          Arena& arena) {
    if (!plan.source.devices)
        throw std::invalid_argument("home step requires at least one contributor rank");
    auto* order = arena.template get<Word>(Index(plan.column_count));
    const auto end = thrust::copy_if(
        execution.policy(), thrust::counting_iterator<Word>(0),
        thrust::counting_iterator<Word>(plan.column_count), order, [=] VM_PLAN_FN(Word c) {
            return step_reuse_detail::reduced_group(plan.groups[plan.columns[c].group]);
        });
    const Word count = Word(end - order);
    thrust::sort(execution.policy(), order, order + count,
                 step_reuse_detail::OutputColumnLess{plan});
    auto* indices = arena.template get<Word>(Index(count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto a = order[i];
        indices[i] = !i ||
                     plan.columns[a].target.owner != plan.columns[order[i - 1]].target.owner ||
                     step_reuse_detail::output_base(plan, a) !=
                         step_reuse_detail::output_base(plan, order[i - 1]);
    });
    thrust::inclusive_scan(execution.policy(), indices, indices + count, indices);
    const Word outputs = count ? execution.read(indices + count - 1) : 0;
    auto* rows = arena.template get<StepCompleteOutput>(Index(outputs));
    const Word width = (plan.source.devices - 1) / 64 + 1;
    if (outputs > Word(std::numeric_limits<Index>::max()) / width)
        throw std::overflow_error("home step contributor sets exceed the index range");
    auto* active = arena.template get<Word>(Index(outputs * width));
    auto* columns = arena.template get<Word>(Index(plan.column_count));
    execution.zero(active, Index(outputs * width * sizeof(Word)));
    each(execution, Index(plan.column_count),
         [=] VM_PLAN_FN(Index c) { columns[c] = gpu_home_none; });
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const Word c = order[i], out = indices[i] - 1;
        auto view = plan.columns[c].target;
        const auto group = plan.groups[plan.columns[c].group];
        if (group.rows != view.rows || group.output_column + group.cols > view.cols)
            atomic_max(error, c + 1);
        columns[c] = out;
        if (!i || indices[i] != indices[i - 1]) {
            view.offset = step_reuse_detail::output_base(plan, c);
            rows[out] = {view};
        }
        step_reuse_detail::ColumnGpuHomes visitor{active + out * width, plan.source.devices, error};
        step_reuse_detail::visit_column(plan, c, visitor);
    });
    const Word invalid = execution.read(error);
    if (invalid) {
        if constexpr (std::is_same_v<Execution, HostExecution>) {
            const auto view = plan.columns[invalid - 1].target;
            const auto group = plan.groups[plan.columns[invalid - 1].group];
            throw std::invalid_argument(
                "invalid complete home step output geometry: rows=" + std::to_string(view.rows) +
                " cols=" + std::to_string(view.cols) + " cap_elements=" + std::to_string(cap) +
                " linear_kind=" + std::to_string(plan.linear.kind) + " group_cols=" +
                std::to_string(group.cols) + " input_rows=" + std::to_string(group.input_rows) +
                " input_cols=" + std::to_string(group.input_cols));
        }
        throw std::invalid_argument("invalid complete home step output geometry");
    }
    each(execution, Index(outputs),
         [=] VM_PLAN_FN(Index i) { rows[i].active = {Word(i) * width, width}; });
    auto* sorted = arena.template get<StepCompleteOutput>(Index(outputs));
    auto* permutation = arena.template get<Word>(Index(outputs));
    auto* inverse = arena.template get<Word>(Index(outputs));
    thrust::sequence(execution.policy(), permutation, permutation + outputs);
    thrust::sort(execution.policy(), permutation, permutation + outputs,
                 step_reuse_detail::OutputLess{rows, active});
    each(execution, Index(outputs), [=] VM_PLAN_FN(Index i) {
        sorted[i] = rows[permutation[i]];
        inverse[permutation[i]] = Word(i);
    });
    each(execution, Index(plan.column_count), [=] VM_PLAN_FN(Index c) {
        if (columns[c] != gpu_home_none)
            columns[c] = inverse[columns[c]];
    });
    auto* rounds = arena.template get<StepCompleteRound>(Index(outputs));
    auto* total = arena.template get<Word>(1);
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        Word n = 0;
        for (Word i = 0; i < outputs; ++i) {
            auto& output = sorted[i];
            const Word elements = output.target.rows * output.target.cols;
            if (!i || rounds[n - 1].reader != output.target.owner ||
                rounds[n - 1].active.compare(active, output.active) != 0 ||
                rounds[n - 1].elements + elements > cap) {
                rounds[n] = {output.target.owner, n % 2, 0, output.active, i, 0};
                ++n;
            }
            auto& round = rounds[n - 1];
            output.round = n - 1;
            output.offset = round.elements;
            round.elements += elements;
            ++round.count;
        }
        total[0] = n;
    });
    return {sorted, columns, rounds, outputs, execution.read(total), active, outputs * width};
}

namespace step_reuse_detail {
struct RankColumn {
    Word rank;
    bool found = false;
    VM_PLAN_FN void operator()(const MemberView& view, double coefficient, GpuHomeBlockLocation) {
        found |= view.present && view.owner == rank && coefficient != 0 && view.scale != 0;
    }
};
struct MarkSource {
    Word* needed;
    const MemberView* members;
    Word rank;
    bool all;
    VM_PLAN_FN void operator()(const MemberView& view, double coefficient, GpuHomeBlockLocation) {
        if (view.present && coefficient != 0 && view.scale != 0 && (all || view.owner == rank))
            atomic_max(needed + (&view - members), Word{1});
    }
};
} // namespace step_reuse_detail

// Shared wire geometry needs only raw columns, not transform groups or consumer tiles.
template <class Execution, class Arena>
StepGeometry step_wire_geometry(const Execution& x, const StepPlan& step,
                                GpuHomeStepMembers members, GpuHomeStepDispatch dispatch,
                                GpuHomeLayoutView source, GpuHomeLayoutView destination,
                                Arena& arena) {
    const Word n = dispatch.row_count;
    auto* groups = arena.template get<StepGeometryGroup>(Index(n));
    auto* columns = arena.template get<StepGeometryColumn>(Index(n));
    auto* order = arena.template get<Word>(Index(n));
    const auto* gemms = step.gemm_rows;
    each(x, Index(n), [=] VM_PLAN_FN(Index i) {
        const auto row = dispatch.rows[i];
        auto target = destination.member(row.target_slab, row.target_member);
        StepGeometryGroup group;
        group.first = Word(i);
        group.count = 1;
        group.reader = target.owner;
        group.family = Word(target.identity.family);
        group.rows = gemms[row.gemm].m;
        group.cols = gemms[row.gemm].n;
        group.output_column = row.output_column;
        groups[i] = group;
        target.offset += row.output_column * target.leading_dimension;
        columns[i] = {Word(i), Word(i),
                      1,       gpu_home_none,
                      target,  destination.slab_begin[row.target_slab] + row.target_member};
        order[i] = Word(i);
    });
    StepGeometry out;
    out.members = members;
    static_cast<GpuHomeStepDispatch&>(out.dispatch) = dispatch;
    out.source = source;
    out.destination = destination;
    out.groups = groups;
    out.columns = columns;
    out.order = order;
    out.group_count = out.column_count = n;
    return out;
}

// Resolve physical locations only for this GPU's operands; retain canonical indices for the wire
// plan.
template <class Execution, class Arena>
StepSourceSpans step_local_source_spans(const Execution& x, StepGeometry plan, Word rank,
                                        Arena& arena) {
    auto* needed = arena.template get<Word>(Index(plan.source.member_count));
    x.zero(needed, Index(plan.source.member_count * sizeof(Word)));
    each(x, Index(plan.column_count), [=] VM_PLAN_FN(Index c) {
        const auto& group = plan.groups[plan.columns[c].group];
        step_reuse_detail::MarkSource visitor{needed, plan.source.members, rank,
                                              !step_reuse_detail::reduced_group(group)};
        step_reuse_detail::visit_column(plan, Word(c), visitor);
    });
    return step_source_spans(x, plan.source, needed, arena);
}

struct StepLocalGeometry {
    StepGeometry geometry;
    StepCompleteOutputs outputs;
};
template <class Execution, class Scratch, class Arena>
StepLocalGeometry step_local_geometry(const Execution& x, const StepPlan& p,
                                      GpuHomeLayoutView source, GpuHomeLayoutView destination,
                                      Word orbitals, Word rank, Word cap, Scratch& scratch,
                                      Arena& retained) {
    const auto shared =
        gpu_home_step_members(x, p.in, p.source_identities, orbitals, source.devices, scratch);
    auto dispatch = gpu_home_step_dispatch(x, p, shared, source, destination, cap, scratch);
    const auto wire = step_wire_geometry(x, p, shared, dispatch, source, destination, scratch);
    auto outputs = step_complete_outputs(x, wire, cap, scratch);
    auto* indices = scratch.template get<Word>(Index(dispatch.row_count));
    const Word count =
        Word(thrust::copy_if(x.policy(), thrust::counting_iterator<Word>(0),
                             thrust::counting_iterator<Word>(dispatch.row_count), indices,
                             [=] VM_PLAN_FN(Word i) {
                                 const auto group = wire.groups[i];
                                 if (!step_reuse_detail::reduced_group(group))
                                     return group.reader == rank;
                                 step_reuse_detail::RankColumn visitor{rank};
                                 step_reuse_detail::visit_column(wire, i, visitor);
                                 return visitor.found;
                             }) -
             indices);
    auto* rows = scratch.template get<GpuHomeStepDispatchRow>(Index(count));
    auto* used = scratch.template get<Word>(Index(shared.row_count));
    x.zero(used, Index(shared.row_count * sizeof(Word)));
    each(x, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto row = dispatch.rows[indices[i]];
        rows[i] = row;
        if (row.mix_row != gpu_home_none)
            atomic_max(
                used + row.mix_row,
                Word(gpu_home_pair_family(
                    Word(destination.member(row.target_slab, row.target_member).identity.family))) +
                    1);
    });
    auto* first = scratch.template get<Word>(Index(shared.row_count + 1));
    auto* sizes = scratch.template get<Word>(Index(shared.row_count + 1));
    x.zero(sizes + shared.row_count, sizeof(Word));
    each(x, Index(shared.row_count), [=] VM_PLAN_FN(Index r) {
        Word n = 0;
        const auto row = shared.rows[r];
        if (used[r])
            for (Word t = row.first; t < row.first + row.count; ++t)
                n += used[r] == 2 || shared.terms[t].owner == rank;
        sizes[r] = n;
    });
    thrust::exclusive_scan(x.policy(), sizes, sizes + shared.row_count + 1, first);
    const Word terms = x.read(first + shared.row_count);
    auto* mixes = retained.template get<GpuHomeStepMixRow>(Index(shared.row_count));
    auto* values = retained.template get<GpuHomeStepMixTerm>(Index(terms));
    each(x, Index(shared.row_count), [=] VM_PLAN_FN(Index r) {
        const auto row = shared.rows[r];
        mixes[r] = {row.item, row.member, first[r], sizes[r]};
        Word at = first[r];
        if (used[r])
            for (Word t = row.first; t < row.first + row.count; ++t)
                if (used[r] == 2 || shared.terms[t].owner == rank)
                    values[at++] = shared.terms[t];
    });
    GpuHomeStepMembers members = shared;
    members.rows = mixes;
    members.terms = values;
    members.term_count = terms;
    // Runtime coefficients retain their identity prefixes after planning scratch is released.
    auto* classes = retained.template get<Word>(p.in.source_classes.count + 1);
    auto* begins = retained.template get<Word>(p.in.phase_a.count + 1);
    x.copy(classes, shared.class_begin, (p.in.source_classes.count + 1) * Index(sizeof(Word)));
    x.copy(begins, shared.mix_begin, (p.in.phase_a.count + 1) * Index(sizeof(Word)));
    members.class_begin = classes;
    members.mix_begin = begins;
    dispatch.rows = rows;
    dispatch.row_count = count;
    const auto grouped = step_geometry_dispatch(x, p, dispatch, source, destination, scratch);
    const auto local_wire =
        step_wire_geometry(x, p, members, dispatch, source, destination, scratch);
    const auto spans = step_local_source_spans(x, local_wire, rank, scratch);
    auto geometry = step_geometry(x, p, members, grouped, source, destination, spans, scratch);
    auto* columns = scratch.template get<Word>(Index(geometry.column_count));
    each(x, Index(geometry.column_count), [=] VM_PLAN_FN(Index c) {
        columns[c] = outputs.columns[indices[geometry.order[geometry.columns[c].first]]];
    });
    outputs.columns = columns;
    return {geometry, outputs};
}

namespace step_reuse_detail {
struct SpanUsed {
    StepSourceSpan span;
    Word first, count;
    bool found = false;
    VM_PLAN_FN void operator()(const MemberView& view, double coefficient,
                               GpuHomeBlockLocation at) {
        if (found || !view.present || coefficient == 0 || Word(view.transposed) != span.transposed)
            return;
        found = at.block == span.block && at.member >= first && at.member - first < count;
    }
};
VM_PLAN_FN inline bool tile_uses(StepGeometry plan, StepConsumerTile tile, Word span) {
    const auto s = plan.spans[span];
    if (plan.groups[tile.group].pairs < 2 && s.pairs != plan.groups[tile.group].pairs)
        return false;
    const auto& group = plan.groups[tile.group];
    if ((group.source_rank != gpu_home_none && s.rank != group.source_rank) ||
        (group.source_block_hint != gpu_home_none &&
         (s.block != group.source_block_hint || s.transposed != group.source_transpose_hint)))
        return false;
    const auto& block = plan.source.blocks[s.block];
    SpanUsed used{s, tile.span == gpu_home_none ? 0 : tile.source_first,
                  tile.span == gpu_home_none ? block.members : tile.sources};
    for (Word c = tile.first; c < tile.first + tile.count && !used.found; ++c)
        visit_column(plan, c, used);
    return used.found;
}
VM_PLAN_FN inline Word target_capacity(const StepGeometryGroup& g, Word cap) {
    Word result = matrix_batch_capacity(cap, g.input_rows * g.input_cols);
    const Word output = matrix_batch_capacity(cap, g.rows * g.cols),
               stage = matrix_batch_capacity(step_batch_cap, g.rows * g.input_cols);
    result = result < output ? result : output;
    return result < stage ? result : stage;
}
struct CountTiles {
    Word count = 0;
    VM_PLAN_FN void operator()(StepConsumerTile) { ++count; }
};
struct WriteTiles {
    StepConsumerTile* rows;
    Word first;
    VM_PLAN_FN void operator()(StepConsumerTile tile) { rows[first++] = tile; }
};
template <class Visitor>
VM_PLAN_FN void enumerate_tiles(StepGeometry plan, StepCompleteOutputs outputs, Word g, Word cap,
                                Visitor& visitor) {
    const auto& group = plan.groups[g];
    if (group.direct_block != gpu_home_none) {
        visitor({g, group.first, group.count, StepConsumerTile::direct});
        return;
    }
    const Word capacity = target_capacity(group, cap);
    if (!capacity)
        return;
    const bool cached_single =
        !group.operation && gpu_home_pair_family(group.family) && !group.pairs;
    if (!cached_single) {
        for (Word c = group.first; c < group.first + group.count;) {
            const bool reduced = reduced_group(group);
            Word end = c + 1;
            while (end < group.first + group.count && end - c < capacity &&
                   (!reduced || outputs.rows[outputs.columns[c]].round ==
                                    outputs.rows[outputs.columns[end]].round))
                ++end;
            StepConsumerTile tile{g, c, end - c,
                                  reduced ? StepConsumerTile::reduction : StepConsumerTile::local};
            if (reduced)
                tile.slot = outputs.rounds[outputs.rows[outputs.columns[c]].round].slot;
            visitor(tile);
            c = end;
        }
        return;
    }
    for (Word s = plan.span_begin[group.source_slab]; s < plan.span_begin[group.source_slab + 1];
         ++s) {
        const auto span = plan.spans[s];
        if (span.pairs)
            continue;
        if ((group.source_rank != gpu_home_none && span.rank != group.source_rank) ||
            (group.source_block_hint != gpu_home_none &&
             (span.block != group.source_block_hint ||
              span.transposed != group.source_transpose_hint)))
            continue;
        const auto& block = plan.source.blocks[span.block];
        const Word input = block.rows * block.cols;
        const Word source_capacity = matrix_batch_capacity(cap, input);
        if (!source_capacity)
            continue;
        Word batch_begin = 0, batch_end = plan.dispatch.batch_count;
        if (block.owner != group.reader) {
            while (batch_begin < batch_end) {
                const Word mid = batch_begin + (batch_end - batch_begin) / 2;
                const auto stream = plan.dispatch.batches[mid];
                if (stream.reader < group.reader ||
                    (stream.reader == group.reader &&
                     (stream.sender < block.owner ||
                      (stream.sender == block.owner && stream.block < span.block))))
                    batch_begin = mid + 1;
                else
                    batch_end = mid;
            }
            while (batch_end < plan.dispatch.batch_count &&
                   plan.dispatch.batches[batch_end].reader == group.reader &&
                   plan.dispatch.batches[batch_end].block == span.block)
                ++batch_end;
        }
        const Word options = block.owner == group.reader
                                 ? (block.members + source_capacity - 1) / source_capacity
                                 : batch_end - batch_begin;
        for (Word b = 0; b < options; ++b) {
            Word first = b * source_capacity;
            Word count =
                block.members - first < source_capacity ? block.members - first : source_capacity;
            Word batch = gpu_home_none;
            if (block.owner != group.reader) {
                batch = batch_begin + b;
                const auto& stream_batch = plan.dispatch.batches[batch];
                first = (stream_batch.offset - block.offset) / input;
                count = stream_batch.elements / input;
            }
            for (Word c = group.first; c < group.first + group.count; c += capacity) {
                StepConsumerTile tile{g,
                                      c,
                                      group.first + group.count - c < capacity
                                          ? group.first + group.count - c
                                          : capacity,
                                      StepConsumerTile::cached_single,
                                      s,
                                      first,
                                      count,
                                      batch};
                if (tile_uses(plan, tile, s))
                    visitor(tile);
            }
        }
    }
}
} // namespace step_reuse_detail

template <class Execution, class Arena>
StepConsumerTiles step_consumer_tiles(const Execution& execution, StepGeometry plan,
                                      Word batch_elements, StepCompleteOutputs outputs,
                                      Arena& arena) {
    auto* counts = arena.template get<Word>(Index(plan.group_count + 1));
    auto* first = arena.template get<Word>(Index(plan.group_count + 1));
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    execution.zero(counts + plan.group_count, sizeof(Word));
    each(execution, Index(plan.group_count), [=] VM_PLAN_FN(Index g) {
        if (plan.groups[g].direct_block == gpu_home_none &&
            !step_reuse_detail::target_capacity(plan.groups[g], batch_elements))
            atomic_max(error, Word{1});
        step_reuse_detail::CountTiles visitor;
        step_reuse_detail::enumerate_tiles(plan, outputs, Word(g), batch_elements, visitor);
        counts[g] = visitor.count;
    });
    if (execution.read(error))
        throw std::invalid_argument("invalid home step matrix dimensions");
    thrust::exclusive_scan(execution.policy(), counts, counts + plan.group_count + 1, first);
    const Word count = execution.read(first + plan.group_count);
    auto* tiles = arena.template get<StepConsumerTile>(Index(count));
    each(execution, Index(plan.group_count), [=] VM_PLAN_FN(Index g) {
        step_reuse_detail::WriteTiles visitor{tiles, first[g]};
        step_reuse_detail::enumerate_tiles(plan, outputs, Word(g), batch_elements, visitor);
    });
    auto* source_counts = arena.template get<Word>(Index(count + 1));
    auto* source_begin = arena.template get<Word>(Index(count + 1));
    auto* candidate_count = arena.template get<Word>(Index(count + 1));
    auto* candidate_begin = arena.template get<Word>(Index(count + 1));
    execution.zero(candidate_count + count, sizeof(Word));
    execution.zero(source_counts + count, sizeof(Word));
    each(execution, Index(count), [=] VM_PLAN_FN(Index p) {
        const auto tile = tiles[p];
        const auto group = plan.groups[tile.group];
        candidate_count[p] =
            tile.kind == StepConsumerTile::direct
                ? 0
                : (tile.span != gpu_home_none ? 1
                                              : plan.span_begin[group.source_slab + 1] -
                                                    plan.span_begin[group.source_slab]);
    });
    thrust::exclusive_scan(execution.policy(), candidate_count, candidate_count + count + 1,
                           candidate_begin);
    const Word candidates = execution.read(candidate_begin + count);
    auto* used = arena.template get<unsigned char>(Index(candidates));
    // Inspect each tile/span once, in parallel; preserve source order when compacting.
    each(execution, Index(candidates), [=] VM_PLAN_FN(Index i) {
        const Word p = Word(action_detail::owner(candidate_begin, Index(count), Word(i)));
        const auto tile = tiles[p];
        const auto group = plan.groups[tile.group];
        const Word span = tile.span != gpu_home_none
                              ? tile.span
                              : plan.span_begin[group.source_slab] + Word(i) - candidate_begin[p];
        used[i] = step_reuse_detail::tile_uses(plan, tile, span);
        if (used[i] && tile.kind == StepConsumerTile::local &&
            plan.source.blocks[plan.spans[span].block].owner != group.reader)
            atomic_max(error, Word{1});
    });
    if (execution.read(error))
        throw std::invalid_argument("home step pair source is not local to its pair output");
    each(execution, Index(count), [=] VM_PLAN_FN(Index p) {
        Word n = 0;
        for (Word i = candidate_begin[p]; i < candidate_begin[p + 1]; ++i)
            n += used[i] != 0;
        source_counts[p] = n;
    });
    thrust::exclusive_scan(execution.policy(), source_counts, source_counts + count + 1,
                           source_begin);
    const Word sources = execution.read(source_begin + count);
    auto* source_rows = arena.template get<Word>(Index(sources));
    each(execution, Index(count), [=] VM_PLAN_FN(Index p) {
        const auto tile = tiles[p];
        const auto group = plan.groups[tile.group];
        Word at = source_begin[p];
        for (Word i = candidate_begin[p]; i < candidate_begin[p + 1]; ++i)
            if (used[i])
                source_rows[at++] =
                    tile.span != gpu_home_none
                        ? tile.span
                        : plan.span_begin[group.source_slab] + i - candidate_begin[p];
    });
    return {tiles, source_begin, source_rows, count, sources, outputs};
}

} // namespace vibemaquis::plan

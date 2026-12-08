#pragma once
#include "dmrg/plan/gpu_home_aliases.hpp"
#include "dmrg/plan/gpu_home_step_dispatch.hpp"
#include "dmrg/plan/step_schedule.hpp"

namespace vibemaquis::plan {
struct StepGeometryGroupRange {
    Word first = 0, count = 0;
};
struct StepGeometryDispatch : GpuHomeStepDispatch {
    const Word* order = nullptr;
    const StepGeometryGroupRange* groups = nullptr;
    Word group_count = 0;
};
namespace step_geometry_detail {
struct GroupLess {
    gpu_home_step_detail::Geometry shape;
    GpuHomeLayoutView source, destination;
    const GpuHomeStepDispatchRow* rows;
    VM_PLAN_FN int compare(Word a, Word b) const {
        const auto &x = rows[a], &y = rows[b];
        const auto &g = shape.gemms[x.gemm], &h = shape.gemms[y.gemm];
        const auto *p = shape.products + shape.gemm_product[x.gemm] * 16,
                   *q = shape.products + shape.gemm_product[y.gemm] * 16;
        const auto &s = source.member(x.source_slab, x.source_begin),
                   &t = source.member(y.source_slab, y.source_begin);
        const auto &u = destination.member(x.target_slab, x.target_member),
                   &v = destination.member(y.target_slab, y.target_member);
        const Word left[]{x.target_home,
                          p[2],
                          p[3],
                          g.a % p[3],
                          p[4],
                          p[5],
                          g.b,
                          g.m,
                          g.n,
                          x.source_slab,
                          Word(u.identity.family),
                          x.target_slab,
                          x.pairs,
                          Word(s.identity.two_rank),
                          Word(u.identity.two_rank),
                          x.output_column,
                          x.source_block,
                          Word(x.mix_row == gpu_home_none && s.transposed)};
        const Word right[]{y.target_home,
                           q[2],
                           q[3],
                           h.a % q[3],
                           q[4],
                           q[5],
                           h.b,
                           h.m,
                           h.n,
                           y.source_slab,
                           Word(v.identity.family),
                           y.target_slab,
                           y.pairs,
                           Word(t.identity.two_rank),
                           Word(v.identity.two_rank),
                           y.output_column,
                           y.source_block,
                           Word(y.mix_row == gpu_home_none && t.transposed)};
        for (Word i = 0; i < sizeof(left) / sizeof(Word); ++i)
            if (left[i] != right[i])
                return left[i] < right[i] ? -1 : 1;
        return 0;
    }
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        const int order = compare(a, b);
        return order ? order < 0 : a < b;
    }
};
} // namespace step_geometry_detail
template <class Execution, class Arena>
StepGeometryDispatch step_geometry_dispatch(const Execution& x, const StepPlan& p,
                                            GpuHomeStepDispatch dispatch, GpuHomeLayoutView source,
                                            GpuHomeLayoutView destination, Arena& arena) {
    StepGeometryDispatch out;
    static_cast<GpuHomeStepDispatch&>(out) = dispatch;
    auto* round = arena.template get<Word>(p.rounds);
    x.copy(round, p.round_begin.data(), p.rounds * Index(sizeof(Word)));
    const gpu_home_step_detail::Geometry shape{p.in,       p.temporaries,  p.destination,
                                               p.products, p.gemm_product, p.gemm_round,
                                               round,      p.gemm_rows};
    const Word n = out.row_count;
    auto* order = arena.template get<Word>(Index(n));
    thrust::sequence(x.policy(), order, order + n);
    const step_geometry_detail::GroupLess less{shape, source, destination, out.rows};
    thrust::sort(x.policy(), order, order + n, less);
    auto* first = arena.template get<Word>(Index(n + 1));
    const auto end = thrust::copy_if(
        x.policy(), thrust::counting_iterator<Word>(0), thrust::counting_iterator<Word>(n), first,
        [=] VM_PLAN_FN(Word i) { return !i || less.compare(order[i - 1], order[i]) != 0; });
    const Word groups = Word(end - first);
    x.copy(first + groups, &n, sizeof(Word));
    auto* ranges = arena.template get<StepGeometryGroupRange>(Index(groups));
    each(x, Index(groups),
         [=] VM_PLAN_FN(Index g) { ranges[g] = {first[g], first[g + 1] - first[g]}; });
    out.order = order;
    out.groups = ranges;
    out.group_count = groups;
    return out;
}

struct StepSourceSpan {
    Word slab = 0, block = 0, transposed = 0, pairs = 0, rank = 0;
    bool operator==(const StepSourceSpan&) const = default;
};
struct StepGeometryColumn {
    Word group = 0, first = 0, count = 0, source_ordinal = gpu_home_none;
    MemberView target;
    Word target_index = 0;
};
struct StepGeometryGroup {
    Word first = 0, count = 0, source_slab = 0, reader = 0, pairs = 0, family = 0;
    Word pack = 0, pack_ld = 0, first_row = 0, input_rows = 0, input_cols = 0;
    Word operand = 0, rows = 0, cols = 0, output_column = 0;
    Word direct_block = gpu_home_none, transposed = 0;
    double alpha = 1;
    Word operation = 0;
    Word source_rank = gpu_home_none, source_block_hint = gpu_home_none, source_transpose_hint = 0;
    bool operator==(const StepGeometryGroup&) const = default;
};
struct StepLinearGeometry {
    Word kind = 0, source_count = 0;
    GpuHomeShapeView source_shape, destination_shape;
    step_detail::StepInputs input;
    GpuHomeStepConversionMembers conversion;
    GpuHomeStepCompletionMembers completion;
    const Word *source_class = nullptr, *source_member = nullptr, *source_member_base = nullptr;
};
struct StepGeometry {
    GpuHomeStepMembers members;
    StepGeometryDispatch dispatch;
    GpuHomeLayoutView source, destination;
    const StepGeometryGroup* groups = nullptr;
    const StepGeometryColumn* columns = nullptr;
    const Word *order = nullptr, *span_begin = nullptr;
    const StepSourceSpan* spans = nullptr;
    const StepGemm* gemms = nullptr;
    Word group_count = 0, column_count = 0, span_count = 0;
    StepLinearGeometry linear;
    const GpuHomeBlockLocation* source_locations = nullptr;
};
namespace step_geometry_detail {
struct SpanLess {
    VM_PLAN_FN bool operator()(StepSourceSpan a, StepSourceSpan b) const {
        if (a.slab != b.slab)
            return a.slab < b.slab;
        if (a.block != b.block)
            return a.block < b.block;
        return a.transposed < b.transposed;
    }
};
struct SameSpan {
    VM_PLAN_FN bool operator()(StepSourceSpan a, StepSourceSpan b) const {
        const SpanLess less;
        return !less(a, b) && !less(b, a);
    }
};
struct ColumnLess {
    StepGeometryDispatch dispatch;
    GpuHomeLayoutView destination;
    const Word* group;
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        if (group[a] != group[b])
            return group[a] < group[b];
        const auto &x = dispatch.rows[a], &y = dispatch.rows[b];
        const auto &u = destination.member(x.target_slab, x.target_member),
                   &v = destination.member(y.target_slab, y.target_member);
        return u.offset != v.offset ? u.offset < v.offset : a < b;
    }
};
} // namespace step_geometry_detail

struct StepSourceSpans {
    const StepSourceSpan* rows = nullptr;
    const Word* first = nullptr;
    Word count = 0;
    const GpuHomeBlockLocation* locations = nullptr;
};
template <class Execution, class Arena>
StepSourceSpans step_source_spans(const Execution& execution, GpuHomeLayoutView source,
                                  const Word* needed, Arena& arena) {
    auto* span_rows = arena.template get<StepSourceSpan>(Index(source.member_count));
    auto* valid = arena.template get<unsigned char>(Index(source.member_count));
    auto* locations = arena.template get<GpuHomeBlockLocation>(Index(source.member_count));
    each(execution, Index(source.member_count), [=] VM_PLAN_FN(Index i) {
        valid[i] = 0;
        locations[i] = {};
        if (!needed[i])
            return;
        const auto& view = source.members[i];
        const auto at = gpu_home_physical_block(source, view);
        locations[i] = at;
        valid[i] = at.block != gpu_home_none;
        span_rows[i] = {Word(action_detail::owner(source.slab_begin, Index(source.slabs), Word(i))),
                        at.block, Word(view.transposed),
                        Word(gpu_home_pair_family(Word(view.identity.family))),
                        Word(view.identity.two_rank)};
    });
    auto* spans = arena.template get<StepSourceSpan>(Index(source.member_count));
    const auto span_last =
        thrust::copy_if(execution.policy(), span_rows, span_rows + source.member_count, valid,
                        spans, [] VM_PLAN_FN(unsigned char present) { return present != 0; });
    const Word present = Word(span_last - spans);
    thrust::sort(execution.policy(), spans, spans + present, step_geometry_detail::SpanLess{});
    const Word span_count = Word(thrust::unique(execution.policy(), spans, spans + present,
                                                step_geometry_detail::SameSpan{}) -
                                 spans);
    auto* span_begin = arena.template get<Word>(Index(source.slabs + 1));
    execution.zero(span_begin, Index((source.slabs + 1) * sizeof(Word)));
    each(execution, Index(span_count),
         [=] VM_PLAN_FN(Index i) { atomic_add(span_begin + spans[i].slab, Word{1}); });
    thrust::exclusive_scan(execution.policy(), span_begin, span_begin + source.slabs + 1,
                           span_begin);
    return {spans, span_begin, span_count, locations};
}

// Factored column lists: coefficient terms are never expanded over charge sectors or routes.
template <class Execution, class Arena>
StepGeometry step_geometry(const Execution& execution, const StepPlan& step,
                           GpuHomeStepMembers members, StepGeometryDispatch dispatch,
                           GpuHomeLayoutView source, GpuHomeLayoutView destination,
                           StepSourceSpans spans, Arena& arena) {
    const Word n = dispatch.row_count, groups = dispatch.group_count;
    auto* row_group = arena.template get<Word>(Index(n));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index g) {
        const auto& group = dispatch.groups[g];
        for (Word r = group.first; r < group.first + group.count; ++r)
            row_group[dispatch.order[r]] = Word(g);
    });
    auto* order = arena.template get<Word>(Index(n));
    thrust::sequence(execution.policy(), order, order + n);
    thrust::sort(execution.policy(), order, order + n,
                 step_geometry_detail::ColumnLess{dispatch, destination, row_group});
    auto* first = arena.template get<Word>(Index(n + 1));
    const auto last = thrust::copy_if(
        execution.policy(), thrust::counting_iterator<Word>(0), thrust::counting_iterator<Word>(n),
        first, [=] VM_PLAN_FN(Word i) {
            if (!i || row_group[order[i - 1]] != row_group[order[i]])
                return true;
            const auto &a = dispatch.rows[order[i - 1]], &b = dispatch.rows[order[i]];
            return a.target_slab != b.target_slab || a.target_member != b.target_member;
        });
    const Word columns = Word(last - first);
    execution.copy(first + columns, &n, sizeof(Word));
    auto* output = arena.template get<StepGeometryColumn>(Index(columns));
    auto* sizes = arena.template get<Word>(Index(groups + 1));
    auto* group_begin = arena.template get<Word>(Index(groups + 1));
    execution.zero(sizes, Index((groups + 1) * sizeof(Word)));
    each(execution, Index(columns), [=] VM_PLAN_FN(Index c) {
        const auto& row = dispatch.rows[order[first[c]]];
        const Word group = row_group[order[first[c]]];
        auto target = destination.member(row.target_slab, row.target_member);
        target.offset += row.output_column * target.leading_dimension;
        output[c] = {
            group,         first[c], first[c + 1] - first[c],
            gpu_home_none, target,   destination.slab_begin[row.target_slab] + row.target_member};
        atomic_add(sizes + group, Word{1});
    });
    thrust::exclusive_scan(execution.policy(), sizes, sizes + groups + 1, group_begin);
    auto* planned = arena.template get<StepGeometryGroup>(Index(groups));
    const auto* gemms = step.gemm_rows;
    const auto* products = step.products;
    const auto* gemm_product = step.gemm_product;
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto& row = dispatch.rows[order[first[group_begin[i]]]];
        const auto& g = gemms[row.gemm];
        const auto* p = products + gemm_product[row.gemm] * 16;
        const auto family =
            Word(destination.member(row.target_slab, row.target_member).identity.family);
        StepGeometryGroup group{group_begin[i],
                                group_begin[i + 1] - group_begin[i],
                                row.source_slab,
                                row.target_home,
                                row.pairs,
                                family,
                                p[2],
                                p[3],
                                g.a % p[3],
                                p[4],
                                p[5],
                                g.b,
                                g.m,
                                g.n,
                                row.output_column};
        const auto& first_source = source.member(row.source_slab, row.source_begin);
        group.source_rank = Word(first_source.identity.two_rank);
        group.source_block_hint = row.source_block;
        group.source_transpose_hint = Word(first_source.transposed);
        bool direct = row.pairs && gpu_home_pair_family(family);
        Word block = gpu_home_none, transposed = 0;
        double alpha = 1;
        for (Word c = group.first; c < group.first + group.count; ++c) {
            auto& column = output[c];
            const auto& input = dispatch.rows[order[column.first]];
            if (column.count != 1 || input.mix_row != gpu_home_none) {
                direct = false;
                break;
            }
            const auto& view = source.member(input.source_slab, input.source_begin);
            const auto at = gpu_home_physical_block(source, view);
            const double scale = view.scale;
            if (view.owner != group.reader ||
                (c != group.first &&
                 (at.block != block || Word(view.transposed) != transposed || scale != alpha))) {
                direct = false;
                break;
            }
            block = at.block;
            transposed = Word(view.transposed);
            alpha = scale;
            column.source_ordinal = at.member;
        }
        if (direct) {
            group.direct_block = block;
            group.transposed = transposed;
            group.alpha = alpha;
        }
        planned[i] = group;
    });
    execution.sync();
    return {members, dispatch, source,      destination, planned,
            output,  order,    spans.first, spans.rows,  gemms,
            groups,  columns,  spans.count, {},          spans.locations};
}

} // namespace vibemaquis::plan

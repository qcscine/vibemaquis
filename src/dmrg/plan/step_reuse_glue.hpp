#pragma once
#include "dmrg/plan/step_reuse_calls.hpp"
#include <type_traits>
namespace vibemaquis::plan {
struct ReuseClear {
    Word work = 0, depth = 0, elements = 0;
    double* out = nullptr;
};
struct ReuseWeight {
    Word work = 0, depth = 0, unit = 0, span = 0;
    double* out = nullptr;
};
struct ReuseTranspose {
    Word work = 0, depth = 0, unit = 0;
    const double* in = nullptr;
    double* out = nullptr;
    Word elements = 0;
};
struct ReuseScatter {
    Word work = 0, depth = 0, unit = 0, member_stride = 0, column_stride = 0;
    const double* in = nullptr;
    Word elements = 0;
};
struct ReuseGlueGroup {
    Word work = 0, depth = 0, first = 0, count = 0, tiles = 1;
};
template <class Row>
struct ReuseGlueRows {
    const Row* rows = nullptr;
    std::vector<ReuseGlueGroup> groups;
};
namespace reuse_glue_detail {
template <class Row>
struct Before {
    VM_PLAN_FN bool operator()(const Row& a, const Row& b) const {
        return a.work != b.work ? a.work < b.work : a.depth < b.depth;
    }
};
template <class Row>
struct Collect {
    plan::StepGeometry geometry;
    plan::StepEmitBindings bindings;
    Row* output = nullptr;
    Word at = 0;
    VM_PLAN_FN void operator()(const plan::StepPrimitive& c) {
        using P = plan::StepPrimitive;
        if constexpr (std::is_same_v<Row, ReuseClear>) {
            if (c.kind != P::clear)
                return;
            if (output)
                output[at] = {c.chunk, c.depth, c.m,
                              bindings.base[c.c.buffer][c.c.slot] + c.c.offset};
        } else if constexpr (std::is_same_v<Row, ReuseWeight>) {
            if (c.kind != P::weights)
                return;
            if (output)
                output[at] = {c.chunk, c.depth, c.tile, c.a.offset,
                              bindings.base[c.c.buffer][c.c.slot] + c.c.offset};
        } else if constexpr (std::is_same_v<Row, ReuseTranspose>) {
            if (c.kind != P::transpose_add)
                return;
            if (output)
                output[at] = {c.chunk, c.depth, c.tile,
                              bindings.base[c.a.buffer][c.a.slot] + c.a.offset,
                              bindings.base[c.c.buffer][c.c.slot] + c.c.offset};
        } else {
            if (c.kind != P::scatter && c.kind != P::partial_scatter)
                return;
            const auto g = geometry.groups[0];
            (void)g;
            if (output)
                output[at] = {c.chunk, c.depth, c.tile,
                              0,       0,       bindings.base[c.a.buffer][c.a.slot] + c.a.offset};
        }
        ++at;
    }
};
} // namespace reuse_glue_detail
inline constexpr Word reuse_glue_chunk_elements = 4096;
namespace reuse_glue_detail {
struct Counts {
    Word value[4]{};
};
struct Add {
    VM_PLAN_FN Counts operator()(Counts a, Counts b) const {
        for (Word k = 0; k < 4; ++k)
            a.value[k] += b.value[k];
        return a;
    }
};
struct CollectAll {
    Collect<ReuseClear> clear;
    Collect<ReuseWeight> weight;
    Collect<ReuseTranspose> transpose;
    Collect<ReuseScatter> scatter;
    VM_PLAN_FN void operator()(const StepPrimitive& p) {
        clear(p);
        weight(p);
        transpose(p);
        scatter(p);
    }
};
} // namespace reuse_glue_detail
template <class Row, class Execution, class Arena>
ReuseGlueRows<Row> finish_reuse_glue(const Execution& x, StepGeometry geometry,
                                     StepConsumerTiles tiles, Row* rows, Word count,
                                     Arena& scratch) {
    if constexpr (std::is_same_v<Row, ReuseScatter> || std::is_same_v<Row, ReuseTranspose>) {
        each(x, Index(count), [=] VM_PLAN_FN(Index i) {
            auto& r = rows[i];
            const auto tile = tiles.rows[r.unit];
            const auto g = geometry.groups[tile.group];
            if constexpr (std::is_same_v<Row, ReuseScatter>) {
                const bool direct = g.direct_block != gpu_home_none;
                r.member_stride = direct && !g.transposed ? g.rows : g.rows * g.cols;
                r.column_stride = direct && !g.transposed
                                      ? g.rows * geometry.source.blocks[g.direct_block].members
                                      : g.rows;
                r.elements = g.rows * g.cols * tile.count;
            } else
                r.elements = g.input_rows * g.input_cols * tile.count;
        });
    }
    thrust::stable_sort(x.policy(), rows, rows + count, reuse_glue_detail::Before<Row>{});
    auto* heads = scratch.template get<Word>(Index(count + 1));
    const auto end = thrust::copy_if(
        x.policy(), thrust::counting_iterator<Word>(0), thrust::counting_iterator<Word>(count),
        heads, [=] VM_PLAN_FN(Word i) {
            return !i || rows[i].work != rows[i - 1].work || rows[i].depth != rows[i - 1].depth;
        });
    const Word groups = Word(end - heads);
    x.copy(heads + groups, &count, sizeof(Word));
    auto* launch = scratch.template get<ReuseGlueGroup>(Index(groups));
    each(x, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto r = rows[heads[i]];
        Word n = 1;
        if constexpr (!std::is_same_v<Row, ReuseWeight>)
            for (Word q = heads[i]; q < heads[i + 1]; ++q)
                n = n > rows[q].elements ? n : rows[q].elements;
        launch[i] = {r.work, r.depth, heads[i], heads[i + 1] - heads[i],
                     (n + reuse_glue_chunk_elements - 1) / reuse_glue_chunk_elements};
    });
    return {rows, x.read(launch, Index(groups))};
}
struct StepReuseGlue {
    ReuseGlueRows<ReuseClear> clear;
    ReuseGlueRows<ReuseWeight> weight;
    ReuseGlueRows<ReuseTranspose> transpose;
    ReuseGlueRows<ReuseScatter> scatter;
};
template <class Execution, class Arena>
StepReuseGlue step_reuse_glue(const Execution& x, StepGeometry geometry, StepConsumerTiles tiles,
                              StepReuseTables tables, StepEmitBindings bindings, Arena& scratch,
                              Arena& arena) {
    const Word n = tiles.count;
    auto* counts = scratch.template get<reuse_glue_detail::Counts>(Index(n + 1));
    auto* first = scratch.template get<reuse_glue_detail::Counts>(Index(n + 1));
    x.zero(counts + n, sizeof(reuse_glue_detail::Counts));
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        reuse_glue_detail::Counts value;
        if (tables.chunks[p] != gpu_home_none) {
            reuse_glue_detail::CollectAll sink{{geometry, bindings},
                                               {geometry, bindings},
                                               {geometry, bindings},
                                               {geometry, bindings}};
            step_reuse_detail::FinalPrimitives<decltype(sink)> visitor{geometry, tiles, tables,
                                                                       Word(p), sink};
            step_reuse_detail::visit_step_math(geometry, tiles, Word(p), visitor);
            value = {{sink.clear.at, sink.weight.at, sink.transpose.at, sink.scatter.at}};
        }
        counts[p] = value;
    });
    thrust::exclusive_scan(x.policy(), counts, counts + n + 1, first, reuse_glue_detail::Counts{},
                           reuse_glue_detail::Add{});
    const auto totals = x.read(first + n);
    auto* clear = arena.template get<ReuseClear>(Index(totals.value[0]));
    auto* weight = arena.template get<ReuseWeight>(Index(totals.value[1]));
    auto* transpose = arena.template get<ReuseTranspose>(Index(totals.value[2]));
    auto* scatter = arena.template get<ReuseScatter>(Index(totals.value[3]));
    each(x, Index(n), [=] VM_PLAN_FN(Index p) {
        if (tables.chunks[p] == gpu_home_none)
            return;
        reuse_glue_detail::CollectAll sink{{geometry, bindings, clear, first[p].value[0]},
                                           {geometry, bindings, weight, first[p].value[1]},
                                           {geometry, bindings, transpose, first[p].value[2]},
                                           {geometry, bindings, scatter, first[p].value[3]}};
        step_reuse_detail::FinalPrimitives<decltype(sink)> visitor{geometry, tiles, tables, Word(p),
                                                                   sink};
        step_reuse_detail::visit_step_math(geometry, tiles, Word(p), visitor);
    });
    return {finish_reuse_glue(x, geometry, tiles, clear, totals.value[0], scratch),
            finish_reuse_glue(x, geometry, tiles, weight, totals.value[1], scratch),
            finish_reuse_glue(x, geometry, tiles, transpose, totals.value[2], scratch),
            finish_reuse_glue(x, geometry, tiles, scatter, totals.value[3], scratch)};
}
} // namespace vibemaquis::plan

#pragma once
#include "dmrg/plan/step_reuse.hpp"
namespace vibemaquis::plan {
struct StepOperandRef {
    enum Buffer : Word {
        source,
        destination,
        packs,
        operands,
        t,
        z,
        x,
        xt,
        weights,
        cache,
        partial,
        receive
    };
    Word buffer = source, offset = 0, slot = 0;
    VM_PLAN_FN StepOperandRef operator+(Word elements) const {
        return {buffer, offset + elements, slot};
    }
    bool operator==(const StepOperandRef&) const = default;
};
struct StepPrimitive {
    enum Kind : Word { gemm, strided, clear, weights, transpose_add, scatter, partial_scatter };
    Word tile = 0, owner = 0, phase = 0, kind = gemm, stage = 0;
    Word chunk = 0, depth = 0, elements = 0;
    Word m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0, batch = 1;
    Word stride_a = 0, stride_b = 0, stride_c = 0, transpose_b = 0;
    Word alpha = 0, beta = 0;
    StepOperandRef a, b, c;
    bool operator==(const StepPrimitive&) const = default;
};
struct StepWorkRange {
    enum Kind : Word { local, single, reduction };
    Word owner = 0, kind = local, reference = 0, depth = 0, index = 0;
    bool operator==(const StepWorkRange&) const = default;
};
namespace step_reuse_detail {
template <class Visitor>
VM_PLAN_FN void emit(StepPrimitive call, Visitor& visitor) {
    if (call.kind != StepPrimitive::gemm && call.kind != StepPrimitive::strided) {
        visitor(call);
        return;
    }
    const GemmBlocks blocks{call.m, call.n};
    for (Word i = 0; i < blocks.count(); ++i) {
        const auto block = blocks[i];
        auto part = call;
        part.m = block.m;
        part.n = block.n;
        part.a.offset += block.row;
        part.b.offset += call.transpose_b ? block.column : block.column * call.ldb;
        part.c.offset += block.row + block.column * call.ldc;
        visitor(part);
    }
}
template <class Visitor>
VM_PLAN_FN void renormalize(StepGeometryGroup group, Word tile, Word owner, Word phase, Word count,
                            Word slot, Visitor& visitor) {
    StepPrimitive call;
    call.tile = tile;
    call.owner = owner;
    call.phase = phase;
    call.kind = StepPrimitive::strided;
    call.stage = 0;
    call.m = group.rows;
    call.n = group.input_cols;
    call.k = group.input_rows;
    call.lda = group.pack_ld;
    call.ldb = group.input_rows;
    call.ldc = group.rows;
    call.batch = count;
    call.stride_b = group.input_rows * group.input_cols;
    call.stride_c = group.rows * group.input_cols;
    call.alpha = as_word(1.);
    call.beta = as_word(0.);
    call.a = {StepOperandRef::packs, group.pack + group.first_row};
    call.b = {StepOperandRef::x, 0, slot};
    call.c = {StepOperandRef::t};
    emit(call, visitor);
    call.stage = 1;
    call.n = group.cols;
    call.k = group.input_cols;
    call.lda = group.rows;
    call.ldb = group.input_cols;
    call.stride_a = group.rows * group.input_cols;
    call.stride_b = 0;
    call.stride_c = group.rows * group.cols;
    call.a = {StepOperandRef::t};
    call.b = {StepOperandRef::operands, group.operand};
    call.c = {StepOperandRef::z, 0, slot};
    emit(call, visitor);
}
template <class Visitor>
VM_PLAN_FN void visit_step_math(StepGeometry plan, StepConsumerTiles tiles, Word p,
                                Visitor& visitor) {
    const auto tile = tiles.rows[p];
    const auto group = plan.groups[tile.group];
    if (tile.kind != StepConsumerTile::direct && tiles.source_begin[p] == tiles.source_begin[p + 1])
        return;
    const Word slot = 0;
    StepPrimitive call;
    call.tile = p;
    call.owner = group.reader;
    call.alpha = as_word(1.);
    call.beta = as_word(0.);
    if (tile.kind == StepConsumerTile::direct) {
        const auto block = plan.source.blocks[group.direct_block];
        call.kind = group.transposed ? StepPrimitive::strided : StepPrimitive::gemm;
        call.m = group.rows;
        call.n = group.transposed ? group.input_cols : block.members * group.input_cols;
        call.k = group.input_rows;
        call.lda = group.pack_ld;
        call.ldb = group.transposed ? block.column_stride : block.rows;
        call.ldc = group.rows;
        call.batch = group.transposed ? block.members : 1;
        call.stride_b = group.transposed ? block.member_stride : 0;
        call.stride_c = group.transposed ? group.rows * group.input_cols : 0;
        call.transpose_b = group.transposed;
        call.alpha = as_word(group.alpha);
        call.a = {StepOperandRef::packs, group.pack + group.first_row};
        call.b = {StepOperandRef::source, block.offset};
        call.c = {StepOperandRef::t};
        emit(call, visitor);
        for (Word first = tile.first; first < tile.first + tile.count;) {
            Word end = first + 1;
            const auto& column = plan.columns[first];
            while (end < tile.first + tile.count &&
                   plan.columns[end].source_ordinal == column.source_ordinal + end - first &&
                   plan.columns[end].target.offset ==
                       column.target.offset + (end - first) * group.rows)
                ++end;
            call.stage = 1;
            call.alpha = as_word(1.);
            call.beta = as_word(1.);
            call.transpose_b = 0;
            call.m = group.transposed ? group.rows : group.rows * (end - first);
            call.n = group.cols;
            call.k = group.input_cols;
            call.lda = group.transposed ? group.rows : group.rows * block.members;
            call.ldb = group.input_cols;
            call.ldc = column.target.leading_dimension;
            call.batch = group.transposed ? end - first : 1;
            call.stride_a = group.transposed ? group.rows * group.input_cols : 0;
            call.stride_b = 0;
            call.stride_c = group.transposed ? group.rows : 0;
            call.a = {StepOperandRef::t, group.rows * column.source_ordinal *
                                             (group.transposed ? group.input_cols : 1)};
            call.b = {StepOperandRef::operands, group.operand};
            call.c = {StepOperandRef::destination, column.target.offset};
            emit(call, visitor);
            first = end;
        }
        return;
    }
    if (tile.kind == StepConsumerTile::cached_single) {
        const auto span = plan.spans[tile.span];
        const auto block = plan.source.blocks[span.block];
        const Word ns = tile.sources;
        call.kind = StepPrimitive::weights;
        call.a.offset = tile.span;
        call.c = {StepOperandRef::weights};
        emit(call, visitor);
        call.kind = StepPrimitive::strided;
        call.m = group.rows;
        call.n = group.input_cols;
        call.k = group.input_rows;
        call.lda = group.pack_ld;
        call.ldb = block.rows;
        call.ldc = group.rows;
        call.batch = ns;
        call.stride_b = block.rows * block.cols;
        call.stride_c = group.rows * group.input_cols;
        call.transpose_b = span.transposed;
        call.a = {StepOperandRef::packs, group.pack + group.first_row};
        call.b = tile.batch == gpu_home_none
                     ? StepOperandRef{StepOperandRef::source,
                                      block.offset + tile.source_first * block.member_stride}
                     : StepOperandRef{StepOperandRef::cache, 0, 0};
        call.c = {StepOperandRef::t};
        emit(call, visitor);
        call.stage = 1;
        call.n = group.cols;
        call.k = group.input_cols;
        call.lda = group.rows;
        call.ldb = group.input_cols;
        call.stride_a = group.rows * group.input_cols;
        call.stride_b = 0;
        call.stride_c = group.rows * group.cols;
        call.transpose_b = 0;
        call.a = {StepOperandRef::t};
        call.b = {StepOperandRef::operands, group.operand};
        call.c = {StepOperandRef::z};
        emit(call, visitor);
        call.stage = 2;
        call.kind = StepPrimitive::gemm;
        call.transpose_b = 0;
        call.m = group.rows * group.cols;
        call.n = tile.count;
        call.k = ns;
        call.lda = call.m;
        call.ldb = ns;
        call.ldc = call.m;
        call.batch = 1;
        call.stride_a = call.stride_b = call.stride_c = 0;
        call.a = {StepOperandRef::z};
        call.b = {StepOperandRef::weights};
        call.c = {StepOperandRef::x};
        emit(call, visitor);
        call.kind = StepPrimitive::scatter;
        call.a = {StepOperandRef::x};
        call.c = {StepOperandRef::destination};
        emit(call, visitor);
        return;
    }
    for (Word s = tiles.source_begin[p]; s < tiles.source_begin[p + 1]; ++s) {
        const auto span = plan.spans[tiles.sources[s]];
        const auto block = plan.source.blocks[span.block];
        bool first_home = true;
        for (Word earlier = tiles.source_begin[p]; earlier < s; ++earlier)
            first_home &=
                plan.source.blocks[plan.spans[tiles.sources[earlier]].block].owner != block.owner;
        call.owner = block.owner;
        if (first_home) {
            call.kind = StepPrimitive::clear;
            call.m = group.input_rows * group.input_cols * tile.count;
            call.c = {StepOperandRef::x, 0, slot};
            emit(call, visitor);
        }
        call.kind = StepPrimitive::weights;
        call.a.offset = tiles.sources[s];
        call.c = {StepOperandRef::weights};
        emit(call, visitor);
        call.stage = 2;
        call.kind =
            block.member_stride == block.rows ? StepPrimitive::strided : StepPrimitive::gemm;
        call.m = call.kind == StepPrimitive::strided ? block.rows : block.rows * block.cols;
        call.n = tile.count;
        call.k = block.members;
        call.lda = call.m;
        call.ldb = block.members;
        call.ldc = block.rows * block.cols;
        call.batch = call.kind == StepPrimitive::strided ? block.cols : 1;
        call.stride_a = call.kind == StepPrimitive::strided ? block.column_stride : 0;
        call.stride_b = 0;
        call.stride_c = call.kind == StepPrimitive::strided ? block.rows : 0;
        call.transpose_b = 0;
        call.beta = as_word(span.transposed ? 0. : 1.);
        call.a = {StepOperandRef::source, block.offset};
        call.b = {StepOperandRef::weights};
        call.c = {span.transposed ? StepOperandRef::xt : StepOperandRef::x, 0,
                  span.transposed ? 0 : slot};
        emit(call, visitor);
        if (span.transposed) {
            call.kind = StepPrimitive::transpose_add;
            call.a = {StepOperandRef::xt};
            call.c = {StepOperandRef::x, 0, slot};
            emit(call, visitor);
        }
    }
    for (Word s = tiles.source_begin[p]; s < tiles.source_begin[p + 1]; ++s) {
        const Word owner = plan.source.blocks[plan.spans[tiles.sources[s]].block].owner;
        bool first_home = true;
        for (Word earlier = tiles.source_begin[p]; earlier < s; ++earlier)
            first_home &=
                plan.source.blocks[plan.spans[tiles.sources[earlier]].block].owner != owner;
        if (!first_home)
            continue;
        if (!group.operation)
            renormalize(group, p, owner, 0, tile.count, 0, visitor);
        call.owner = owner;
        call.phase = 0;
        call.kind = tile.kind == StepConsumerTile::reduction ? StepPrimitive::partial_scatter
                                                             : StepPrimitive::scatter;
        call.a = {group.operation ? StepOperandRef::x : StepOperandRef::z};
        call.c = tile.kind == StepConsumerTile::reduction
                     ? StepOperandRef{StepOperandRef::partial, 0, tile.slot}
                     : StepOperandRef{StepOperandRef::destination};
        emit(call, visitor);
    }
}
} // namespace step_reuse_detail

namespace step_reuse_detail {
VM_PLAN_FN inline Word private_buffer(Word buffer) {
    return buffer >= StepOperandRef::t && buffer <= StepOperandRef::weights
               ? buffer - StepOperandRef::t
               : gpu_home_none;
}
struct CallExtents {
    Word values[3];
    VM_PLAN_FN Word operator[](Word i) const { return values[i]; }
};
VM_PLAN_FN inline CallExtents call_extents(StepGeometry plan, StepConsumerTiles tiles,
                                           StepPrimitive call) {
    const auto tile = tiles.rows[call.tile];
    const auto group = plan.groups[tile.group];
    Word a = 0, b = 0, c = 0;
    if (call.kind == StepPrimitive::gemm || call.kind == StepPrimitive::strided) {
        a = (call.k - 1) * call.lda + call.m + (call.batch - 1) * call.stride_a;
        b = (call.transpose_b ? (call.k - 1) * call.ldb + call.n
                              : (call.n - 1) * call.ldb + call.k) +
            (call.batch - 1) * call.stride_b;
        c = (call.n - 1) * call.ldc + call.m + (call.batch - 1) * call.stride_c;
    } else if (call.kind == StepPrimitive::clear)
        c = call.m;
    else if (call.kind == StepPrimitive::weights) {
        const auto span = plan.spans[call.a.offset];
        c = (tile.span == gpu_home_none ? plan.source.blocks[span.block].members : tile.sources) *
            tile.count;
    } else if (call.kind == StepPrimitive::transpose_add)
        a = c = group.input_rows * group.input_cols * tile.count;
    else if (call.kind == StepPrimitive::scatter || call.kind == StepPrimitive::partial_scatter)
        a = group.rows * group.cols * tile.count;
    return {a, b, c};
}
struct WorkKey {
    Word kind, reference;
};
VM_PLAN_FN inline WorkKey work_key(StepConsumerTiles tiles, Word p) {
    const auto tile = tiles.rows[p];
    if (tile.kind == StepConsumerTile::cached_single && tile.batch != gpu_home_none)
        return {StepWorkRange::single, tile.batch};
    if (tile.kind == StepConsumerTile::reduction)
        return {StepWorkRange::reduction,
                tiles.outputs.rows[tiles.outputs.columns[tile.first]].round};
    return {StepWorkRange::local, 0};
}
VM_PLAN_FN inline Word work_frame(StepConsumerTiles tiles, StepOutputSchedule outputs,
                                  StepWorkRange work) {
    return work.kind == StepWorkRange::reduction
               ? outputs.round[tiles.outputs.rounds[work.reference].first]
               : gpu_home_none;
}
struct TransformKey {
    Word values[13]{};
};
VM_PLAN_FN inline TransformKey transform_key(StepGeometry plan, StepConsumerTile tile, Word p) {
    const auto g = plan.groups[tile.group];
    if (tile.kind == StepConsumerTile::direct)
        return {{gpu_home_none - 1, g.reader, g.pack, g.pack_ld, g.first_row, g.input_rows,
                 g.input_cols, g.rows, g.direct_block, g.transposed, as_word(g.alpha)}};
    if (tile.kind != StepConsumerTile::cached_single)
        return {{gpu_home_none, p}};
    return {{g.reader, g.pack, g.pack_ld, g.first_row, g.input_rows, g.input_cols, g.operand,
             g.rows, g.cols, tile.span, tile.source_first, tile.sources, tile.batch}};
}
VM_PLAN_FN inline int compare_transform(TransformKey a, TransformKey b) {
    for (Word i = 0; i < 13; ++i)
        if (a.values[i] != b.values[i])
            return a.values[i] < b.values[i] ? -1 : 1;
    return 0;
}
} // namespace step_reuse_detail
} // namespace vibemaquis::plan

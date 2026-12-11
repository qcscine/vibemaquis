#pragma once
#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/gpu_home_action_layout.hpp"
#include "dmrg/plan/gpu_home_action_order.hpp"

namespace vibemaquis::plan {
// Canonical flags express the requested transform against the stored matrix; flat flags
// preserve the leading dimension of a valid member/input reshape.
struct GpuHomeOperand {
    unsigned side = 0;
    Word slab = 0, member = 0, column = 0;
    bool present = false;
};
struct GpuHomeGemm {
    CallKey key{};
    const double *a = nullptr, *b = nullptr;
    double* c = nullptr;
    Word slabs[2] = {gpu_home_none, gpu_home_none};
    bool canonical_a = false, canonical_b = false, flat_a = false, flat_b = false;
};
VM_PLAN_FN inline GpuHomeOperand gpu_home_operand(const NativeActionView& native,
                                                  const ActionArenas& at, const double* pointer,
                                                  Word* error = nullptr) {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    for (unsigned side = 0; side < 2; ++side) {
        const auto base = reinterpret_cast<std::uintptr_t>(at[2 + side]);
        const auto& table = native.action.slabs[side];
        if (!table.count || address < base)
            continue;
        const auto last = table.rows + (table.count - 1) * 6;
        const Word end = last[5] + last[2] * last[3] * last[4];
        if (address >= base + end * sizeof(double))
            continue;
        const Word offset = (address - base) / sizeof(double);
        const Index q = action_detail::owner(table.rows + 5, table.count, offset, 6);
        const auto s = table.rows + q * 6;
        const Word local = offset - s[5];
        if (local % s[2]) {
            if (error)
                atomic_max(error, Word{1});
            return {};
        }
        return {side, Word(q), (local / s[2]) % s[4], local / (s[2] * s[4]), true};
    }
    return {};
}
VM_PLAN_FN inline GpuHomeOperand gpu_home_operand_at(const NativeActionView& native,
                                                     const ActionArenas& at, const double* pointer,
                                                     Word code, Word* error = nullptr) {
    if (code == gpu_home_none)
        return {};
    const Word side = code >> 63, slab = code & (gpu_home_none >> 1);
    const auto* shape = native.action.slabs[side].rows + slab * 6;
    const Word address = reinterpret_cast<std::uintptr_t>(pointer),
               base = reinterpret_cast<std::uintptr_t>(at[2 + side]) + shape[5] * sizeof(double);
    const Word local = (address - base) / sizeof(double);
    if (address < base || (address - base) % sizeof(double) || local % shape[2] ||
        local >= shape[2] * shape[3] * shape[4]) {
        if (error)
            atomic_max(error, Word{1});
        return {};
    }
    return {unsigned(side), slab, (local / shape[2]) % shape[4], local / (shape[2] * shape[4]),
            true};
}
struct GpuHomeCallBlock {
    GpuHomeGemm call;
    Word count = 0, tiles = 1, a_step = 0, b_step = 0, c_step = 0, a_tile = 0, b_tile = 0,
         c_tile = 0;
    unsigned projection = 0; // 1: canonical A per member; 2: canonical B per member.
};
struct GpuHomeActionCalls {
    const GpuHomeCallBlock* blocks = nullptr;
    const Word* first = nullptr;
    const Index* row_of = nullptr;
    Index rows = 0, count = 0;
    VM_PLAN_FN GpuHomeGemm at(Index i, const NativeActionView& native, const ActionArenas& arenas,
                              Word* error = nullptr) const {
        const Index row = row_of[i];
        const auto& block = blocks[row];
        const Word local = Word(i) - first[row], outer = local / block.tiles,
                   tile = local % block.tiles;
        auto call = block.call;
        call.a += outer * block.a_step + tile * block.a_tile;
        call.b += outer * block.b_step + tile * block.b_tile;
        call.c += outer * block.c_step + tile * block.c_tile;
        if (block.projection) {
            const bool first = block.projection == 1;
            const auto operand = gpu_home_operand_at(native, arenas, first ? call.a : call.b,
                                                     call.slabs[first ? 0 : 1], error);
            const auto view = native.layout[operand.side].member(operand.slab, operand.member);
            if (block.projection == 1)
                call.key.w[2] = Word(!view.transposed);
            else {
                call.key.w[10] = Word(view.transposed);
                call.key.w[8] = view.leading_dimension;
            }
        }
        return call;
    }
};
VM_PLAN_FN inline GpuHomeCallBlock gpu_home_decode_block(GpuHomeCallBlock block,
                                                         const NativeActionView& native,
                                                         const ActionArenas& at,
                                                         Word* error = nullptr) {
    for (unsigned i = 0; i < 2; ++i) {
        const auto operand = gpu_home_operand(native, at, i ? block.call.b : block.call.a, error);
        block.call.slabs[i] =
            operand.present ? (Word(operand.side) << 63) | operand.slab : gpu_home_none;
    }
    return block;
}
namespace gpu_home_action_call_detail {
struct Rows {
    const Word* gemms[4];
    Index base[5] = {};
};
VM_PLAN_FN inline GpuHomeCallBlock block(const NativeActionView& native, const ActionArenas& at,
                                         const Word* g, Word chunk, Word phase, Word* error) {
    GpuHomeCallBlock out;
    if (!action_detail::singles(g))
        return out;
    auto& call = out.call;
    call.key = {{chunk, phase, g[0], g[4], g[1], g[2], g[3], g[7], g[11], g[15], 0, as_word(1.0)}};
    call.a = at[g[5]] + g[6];
    call.b = at[g[9]] + g[10];
    call.c = at[g[13]] + g[14];
    const auto operand = gpu_home_operand(native, at, call.b, error);
    const unsigned kind = operand.present ? native.kind[operand.side][operand.slab] : 0;
    if (phase == 1 && (kind == 2 || kind == 4)) {
        const auto dims = action_detail::slab_dims(native.action, operand.side, operand.slab);
        const Word cols = dims.cols, length = g[2] / cols;
        const auto first = native.layout[operand.side].member(operand.slab, operand.member);
        // Remote caches hold individual matrices, not a contiguous multi-member stack.
        const Word reader = native.parts.count ? native.parts.parts[8] : gpu_home_none;
        bool consecutive = first.present && (length == 1 || first.owner == reader);
        for (Word m = 1; m < length; ++m) {
            const auto v = native.layout[operand.side].member(operand.slab, operand.member + m);
            consecutive = consecutive && v.present && v.owner == first.owner &&
                          v.offset == first.offset + m * first.rows &&
                          v.leading_dimension == first.leading_dimension &&
                          v.transposed == first.transposed && v.scale == first.scale;
        }
        const auto* source = call.b;
        if (consecutive && kind == 2 && first.transposed) {
            call.key = {{chunk, 1, 0, g[4], cols * length, g[1], g[3], first.leading_dimension,
                         g[7], cols * length, Word(!g[0]), as_word(1.0)}};
            call.a = source;
            call.b = at[g[5]] + g[6];
            call.canonical_a = true;
            out.count = 1;
            return out;
        }
        const bool compact = first.leading_dimension == dims.rows * length;
        if (consecutive && kind == 4 && !first.transposed && (compact || cols < length)) {
            call.key = {{chunk, 1, g[0], g[4], g[1], compact ? length * cols : length, g[3], g[7],
                         dims.rows, g[1], 0, as_word(1.0)}};
            call.canonical_b = call.flat_b = true;
            out.count = compact ? 1 : cols;
            out.b_step = dims.rows * dims.members;
            out.c_step = g[1] * length;
            return out;
        }
        out.count = length;
        if (kind == 2) {
            call.key = {{chunk, 1, Word(!first.transposed), g[4], cols, g[1], g[3], cols, g[7],
                         cols * length, Word(!g[0]), as_word(1.0)}};
            call.a = source;
            call.b = at[g[5]] + g[6];
            call.canonical_a = true;
            out.a_step = dims.rows;
            out.c_step = cols;
            out.projection = 1;
        } else {
            call.key = {{chunk, 1, g[0], g[4], g[1], cols, g[3], g[7], first.leading_dimension,
                         g[1] * length, Word(first.transposed), as_word(1.0)}};
            call.canonical_b = true;
            out.b_step = dims.rows;
            out.c_step = g[1];
            out.projection = 2;
        }
        return out;
    }
    out.count = action_detail::singles(g);
    if (!g[18]) {
        out.a_step = g[8];
        out.b_step = g[12];
        out.c_step = g[16];
    } else if (action_detail::by_column(g)) {
        call.key.w[5] /= g[18];
        call.key.w[8] = g[19];
        call.key.w[9] *= g[18];
        out.b_step = g[11];
        out.c_step = g[15];
    } else {
        call.key.w[5] = g[18];
        out.b_step = g[19];
        out.c_step = g[18] * g[15];
    }
    const auto a = gpu_home_operand(native, at, call.a, error),
               b = gpu_home_operand(native, at, call.b, error);
    if (phase == 2 && a.present && native.kind[a.side][a.slab] == 3) {
        const Word m = native.tile_rows[a.side][a.slab];
        if (!m || a.member || call.key.w[5] % m) {
            atomic_max(error, Word{2});
            return {};
        }
        out.tiles = call.key.w[5] / m;
        out.count *= out.tiles;
        out.b_tile = m * call.key.w[6];
        out.c_tile = m * call.key.w[4];
        call.key.w[2] = 0;
        call.key.w[10] = 1;
        call.key.w[5] = m;
        call.key.w[7] = call.key.w[4];
        call.key.w[8] = m;
        call.canonical_a = true;
    } else if (phase == 2 && b.present && native.kind[b.side][b.slab] == 3) {
        if (b.member) {
            atomic_max(error, Word{2});
            return {};
        }
        call.key.w[2] = 0;
        call.key.w[10] = 1;
        call.key.w[7] = call.key.w[4];
        call.key.w[8] = call.key.w[5];
        call.canonical_b = true;
    }
    return out;
}
} // namespace gpu_home_action_call_detail

// Keep batched rows compact through dependency planning; expand only the bound pointer tables.
template <class Execution, class Arena>
GpuHomeActionCalls gpu_home_action_calls(const Execution& execution, const NativeActionView& native,
                                         const ActionShare& share, const ActionArenas& at,
                                         Arena& arena) {
    gpu_home_action_call_detail::Rows rows;
    for (unsigned p = 0; p < 4; ++p) {
        rows.gemms[p] = share.gemms[p];
        rows.base[p + 1] = rows.base[p] + share.gemm_count[p];
    }
    const Index size = rows.base[4];
    if (!size)
        return {};
    const Index chunks = share.chunks;
    auto* chunk_rows = arena.template get<Index>(3 * (chunks + 1));
    for (unsigned p = 0; p < 3; ++p)
        execution.copy(chunk_rows + p * (chunks + 1), share.chunk_first[p].data(),
                       (chunks + 1) * Index(sizeof(Index)));
    auto* blocks = arena.template get<GpuHomeCallBlock>(size);
    auto* counts = arena.template get<Word>(size + 1);
    auto* first = arena.template get<Word>(size + 1);
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    execution.zero(counts + size, sizeof(Word));
    each(execution, size, [=] VM_PLAN_FN(Index i) {
        const unsigned phase = i < rows.base[1]   ? 0
                               : i < rows.base[2] ? 1
                               : i < rows.base[3] ? 2
                                                  : 3;
        const Index row = i - rows.base[phase];
        const Word chunk =
            phase ? Word(action_detail::owner(chunk_rows + (phase - 1) * (chunks + 1), chunks, row))
                  : 0;
        blocks[i] = gpu_home_decode_block(
            gpu_home_action_call_detail::block(native, at,
                                               rows.gemms[phase] + row * action_detail::gemm_words,
                                               chunk, phase, error),
            native, at, error);
        counts[i] = blocks[i].count;
    });
    thrust::exclusive_scan(execution.policy(), counts, counts + size + 1, first);
    auto* summary = arena.template get<Word>(2);
    each(execution, 1, [=] VM_PLAN_FN(Index) {
        summary[0] = first[size];
        summary[1] = *error;
    });
    const auto dimensions = execution.read(summary, 2);
    if (dimensions[1])
        throw std::logic_error("invalid home projection geometry");
    const Index count = Index(dimensions[0]);
    auto* row_of = arena.template get<Index>(count);
    each(execution, size, [=] VM_PLAN_FN(Index i) {
        for (Word j = first[i]; j < first[i + 1]; ++j)
            row_of[j] = i;
    });
    return {blocks, first, row_of, size, count};
}

extern template GpuHomeActionCalls gpu_home_action_calls(const HostExecution&,
                                                         const NativeActionView&,
                                                         const ActionShare&, const ActionArenas&,
                                                         HostArena&);

} // namespace vibemaquis::plan

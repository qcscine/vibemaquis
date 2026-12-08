#pragma once

#include "dmrg/plan/calls.hpp"
#include "dmrg/plan/step_share.hpp"

#include <cuda/functional>
#include <cuda/std/functional>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <algorithm>
#include <array>
#include <numeric>
#include <utility>
#include <vector>

// A step share's GEMMs listed for batched calls, destination round by round. A round's stage 1
// covers, per product, only the pack rows its GEMMs read (the union of their row slices: a piece),
// in row blocks of at most max_gemm_extent rows;
// pieces fall into batches by their scratch prefix within the round. Stage 1 T = P S is one GEMM
// per (piece, slab column) (stage 0); a folded product's is S' = P S over its item's sources
// (stage 0), then T = S' W (stage 1). Stage 2 D += T B is one per GEMM into the round's partial,
// in waves (a GEMM's rank among the GEMMs of its shape writing its block, so no batched call
// writes a block twice). Stages 0 and 1 write, stage 2 accumulates. Everything is listed where the
// execution runs; the host reads the call table (round, batch, stage, wave, shape) once.
namespace vibemaquis::plan {

// The calls, keyed (round, batch, stage, wave, m, n, k, lda, ldb, ldc).
inline constexpr Word step_accumulate = 2U; // the stage of D += T B
inline constexpr Word step_open = 3U;       // identity bra: D += alpha P S directly
struct StepCalls : Calls {
    Index batches = 0, stage1_calls = 0, stage2_calls = 0, waves = 0, entries = 0;
    double stage1_flops = 0.0;
    Word scratch_elements = 0U;
};

// A dense entry's strided calls: row/target blocks with unchanged leading dimensions/strides.
template <class F>
void list_dense_gemms(const Word* dense, F call) {
    const GemmBlocks blocks{dense[2], dense[6]};
    for (Word q = 0; q < blocks.count(); ++q) {
        const auto b = blocks[q];
        std::array<Word, step_detail::dense_words> d;
        std::copy_n(dense, d.size(), d.begin());
        d[0] += b.row + b.column * d[10];
        d[1] += b.row;
        d[7] += b.column * d[5];
        d[2] = b.m;
        d[6] = b.n;
        call(d.data());
    }
}

namespace call_detail {
struct SliceBefore { // GEMMs by (round, product, first pack row)
    const Word *round, *product, *row;
    VM_PLAN_FN bool operator()(Index x, Index y) const {
        if (round[x] != round[y])
            return round[x] < round[y];
        if (product[x] != product[y])
            return product[x] < product[y];
        return row[x] < row[y];
    }
};
// Stage-2 writers of a block within a batch: (round, batch, m, n, k, lda, ldc, c).
struct ShapeBlock {
    const CallKey* keys;
    const Word* c;
    VM_PLAN_FN bool same(Index x, Index y) const {
        constexpr Index fields[7] = {0, 1, 4, 5, 6, 7, 9};
        for (const Index i : fields)
            if (keys[x].w[i] != keys[y].w[i])
                return false;
        return c[x] == c[y];
    }
    VM_PLAN_FN bool operator()(Index x, Index y) const {
        constexpr Index fields[7] = {0, 1, 4, 5, 6, 7, 9};
        for (const Index i : fields)
            if (keys[x].w[i] != keys[y].w[i])
                return keys[x].w[i] < keys[y].w[i];
        return c[x] < c[y];
    }
};

template <class Execution, class Arena>
void assign_waves(const Execution& execution, CallKey* keys, const Word* written, Index first,
                  Index count, Arena& arena) {
    const auto policy = execution.policy();
    Index* by_block = arena.template get<Index>(count);
    Word* head = arena.template get<Word>(count);
    thrust::sequence(policy, by_block, by_block + count, first);
    const ShapeBlock shape_block{keys, written};
    thrust::stable_sort(policy, by_block, by_block + count, shape_block);
    each(execution, count, [=] VM_PLAN_FN(Index j) {
        head[j] =
            j == 0 || !shape_block.same(by_block[j], by_block[j - 1]) ? static_cast<Word>(j) : 0U;
    });
    thrust::inclusive_scan(policy, head, head + count, head, cuda::maximum<Word>());
    each(execution, count,
         [=] VM_PLAN_FN(Index j) { keys[by_block[j]].w[3] = static_cast<Word>(j) - head[j]; });
}
} // namespace call_detail

// Lists `share`'s calls over the given buffers (`partial` holds one round; without it the listing
// only sizes the calls), with a scratch budget of `budget` elements per batch.
template <class Execution, class Arena>
StepCalls step_calls(const Execution& execution, const StepShare& share, const double* packs,
                     const double* operands, const double* source, const double* temporaries,
                     double* partial, Word budget, Arena& arena) {
    using namespace call_detail;
    using step_detail::product_words;
    const auto policy = execution.policy();
    StepCalls out;
    const Index gemms = share.gemms_count;
    if (gemms == 0)
        return out;
    const Word* products = share.products;
    const StepGemm* rows = share.gemms;
    const Word* gemm_product = share.gemm_product;
    const Word* gemm_round = share.gemm_round;
    if (share.identity_bra) {
        // No bra product or T scratch: the usual batch key groups equal scalar weights instead.
        auto* keys = arena.template get<CallKey>(gemms);
        auto* written = arena.template get<Word>(gemms);
        auto** a = arena.template get<const double*>(gemms);
        auto** b = arena.template get<const double*>(gemms);
        auto** c = arena.template get<double*>(gemms);
        each(execution, gemms, [=] VM_PLAN_FN(Index j) {
            const auto& g = rows[j];
            const auto* p = products + gemm_product[j] * product_words;
            keys[j] =
                CallKey{{gemm_round[j], g.alpha, step_open, 0U, g.m, g.n, g.k, p[3], p[11], g.ldc}};
            written[j] = g.c;
            a[j] = packs + p[2] + g.a;
            b[j] = (p[0] != 0U ? temporaries : source) + p[1] + g.b;
            c[j] = partial + g.c;
        });
        assign_waves(execution, keys, written, 0, gemms, arena);
        list_calls(execution, keys, a, b, c, gemms, out, arena, false);
        out.entries = gemms;
        out.stage1_calls = static_cast<Index>(out.keys.size());
        for (std::size_t r = 0; r < out.keys.size(); ++r) {
            const auto* k = out.keys[r].w;
            out.stage1_flops += flops_per_multiply_add * double(k[4]) * double(k[5]) *
                                double(k[6]) * double(out.count[r]);
        }
        return out;
    }
    // 1. Pieces: per (round, product) the unions of its GEMMs' pack row slices [a mod pack rows, +
    // m).
    Index* order = arena.template get<Index>(gemms);
    Word* row = arena.template get<Word>(gemms);
    Word* segment = arena.template get<Word>(gemms);
    Word* end = arena.template get<Word>(gemms);
    Word* reach = arena.template get<Word>(gemms);
    each(execution, gemms, [=] VM_PLAN_FN(Index i) {
        row[i] = rows[i].a % products[gemm_product[i] * product_words + 3];
    });
    thrust::sequence(policy, order, order + gemms);
    thrust::sort(policy, order, order + gemms, SliceBefore{gemm_round, gemm_product, row});
    each(execution, gemms, [=] VM_PLAN_FN(Index j) {
        segment[j] = gemm_round[order[j]] << 40U | gemm_product[order[j]];
        end[j] = row[order[j]] + rows[order[j]].m;
    });
    thrust::inclusive_scan_by_key(policy, segment, segment + gemms, end, reach,
                                  cuda::std::equal_to<Word>(), cuda::maximum<Word>());
    Word* piece = arena.template get<Word>(gemms);
    each(execution, gemms, [=] VM_PLAN_FN(Index j) {
        piece[j] =
            j == 0 || segment[j] != segment[j - 1] || row[order[j]] >= reach[j - 1] ? 1U : 0U;
    });
    thrust::inclusive_scan(policy, piece, piece + gemms, piece);
    const auto pieces = static_cast<Index>(execution.read(piece + gemms - 1)); // ids from 1
    Word* piece_product = arena.template get<Word>(pieces);
    Word* piece_round = arena.template get<Word>(pieces);
    Word* row_begin = arena.template get<Word>(pieces);
    Word* row_end = arena.template get<Word>(pieces);
    execution.zero(row_end, pieces * static_cast<Index>(sizeof(Word)));
    each(execution, gemms, [=] VM_PLAN_FN(Index j) {
        const Word q = piece[j] - 1U;
        if (j == 0 || piece[j - 1] != piece[j]) {
            piece_product[q] = gemm_product[order[j]];
            piece_round[q] = gemm_round[order[j]];
            row_begin[q] = row[order[j]];
        }
        atomic_max(row_end + q, end[j]);
    });
    // 2. Batches within each round by scratch prefix (batch = prefix / budget); scratch as far as a
    // batch reaches.
    Word* size = arena.template get<Word>(pieces);
    Word* at = arena.template get<Word>(pieces);
    Word* batch = arena.template get<Word>(pieces);
    Word* reach_end = arena.template get<Word>(pieces);
    each(execution, pieces, [=] VM_PLAN_FN(Index q) {
        const Word* x = products + piece_product[q] * product_words;
        size[q] = (row_end[q] - row_begin[q]) * (x[8] + x[12]) * x[5]; // T, and S' when folded
    });
    thrust::exclusive_scan_by_key(policy, piece_round, piece_round + pieces, size, at);
    const Word per_batch = std::max<Word>(budget, 1U);
    each(execution, pieces, [=] VM_PLAN_FN(Index q) {
        batch[q] = at[q] / per_batch;
        at[q] -= batch[q] * per_batch;
        reach_end[q] = at[q] + size[q];
    });
    out.scratch_elements =
        thrust::reduce(policy, reach_end, reach_end + pieces, Word{0}, cuda::maximum<Word>());
    double* scratch = partial != nullptr
                          ? arena.template get<double>(static_cast<Index>(out.scratch_elements))
                          : nullptr;
    // 3. Stage 1 per (piece, column, row block): one GEMM, two when folded.
    constexpr Word block_rows = max_gemm_extent;
    Word* columns = arena.template get<Word>(pieces + 1);
    Word* column_base = arena.template get<Word>(pieces + 1);
    execution.zero(columns + pieces, sizeof(Word));
    each(execution, pieces, [=] VM_PLAN_FN(Index q) {
        const Word* x = products + piece_product[q] * product_words;
        const Word blocks = (row_end[q] - row_begin[q] + block_rows - 1U) / block_rows;
        columns[q] = x[4] != 0U && x[8] != 0U ? x[5] * (x[12] != 0U ? 2U : 1U) * blocks : 0U;
    });
    thrust::exclusive_scan(policy, columns, columns + pieces + 1, column_base);
    const auto stage1 = static_cast<Index>(execution.read(column_base + pieces));
    const Index entries = stage1 + gemms;
    auto* keys = arena.template get<CallKey>(entries);
    Word* written = arena.template get<Word>(entries);
    auto** a = reinterpret_cast<const double**>(arena.template get<Word>(entries));
    auto** b = reinterpret_cast<const double**>(arena.template get<Word>(entries));
    auto** c = reinterpret_cast<double**>(arena.template get<Word>(entries));
    const double* weights = share.weights;
    each(execution, pieces, [=] VM_PLAN_FN(Index q) {
        const Word* x = products + piece_product[q] * product_words;
        const Word m = row_end[q] - row_begin[q];
        const Word blocks = (m + block_rows - 1U) / block_rows;
        if (column_base[q + 1] == column_base[q])
            return; // no stage 1
        // Row block r of a column: rows [r * block_rows, + rows) of A and C, same leading dims.
        if (x[12] == 0U) {
            for (Word j = 0; j < x[5]; ++j)
                for (Word r = 0; r < blocks; ++r) {
                    const Word e = column_base[q] + j * blocks + r, top = r * block_rows;
                    const Word rows_r = m - top < block_rows ? m - top : block_rows;
                    keys[e] = CallKey{
                        {piece_round[q], batch[q], 0U, 0U, rows_r, x[8], x[4], x[3], x[10], m}};
                    a[e] = packs + x[2] + row_begin[q] + top;
                    b[e] = (x[0] != 0U ? temporaries : source) + x[1] + x[11] * j;
                    c[e] = scratch + at[q] + m * x[8] * j + top;
                }
            return;
        }
        const Word u = x[12];
        double* folded = scratch + at[q] + m * x[8] * x[5]; // S' (m x u per column) after T
        for (Word j = 0; j < x[5]; ++j)
            for (Word r = 0; r < blocks; ++r) {
                const Word e = column_base[q] + 2U * (j * blocks + r), top = r * block_rows;
                const Word rows_r = m - top < block_rows ? m - top : block_rows;
                keys[e] =
                    CallKey{{piece_round[q], batch[q], 0U, 0U, rows_r, u, x[4], x[3], x[10], m}};
                a[e] = packs + x[2] + row_begin[q] + top;
                b[e] = source + x[1] + x[11] * j;
                c[e] = folded + m * u * j + top;
                keys[e + 1] = CallKey{{piece_round[q], batch[q], 1U, 0U, rows_r, x[8], u, m, u, m}};
                a[e + 1] = folded + m * u * j + top;
                b[e + 1] = weights + x[13];
                c[e + 1] = scratch + at[q] + m * x[8] * j + top;
            }
    });
    // 4. Stage 2 per GEMM (sorted order j) from its piece.
    each(execution, gemms, [=] VM_PLAN_FN(Index j) {
        const StepGemm& g = rows[order[j]];
        const Word q = piece[j] - 1U, m = row_end[q] - row_begin[q];
        const Word pack_rows = products[piece_product[q] * product_words + 3];
        const Word member = (g.a - row[order[j]]) / pack_rows;
        keys[stage1 + j] =
            CallKey{{piece_round[q], batch[q], step_accumulate, 0U, g.m, g.n, g.k,
                     m * products[piece_product[q] * product_words + 8], g.k, g.ldc}};
        written[stage1 + j] = g.c;
        a[stage1 + j] = scratch + at[q] + (row[order[j]] - row_begin[q]) + m * member;
        b[stage1 + j] = operands + g.b;
        c[stage1 + j] = partial + g.c;
    });
    assign_waves(execution, keys, written, stage1, gemms, arena);
    // 5. The batched calls.
    list_calls(execution, keys, a, b, c, entries, out, arena, false);
    std::vector<std::pair<Word, Word>> batches;
    for (std::size_t r = 0; r < out.keys.size(); ++r) {
        const Word* k = out.keys[r].w;
        if (batches.empty() || batches.back() != std::pair<Word, Word>{k[0], k[1]})
            batches.emplace_back(k[0], k[1]);
        if (k[2] == step_accumulate) {
            ++out.stage2_calls;
            out.waves = std::max(out.waves, static_cast<Index>(k[3]) + 1);
        } else {
            ++out.stage1_calls;
            out.stage1_flops += flops_per_multiply_add * static_cast<double>(k[4]) *
                                static_cast<double>(k[5]) * static_cast<double>(k[6]) *
                                static_cast<double>(out.count[r]);
        }
    }
    out.batches = static_cast<Index>(batches.size());
    out.entries = std::accumulate(out.count.begin(), out.count.end(), Index{0});
    return out;
}

} // namespace vibemaquis::plan

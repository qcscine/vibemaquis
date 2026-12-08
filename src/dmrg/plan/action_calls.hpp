#pragma once

#include "dmrg/plan/action_share.hpp"
#include "dmrg/plan/calls.hpp"

// An action share's rows listed for batched calls: each row as its single GEMMs (over its batch,
// or its split operand's columns or groups as BatchedGemm runs it), keyed (chunk, phase, transpose
// A, beta, m, n, k, lda, ldb, ldc). The rows of one chunk and phase write disjoint blocks, so a
// call never writes a block twice. Mixes are phase 0 of chunk 0 and run at preparation.
namespace vibemaquis::plan {

namespace action_detail {
// Single GEMMs of a row: split columns (more groups than split columns and an outer stride past the
// depth), split groups, or its batch.
VM_PLAN_FN inline bool by_column(const Word* g) {
    return g[18] < g[2] / g[18] && g[19] >= g[3];
}
VM_PLAN_FN inline Word singles(const Word* g) {
    if (g[1] == 0U || g[2] == 0U || g[3] == 0U || g[17] == 0U)
        return 0U;
    if (g[18] == 0U)
        return g[17];
    return by_column(g) ? g[18] : g[2] / g[18];
}
} // namespace action_detail

template <class Execution, class Arena>
Calls action_calls(const Execution& execution, const ActionShare& share, const ActionArenas& arenas,
                   Arena& arena) {
    using namespace action_detail;
    const auto policy = execution.policy();
    // Rows of every phase in one index: phase p's at [phase_base[p], phase_base[p + 1]).
    Index phase_base[5] = {0};
    for (int p = 0; p < 4; ++p)
        phase_base[p + 1] = phase_base[p] + share.gemm_count[p];
    const Index rows = phase_base[4];
    Calls out;
    if (rows == 0)
        return out;
    Word* row_table = arena.template get<Word>(rows * gemm_words);
    for (int p = 0; p < 4; ++p)
        execution.copy(row_table + phase_base[p] * gemm_words, share.gemms[p],
                       share.gemm_count[p] * gemm_words * Index(sizeof(Word)));
    // Each row's chunk (phase 0: chunk 0) from the chunks' first rows.
    const Index chunks = share.chunks;
    Index* chunk_rows = arena.template get<Index>(3 * (chunks + 1));
    for (int p = 0; p < 3; ++p)
        execution.copy(chunk_rows + p * (chunks + 1), share.chunk_first[p].data(),
                       (chunks + 1) * Index(sizeof(Index)));
    Word* count = arena.template get<Word>(rows + 1);
    Word* first = arena.template get<Word>(rows + 1);
    execution.zero(count + rows, Index(sizeof(Word)));
    each(execution, rows,
         [=] VM_PLAN_FN(Index r) { count[r] = singles(row_table + r * gemm_words); });
    thrust::exclusive_scan(policy, count, count + rows + 1, first);
    const auto entries = Index(execution.read(first + rows));
    auto* keys = arena.template get<CallKey>(entries);
    auto** a = reinterpret_cast<const double**>(arena.template get<Word>(entries));
    auto** b = reinterpret_cast<const double**>(arena.template get<Word>(entries));
    auto** c = reinterpret_cast<double**>(arena.template get<Word>(entries));
    const Index base1 = phase_base[1], base2 = phase_base[2], base3 = phase_base[3];
    const ActionArenas at = arenas;
    each(execution, rows, [=] VM_PLAN_FN(Index r) {
        const Word* g = row_table + r * gemm_words;
        const Word phase = r < base1 ? 0U : r < base2 ? 1U : r < base3 ? 2U : 3U;
        Word chunk = 0U;
        if (phase != 0U) {
            const Index* f = chunk_rows + Index(phase - 1U) * (chunks + 1);
            const Index local = r - (phase == 1U ? base1 : phase == 2U ? base2 : base3);
            chunk = Word(owner(f, chunks, local));
        }
        const double* abase = at[g[5]] + g[6];
        const double* bbase = at[g[9]] + g[10];
        double* cbase = at[g[13]] + g[14];
        const Word split = g[18], n = g[2];
        for (Word e = 0; e < count[r]; ++e) {
            const Word x = first[r] + e;
            Word sn = n, ldb = g[11], ldc = g[15];
            const double *ae = abase, *be = bbase;
            double* ce = cbase;
            if (split == 0U) {
                ae += e * g[8];
                be += e * g[12];
                ce += e * g[16];
            } else if (by_column(g)) { // column e of every group
                sn = n / split;
                be += e * g[11];
                ldb = g[19];
                ce += e * g[15];
                ldc = split * g[15];
            } else { // group e
                sn = split;
                be += e * g[19];
                ce += e * split * g[15];
            }
            keys[x] = CallKey{{chunk, phase, g[0], g[4], g[1], sn, g[3], g[7], ldb, ldc}};
            a[x] = ae;
            b[x] = be;
            c[x] = ce;
        }
    });
    list_calls(execution, keys, a, b, c, entries, out, arena, true);
    return out;
}

// The diagonal's tile GEMMs (one per output tile, ActionShare::diagonal_gemms) over the stacks
// `a` (alpha L diagonals) and `b` (R diagonals), accumulating into `diagonal`.
template <class Execution, class Arena>
Calls diagonal_calls(const Execution& execution, const ActionShare& share, double* a, double* b,
                     double* diagonal, Arena& arena) {
    ActionShare tiles;
    tiles.gemms[0] = share.diagonal_gemms;
    tiles.gemm_count[0] = share.diagonal_tile_count;
    for (auto& f : tiles.chunk_first)
        f = {0};
    ActionArenas arenas{};
    arenas[action_detail::output_arena] = diagonal;
    arenas[action_detail::left_arena] = b;
    arenas[action_detail::right_arena] = a;
    return action_calls(execution, tiles, arenas, arena);
}

// A mix group's GEMMs (`count` rows of gemm_words at `gemms`, mix_plan.hpp) over this device's
// slices of the states, the plan's weights and the group's out arena.
template <class Execution, class Arena>
Calls mix_group_calls(const Execution& execution, Word* gemms, Index count, double* left,
                      double* right, double* weights, double* out, Arena& arena) {
    ActionShare rows;
    rows.gemms[0] = gemms;
    rows.gemm_count[0] = count;
    for (auto& f : rows.chunk_first)
        f = {0};
    ActionArenas arenas{};
    arenas[action_detail::left_arena] = left;
    arenas[action_detail::right_arena] = right;
    arenas[action_detail::weights_arena] = weights;
    arenas[action_detail::mix_arena] = out;
    return action_calls(execution, rows, arenas, arena);
}

} // namespace vibemaquis::plan

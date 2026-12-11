#pragma once

#include "dmrg/plan/step_plan.hpp"

// A step's table walks, element by element, for both backends: the site's stage-1 packs, the
// stage-2 operands, and the weighted combinations of phases A and C. The host loops over the
// elements; the GPU runs one block per slice, operand or combination.
namespace vibemaquis::plan {

// What the value walks read of a StepPlan (which holds host vectors a kernel cannot take).
struct StepValueTables {
    step_detail::StepInputs in;
    const Word *slices = nullptr, *pack_of_slice = nullptr, *pack_rows = nullptr,
               *pack_depth = nullptr, *pack_offset = nullptr, *site_at = nullptr,
               *operand_rows = nullptr, *bra_at = nullptr;
};
[[nodiscard]] inline StepValueTables value_tables(const StepPlan& p) {
    return {p.in,          p.slices,  p.pack_of_slice, p.pack_rows, p.pack_depth,
            p.pack_offset, p.site_at, p.operand_rows,  p.bra_at};
}

// Pack slice s (site block, start, pack row, transposed): right steps copy the block's rows as
// they are, left steps its depth x cols slice transposed.
VM_PLAN_FN inline Word slice_elements(const StepValueTables& t, Index s) {
    const Word* x = t.slices + s * 4;
    const Word* block = t.in.site_blocks.rows + x[0] * 4;
    return (x[3] == 1U ? block[3] : block[2]) * t.pack_depth[t.pack_of_slice[s]];
}
VM_PLAN_FN inline void pack_value(const StepValueTables& t, const double* site, double* packs,
                                  Index s, Word q) {
    const Word* x = t.slices + s * 4;
    const Word p = t.pack_of_slice[s];
    const Word* block = t.in.site_blocks.rows + x[0] * 4;
    const Word rows = block[2], cols = block[3];
    const double* values = site + t.site_at[x[0]];
    double* out = packs + t.pack_offset[p];
    if (x[3] == 0U) {
        const Word i = q % rows, j = q / rows;
        out[x[2] + i + t.pack_rows[p] * j] = values[i + rows * j];
    } else {
        const Word i = q % cols, j = q / cols;
        out[x[2] + i + t.pack_rows[p] * j] = values[x[1] + j + rows * i];
    }
}

// Operand o (block, first, alpha bits, k, n, offset): alpha op(B), k x n, from the slice at row
// `first` of its site block (the site's, or a bra's of the same blocks: a transition step).
VM_PLAN_FN inline Word operand_elements(const StepValueTables& t, Index o) {
    const Word* x = t.operand_rows + o * 7;
    return x[3] * x[4];
}
VM_PLAN_FN inline void operand_value(const StepValueTables& t, const double* site, double* operands,
                                     Index o, Word q) {
    const Word* x = t.operand_rows + o * 7;
    const Word rows = t.in.bra_blocks.rows[x[0] * 4 + 2], k = x[3];
    const double* b = site + t.bra_at[x[0]] + x[1];
    const Word p = q % k, j = q / k;
    operands[x[5] + q] = as_double(x[2]) * (t.in.right != 0U ? b[j + rows * p] : b[p + rows * j]);
}

// Combination c (destination, ld, rows, cols, term0, term1): out (rows x cols at destination,
// ld) (=|+=) sum_t w_t in (at source_t, ld_t).
VM_PLAN_FN inline Word combination_elements(const Word* combos, Index c) {
    const Word* x = combos + c * 6;
    return x[2] * x[3];
}
VM_PLAN_FN inline void combine_value(const Word* combos, const Word* terms, const double* in,
                                     double* out, bool accumulate, Index c, Word q) {
    const Word* x = combos + c * 6;
    const Word i = q % x[2], j = q / x[2];
    double value = 0.0;
    for (Word t = x[4]; t < x[5]; ++t) {
        const double input = in[terms[t * 3] + i + terms[t * 3 + 1] * j];
        value += as_double(terms[t * 3 + 2]) * input;
    }
    double& o = out[x[0] + i + x[1] * j];
    o = accumulate ? o + value : value;
}

} // namespace vibemaquis::plan

#pragma once

#include "dmrg/plan/action_share.hpp"
#include "dmrg/plan/step_share.hpp"

#include <algorithm>

// The GPU's buffer sizes for a planned action and step, as the backend allocates them and a dry
// run predicts them (elements unless stated).
namespace vibemaquis::plan {

// A step's destination round scratch and call batches.
inline constexpr Word step_round_cap = Word{1U} << 26U;
inline constexpr Word step_batch_cap = Word{1U} << 24U;
// Staging per slot of one exchange, and a mix group's out arena (a larger region is a group of
// its own).
inline constexpr Word exchange_peer_slots = 4U;
inline constexpr Word exchange_stage_cap = Word{1U} << 24U;
inline constexpr Word mix_group_cap = Word{1U} << 28U;

// Budgets bound batches of whole matrices, never the admissible matrix dimensions.
VM_PLAN_FN inline Word matrix_batch_capacity(Word cap, Word elements) {
    if (!elements)
        return 0;
    const Word count = cap / elements;
    return count ? count : 1;
}

// Buffers carved from one allocation start on 256-byte boundaries, as separate allocations do:
// cuBLAS picks its kernels, and so its summation order, by operand alignment.
inline constexpr Word buffer_alignment = 32U; // doubles
[[nodiscard]] constexpr Word aligned(Word elements) {
    return (elements + buffer_alignment - 1U) / buffer_alignment * buffer_alignment;
}

// `directions` staging arenas, four slots each; one rank exchanges nothing.
[[nodiscard]] constexpr Word exchange_staging(Word ranks, Word directions) {
    return ranks > 1U ? directions * exchange_peer_slots * exchange_stage_cap : 0U;
}

// An action share's persistent mixes and full diagonal, and a transient region shared by
// the apply's input, output and scratch and the diagonal's stacks. Assembly staging is separate.
// `extent` is the pair vector's length rounded up to whole segments.
struct ActionBuffers {
    Word values = 0U, transient = 0U;
};
[[nodiscard]] inline ActionBuffers action_buffers(const ActionShare& share, Word extent) {
    return {aligned(share.mix_elements) + extent,
            std::max(2U * extent + share.partial_elements + share.stage_elements,
                     share.diagonal_scratch[0] + share.diagonal_scratch[1])};
}

// A step share's buffers on one GPU: gathered (its source sub-slabs and the gather's staging),
// then prepared (the site and a bra's, packs, operands, temporaries and two round partials: one
// computes while the other is reduced).
struct StepBuffers {
    Word gathered = 0U, prepared = 0U;
};
[[nodiscard]] inline StepBuffers step_buffers(const StepPlan& p, const StepShare& share, Word ranks,
                                              bool bra) {
    return {aligned(share.source_elements) + exchange_staging(ranks, 2U),
            aligned(p.site_elements) + (bra ? aligned(p.bra_elements) : 0U) +
                aligned(p.pack_elements) + aligned(p.operand_elements) +
                aligned(share.temporary_elements) + 2U * aligned(p.round_extent)};
}

} // namespace vibemaquis::plan

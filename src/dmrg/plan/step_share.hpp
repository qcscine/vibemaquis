#pragma once

#include "dmrg/plan/step_plan.hpp"

#include <thrust/copy.h>
#include <thrust/scan.h>

// A device's share of a planned step: its temporaries' phase A, its products (renumbered in order)
// and their GEMMs (grouped by product). Its source (owned members and those its phase A needs) is
// one column-major sub-slab per source slab; its temporaries (owned members) are compact
// member-major: per member its offset there (none: absent), in member order.
namespace vibemaquis::plan {

struct StepShare {
    bool identity_bra = false;
    PhaseLists phase_a;
    Word* products = nullptr;
    Index products_count = 0;
    StepGemm* gemms = nullptr;
    Word *gemm_product = nullptr, *gemm_round = nullptr;
    Index gemms_count = 0;
    Word* source_sub = nullptr; // per source slab: offset, first member, members of its sub-slab
    const double* weights = nullptr; // the plan's phase-A weights (folded products read them)
    Word* temporary_local = nullptr;
    Word source_elements = 0U, temporary_elements = 0U;
};

namespace step_detail {
// Per member its compact offset where present (sizes rows x cols in member order), none elsewhere.
template <class Execution, class Arena, class Present>
Word* compact(const Execution& execution, const Word* slabs, Index slab_count,
              const Word* member_base, Index members, Present present, Word& total, Arena& arena) {
    const auto policy = execution.policy();
    Word* size = arena.template get<Word>(members + 1);
    Word* at = arena.template get<Word>(members + 1);
    execution.zero(size + members, sizeof(Word));
    each(execution, slab_count, [=] VM_PLAN_FN(Index q) {
        const Word* slab = slabs + q * 6;
        for (Word m = 0; m < slab[4]; ++m)
            size[member_base[q] + m] =
                present(static_cast<Index>(member_base[q] + m)) ? slab[2] * slab[3] : 0U;
    });
    thrust::exclusive_scan(policy, size, size + members + 1, at);
    total = execution.read(at + members);
    each(execution, members, [=] VM_PLAN_FN(Index i) {
        if (!present(i))
            at[i] = none;
    });
    return at;
}
} // namespace step_detail

template <class Execution, class Arena>
StepShare step_share(const Execution& execution, const StepPlan& plan, Word device, Arena& arena) {
    using namespace step_detail;
    const auto policy = execution.policy();
    StepShare share;
    share.identity_bra = plan.in.identity_bra;
    { // The source sub-slabs: per slab the device's consecutive members, offsets in slab order.
        const Index slabs = plan.in.source_slabs.count;
        const Word* first = plan.source_range_first + static_cast<Index>(device) * slabs;
        const Word* count = plan.source_range_count + static_cast<Index>(device) * slabs;
        const Word* source_slabs = plan.in.source_slabs.rows;
        Word* size = arena.template get<Word>(slabs + 1);
        Word* at = arena.template get<Word>(slabs + 1);
        Word* sub = arena.template get<Word>(slabs * 3);
        execution.zero(size + slabs, sizeof(Word));
        each(execution, slabs, [=] VM_PLAN_FN(Index q) {
            size[q] = source_slabs[q * 6 + 2] * source_slabs[q * 6 + 3] * count[q];
        });
        thrust::exclusive_scan(policy, size, size + slabs + 1, at);
        share.source_elements = execution.read(at + slabs);
        each(execution, slabs, [=] VM_PLAN_FN(Index q) {
            sub[q * 3] = at[q];
            sub[q * 3 + 1] = count[q] != 0U ? first[q] : 0U;
            sub[q * 3 + 2] = count[q];
        });
        share.source_sub = sub;
    }
    share.weights = reinterpret_cast<const double*>(plan.in.weights.rows);
    share.temporary_local =
        compact(execution, plan.temporaries.slabs, plan.temporaries.slab_count,
                plan.temporary_member_base, plan.temporary_members,
                TemporaryPresent{plan.temporary_owner, device}, share.temporary_elements, arena);
    Layout source = plan.source_layout, temporaries = plan.temporary_layout;
    source.sub = share.source_sub;
    temporaries.local = share.temporary_local;
    temporaries.member_base = plan.temporary_member_base;
    share.phase_a =
        phase_lists(execution,
                    Phase{false, plan.in.phase_a, plan.in.a_rows, plan.in.a_terms, source,
                          temporaries, plan.temporary_owner, plan.temporary_member_base, device},
                    arena);
    const Index products = plan.products_count, gemms = plan.gemms;
    Word* mine = arena.template get<Word>(products + 1);
    Word* renumber = arena.template get<Word>(products + 1);
    execution.zero(mine + products, sizeof(Word));
    const Word* owner = plan.owner;
    each(execution, products, [=] VM_PLAN_FN(Index p) { mine[p] = owner[p] == device ? 1U : 0U; });
    thrust::exclusive_scan(policy, mine, mine + products + 1, renumber);
    share.products_count = static_cast<Index>(execution.read(renumber + products));
    share.products = arena.template get<Word>(share.products_count * product_words);
    Word* out = share.products;
    const Word* all = plan.products;
    each(execution, products * product_words, [=] VM_PLAN_FN(Index q) {
        if (mine[q / product_words] != 0U)
            out[renumber[q / product_words] * product_words + q % product_words] = all[q];
    });
    { // Into the compact buffers: a product's first member (and a sub-slab's column stride).
        const Word* sub = share.source_sub;
        const Word* temporary_local = share.temporary_local;
        const Word* temporary_base = plan.temporary_member_base;
        each(execution, share.products_count, [=] VM_PLAN_FN(Index p) {
            Word* x = out + p * product_words;
            if (x[0] != 0U && x[12] == 0U) {
                x[1] = temporary_local[temporary_base[x[6]] + x[7]];
                return;
            }
            const bool folded = x[12] != 0U; // its stage 1 reads the item's sources
            const Word* s = sub + (folded ? x[14] : x[6]) * 3;
            x[1] = s[0] + x[4] * ((folded ? x[15] : x[7]) - s[1]);
            x[11] = x[4] * s[2];
        });
    }
    Index* selected = arena.template get<Index>(gemms);
    share.gemms_count = thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                                        thrust::counting_iterator<Index>(gemms), selected,
                                        OwnedGemm{plan.gemm_product, plan.owner, device}) -
                        selected;
    share.gemms = arena.template get<StepGemm>(share.gemms_count);
    share.gemm_product = arena.template get<Word>(share.gemms_count);
    share.gemm_round = arena.template get<Word>(share.gemms_count);
    {
        StepGemm* rows = share.gemms;
        Word* product = share.gemm_product;
        Word* round = share.gemm_round;
        const StepGemm* all_rows = plan.gemm_rows;
        const Word* all_product = plan.gemm_product;
        const Word* all_round = plan.gemm_round;
        each(execution, share.gemms_count, [=] VM_PLAN_FN(Index j) {
            rows[j] = all_rows[selected[j]];
            product[j] = renumber[all_product[selected[j]]];
            round[j] = all_round[selected[j]];
        });
    }
    return share;
}

} // namespace vibemaquis::plan

#pragma once

#include "base/text.hpp"
#include "dmrg/plan/host_gemm.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_values.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

// A step share run on the host from its plan, share and calls (planned with HostExecution): the
// site's packs and operands, phase A into the temporaries, then per destination round its listed
// calls and phase C into the partial, which done(round, first element, elements) takes before the
// next round.
namespace vibemaquis::plan {

// The stage-1 packs from the site's blocks and the stage-2 operands from `operand_site` (the
// site's, or a bra's of the same blocks: a transition step).
inline void step_values_host(const StepPlan& plan, const double* site, const double* operand_site,
                             double* packs, double* operands) {
    const auto tables = value_tables(plan);
    for (Index s = 0; s < plan.slices_count; ++s)
        for (Word q = 0; q < slice_elements(tables, s); ++q)
            pack_value(tables, site, packs, s, q);
    for (Index o = 0; o < plan.operands; ++o)
        for (Word q = 0; q < operand_elements(tables, o); ++q)
            operand_value(tables, operand_site, operands, o, q);
}

// out (rows x cols at destination, ld) (=|+=) sum_t w_t in (at source_t, ld_t), per combination.
inline void combine_host(const Word* combos, Index count, const Word* terms, const double* in,
                         double* out, bool accumulate) {
    for (Index c = 0; c < count; ++c)
        for (Word q = 0; q < combination_elements(combos, c); ++q)
            combine_value(combos, terms, in, out, accumulate, c, q);
}
// Per column: out (rows x targets, its member stride) (=|+=) in (rows x sources, its member stride)
// W (sources x targets), per dense entry.
inline void dense_host(const Word* dense, Index count, const double* weights, const double* in,
                       double* out) {
    for (Index e = 0; e < count; ++e) {
        list_dense_gemms(dense + e * step_detail::dense_words, [&](const Word* d) {
            for (Word col = 0; col < d[3]; ++col)
                host_gemm(false, d[2], d[6], d[5], in + d[1] + col * d[8], d[11], weights + d[7],
                          d[5], d[9] != 0U, out + d[0] + col * d[4], d[10]);
        });
    }
}
// The listed calls of round `round`: C (=|+=) A B per entry (stage 2 accumulates). A run's entries
// write disjoint outputs (one batched call on the GPU) and run at once; runs run in order.
inline void run_calls_host(const StepCalls& calls, Word round,
                           vm::execution::TaskExecutor* executor) {
    for (std::size_t r = 0; r < calls.keys.size(); ++r) {
        const Word* k = calls.keys[r].w;
        if (k[0] != round)
            continue;
        host_for(executor, calls.count[r], [&](Index i) {
            const Index e = calls.first[r] + i;
            host_gemm(false, k[4], k[5], k[6], calls.a[e], k[7], calls.b[e], k[8],
                      k[2] == step_accumulate || k[2] == step_open, calls.c[e], k[9],
                      k[2] == step_open ? as_double(k[1]) : 1.0);
        });
    }
}

template <class Done>
void run_step_host(const StepPlan& plan, const StepShare& share, const StepCalls& calls,
                   const double* source, double* temporaries, double* partial,
                   vm::execution::TaskExecutor* executor, Done&& done) {
    const auto* weights = reinterpret_cast<const double*>(plan.in.weights.rows);
    std::fill_n(temporaries, share.temporary_elements, 0.0);
    combine_host(share.phase_a.combos, share.phase_a.combo_count, share.phase_a.terms, source,
                 temporaries, false);
    dense_host(share.phase_a.dense, share.phase_a.dense_count, weights, source, temporaries);
    for (Index r = 0; r < plan.rounds; ++r) {
        const auto round = static_cast<std::size_t>(r);
        const Word elements = plan.round_end[round] - plan.round_begin[round];
        std::fill_n(partial, elements, 0.0);
        run_calls_host(calls, static_cast<Word>(r), executor);
        const Index dense_first = plan.phase_c_dense_first[round];
        const Index combo_first = plan.phase_c_combo_first[round];
        dense_host(plan.phase_c.dense + dense_first * step_detail::dense_words,
                   plan.phase_c_dense_first[round + 1] - dense_first, weights, partial, partial);
        combine_host(plan.phase_c.combos + combo_first * 6,
                     plan.phase_c_combo_first[round + 1] - combo_first, plan.phase_c.terms, partial,
                     partial, true);
        done(r, plan.round_begin[round], elements);
    }
}

// A planned step's destination values (the planner's destination layout) and its full
// destination's layout tables.
struct HostStep {
    std::vector<double> destination;
    std::vector<Word> classes, blocks, slabs;
    double flops = 0.0;
};

// A planned step on the host over `devices` shares run in turn: `words` (the step planner's
// input), the site's blocks (`site`, concatenated column-major; `bra`, the stage-2 values of a
// transition, or null) and the source's values. Destination rounds hold `round_cap` elements, call
// batches `batch_cap`; `fold_every_fit` as plan_step's.
inline HostStep run_planned_step_host(const Word* words, Index count, const double* site,
                                      const double* bra, const double* source, Word devices,
                                      Word round_cap, Word batch_cap, bool fold_every_fit,
                                      vm::execution::TaskExecutor* executor) {
    HostArena arena;
    const HostExecution host;
    const auto planned = plan_step(host, words, count, devices, round_cap, arena, fold_every_fit);
    if (bra == nullptr && planned.in.bra_blocks.rows != planned.in.site_blocks.rows)
        throw std::invalid_argument("rectangular step requires bra values: the bra block list "
                                    "differs from the site block list (" +
                                    vm::base::text(planned.in.site_blocks.count) +
                                    " site blocks, " + vm::base::text(planned.in.bra_blocks.count) +
                                    " bra blocks) (host step)");
    HostStep out;
    const auto& full = planned.in.trimmed != 0U ? planned.full : planned.destination;
    out.classes.assign(full.classes, full.classes + full.class_count * 3);
    out.blocks.assign(full.blocks, full.blocks + full.block_count * 2);
    out.slabs.assign(full.slabs, full.slabs + full.slab_count * 6);
    auto& destination = out.destination;
    destination.assign(planned.destination.elements, 0.0);
    for (Index p = 0; p < planned.products_count; ++p)
        out.flops += planned.product_flops[p];
    std::vector<double> packs(planned.pack_elements), operands(planned.operand_elements),
        partial(planned.round_extent);
    step_values_host(planned, site, bra != nullptr ? bra : site, packs.data(), operands.data());
    for (Word device = 0; device < devices; ++device) {
        const auto share = step_share(host, planned, device, arena);
        std::vector<double> local(share.source_elements), temporaries(share.temporary_elements);
        // The share's sub-slabs: per slab and column, its members' rows.
        for (Index q = 0; q < planned.in.source_slabs.count; ++q) {
            const Word* slab = planned.in.source_slabs.rows + q * 6;
            const Word* sub = share.source_sub + q * 3;
            for (Word c = 0; c < slab[3]; ++c)
                std::memcpy(local.data() + sub[0] + slab[2] * sub[2] * c,
                            source + slab[5] + slab[2] * (sub[1] + slab[4] * c),
                            slab[2] * sub[2] * sizeof(double));
        }
        const auto calls = step_calls(host, share, packs.data(), operands.data(), local.data(),
                                      temporaries.data(), partial.data(), batch_cap, arena);
        run_step_host(planned, share, calls, local.data(), temporaries.data(), partial.data(),
                      executor, [&](Index, Word begin, Word elements) {
                          for (Word i = 0; i < elements; ++i)
                              destination[begin + i] += partial[i];
                      });
    }
    return out;
}

} // namespace vibemaquis::plan

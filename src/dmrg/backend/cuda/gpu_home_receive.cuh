#pragma once
#include "dmrg/plan/gpu_home_mix_sparse.hpp"

namespace vibemaquis::gpu_run::gpu_home_action_detail {
using plan::Word;
// Prefixes partition actual packet elements, so one grid balances small and large stretches.
static __global__ void add_device_mix_packet(plan::GpuHomeSparseMixRun const* runs,
                                             const Word* order, const Word* first,
                                             const plan::GpuHomeMixColumnView* columns, Word packet,
                                             Word elements, const double* receive, double* output) {
    for (Word i = Word(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += Word(gridDim.x) * blockDim.x) {
        const auto r =
            runs[plan::gpu_home_sparse_run(runs, order, first[packet], first[packet + 1], i)];
        const auto c = columns[r.column];
        auto* to = output + plan::gpu_home_sparse_target(c, c.rows * r.columns, i - r.offset);
        if (r.concurrent)
            atomicAdd(to, receive[i]);
        else
            *to += receive[i];
    }
}
static __global__ void zero_device_mix_missing(const plan::GpuHomeMixColumnView* columns,
                                               const Word* prefix, Word begin, Word end,
                                               Word elements, double* output) {
    for (Word i = Word(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += Word(gridDim.x) * blockDim.x) {
        const Word at = prefix[begin] + i;
        Word lo = begin, hi = end;
        while (lo + 1 < hi) {
            const Word mid = lo + (hi - lo) / 2;
            if (prefix[mid] <= at)
                lo = mid;
            else
                hi = mid;
        }
        const auto c = columns[lo];
        output[plan::gpu_home_sparse_target(c, c.rows, at - prefix[lo])] = 0;
    }
}

} // namespace vibemaquis::gpu_run::gpu_home_action_detail

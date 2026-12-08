// Grow-only pinned host staging shared by a GPU's copies and stored-state tiers.
#pragma once

#include "base/cuda_check.hpp"
#include "dmrg/backend/storage_telemetry.hpp"
#include "dmrg/plan/execution.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace vibemaquis::gpu_run {
using plan::Word;
inline constexpr Word align_bytes = 4096; // pinned buffers padded to whole pages

struct Pinned {
    void* p = nullptr;
    Word bytes = 0;
    ~Pinned() { (void)cudaFreeHost(p); }
    double* at_least(Word elements, StorageTelemetry& telemetry) {
        const Word need = (std::max<Word>(elements, 1) * sizeof(double) + align_bytes - 1) /
                          align_bytes * align_bytes;
        if (need > bytes) {
            telemetry.measure(StorageTelemetry::pinned_growth, need, [&] {
                (void)cudaFreeHost(p);
                cuda_detail::check_pinned(cudaMallocHost(&p, need), "pin tier staging", need);
            });
            bytes = need;
        }
        return static_cast<double*>(p);
    }
};

} // namespace vibemaquis::gpu_run

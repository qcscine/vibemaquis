// Grow-only pinned host staging shared by a GPU's copies and stored-state tiers.
#pragma once

#include "base/cuda_check.hpp"
#include "dmrg/backend/storage_telemetry.hpp"
#include "dmrg/plan/execution.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace vibemaquis::gpu_run {
using plan::Word;
inline constexpr Word align_bytes = 4096; // pinned buffers padded to whole pages

struct Pinned {
    void* p = nullptr;
    Word bytes = 0;
    ~Pinned() {
        if (p)
            (void)cudaFreeHost(p);
    }
    double* at_least(Word elements, StorageTelemetry& telemetry) {
        constexpr Word maximum = std::numeric_limits<Word>::max();
        if (elements > (maximum - align_bytes + 1) / sizeof(double))
            throw std::overflow_error("pinned tier staging extent overflow");
        const Word need = (std::max<Word>(elements, 1) * sizeof(double) + align_bytes - 1) /
                          align_bytes * align_bytes;
        if (need > bytes) {
            const Word capacity = std::max(need, bytes <= maximum / 2 ? bytes * 2 : bytes);
            telemetry.measure(StorageTelemetry::pinned_growth, capacity, [&] {
                void* next = nullptr;
                cuda_detail::check_pinned(cudaMallocHost(&next, capacity), "pin tier staging",
                                          capacity);
                if (p)
                    (void)cudaFreeHost(p);
                p = next;
                bytes = capacity;
            });
        }
        return static_cast<double*>(p);
    }
};

} // namespace vibemaquis::gpu_run

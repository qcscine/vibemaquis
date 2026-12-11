#pragma once

#include "dmrg/plan/gpu_home_action_memory.hpp"
#include "dmrg/plan/gpu_home_action_schedule.hpp"

namespace vibemaquis::plan {
enum class GpuHomeActionTraffic { mix, single_cache, scalar_cache, diagonal };
struct GpuHomeActionTransfer {
    GpuHomeActionTraffic kind{};
    Word source = 0, destination = 0, elements = 0;
};
struct GpuHomeDiagonalTerm {
    const double *left = nullptr, *right = nullptr;
    Word left_stride = 0, right_stride = 0, a = 0, b = 0, k = 0, depth = 0, rows = 0, cols = 0;
    double alpha = 0;
};
struct GpuHomeActionDeviceCensus {
    GpuHomeActionPlanningMemory planning;
    std::array<double, 4> flops{};
    std::array<Word, 4> call_classes{}, submissions{};
    double mix_flops = 0, diagonal_flops = 0, largest_chunk = 0;
    Word graph_count = 0, call_group_count = 0;
    Word outputs = 0, stored_bytes = 0, mix_bytes = 0, stage_bytes = 0, partial_bytes = 0,
         weights_bytes = 0, single_cache_bytes = 0, scalar_cache_bytes = 0, zero_bytes = 0,
         vector_bytes = 0, pointer_bytes = 0, resident_bytes = 0;
    // Additional live scratch during each ordered preparation phase, excluding resident arrays.
    Word call_prepare_bytes = 0, mix_prepare_bytes = 0, diagonal_prepare_bytes = 0;
};
struct GpuHomeActionCensus {
    Word vector_elements = 0, segment_elements = 0;
    std::vector<GpuHomeActionDeviceCensus> devices;
    std::vector<GpuHomeActionTransfer> transfers;
};

// Actual shared GEMM/read/mix descriptors; no tensor values, CUDA context or hardware rates.
// Davidson segments and cuBLAS/driver allocations belong to the caller's lifetime replay.
[[nodiscard]] GpuHomeActionCensus gpu_home_action_census(std::span<const Word> words,
                                                         const GpuHomeLayout& left,
                                                         const GpuHomeLayout& right,
                                                         std::span<const Word> nodes, Word chunk,
                                                         Word frame_bytes = mix_frame_bytes);
} // namespace vibemaquis::plan

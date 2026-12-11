#pragma once

#include "dmrg/plan/gpu_home_step_layout.hpp"
#include "dmrg/plan/step_output.hpp"

#include <array>
#include <vector>

namespace vibemaquis::plan {
enum class GpuHomeStepPhase { renormalize, bare, conversion, completion };
enum class GpuHomeStepTraffic { singles, scalars, strings, reduction };
struct GpuHomeStepCensusTransfer {
    GpuHomeStepTraffic kind{};
    Word source = 0, destination = 0, elements = 0;
};
inline constexpr std::array step_resource_names{
    "cache", "weighted_inputs", "partial_slots", "receive_slots", "site",
    "packs", "operands",        "bra",           "call_scratch",  "packed_send"};
struct GpuHomeStepDeviceCensus {
    std::array<double, 3> flops{};
    Word metadata_bytes = 0, scratch_bytes = 0, payload_bytes = 0;
    std::array<Word, step_resource_names.size()> resources{};
};
struct GpuHomeStepPhaseCensus {
    GpuHomeStepPhase phase{};
    bool source_live = true;
    std::vector<GpuHomeStepDeviceCensus> devices;
    std::vector<GpuHomeStepCensusTransfer> transfers;
};
struct GpuHomeStepCensus {
    BatchedLayout canonical, logical;
    std::vector<Word> classes, blocks, slabs;
    Word cut = 0, destination_plan_bytes = 0;
    bool right = false, crossover = false;
    std::vector<GpuHomeStepPhaseCensus> phases;
};
// Uses the runtime reuse/typed-glue passes and allocation lifetimes, metadata only.
// Payload includes the final/intermediate operators, excludes borrowed source arrays,
// retained frontend home views, and cuBLAS/NCCL/Thrust/driver allocations.
[[nodiscard]] GpuHomeStepCensus gpu_home_step_census(std::span<const Word> words,
                                                     const BatchedLayout& source_stored,
                                                     const GpuHomeLayout& source_physical,
                                                     Word orbitals, bool bra);
} // namespace vibemaquis::plan

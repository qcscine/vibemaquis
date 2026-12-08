#pragma once

#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/step_plan.hpp"

namespace vibemaquis::plan {
extern template StepPlan plan_step(const HostExecution&, const Word*, Index, Word, Word, HostArena&,
                                   bool);
using GpuHomeLocation = std::pair<Word, Word>; // logical slab, member
// The computed destination, directly from labelled planner words. No symbolic graph
// or external label file is needed by the execution/storage backend.
[[nodiscard]] BatchedLayout gpu_home_step_destination(const StepPlan& step);
[[nodiscard]] BatchedLayout gpu_home_step_source(const StepPlan& step, const BatchedLayout& stored);
// CPU parsing is instantiated once in C++, independently of CUDA translation units.
struct GpuHomeStepProgram {
    std::vector<Word> words;
    HostArena arena;
    StepPlan step;
    BatchedLayout source, destination;
    GpuHomeStepProgram(std::span<const Word> input, const BatchedLayout& stored_source);
};

struct GpuHomeStepOutputCombination {
    GpuHomeLocation target;
    std::vector<std::pair<GpuHomeLocation, double>> terms;
};

// Run only after every source operator is complete, including crossover PQ and S/H reductions.
// Each source is read at its home; reduce weighted partials into the target's home.
[[nodiscard]] std::vector<GpuHomeStepOutputCombination>
gpu_home_step_output_combinations(const StepPlan& step);

[[nodiscard]] BatchedLayout gpu_home_step_bare_layout(const BatchedLayout& stored_bare,
                                                      const StepPlan& step);
} // namespace vibemaquis::plan

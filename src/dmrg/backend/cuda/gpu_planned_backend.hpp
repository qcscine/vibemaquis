#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "execution/communicator.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

namespace vibemaquis {

// Canonical operators stay at their GPU homes. Readers receive complete pre-sums and cache
// nonpair operands. Processes drive equally many exclusive GPUs, with NCCL between all GPU ranks.
// Stored states use this process's host budget, then files under scratch_dir. Davidson uses
// distributed row segments.
class GpuPlannedBackend final : public PlannedBackend {
public:
    // `devices`: the selected CUDA ordinals (distinct). `ranks`:
    // the run's processes (none: this process alone). `host_budget`: this process's host bytes of
    // stored states, divided over its GPUs, the rest in `scratch_dir` (empty: the run stops).
    // `chunk_elements`: an action chunk's scratch (zero: a sixteenth of a GPU).
    GpuPlannedBackend(const std::vector<std::size_t>& devices, vm::execution::Communicator* ranks,
                      std::size_t host_budget = std::numeric_limits<std::size_t>::max(),
                      std::size_t chunk_elements = 0U, std::filesystem::path scratch_dir = {});
    ~GpuPlannedBackend() override;
    [[nodiscard]] bool gpu_homes() const override { return true; }
    GpuPlannedBackend(const GpuPlannedBackend&) = delete;
    GpuPlannedBackend& operator=(const GpuPlannedBackend&) = delete;

    PlannedHandle load(BatchedState state, std::size_t orbitals) override;
    PlannedStepResult step(std::span<const std::uint64_t> words, std::span<const double> site,
                           PlannedHandle source, std::span<const double> bra) override;
    PlannedHandle keep(const PlannedValues& values, const BatchedLayout& from,
                       const BatchedLayout& to) override;
    PlannedHandle expand(const PlannedValues& stored, const BatchedAdjointExpansion& expansion,
                         const BatchedLayout& logical) override;
    std::vector<double> inner_products(const PlannedValues& left, const BatchedLayout& left_layout,
                                       const PlannedValues& right,
                                       const BatchedLayout& right_layout,
                                       std::span<const MemberPair> pairs) override;
    void prepare(std::span<const std::uint64_t> words, PlannedHandle left, PlannedHandle right,
                 const Su2PairCoupledBasis& basis, int moving_side = 0) override;
    BatchedSolve
    solve(std::span<const std::vector<double>> initial,
          std::span<const std::vector<double>> constraints,
          const solver::EigensolverConfiguration& configuration,
          const std::function<void(const std::function<void()>&)>& account_apply) override;
    void apply(std::span<const double> input, std::span<double> output) override;
    [[nodiscard]] PlannedActionCounts counts() const override;
    [[nodiscard]] PlannedStatistics statistics() const override;
    [[nodiscard]] PlannedReport take_report() override;
    [[nodiscard]] std::span<const DenseFactorizationProvider* const>
    factorization_providers() const override;
    [[nodiscard]] std::size_t devices() const override;
    [[nodiscard]] std::size_t chunk_elements() const override;
    void synchronize() override;
    [[nodiscard]] std::vector<std::size_t> capacities() const override;
    void release_free_memory() override;
    // The prepared action's diagonal in the pair basis (read back from the devices).
    [[nodiscard]] std::vector<double> diagonal() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vibemaquis

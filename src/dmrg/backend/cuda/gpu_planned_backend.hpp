#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "execution/communicator.hpp"

#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

namespace vibemaquis {

// The planned work on the GPUs of every process of a run: one thread per local GPU, NCCL between
// all ranks' GPUs (a rank is a GPU); every rank plans each step and action from the sweep's words
// and runs its share with cuBLAS. Boundaries lie over the ranks in slices cut at slab-column
// starts; stored states go to host memory, then files in the scratch directory; the local solve
// runs in device Davidson over the ranks' row segments.
class GpuPlannedBackend final : public PlannedBackend {
public:
    // `devices`: this process's CUDA ordinals (distinct; every process drives as many). `ranks`:
    // the run's processes (none: this process alone). `host_budget`: host bytes of stored states,
    // the rest in files in `scratch_dir` (empty: none, the run ends instead). `chunk_elements`:
    // an action chunk's scratch (zero: a sixteenth of a GPU). `step_fold_every_fit`: steps fold
    // every dense phase-A item that fits (small cases).
    GpuPlannedBackend(const std::vector<std::size_t>& devices, vm::execution::Communicator* ranks,
                      std::size_t host_budget = std::numeric_limits<std::size_t>::max(),
                      std::size_t chunk_elements = 0U, bool step_fold_every_fit = false,
                      std::filesystem::path scratch_dir = {});
    ~GpuPlannedBackend() override;
    GpuPlannedBackend(const GpuPlannedBackend&) = delete;
    GpuPlannedBackend& operator=(const GpuPlannedBackend&) = delete;

    PlannedHandle load(std::vector<double> values) override;
    PlannedStepResult step(std::span<const std::uint64_t> words, std::span<const double> site,
                           PlannedHandle source, std::span<const double> bra) override;
    [[nodiscard]] ReducedBlockMatrix step_density(std::span<const std::vector<std::uint64_t>> words,
                                                  std::span<const std::vector<double>> sites,
                                                  std::span<const double> weights,
                                                  std::span<const double> bra, PlannedHandle source,
                                                  ReducedBlockMatrix density,
                                                  double noise) override;
    PlannedHandle keep(const PlannedValues& values, const BatchedLayout& from,
                       const BatchedLayout& to) override;
    PlannedHandle expand(const PlannedValues& stored,
                         const BatchedAdjointExpansion& expansion) override;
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

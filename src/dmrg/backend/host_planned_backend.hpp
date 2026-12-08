#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/backend/stored_states.hpp"
#include "execution/task_executor.hpp"

#include <filesystem>
#include <limits>
#include <memory>

namespace vibemaquis {

// How the host runs planned work: the stored states' host bytes (the rest in files in
// `scratch_dir`, when set), the devices
// whose shares it runs in turn (a dry run of a device split, or one), an action chunk's scratch, a
// step round's elements, and the lanes its calls run on, each calling BLAS on one thread (its own:
// the run's executor is busy with splits and planning meanwhile).
struct HostPlannedOptions {
    std::size_t host_budget = std::numeric_limits<std::size_t>::max();
    std::filesystem::path scratch_dir{};
    std::size_t devices = 1U;
    std::size_t chunk_elements = std::size_t{1U} << 24U;
    std::size_t step_round_elements = std::size_t{1U} << 26U;
    bool step_fold_every_fit = false; // fold every dense phase-A item that fits (small cases)
    std::size_t lanes = 0U;           // zero: the physical cores
};

// The planned work on the host: the planners run with HostExecution, their listed calls on BLAS.
class HostPlannedBackend final : public PlannedBackend {
public:
    explicit HostPlannedBackend(HostPlannedOptions options = {});
    ~HostPlannedBackend() override;
    HostPlannedBackend(const HostPlannedBackend&) = delete;
    HostPlannedBackend& operator=(const HostPlannedBackend&) = delete;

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
    [[nodiscard]] std::vector<double> diagonal() const;
    [[nodiscard]] PlannedActionCounts counts() const override;
    [[nodiscard]] PlannedStatistics statistics() const override;
    [[nodiscard]] std::span<const DenseFactorizationProvider* const>
    factorization_providers() const override {
        return {};
    }
    [[nodiscard]] std::size_t devices() const override { return options_.devices; }
    [[nodiscard]] std::size_t chunk_elements() const override { return options_.chunk_elements; }
    [[nodiscard]] std::vector<std::size_t> capacities() const override {
        return std::vector<std::size_t>(devices(), std::numeric_limits<std::size_t>::max());
    }

private:
    struct Action;
    // The prepared action on the input arena (the batched layout) into the output arena.
    void run_action();
    HostPlannedOptions options_;
    std::unique_ptr<vm::execution::TaskExecutor> lanes_; // none: one lane, the calling thread
    std::unique_ptr<Action> action_;
    PlannedStatistics statistics_;
    std::unique_ptr<StoredStates> store_;
};

} // namespace vibemaquis

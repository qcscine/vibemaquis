#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "execution/task_executor.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vibemaquis {

// One SU(2) sweep's boundaries and actions, planned bond by bond. A bond's action is planned
// from its templates over the moving state and the untouched one; after the split, the moving
// state absorbs the bond's isometry in a planned step. Stored states keep the members the action
// of the same bond reads in the other direction (canonical partners only); they are expanded
// when read. Layouts and records stay here; values live in the backend.
// What members alone fix is planned one bond ahead, on its own thread and executor while the bond
// solves: the moving state's next step (record, skeleton, symbolic words) and the next bond's
// templates over that step's destination members. Only what blocks, dimensions or the absorbed
// site fix is planned on the bond's critical path.
class PlannedSweep {
public:
    // Builds the states the first sweep reads on `engine`, which outlives the sweep
    // (`initial_progress` reports each step's source and destination layouts of the first sweep's
    // right boundaries).
    PlannedSweep(
        std::shared_ptr<const BoundaryCoefficientPlan> plan, std::span<const PG> irreps,
        std::span<const TaggedTerm> terms, std::span<const MpsTensor> sites, PlannedBackend& engine,
        bool first_rightward, std::shared_ptr<vm::execution::TaskExecutor> executor,
        const std::function<void(std::size_t, bool, const BatchedLayout&)>& initial_progress = {},
        bool defer_initial_boundaries = false);

    // Joins planning, retains the moving left state and rebuilds just the current right state.
    void replace_suffix(std::span<const MpsTensor> sites, std::size_t cut);
    void start_sweep(std::span<const MpsTensor> sites, bool rightward);
    // Plans and prepares the action of bond (first, first + 1) in `basis`.
    void prepare(std::size_t first, bool rightward, const Su2PairCoupledBasis& basis);
    [[nodiscard]] ReducedBlockMatrix density(std::span<const TwoSiteTensor> roots,
                                             std::span<const double> weights, double noise,
                                             bool rightward);
    [[nodiscard]] PlannedBackend& engine() noexcept { return backend_; }
    // Moves the boundary past bond `first` (its isometry is in `sites`), storing the state it
    // leaves for the next sweep.
    void advance(std::span<const MpsTensor> sites, std::size_t first, bool rightward);

    struct PairExpectation {
        double expectation = 0.0; // <v|H|v> under the prepared action
        double norm_squared = 0.0;
    };
    [[nodiscard]] PairExpectation pair_expectation(const MpsTensor& left, const MpsTensor& right,
                                                   const Su2PairCoupledBasis& basis);
    void synchronize() { backend_.synchronize(); }
    [[nodiscard]] PlannedReport take_report();
    // Bytes of the states stored so far, and of the layouts they are read in.
    [[nodiscard]] std::size_t stored_bytes() const noexcept { return stored_bytes_; }
    [[nodiscard]] std::size_t read_bytes() const noexcept { return read_bytes_; }

private:
    struct Stored {
        PlannedHandle values; // the stored layout's (expansion.stored)
        BatchedLayout layout; // the layout it is read in
        BatchedAdjointExpansion expansion;
    };
    // Absorbs the next site into `sweep`'s state `values` (`symbolic` its next step); with `keep`,
    // stores the state it leaves.
    void step(BatchedSweep& sweep, PlannedHandle& values, std::span<const MpsTensor> sites,
              bool keep, BatchedSweep::SymbolicStep symbolic);
    // Planned ahead: the moving state's next step, and the templates of bond `first` in direction
    // `rightward` over `moving` (its moving side's classes and members).
    struct Ahead {
        std::optional<BatchedSweep::SymbolicStep> step;
        std::optional<std::pair<BatchedLayout, BatchedAdjointExpansion>> storage;
        double storage_plan_seconds = 0.0;
        std::size_t first = 0U;
        bool rightward = false;
        std::optional<BatchedActionTemplates> templates;
        std::optional<BatchedLayout> moving;
    };
    void join(); // the planning ahead, into ready_
    [[nodiscard]] std::pair<BatchedLayout, BatchedAdjointExpansion>
    canonical_storage(const BatchedLayout& layout, std::size_t cut, bool right) const;

    std::vector<PG> irreps_;
    std::shared_ptr<const BoundaryCoefficientPlan> plan_;
    std::shared_ptr<vm::execution::TaskExecutor> executor_;
    std::vector<std::vector<const TaggedTerm*>> residuals_;
    std::shared_ptr<StepRecords> records_;
    PlannedBackend& backend_;
    std::vector<std::optional<Stored>> left_states_, right_states_;
    std::optional<BatchedSweep> moving_;
    PlannedHandle moving_values_;
    // The members the last prepared action read, per side: what a stored state keeps.
    std::optional<std::array<std::vector<OperatorIdentity>, 2U>> operand_members_;
    std::size_t stored_bytes_ = 0U, read_bytes_ = 0U;
    // The sweep's own planning lanes (the thread ahead, the step's compiles): the caller's executor
    // also serves work overlapping the step (the split's gauge propagation).
    std::shared_ptr<vm::execution::TaskExecutor> planning_;
    double storage_plan_seconds_ = 0.0;
    Ahead ready_;
    std::future<Ahead> ahead_; // last: joined before the members it reads go
};

} // namespace vibemaquis

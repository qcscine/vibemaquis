#pragma once

#include "dmrg/contraction/operator_boundary.hpp"
#include "dmrg/run/planned_sweep.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/run/su2_sweep_support.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "vibemaquis/progress.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace vibemaquis {

namespace dmrg_detail {

struct TimedCoefficientPlan {
    std::shared_ptr<BoundaryCoefficientPlan> plan;
    double seconds = 0.0;
};
[[nodiscard]] TimedCoefficientPlan
make_coefficient_plan(std::span<const PG> irreps, std::span<const TaggedTerm> terms,
                      const std::shared_ptr<vm::execution::TaskExecutor>& executor);

// One boundary-operator program sweep, with the engine chosen by the run backend.
class Su2SweepRoute {
public:
    // Reports initial host boundary steps: each right boundary step, with the root's start.
    struct InitialProgress {
        std::function<void(const ProgressEvent&)> emit;
        std::chrono::steady_clock::time_point started;
    };

    // Builds the boundaries the first sweep reads: right ones rightward, left ones leftward.
    Su2SweepRoute(std::span<MpsTensor> sites, std::shared_ptr<const BoundaryCoefficientPlan> plan,
                  std::span<const PG> irreps, std::span<const TaggedTerm> terms,
                  std::shared_ptr<vm::execution::TaskExecutor> executor, const DMRGOpts& opts,
                  const RunContext& execution, bool first_rightward,
                  const InitialProgress& progress = {});
    Su2SweepRoute(const Su2SweepRoute&) = delete;
    Su2SweepRoute& operator=(const Su2SweepRoute&) = delete;
    ~Su2SweepRoute();

    [[nodiscard]] double device_seconds() const noexcept { return device_seconds_; }
    [[nodiscard]] double initial_boundary_seconds() const noexcept {
        return initial_boundary_seconds_;
    }
    // The construction's driver-thread time by segment, and the engine's work in it.
    [[nodiscard]] const SegmentSeconds& setup_segments() const noexcept { return setup_segments_; }
    [[nodiscard]] const std::optional<ScalarGpuActionUpdateRecord>& setup_report() const noexcept {
        return setup_report_;
    }

    // Starts a sweep in its direction from the boundaries the last one left; the calls below
    // act on bonds of this sweep.
    void begin_sweep(bool rightward);
    // Whether bond (first, first + 1) is the sweep's last.
    [[nodiscard]] bool end_bond(std::size_t first) const noexcept {
        return rightward_ ? first + 2U == sites_.size() : first == 0U;
    }
    // Whether the split may gauge on another host thread while the boundary advances.
    [[nodiscard]] bool overlap_gauge(std::size_t first) const;
    // Available factorization providers for the split.
    [[nodiscard]] std::span<const DenseFactorizationProvider* const> factorizations();
    struct PairExpectation {
        double expectation = 0.0; // <v|H|v>
        double norm_squared = 0.0;
    };
    // <v|H|v> and <v|v> for the pair (left, right) under the prepared action.
    [[nodiscard]] PairExpectation pair_expectation(const MpsTensor& left, const MpsTensor& right,
                                                   const Su2PairCoupledBasis& basis);
    // At the sweep's end bond (first, first + 1), where every other site is an isometry, records
    // <psi|H|psi> from the rejoined centre pair under the bond's prepared action.
    void record_endpoint(std::size_t first, const Su2PairCoupledBasis& basis);
    // Moves the boundary past the split bond. Returns the seconds spent waiting for an
    // overlapped gauge, which `commit` completes.
    double advance(std::size_t first, SplitCommit* commit);
    // The engine's work since the last update.
    [[nodiscard]] std::optional<ScalarGpuActionUpdateRecord> finish_update();
    // The sweep's <psi|H|psi> recorded at its end bond (without the core energy).
    [[nodiscard]] double endpoint_expectation() const;
    // Waits for the sweep's device work and publishes its record.
    void synchronize();
    // Frees every boundary; the route is not used again.
    void release();

    [[nodiscard]] PlannedSweep& sweep() noexcept { return *sweep_; }

private:
    std::span<MpsTensor> sites_;
    std::shared_ptr<const BoundaryCoefficientPlan> plan_;
    std::span<const PG> irreps_;
    std::span<const TaggedTerm> terms_;
    std::shared_ptr<vm::execution::TaskExecutor> executor_;

    // Publishes the run's batched record: earlier routes' (a sequential run has one per root)
    // with this one's work so far.
    void publish();

    ScalarPhaseTiming* timing_;
    std::optional<ScalarBatchedGpuTimingRecord> earlier_;
    PlannedStatistics reported_; // the work the last update record covered
    PlannedStatistics baseline_; // the shared engine's statistics when this route began
    std::unique_ptr<PlannedSweep> sweep_;
    std::optional<double> endpoint_;
    bool rightward_ = true;
    double device_seconds_ = 0.0;
    double initial_boundary_seconds_ = 0.0;
    SegmentSeconds setup_segments_{};
    std::optional<ScalarGpuActionUpdateRecord> setup_report_;
};

} // namespace dmrg_detail
} // namespace vibemaquis

#pragma once

#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/extrapolation.hpp"
#include "dmrg/run/su2_sweep_route.hpp"
#include "dmrg/run/update_phase_clock.hpp"

namespace vibemaquis::dmrg_detail {

[[nodiscard]] inline bool sweep_rightward(std::size_t sweep, std::size_t origin = 0U) noexcept {
    return (sweep + origin) % 2U == 0U;
}

// The three public trace/progress forms describe the same sweep execution.
enum class SweepPublication { ground, constrained, state_avg };

struct SweepCapabilities {
    bool noise = false;
    bool stability = false;
    bool converge_after_noise = false;
};

struct SweepTruncation {
    std::size_t bond_dimension = 0U;
    double discarded_weight = 0.0;
    double discarded_fraction = 0.0;
    bool maximum_limited = false;
    double capacity_discarded_weight = 0.0;
};

struct SweepMeasurement {
    std::vector<double> energies;
    double norm_squared = 0.0;
    bool contraction_valid = true;
    std::vector<double> overlaps;
    double maximum_overlap = 0.0;
    bool overlap_accepted = true;
    bool order_accepted = true;
};

struct SweepDriverState {
    SweepEnergies objectives;
    std::vector<SweepEnergies> root_energies;
    std::vector<double> energies;
    std::optional<double> norm_squared;
    bool converged = false;
    bool objective_ever_converged = false;
    SweepDirection final_direction = SweepDirection::left_to_right;
    StabilityCursor stability;
};

struct SweepExtrapolation {
    struct Reference {
        std::vector<MpsTensor> sites;
        double norm_squared = 0.0;
        double energy = 0.0;
    };
    std::optional<Reference> reference;
    std::vector<std::size_t> caps;
    std::size_t point = 0U;
    std::size_t sweeps = 0U;
};

// Only local vector construction, representation and truncation differ. The driver owns
// all sweep control, the route, solves, residual gates, accounting and publication order.
class Su2LocalStrategy {
public:
    virtual ~Su2LocalStrategy() = default;
    virtual SweepCapabilities capabilities() const = 0;
    virtual const TwoSiteTensor& merge(std::size_t sweep, std::size_t first, bool rightward) = 0;
    virtual std::vector<std::vector<double>> initial(const Su2PairCoupledBasis& basis) = 0;
    virtual std::vector<std::vector<double>> constraints(const Su2PairCoupledBasis&) { return {}; }
    virtual std::vector<double> probe_initial(const Su2PairCoupledBasis& basis, std::uint64_t seed,
                                              std::size_t sweep, std::size_t first) = 0;
    virtual std::vector<std::vector<double>> retry_initial(const Su2PairCoupledBasis&,
                                                           const BatchedSolve& solved,
                                                           std::vector<double> probe) = 0;
    virtual void solution(const Su2PairCoupledBasis& basis, BatchedSolve& solved) = 0;
    virtual void white(PlannedSweep& sweep, const Su2PairCoupledBasis& basis,
                       const BatchedSolve& solved, bool rightward, double weight) = 0;
    virtual void split(const Su2PairCoupledBasis& basis, const BatchedSolve& solved, bool rightward,
                       const TruncationLimits& limits, SplitExecution execution,
                       double tolerance) = 0;
    virtual const SplitTiming& split_timing() const = 0;
    virtual void gauge(std::size_t first, bool rightward, SplitExecution execution,
                       bool overlap) = 0;
    virtual SplitCommit* commit() { return nullptr; }
    virtual void endpoint(Su2SweepRoute& route, std::size_t first, bool rightward,
                          const Su2PairCoupledBasis& basis) = 0;
    virtual void advanced(std::size_t first, bool rightward) = 0;
    virtual void finish_update() = 0;
    virtual SweepTruncation truncation(std::size_t root) const = 0;
    virtual std::size_t retained_full_dimension(bool rightward) const = 0;
    virtual SweepMeasurement measure(Su2SweepRoute& route, double core_energy) = 0;
    virtual void assess(SweepMeasurement&) {}
    // Makes the state/checkpoint extras for this representation available to the writer.
    virtual double checkpoint_state(std::size_t next_sweep, const SweepDriverState& state,
                                    ChkpRuntime& runtime) = 0;
};

// Single-state representation: a pair-basis split for the ground root and a sequential
// tensor split for a constrained root. Keeping both numerical splits preserves trajectories.
class Su2SingleRootStrategy : public Su2LocalStrategy {
public:
    Su2SingleRootStrategy(std::span<MpsTensor> sites, std::span<const LocalAlgebra> algebra,
                          bool pair_split)
        : sites_(sites), algebra_(algebra), pair_split_(pair_split) {}
    SweepCapabilities capabilities() const override {
        return {pair_split_, pair_split_, pair_split_};
    }
    std::vector<std::vector<double>> initial(const Su2PairCoupledBasis& basis) override;
    std::vector<double> probe_initial(const Su2PairCoupledBasis& basis, std::uint64_t seed,
                                      std::size_t sweep, std::size_t first) override;
    std::vector<std::vector<double>> retry_initial(const Su2PairCoupledBasis&,
                                                   const BatchedSolve& solved,
                                                   std::vector<double> probe) override;
    void solution(const Su2PairCoupledBasis& basis, BatchedSolve& solved) override;
    void white(PlannedSweep& sweep, const Su2PairCoupledBasis& basis, const BatchedSolve& solved,
               bool rightward, double weight) override;
    void split(const Su2PairCoupledBasis& basis, const BatchedSolve& solved, bool rightward,
               const TruncationLimits& limits, SplitExecution execution, double tolerance) override;
    const SplitTiming& split_timing() const override { return split_->timing; }
    void gauge(std::size_t first, bool rightward, SplitExecution execution, bool overlap) override;
    SplitCommit* commit() override { return commit_.get(); }
    void endpoint(Su2SweepRoute& route, std::size_t first, bool rightward,
                  const Su2PairCoupledBasis& basis) override;
    void advanced(std::size_t first, bool rightward) override;
    void finish_update() override;
    SweepTruncation truncation(std::size_t) const override;
    std::size_t retained_full_dimension(bool rightward) const override;
    SweepMeasurement measure(Su2SweepRoute& route, double core_energy) override;
    double checkpoint_state(std::size_t, const SweepDriverState& state, ChkpRuntime&) override;

protected:
    std::span<MpsTensor> sites_;
    std::span<const LocalAlgebra> algebra_;
    std::optional<TwoSiteTensor> pair_;
    std::size_t first_ = 0U;

private:
    bool pair_split_;
    std::optional<TwoSiteTensor> solution_;
    std::optional<ReducedBlockMatrix> density_;
    std::optional<TwoSiteSplitResult> split_;
    std::unique_ptr<SplitCommit> commit_;
};

struct SweepDriver {
    const Su2PreparedDMRG& prepared;
    const DMRGOpts& opts;
    RootSetControl& progress;
    RunContext& execution;
    std::span<MpsTensor> sites;
    std::span<RootResult> roots;
    Su2SweepRoute* route;
    Su2LocalStrategy& local;
    SweepPublication publication;
    std::size_t first_sweep = 0U;
    std::size_t sweep_origin = 0U;
    std::chrono::steady_clock::time_point started;
    std::span<const double> weights = {};
    bool warmup = false;
    SweepExtrapolation* extrapolation = nullptr;

    void run(SweepDriverState& state);
};

} // namespace vibemaquis::dmrg_detail

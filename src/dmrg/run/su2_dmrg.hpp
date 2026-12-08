#pragma once

#include "dmrg/contraction/operator_boundary.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/run/noise_schedule.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "io/checkpoint.hpp"

#include "execution/task_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vibemaquis {
class BoundaryCoefficientPlan;
}

namespace vibemaquis::dmrg_detail {
struct PreparedDMRGInput;

[[nodiscard]] inline std::size_t converging_sweeps(const DMRGOpts& opts) noexcept {
    return std::max(std::size_t{1U}, noise_sweeps(opts.noise) + converging_sweeps_after_noise);
}
[[nodiscard]] inline TruncationLimits sweep_limits(const DMRGOpts& opts,
                                                   std::size_t sweep) noexcept {
    const auto entry = [sweep](const std::vector<std::size_t>& schedule) {
        return schedule[std::min(sweep, schedule.size() - 1U)];
    };
    return {.minimum = entry(opts.min_bond_dims),
            .maximum = entry(opts.max_bond_dims),
            .discarded_weight_cutoff = opts.discarded_weight_cutoff};
}

struct RunRootCounts {
    std::size_t sweep;
    std::size_t warmup;
};
[[nodiscard]] inline RunRootCounts run_root_counts(const DMRGOpts& opts) noexcept {
    return {opts.excited_method == MultiRootMethod::state_avg ? opts.nroots : 1U,
            opts.warmup_roots >= 2U && !opts.chkp.restart ? opts.warmup_roots : 0U};
}

struct Su2OrthogonalRootResult {
    std::vector<MpsTensor> state;
    double norm_squared = 0.0;
};

// SU(2)-specific immutable Hamiltonian snapshot shared by the sweep strategies.
// Each run owns its root MPS tensors.
class Su2PreparedDMRG {
public:
    ~Su2PreparedDMRG();
    Su2PreparedDMRG(const Su2PreparedDMRG&) = delete;
    Su2PreparedDMRG& operator=(const Su2PreparedDMRG&) = delete;
    Su2PreparedDMRG(Su2PreparedDMRG&&) noexcept = default;
    Su2PreparedDMRG& operator=(Su2PreparedDMRG&&) noexcept = default;

    [[nodiscard]] const std::string& integral_identity() const noexcept {
        return integral_identity_;
    }
    [[nodiscard]] std::span<const double> one_body_diagonal() const noexcept {
        return one_body_diagonal_;
    }
    [[nodiscard]] double one_site_energy() const noexcept { return one_site_energy_; }
    [[nodiscard]] std::span<const PG> irreps() const noexcept { return irreps_; }
    [[nodiscard]] std::span<const LocalAlgebra> algebra() const noexcept { return algebra_; }
    [[nodiscard]] std::span<const ReducedIndex> physical() const noexcept { return physical_; }
    [[nodiscard]] std::span<const TaggedTerm> terms() const noexcept {
        return coefficient_plan_->terms();
    }
    [[nodiscard]] const std::shared_ptr<vm::execution::TaskExecutor>& executor() const noexcept {
        return executor_;
    }
    [[nodiscard]] const std::shared_ptr<const BoundaryCoefficientPlan>&
    coefficient_plan() const noexcept {
        return coefficient_plan_;
    }
    [[nodiscard]] const ScalarPreparationTimingRecord& timing() const noexcept { return timing_; }
    // The run chose its orbital order before preparing (a Fiedler pre-run) in `seconds`.
    void record_orbital_ordering(double seconds, bool from_checkpoint) noexcept {
        timing_.orbital_order_wall_seconds = seconds;
        if (!from_checkpoint)
            timing_.total_wall_seconds += seconds;
    }
    [[nodiscard]] std::span<const double> init_occ() const noexcept { return init_occ_; }
    [[nodiscard]] ReducedCharge target() const noexcept { return target_; }
    [[nodiscard]] const Su2Topology& topology() const noexcept { return *topology_; }
    [[nodiscard]] const Su2BondCapacities& bond_capacities(std::size_t roots) const {
        return capacities_.at(roots);
    }
    [[nodiscard]] std::optional<RestartState> take_checkpoint() {
        return std::exchange(checkpoint_, std::nullopt);
    }

private:
    friend Su2PreparedDMRG prepare_su2_dmrg(::vibemaquis::DMRGOpts&, PreparedDMRGInput,
                                            InputSummary&);
    Su2PreparedDMRG() = default;

    std::string integral_identity_;
    std::vector<double> one_body_diagonal_;
    double one_site_energy_ = 0.0;
    std::vector<double> init_occ_;
    std::vector<PG> irreps_;
    std::vector<LocalAlgebra> algebra_;
    std::vector<ReducedIndex> physical_;
    std::shared_ptr<vm::execution::TaskExecutor> executor_;
    std::shared_ptr<const BoundaryCoefficientPlan> coefficient_plan_;
    ScalarPreparationTimingRecord timing_;
    std::optional<RestartState> checkpoint_;
    ReducedCharge target_{};
    std::shared_ptr<const Su2Topology> topology_;
    std::map<std::size_t, Su2BondCapacities> capacities_;
};

[[nodiscard]] Su2PreparedDMRG prepare_su2_dmrg(DMRGOpts& opts, PreparedDMRGInput input,
                                               InputSummary& summary);
[[nodiscard]] RunContext make_run_context(const DMRGOpts&, ChkpRuntime&);

// One-root ground specialization used by scalar and multi-root orchestration.
void run_su2_ground_root(const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                         RootSetControl& root_control, DMRGResult& result, RunContext execution);

[[nodiscard]] Su2OrthogonalRootResult run_su2_orthogonal_root(
    const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
    std::span<const std::span<const MpsTensor>> references, std::span<const double> reference_norms,
    std::size_t root, double overlap_tolerance, double root_order_tolerance, double previous_energy,
    RootSetControl& root_control, RunContext execution, RootResult& result);

} // namespace vibemaquis::dmrg_detail

#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/run/root_projections.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/run/su2_sweep_driver.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

using Clock = std::chrono::steady_clock;
using dmrg_detail::ValidationError;

class ConstrainedLocalStrategy final : public dmrg_detail::Su2SingleRootStrategy {
public:
    ConstrainedLocalStrategy(std::span<MpsTensor> sites, std::span<const LocalAlgebra> algebra,
                             PlannedBackend& engine, dmrg_detail::Su2RootProjections& projections,
                             std::span<const std::span<const MpsTensor>> references,
                             std::span<const double> norms, double overlap_tolerance,
                             double order_tolerance, double previous_energy)
        : Su2SingleRootStrategy(sites, algebra, false), engine_(engine), projections_(projections),
          references_(references), norms_(norms), overlap_tolerance_(overlap_tolerance),
          order_tolerance_(order_tolerance), previous_energy_(previous_energy) {}
    const TwoSiteTensor& merge(std::size_t, std::size_t first, bool) override {
        first_ = first;
        pair_.emplace(sites_[first], sites_[first + 1U]);
        return *pair_;
    }
    std::vector<std::vector<double>> constraints(const Su2PairCoupledBasis& basis) override {
        return projections_.vectors(first_, sites_, basis);
    }
    void advanced(std::size_t first, bool rightward) override {
        projections_.advanced(first, rightward, sites_);
        Su2SingleRootStrategy::advanced(first, rightward);
    }
    void assess(dmrg_detail::SweepMeasurement& result) override {
        result.overlaps.reserve(references_.size());
        for (std::size_t i = 0U; i < references_.size(); ++i) {
            const double cross = dmrg_detail::overlap(engine_, references_[i], sites_, algebra_);
            if (!std::isfinite(cross))
                throw std::runtime_error(
                    "SU2 orthogonal normalized overlap is nonfinite: reference " +
                    vm::base::text(i) + " cross overlap " + vm::base::text(cross));
            double value = 0.0;
            try {
                value =
                    dmrg_detail::absolute_normalized_overlap(cross, norms_[i], result.norm_squared);
                if (!std::isfinite(value))
                    throw std::runtime_error("nonfinite normalized overlap");
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    "SU2 orthogonal normalized overlap is nonfinite: reference " +
                    vm::base::text(i) + " cross overlap " + vm::base::text(cross) +
                    ", reference squared norm " + vm::base::text(norms_[i]) +
                    ", current squared norm " + vm::base::text(result.norm_squared) + " (" +
                    error.what() + ")");
            }
            result.overlaps.push_back(value);
            result.maximum_overlap = std::max(result.maximum_overlap, value);
        }
        result.overlap_accepted = result.maximum_overlap <= overlap_tolerance_;
        result.order_accepted = result.energies.front() + order_tolerance_ >= previous_energy_;
    }

private:
    PlannedBackend& engine_;
    dmrg_detail::Su2RootProjections& projections_;
    std::span<const std::span<const MpsTensor>> references_;
    std::span<const double> norms_;
    double overlap_tolerance_, order_tolerance_, previous_energy_;
};

dmrg_detail::Su2OrthogonalRootResult
run_su2_orthogonal_root_impl(const dmrg_detail::Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                             std::span<const std::span<const MpsTensor>> references,
                             std::span<const double> reference_norms, std::size_t root,
                             double overlap_tolerance, double root_order_tolerance,
                             double previous_energy, dmrg_detail::RootSetControl& root_control,
                             dmrg_detail::RunContext execution, RootResult& result) {
    dmrg_detail::Su2OrthogonalRootResult output;
    result.root_index = root;
    result.objective_kind = RootObjective::constrained;
    result.local_niterations = 0U;
    const auto started = Clock::now();
    const auto finish = [&] {
        result.wall_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    };
    {
        if (references.empty() || references.size() != reference_norms.size() || root == 0U)
            throw ValidationError("orthogonal root requires accepted lower-root references: root " +
                                  vm::base::text(root) + " has " +
                                  vm::base::text(references.size()) + " references and " +
                                  vm::base::text(reference_norms.size()) + " reference norms");
        for (const double norm : reference_norms)
            if (!std::isfinite(norm) || !(norm > 0.0))
                throw ValidationError("orthogonal reference norm is invalid: root " +
                                      vm::base::text(root) + " reference squared norm " +
                                      vm::base::text(norm));
        const auto algebra = prepared.algebra();
        const auto physical = prepared.physical();
        const auto& executor = prepared.executor();
        dmrg_detail::OperationRegion setup_region(OperationPhase::solve_setup);
        const auto setup_started = Clock::now();
        // A restart continues the checkpointed root at its sweep cursor.
        auto* chkp = execution.chkp;
        auto* restart = chkp != nullptr && chkp->restart ? &*chkp->restart : nullptr;
        if (restart != nullptr && (!restart->roots || restart->roots->active_root != root))
            throw ValidationError(
                "checkpoint does not continue this sequential root: root " + vm::base::text(root) +
                ", checkpoint " +
                (restart->roots ? "continues root " + vm::base::text(restart->roots->active_root)
                                : std::string("has no root-set record")));
        const std::size_t first_sweep = restart == nullptr ? 0U : restart->next_sweep;
        auto sites =
            restart == nullptr
                ? initialize_canonical_mps(physical, prepared.target(), opts.max_bond_dims.front(),
                                           0U, execution.seed, prepared.init_occ(),
                                           prepared.topology())
                : std::move(std::get<dmrg_detail::Su2RetainedState>(restart->capture.state).sites);

        const double mps_seconds =
            std::chrono::duration<double>(Clock::now() - setup_started).count();
        const std::size_t length = sites.size();
        if ((opts.execution.backend == Backend::CUDA) && length < 2U)
            throw ValidationError("SU2 CUDA execution supports only two-site updates: " +
                                  vm::base::text(length) + " site given in the orthogonal root");
        // Even sweeps run left to right: a sequential checkpoint's sweep origin is always zero
        // (read_checkpoint rejects any other).
        const bool first_rightward = dmrg_detail::sweep_rightward(first_sweep);
        // A restart that converged or used its sweeps needs no boundaries.
        std::optional<dmrg_detail::Su2SweepRoute> route;
        std::optional<dmrg_detail::Su2RootProjections> projections;
        if ((restart == nullptr || !restart->converged) && first_sweep < opts.max_sweeps) {
            auto plan = prepared.coefficient_plan();
            route.emplace(sites, std::move(plan), prepared.irreps(), prepared.terms(), executor,
                          opts, execution, first_rightward);
            projections.emplace(route->sweep().engine(), references, sites, algebra,
                                prepared.irreps(), first_rightward);
        }
        if (execution.phase_timing != nullptr)
            dmrg_detail::accumulate_setup(
                execution.phase_timing->setup,
                {.mps_wall_seconds = mps_seconds,
                 .initial_boundary_wall_seconds = route ? route->initial_boundary_seconds() : 0.0,
                 .device_wall_seconds = route ? route->device_seconds() : 0.0,
                 .total_wall_seconds =
                     std::chrono::duration<double>(Clock::now() - setup_started).count(),
                 .segment_seconds = route ? route->setup_segments() : dmrg_detail::SegmentSeconds{},
                 .cuda = route ? route->setup_report() : std::nullopt});
        result.updates.reserve(opts.max_sweeps * (length - 1U));
        result.sweeps.reserve(opts.max_sweeps);

        dmrg_detail::SweepDriverState sweep_state;
        if (restart != nullptr) {
            sweep_state.objectives.previous = restart->previous_energy;
            sweep_state.objectives.earlier = restart->earlier_energy;
            sweep_state.root_energies = {sweep_state.objectives};
            result.energy = restart->previous_energy;
            result.objective = restart->previous_energy;
            result.norm = std::sqrt(restart->capture.metadata.norm_squared);
            sweep_state.objective_ever_converged = restart->roots->objective_ever_converged;
            sweep_state.norm_squared = restart->capture.metadata.norm_squared;
            sweep_state.converged = restart->converged;
        }
        if (route) {
            ConstrainedLocalStrategy local(sites, algebra, route->sweep().engine(), *projections,
                                           references, reference_norms, overlap_tolerance,
                                           root_order_tolerance, previous_energy);
            dmrg_detail::SweepDriver{.prepared = prepared,
                                     .opts = opts,
                                     .progress = root_control,
                                     .execution = execution,
                                     .sites = sites,
                                     .roots = std::span(&result, 1U),
                                     .route = &*route,
                                     .local = local,
                                     .publication = dmrg_detail::SweepPublication::constrained,
                                     .first_sweep = first_sweep,
                                     .started = started}
                .run(sweep_state);
        }
        dmrg_detail::OperationRegion publication_region(OperationPhase::publication);
        const bool accepted = sweep_state.converged;
        const bool objective_ever_converged = sweep_state.objective_ever_converged;
        const double final_norm = sweep_state.norm_squared.value_or(0.0);

        if (!accepted && objective_ever_converged) {
            result.status = Status::validation_failed;
            result.message =
                "SU2 orthogonal root failed residual, overlap, or energy-order acceptance";
            finish();
            return output;
        }
        // Converged, or the last sweep's state published unconverged.
        result.status = accepted ? Status::converged : Status::max_sweeps;
        result.message = accepted
                             ? "SU2 sequential orthogonal root converged"
                             : "SU2 orthogonal physical energy did not converge before max_sweeps";
        output.norm_squared = final_norm;
        output.state = std::move(sites);
    }
    finish();
    return output;
}

} // namespace

dmrg_detail::Su2OrthogonalRootResult dmrg_detail::run_su2_orthogonal_root(
    const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
    std::span<const std::span<const MpsTensor>> references, std::span<const double> reference_norms,
    std::size_t root, double overlap_tolerance, double root_order_tolerance, double previous_energy,
    RootSetControl& root_control, RunContext execution, RootResult& result) {
    return run_su2_orthogonal_root_impl(prepared, opts, references, reference_norms, root,
                                        overlap_tolerance, root_order_tolerance, previous_energy,
                                        root_control, std::move(execution), result);
}

} // namespace vibemaquis

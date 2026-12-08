#include "dmrg/run/su2_dmrg.hpp"
#include "base/text.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/run/preflight.hpp"
#include "dmrg/run/su2_sweep_driver.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

using Clock = std::chrono::steady_clock;
using dmrg_detail::LocalConvergenceError;
using dmrg_detail::ValidationError;

class GroundLocalStrategy final : public dmrg_detail::Su2SingleRootStrategy {
public:
    using Su2SingleRootStrategy::Su2SingleRootStrategy;
    const TwoSiteTensor& merge(std::size_t, std::size_t first, bool) override {
        first_ = first;
        pair_.emplace(TwoSiteTensor::shape_for(sites_[first], sites_[first + 1U]));
        return *pair_;
    }
};

void run_su2_ground_root_impl(const dmrg_detail::Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                              dmrg_detail::RootSetControl& root_control, DMRGResult& result,
                              dmrg_detail::RunContext execution) {
    const auto started = root_control.started();
    auto& root = result.roots.front();
    root.initial_requested_bond_dimension = 0U;
    root.initial_retained_bond_dimension = 0U;
    root.initial_retained_full_bond_dimension = 0U;
    root.initial_structural_minimum_exceeded_cap = false;
    dmrg_detail::OperationRegion setup_region(OperationPhase::solve_setup);
    const auto setup_started = Clock::now();
    if (execution.phase_timing != nullptr)
        execution.phase_timing->preparation = prepared.timing();
    if (execution.phase_timing != nullptr)
        execution.phase_timing->preparation.ci_deas_pilot_wall_seconds =
            detail::DMRGFrontendAccess::ci_deas_pilot_seconds(opts);
    double mps_seconds = 0.0;
    const auto finish = [&] {
        root.wall_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        result.status = root.status;
        result.message = root.message;
        root.objective = root.energy;
    };
    if (execution.state_capture != nullptr)
        *execution.state_capture = {};
    {
        if (opts.execution.backend == Backend::CUDA && prepared.physical().size() == 1U)
            throw ValidationError("SU2 CUDA execution supports only two-site updates: " +
                                  vm::base::text(prepared.physical().size()) + " site given");
        const auto& executor = prepared.executor();
        const auto irreps = prepared.irreps();
        const auto algebra = prepared.algebra();
        const auto physical = prepared.physical();
        const auto target = prepared.target();
        auto* chkp = execution.chkp;
        auto* restart = chkp != nullptr && chkp->restart ? &*chkp->restart : nullptr;
        const bool continued = restart != nullptr && restart->kind == RestartKind::continued;
        const std::size_t first_sweep = restart == nullptr ? 0U : restart->next_sweep;
        const std::size_t sweep_origin = chkp != nullptr ? chkp->sweep_origin : 0U;
        const auto initial_bond_dimension = opts.max_bond_dims.front();
        const auto mps_started = Clock::now();
        auto sites =
            restart != nullptr
                ? std::move(std::get<dmrg_detail::Su2RetainedState>(restart->capture.state).sites)
            : execution.initial_state != nullptr
                ? std::move(
                      std::get<dmrg_detail::Su2RetainedState>(execution.initial_state->state).sites)
                : initialize_canonical_mps(physical, target, initial_bond_dimension, 0U,
                                           execution.seed, prepared.init_occ(),
                                           prepared.topology());

        mps_seconds = std::chrono::duration<double>(Clock::now() - mps_started).count();
        dmrg_detail::SweepEnergies sweep_energies;
        std::optional<double> final_norm_squared;
        bool sweep_converged = false;
        if (continued) {
            if (first_sweep > 0U) { // its completed sweeps' energy stands until a sweep completes
                sweep_energies.previous = restart->previous_energy;
                root.energy = restart->previous_energy;
            }
            sweep_energies.earlier = restart->earlier_energy;
            final_norm_squared = restart->capture.metadata.norm_squared;
            // A converged checkpoint sweeps again, so that an extrapolation has its converged
            // point.
            sweep_converged = restart->converged && !opts.extrapolate.enabled();
        }
        root.initial_requested_bond_dimension =
            dmrg_detail::sweep_limits(opts, first_sweep).maximum;
        const auto record_initial = [&](const ReducedIndex& index) {
            const auto reduced = reduced_bond_dimension(index);
            const auto full = full_bond_dimension(index);
            *root.initial_retained_bond_dimension =
                std::max(*root.initial_retained_bond_dimension, reduced);
            *root.initial_retained_full_bond_dimension =
                std::max(*root.initial_retained_full_bond_dimension, full);
            *root.initial_structural_minimum_exceeded_cap |=
                reduced > *root.initial_requested_bond_dimension;
        };
        record_initial(sites.front().left_index());
        for (const auto& site : sites)
            record_initial(site.right_index());

        const bool emit_events = root_control.has_callback();
        const auto emit_progress = [&](const ProgressEvent& event) { root_control.emit(event); };
        // Ground-root updates execute the boundary-operator programs in the pair basis.
        const auto& coefficient_plan = prepared.coefficient_plan();
        // The boundary-operator route reports the bond dimensions of its own normal/complementary
        // decomposition, without building the generic MPO, computed beside the setup.
        dmrg_detail::Preflight preflight;
        const auto report_preflight = [&] {
            if (emit_events)
                emit_progress(dmrg_detail::progress_preflight_complete(
                    sites.size(), preflight.started()
                                      ? preflight.dimensions()
                                      : std::vector<std::size_t>(sites.size() + 1U, 1U)));
        };
        if (emit_events && coefficient_plan && sites.size() > 1U)
            preflight.start(coefficient_plan, irreps, prepared.terms(), executor->nlanes());
        if (sites.size() == 1U) {
            report_preflight();
            if (execution.phase_timing != nullptr)
                dmrg_detail::accumulate_setup(
                    execution.phase_timing->setup,
                    {.mps_wall_seconds = mps_seconds,
                     .preflight_prepare_wall_seconds = preflight.prepare_seconds(),
                     .preflight_wall_seconds = preflight.seconds(),
                     .preflight_wait_seconds = preflight.wait_seconds(),
                     .total_wall_seconds =
                         std::chrono::duration<double>(Clock::now() - setup_started).count()});
            double norm2 = 0.0;
            norm2 = dmrg_detail::overlap(execution.engine->get(), sites, sites, algebra);
            if (restart == nullptr) {
                if (!std::isfinite(norm2) || !(norm2 > 0.0))
                    throw std::runtime_error(
                        "SU2 exact one-orbital state has invalid norm: squared norm " +
                        vm::base::text(norm2));
                sites.front().scale(1.0 / std::sqrt(norm2));
                norm2 = dmrg_detail::overlap(execution.engine->get(), sites, sites, algebra);
            }
            const auto& integrals = prepared.integrals();
            const int electrons = integrals.nelec;
            const double energy = integrals.core_energy +
                                  static_cast<double>(electrons) * integrals.one_body(0U, 0U) +
                                  (electrons == 2 ? integrals.two_body(0U, 0U, 0U, 0U) : 0.0);
            if (!std::isfinite(norm2) || !(norm2 > 0.0) || !std::isfinite(energy))
                throw std::runtime_error(
                    "SU2 exact one-orbital contraction is nonfinite or nonpositive: squared norm " +
                    vm::base::text(norm2) + ", energy " + vm::base::text(energy));
            if (continued && (!dmrg_detail::finite_relative_consistent(
                                  norm2, restart->capture.metadata.norm_squared,
                                  dmrg_detail::rayleigh_consistency_tolerance) ||
                              !dmrg_detail::finite_relative_consistent(
                                  energy, restart->previous_energy,
                                  dmrg_detail::rayleigh_consistency_tolerance)))
                throw std::runtime_error(
                    "SU2 exact one-orbital checkpoint is inconsistent: squared norm " +
                    vm::base::text(norm2) + " against checkpoint " +
                    vm::base::text(restart->capture.metadata.norm_squared) + ", energy " +
                    vm::base::text(energy) + " against checkpoint " +
                    vm::base::text(restart->previous_energy));
            root.energy = energy;
            root.norm = std::sqrt(norm2);
            if (chkp != nullptr)
                dmrg_detail::record_sweep(*chkp, std::span(&root, 1U));
            if (chkp != nullptr && chkp->options != nullptr && chkp->options->output.has_value()) {
                const auto metadata = dmrg_detail::make_wavefunction_metadata(
                    Sym::su2, opts.orbital_order, irreps, norm2);
                dmrg_detail::write_chkp(*chkp, *chkp->identity, metadata, sites, irreps, target, 0U,
                                        energy, std::nullopt, true);
            }
            root.status = Status::converged;
            root.message = "SU2 exact one-orbital sector evaluated";
            emit_progress(dmrg_detail::progress_dmrg_end(root.status));
            if (execution.state_capture != nullptr) {
                execution.state_capture->metadata = dmrg_detail::make_wavefunction_metadata(
                    Sym::su2, opts.orbital_order, irreps, norm2);
                execution.state_capture->state = dmrg_detail::Su2RetainedState{
                    std::move(sites), std::vector<PG>(irreps.begin(), irreps.end()), target};
            }
            finish();
            return;
        }
        if (sweep_converged || first_sweep == opts.max_sweeps) {
            report_preflight();
            if (execution.phase_timing != nullptr)
                dmrg_detail::accumulate_setup(
                    execution.phase_timing->setup,
                    {.mps_wall_seconds = mps_seconds,
                     .preflight_prepare_wall_seconds = preflight.prepare_seconds(),
                     .preflight_wall_seconds = preflight.seconds(),
                     .preflight_wait_seconds = preflight.wait_seconds(),
                     .total_wall_seconds =
                         std::chrono::duration<double>(Clock::now() - setup_started).count()});
            dmrg_detail::OperationRegion publication_region(OperationPhase::publication);
            root.status = sweep_converged ? Status::converged : Status::max_sweeps;
            root.message = sweep_converged ? "checkpoint already records convergence"
                                           : "checkpoint already reached max_sweeps";
            root.energy = sweep_energies.previous;
            root.norm = std::sqrt(*final_norm_squared);
            if (sweep_converged)
                emit_progress(dmrg_detail::progress_dmrg_end(root.status));
            if (execution.state_capture != nullptr) {
                execution.state_capture->metadata = dmrg_detail::make_wavefunction_metadata(
                    Sym::su2, opts.orbital_order, irreps, *final_norm_squared);
                execution.state_capture->state = dmrg_detail::Su2RetainedState{
                    std::move(sites), std::vector<PG>(irreps.begin(), irreps.end()), target};
            }
            finish();
            return;
        }
        const std::size_t length = sites.size();
        if (execution.phase_timing != nullptr && length > 1U) {
            const auto updates_per_sweep = length - 1U;
            execution.phase_timing->updates.reserve(opts.max_sweeps * updates_per_sweep);
        }

        dmrg_detail::Su2SweepRoute route(
            sites, coefficient_plan, irreps, prepared.terms(), executor, opts, execution,
            dmrg_detail::sweep_rightward(first_sweep, sweep_origin),
            {.emit = emit_events ? std::function<void(const ProgressEvent&)>(emit_progress)
                                 : std::function<void(const ProgressEvent&)>{},
             .started = started});
        report_preflight();
        if (execution.phase_timing != nullptr)
            dmrg_detail::accumulate_setup(
                execution.phase_timing->setup,
                {.mps_wall_seconds = mps_seconds,
                 .initial_boundary_wall_seconds = route.initial_boundary_seconds(),
                 .device_wall_seconds = route.device_seconds(),
                 .preflight_prepare_wall_seconds = preflight.prepare_seconds(),
                 .preflight_wall_seconds = preflight.seconds(),
                 .preflight_wait_seconds = preflight.wait_seconds(),
                 .total_wall_seconds =
                     std::chrono::duration<double>(Clock::now() - setup_started).count(),
                 .segment_seconds = route.setup_segments(),
                 .cuda = route.setup_report()});

        dmrg_detail::SweepDriverState sweep_state;
        sweep_state.objectives = sweep_energies;
        sweep_state.norm_squared = final_norm_squared;
        sweep_state.stability = continued ? restart->stability : dmrg_detail::StabilityCursor{};
        if (opts.stability_check)
            root.instabilities = sweep_state.stability.instabilities;
        dmrg_detail::SweepExtrapolation extrapolation;
        GroundLocalStrategy local(sites, algebra, true);
        dmrg_detail::SweepDriver{.prepared = prepared,
                                 .opts = opts,
                                 .progress = root_control,
                                 .execution = execution,
                                 .sites = sites,
                                 .roots = std::span(&root, 1U),
                                 .route = &route,
                                 .local = local,
                                 .publication = dmrg_detail::SweepPublication::ground,
                                 .first_sweep = first_sweep,
                                 .sweep_origin = sweep_origin,
                                 .started = started,
                                 .extrapolation = &extrapolation}
            .run(sweep_state);
        dmrg_detail::OperationRegion publication_region(OperationPhase::publication);
        sweep_converged = sweep_state.converged || extrapolation.reference.has_value();
        final_norm_squared = sweep_state.norm_squared;

        if (!sweep_converged) { // the last sweep's state, published unconverged
            root.status = Status::max_sweeps;
            root.message = "sweep convergence was not reached before max_sweeps";
            if (execution.state_capture != nullptr) {
                execution.state_capture->metadata = dmrg_detail::make_wavefunction_metadata(
                    Sym::su2, opts.orbital_order, irreps, *final_norm_squared);
                execution.state_capture->state = dmrg_detail::Su2RetainedState{
                    std::move(sites), std::vector<PG>(irreps.begin(), irreps.end()), target};
            }
            finish();
            return;
        }
        if (root.extrapolation && !root.extrapolation->skipped) {
            root.extrapolation->complete = extrapolation.point == extrapolation.caps.size();
            dmrg_detail::fit_extrapolation(*root.extrapolation, opts.energy_tol);
        }
        if (extrapolation.reference) {
            sites = std::move(extrapolation.reference->sites);
            final_norm_squared = extrapolation.reference->norm_squared;
            root.energy = extrapolation.reference->energy;
            root.norm = std::sqrt(extrapolation.reference->norm_squared);
        }

        root.status = Status::converged;
        root.message = "VibeMaquis DMRG converged with scalable MPS/MPO validation; "
                       "global eigen-residual and variance were not evaluated";
        emit_progress(dmrg_detail::progress_dmrg_end(root.status));
        if (succeeded(root.status) && execution.state_capture != nullptr) {
            if (!final_norm_squared)
                throw std::logic_error("converged SU2 DMRG state has no final norm: status " +
                                       vm::base::text(static_cast<int>(root.status)));
            execution.state_capture->metadata = dmrg_detail::make_wavefunction_metadata(
                Sym::su2, opts.orbital_order, irreps, *final_norm_squared);
            execution.state_capture->state = dmrg_detail::Su2RetainedState{
                std::move(sites), std::vector<PG>(irreps.begin(), irreps.end()), target};
        }
    }
    finish();
}

} // namespace

void dmrg_detail::run_su2_ground_root(const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                                      RootSetControl& root_control, DMRGResult& result,
                                      RunContext execution) {
    run_su2_ground_root_impl(prepared, opts, root_control, result, std::move(execution));
}

} // namespace vibemaquis

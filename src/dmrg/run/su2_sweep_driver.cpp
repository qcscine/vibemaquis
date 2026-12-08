#include "dmrg/run/su2_sweep_driver.hpp"
#include "base/text.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/tensor/ci_deas.hpp"
#include "io/fcidump.hpp"
#include <numeric>

#include "base/checked_arithmetic.hpp"
#include "base/gaussian.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "dmrg/runtime/timeline.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "execution/communicator.hpp"
#include "linalg/host.hpp"
#include "solver/vector_projection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <future>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace vibemaquis::dmrg_detail {
namespace {
using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point started) {
    return std::chrono::duration<double>(Clock::now() - started).count();
}
// The slowest device's stream seconds in an apply's phases (zero without devices): the host only
// enqueues a GPU apply, so its own clock does not time one.
double apply_stream_seconds(const DeviceTable& stream_seconds) {
    std::vector<double> device;
    for (const auto& [phase, seconds] : stream_seconds)
        if (phase == "gather" || phase == "stage1" || phase == "stage2" || phase == "finals" ||
            phase == "reduce") {
            device.resize(std::max(device.size(), seconds.size()));
            for (std::size_t d = 0U; d < seconds.size(); ++d)
                device[d] += seconds[d];
        }
    return device.empty() ? 0.0 : *std::max_element(device.begin(), device.end());
}
std::vector<double> normal_vector(std::size_t size, std::uint64_t seed, std::size_t sweep,
                                  std::size_t first) {
    auto engine = bond_engine(seed, sweep, first);
    std::vector<double> result(size);
    for (auto& value : result)
        value = vm::base::standard_normal(engine);
    return result;
}
} // namespace

std::vector<std::vector<double>> Su2SingleRootStrategy::initial(const Su2PairCoupledBasis& basis) {
    std::vector<std::vector<double>> result(1U, std::vector<double>(basis.scalar_size()));
    basis.join(sites_[first_], sites_[first_ + 1U], result.front());
    return result;
}
std::vector<double> Su2SingleRootStrategy::probe_initial(const Su2PairCoupledBasis& basis,
                                                         std::uint64_t seed, std::size_t sweep,
                                                         std::size_t first) {
    return normal_vector(basis.scalar_size(), seed, sweep, first);
}
std::vector<std::vector<double>> Su2SingleRootStrategy::retry_initial(const Su2PairCoupledBasis&,
                                                                      const BatchedSolve&,
                                                                      std::vector<double> probe) {
    return {std::move(probe)};
}
void Su2SingleRootStrategy::solution(const Su2PairCoupledBasis& basis, BatchedSolve& solved) {
    density_.reset();
    const auto& vector = solved.solved.eigenvectors.front();
    if (!pair_split_) {
        solution_.emplace(pair_->clone());
        basis.to_sequential(vector, *solution_);
        const double norm = frobenius_inner_product(solution_->data(), solution_->data());
        if (!std::isfinite(norm) || !(norm > 0.0))
            throw std::runtime_error("SU2 sequential local vector has invalid norm: norm " +
                                     vm::base::text(norm) + ", vector size " +
                                     vm::base::text(basis.scalar_size()));
    }
}
void Su2SingleRootStrategy::white(PlannedSweep& sweep, const Su2PairCoupledBasis& basis,
                                  const BatchedSolve& solved, bool rightward, double weight) {
    solution_.emplace(pair_->clone());
    basis.to_sequential(solved.solved.eigenvectors.front(), *solution_);
    density_.emplace(sweep.density(std::span(&*solution_, 1U), std::array{1.0}, weight, rightward));
}
void Su2SingleRootStrategy::split(const Su2PairCoupledBasis& basis, const BatchedSolve& solved,
                                  bool rightward, const TruncationLimits& limits,
                                  SplitExecution execution, double tolerance) {
    if (density_) {
        auto result = TwoSiteTensor::split_state_avg(std::span(&*solution_, 1U), std::array{1.0},
                                                     rightward ? SplitDirection::left_to_right
                                                               : SplitDirection::right_to_left,
                                                     limits, tolerance, execution, &*density_);
        result.shared_truncation.discarded_weight = result.discarded_weights.front();
        result.shared_truncation.discarded_fraction = result.discarded_fractions.front();
        split_.emplace(TwoSiteSplitResult{
            std::move(result.left.front()), std::move(result.right.front()),
            std::move(result.shared_truncation),
            rightward ? SplitDirection::left_to_right : SplitDirection::right_to_left,
            result.timing});
    } else if (pair_split_)
        split_.emplace(pair_->split_pair(basis, solved.solved.eigenvectors.front(),
                                         rightward ? SplitDirection::left_to_right
                                                   : SplitDirection::right_to_left,
                                         limits, execution));
    else
        split_.emplace(rightward ? solution_->split_l2r(limits, execution)
                                 : solution_->split_r2l(limits, execution));
}
void Su2SingleRootStrategy::gauge(std::size_t first, bool rightward, SplitExecution execution,
                                  bool overlap) {
    commit_ = std::make_unique<SplitCommit>(
        sites_, first, rightward, std::move(*split_),
        SplitCommit::Factorization{
            execution.executor, {execution.factorizations.begin(), execution.factorizations.end()}},
        overlap);
    split_.reset();
}
void Su2SingleRootStrategy::endpoint(Su2SweepRoute& route, std::size_t first, bool,
                                     const Su2PairCoupledBasis& basis) {
    route.record_endpoint(first, basis);
}
void Su2SingleRootStrategy::advanced(std::size_t, bool) {
    pair_.reset();
}
void Su2SingleRootStrategy::finish_update() {
    commit_.reset();
    solution_.reset();
}
SweepTruncation Su2SingleRootStrategy::truncation(std::size_t) const {
    const auto& value = commit_->split().truncation;
    return {value.bond_dimension, value.discarded_weight, value.discarded_fraction,
            value.maximum_limited, value.capacity_discarded_weight};
}
std::size_t Su2SingleRootStrategy::retained_full_dimension(bool rightward) const {
    return full_bond_dimension(rightward ? sites_[first_].right_index()
                                         : sites_[first_ + 1U].left_index());
}
SweepMeasurement Su2SingleRootStrategy::measure(Su2SweepRoute& route, double core_energy) {
    // On the run's engine: the sweep's states are unchanged by it.
    const double norm2 = overlap(route.sweep().engine(), sites_, sites_, algebra_);
    const double expectation = route.endpoint_expectation();
    return {.energies = {expectation / norm2 + core_energy},
            .norm_squared = norm2,
            .contraction_valid = std::isfinite(norm2) && norm2 > 0.0 && std::isfinite(expectation),
            .overlaps = {}};
}
double Su2SingleRootStrategy::checkpoint_state(std::size_t, const SweepDriverState& state,
                                               ChkpRuntime&) {
    return *state.norm_squared;
}

void SweepDriver::run(SweepDriverState& state) {
    OperationRegion sweep_region(OperationPhase::solve_sweeps);
    const bool ground = publication == SweepPublication::ground;
    const bool averaged = publication == SweepPublication::state_avg;
    const auto nroots = roots.size();
    const auto capabilities = local.capabilities();
    const auto counts = run_root_counts(opts);
    const auto& capacities = prepared.bond_capacities(warmup ? counts.warmup : counts.sweep);
    const double core_energy = core_energy_of_terms(prepared.terms());
    const bool ci_deas = opts.init_method == InitMethod::ci_deas;
    std::vector<int> reference;
    std::vector<std::size_t> priority;
    std::vector<CiDeasPath> previous_ci_paths;
    if (ci_deas) {
        const auto physical = prepared.physical();
        std::vector<double> diagonal(physical.size());
        for (std::size_t i = 0U; i < physical.size(); ++i)
            diagonal[i] = prepared.integrals().one_body(i, i);
        reference = ci_deas_reference(physical, diagonal, opts.orbital_order, prepared.target());
        const auto entropies = detail::DMRGFrontendAccess::ci_deas_entropies(opts);
        if (entropies.size() != physical.size())
            throw std::logic_error(
                "CI-DEAS pilot entropies are absent: " + vm::base::text(entropies.size()) +
                " entropies for " + vm::base::text(physical.size()) + " sites");
        priority.resize(physical.size());
        std::iota(priority.begin(), priority.end(), 0U);
        const auto original = [&](auto i) {
            return opts.orbital_order.empty() ? i : opts.orbital_order[i];
        };
        std::sort(priority.begin(), priority.end(), [&](auto a, auto b) {
            return std::pair{-entropies[original(a)], original(a)} <
                   std::pair{-entropies[original(b)], original(b)};
        });
    }
    if (state.root_energies.empty())
        state.root_energies.resize(nroots);
    if (state.energies.empty())
        state.energies.resize(nroots);
    for (std::size_t sweep = first_sweep;
         sweep < opts.max_sweeps && (ground || warmup || !state.converged); ++sweep) {
        const auto sweep_started = Clock::now();
        const bool rightward = sweep_rightward(sweep, sweep_origin);
        const auto& sector_capacities = capacities.directional(rightward);
        const auto direction =
            rightward ? SweepDirection::left_to_right : SweepDirection::right_to_left;
        const bool extrapolating = extrapolation != nullptr && extrapolation->reference.has_value();
        auto limits = sweep_limits(opts, sweep);
        if (extrapolating) {
            limits.maximum = extrapolation->caps[extrapolation->point];
            limits.minimum = std::min(limits.minimum, limits.maximum);
            ++extrapolation->sweeps;
        }
        const auto cap = limits.maximum;
        const auto update_start = roots.front().updates.size();
        std::vector<double> maximum_residuals(nroots, 0.0), maximum_discarded(nroots, 0.0);
        std::vector<double> last_residuals(nroots, 0.0), last_energies(nroots, 0.0);
        route->begin_sweep(rightward);
        state.final_direction = direction;
        (void)Timeline::current().take();
        const auto timed_from =
            execution.phase_timing != nullptr ? execution.phase_timing->updates.size() : 0U;
        for_each_bond(rightward, sites.size(), [&](std::size_t first) {
            CurrentUpdate::set("sweep " + vm::base::text(sweep) + ", bond " +
                               vm::base::text(first) +
                               (rightward ? ", left_to_right" : ", right_to_left"));
            const auto update_started = Clock::now();
            // shortcut: the counter is process-wide, so concurrent runs in one process share it.
            const auto svd_qr_retries = vm::linalg::svd_qr_retries();
            UpdatePhaseClock phases(execution.phase_timing != nullptr);
            Timeline::current().begin();
            std::optional<CiDeasStepRecord> ci_record;
            if (ci_deas && sweep == 0U) {
                if (!rightward)
                    throw std::logic_error(
                        "CI-DEAS first sweep must be rightward: sweep 0 runs " +
                        std::string(rightward ? "left_to_right" : "right_to_left"));
                const auto environment_started = Clock::now();
                auto environment = ci_deas_environment(prepared.physical(), prepared.target(),
                                                       sites[first].left_index(), first, reference,
                                                       priority, opts.init_ci_deas_excitation_level,
                                                       opts.max_bond_dims.front());
                ci_record.emplace();
                ci_record->candidate_capacity = environment.capacity;
                ci_record->unrestricted_capacity = environment.unrestricted_capacity;
                ci_record->environment_size = environment.paths.size();
                ci_record->activated_orbitals = environment.activated;
                ci_record->excitation_level = environment.excitation_level;
                ci_record->projected_guess_norm = install_ci_deas(
                    sites, first, environment, execution.seed + 2U * first, previous_ci_paths);
                ci_record->projected_guess = ci_record->projected_guess_norm > 0.0;
                previous_ci_paths = std::move(environment.paths);
                ci_record->environment_wall_seconds = seconds_since(environment_started);
                const auto boundary_started = Clock::now();
                route->sweep().replace_suffix(sites, first + 2U);
                ci_record->boundary_wall_seconds = seconds_since(boundary_started);
            }
            phases.start();
            std::optional<Timeline::Scope> segment(std::in_place, Segment::merge);
            const auto& pair = local.merge(sweep, first, rightward);
            phases.stop(&ScalarUpdatePhaseWallSeconds::merge);
            phases.start();
            segment.emplace(Segment::descriptor);
            const Su2PairCoupledBasis basis(pair);
            // The starting vectors are joined on their own thread while the bond prepares (the
            // strategy only reads its sites there).
            auto joining = std::async(std::launch::async, [&] { return local.initial(basis); });
            // Constraints are representation-dependent; their construction belongs to the
            // local strategy, while arena sizing and the solve always follow the same route.
            auto constraints = local.constraints(basis);
            route->sweep().prepare(first, rightward, basis);
            phases.stop(&ScalarUpdatePhaseWallSeconds::descriptor);
            phases.start();
            segment.emplace(Segment::solve);
            auto initial = joining.get();
            std::size_t napplies = 0U;
            double apply_seconds = 0.0;
            const auto account_apply = [&](const std::function<void()>& operation) {
                if (ground) {
                    ++napplies;
                    ++roots.front().physical_h_napplies;
                    if (napplies % progress_interval_matvecs == 0U)
                        progress.emit(progress_matvec(ProgressStage::matvec_progress, std::nullopt,
                                                      sweep, first, napplies));
                }
                Clock::time_point apply_started;
                if (ground && opts.progress_callback)
                    apply_started = Clock::now();
                operation();
                if (ground && opts.progress_callback)
                    apply_seconds += seconds_since(apply_started);
                if (!ground) {
                    ++napplies;
                    if (!averaged && progress.has_callback() &&
                        napplies % progress_interval_matvecs == 0U)
                        progress.emit(progress_matvec(ProgressStage::projected_matvec_progress,
                                                      roots.front().root_index, sweep, first,
                                                      napplies));
                }
            };
            auto& engine = route->sweep().engine();
            BatchedSolve solved;
            std::optional<double> stability_gap;
            // Every solve of the update (a stability probe and its retry included): each applies
            // the action once more for its independent residual.
            std::size_t solves = 1U;
            int iterations = 0;
            double residual_seconds = 0.0;
            try {
                solved = engine.solve(initial, constraints, execution.eigensolver, account_apply);
                iterations = solved.solved.niterations;
                residual_seconds = solved.residual_apply_wall_seconds;
                if (state.stability.pending && (!averaged || solved.solved.converged())) {
                    // State-average constructs its random sequential vector before testing the
                    // dimension; ground skips construction in a one-dimensional space.
                    std::vector<double> probe_start;
                    if (averaged || basis.scalar_size() > nroots)
                        probe_start = local.probe_initial(basis, execution.seed, sweep, first);
                    if (basis.scalar_size() > nroots) {
                        const std::array starts{std::move(probe_start)};
                        auto probe = engine.solve(starts, solved.solved.eigenvectors,
                                                  execution.eigensolver, account_apply);
                        ++solves;
                        iterations += probe.solved.niterations;
                        residual_seconds += probe.residual_apply_wall_seconds;
                        stability_gap =
                            probe.solved.eigenvalues.front() - solved.solved.eigenvalues.back();
                        if (*stability_gap < -opts.energy_tol) {
                            auto retry = local.retry_initial(
                                basis, solved, std::move(probe.solved.eigenvectors.front()));
                            solved = engine.solve(retry, constraints, execution.eigensolver,
                                                  account_apply);
                            ++solves;
                            iterations += solved.solved.niterations;
                            residual_seconds += solved.residual_apply_wall_seconds;
                        } else if (!probe.solved.converged())
                            throw LocalConvergenceError(
                                std::string(averaged ? "state-averaged stability probe did not "
                                                       "converge; the bond's stability is "
                                                       "unverified"
                                                     : "SU2 stability probe did not converge; "
                                                       "the bond's stability is unverified") +
                                ": status " +
                                vm::base::text(static_cast<int>(probe.solved.status)) + " after " +
                                vm::base::text(probe.solved.niterations) + " iterations");
                    }
                }
            } catch (const solver::ProjectedVectorCollapsed& error) {
                if (!averaged)
                    throw;
                throw LocalConvergenceError(error.what());
            }
            const auto& eigenvalues = solved.solved.eigenvalues;
            last_residuals = solved.independent_residual_norms;
            if (last_residuals.size() != nroots)
                throw std::runtime_error("multi-root residual count is invalid: " +
                                         vm::base::text(last_residuals.size()) + " residuals for " +
                                         vm::base::text(nroots) + " roots");
            const auto gate_values = [&] {
                std::string text =
                    ": status " + vm::base::text(static_cast<int>(solved.solved.status)) + ", " +
                    vm::base::text(solved.solved.niterations) + " iterations, residual norms";
                for (const double residual : last_residuals)
                    text += " " + vm::base::text(residual);
                return text + ", tolerance " + vm::base::text(execution.eigensolver.tolerance);
            };
            bool residuals_accepted = solved.solved.converged();
            for (std::size_t root = 0U; root < nroots; ++root) {
                last_energies[root] = eigenvalues[root] + core_energy;
                residuals_accepted &=
                    local_residual_accepted(solved.solved.converged(), last_energies[root],
                                            last_residuals[root], execution.eigensolver.tolerance);
            }
            double objective = last_energies.front();
            if (averaged) {
                objective = 0.0;
                for (std::size_t root = 0U; root < nroots; ++root)
                    objective = std::fma(weights[root], last_energies[root], objective);
            }
            if (ground) {
                roots.front().physical_h_napplies += solves;
                apply_seconds += residual_seconds;
            }
            // Emitted once the update's device report is in (finish_update).
            std::optional<EffectiveHamiltonianFlopsProgress> hv_progress;
            if (ground && opts.progress_callback) {
                const auto counts = engine.counts();
                const auto mac1 = static_cast<std::size_t>(counts.stage1 / 2.0);
                const auto mac2 = static_cast<std::size_t>((counts.stage2 + counts.finals) / 2.0);
                const auto maximum_bucket = static_cast<std::size_t>(counts.largest_chunk / 2.0);
                const auto maximum_lane = static_cast<std::size_t>(counts.largest_device / 2.0);
                const auto mac = vm::base::checked_add(mac1, mac2, "action cost overflow");
                const auto flops = vm::base::checked_multiply(mac, 2U, "action cost overflow");
                const auto total_mac =
                    vm::base::checked_multiply(mac, napplies + solves, "action cost overflow");
                const auto total_flops =
                    vm::base::checked_multiply(total_mac, 2U, "action cost overflow");
                hv_progress = EffectiveHamiltonianFlopsProgress{
                    .sweep_index = sweep,
                    .bond_index = first,
                    .first_stage_mac_per_apply = mac1,
                    .second_stage_mac_per_apply = mac2,
                    .output_nbuckets = counts.outputs,
                    .active_output_nbuckets = counts.outputs,
                    .maximum_bucket_cost = maximum_bucket,
                    .total_bucket_cost = mac1 + mac2,
                    .selected_nlanes = prepared.executor()->nlanes(),
                    .predicted_maximum_lane_load = maximum_lane,
                    .total_mac_per_apply = mac,
                    .total_flops_per_apply = flops,
                    .napplies = napplies + solves,
                    .total_mac = total_mac,
                    .total_flops = total_flops,
                    .apply_wall_seconds = apply_seconds,
                    .gflops_per_second = 0.0};
            }
            // Ground failure traces include the failed solve; other publications have always
            // rejected the solve before recording its update.
            const auto make_update = [&](std::size_t root) {
                RootUpdateTrace update;
                update.root_index = roots[root].root_index;
                update.sweep_index = sweep;
                update.bond_index = first;
                update.direction = direction;
                update.requested_bond_dimension = cap;
                update.energy = last_energies[root];
                update.objective = objective;
                update.objective_kind = roots[root].objective_kind;
                update.independent_residual_norm = last_residuals[root];
                update.physical_h_napplies = (root == 0U ? napplies : 0U) + solves;
                update.independent_residual_napplies = solves;
                if (ground)
                    update.nsolves = solves;
                update.local_niterations = root == 0U ? static_cast<std::size_t>(iterations) : 0U;
                if (!ground && !averaged) {
                    update.maximum_constraint_leakage = solved.maximum_leakage;
                    update.nconstraints = constraints.size();
                    update.numerical_constraint_rank = solved.projection.rank;
                }
                return update;
            };
            const auto account = [&](RootResult& root, const RootUpdateTrace& update) {
                if (!ground)
                    root.physical_h_napplies += update.physical_h_napplies;
                ++root.independent_residual_napplies;
                root.local_niterations =
                    root.local_niterations.value_or(0U) + *update.local_niterations;
                root.maximum_independent_residual_norm =
                    std::max(root.maximum_independent_residual_norm.value_or(
                                 update.independent_residual_norm),
                             update.independent_residual_norm);
            };
            if (ground) {
                const auto update = make_update(0U);
                account(roots.front(), update);
                if (!residuals_accepted) {
                    auto failure = update;
                    failure.wall_seconds = seconds_since(update_started);
                    roots.front().updates.push_back(failure);
                    progress.emit(progress_local_nonconvergence(sweep, first));
                }
            }
            if (!residuals_accepted) {
                if (ground)
                    throw LocalConvergenceError(
                        "local Davidson solve did not pass its residual gate" + gate_values());
                if (!averaged)
                    throw LocalConvergenceError(
                        "SU2 orthogonal local eigensolve or projected residual gate failed" +
                        gate_values());
                if (!solved.solved.converged())
                    throw LocalConvergenceError(
                        std::string(solved.solved.status == solver::SolveStatus::max_iterations
                                        ? "multi-root Davidson exhausted its cumulative apply limit"
                                        : "multi-root Davidson lost every expansion direction") +
                        gate_values());
                throw LocalConvergenceError(
                    "multi-root Davidson solve did not pass its residual gate" + gate_values());
            }
            const double noise = !extrapolating && sweep < opts.noise.size() &&
                                         !route->end_bond(first) && capabilities.noise
                                     ? opts.noise[sweep]
                                     : 0.0;
            if (!ground)
                local.solution(basis, solved);
            phases.stop(&ScalarUpdatePhaseWallSeconds::local_solve);
            phases.start();
            segment.emplace(Segment::split);
            if (ground)
                local.solution(basis, solved);
            if (noise > 0.0) {
                local.white(route->sweep(), basis, solved, rightward, noise);
                phases.stop(&ScalarUpdatePhaseWallSeconds::white);
                phases.start();
            }
            auto factorizations = route->factorizations();
            std::vector<const DenseFactorizationProvider*> density_factorizations;
            if (noise > 0.0 && !factorizations.empty()) {
                density_factorizations = factorizations_on_device(factorizations, 0U);
                factorizations = density_factorizations;
            }
            const SplitExecution split_execution{.executor = prepared.executor().get(),
                                                 .factorizations = factorizations,
                                                 .ranks = vm::execution::world()};
            auto bond_limits = limits;
            bond_limits.sector_capacities = &sector_capacities[first + 1U];
            local.split(basis, solved, rightward, bond_limits, split_execution,
                        execution.eigensolver.tolerance);
            const auto split_timing = local.split_timing();
            phases.stop(&ScalarUpdatePhaseWallSeconds::split);
            if (averaged)
                progress.emit(StateAvgGramCompleteProgress{});
            phases.start();
            segment.emplace(Segment::gauge);
            local.gauge(first, rightward, split_execution,
                        !averaged && route->overlap_gauge(first));
            phases.stop(&ScalarUpdatePhaseWallSeconds::gauge);
            phases.start();
            segment.emplace(Segment::boundary);
            if (route->end_bond(first))
                local.endpoint(*route, first, rightward, basis);
            const double gauge_wait = route->advance(first, local.commit());
            local.advanced(first, rightward);
            phases.stop(&ScalarUpdatePhaseWallSeconds::boundary);
            segment.reset();
            phases.transfer(gauge_wait, &ScalarUpdatePhaseWallSeconds::boundary,
                            &ScalarUpdatePhaseWallSeconds::gauge);
            auto gpu_action = route->finish_update();
            if (hv_progress) {
                if (gpu_action)
                    if (const auto seconds = apply_stream_seconds(gpu_action->stream_seconds);
                        seconds > 0.0)
                        hv_progress->apply_wall_seconds = seconds;
                const auto seconds = hv_progress->apply_wall_seconds;
                hv_progress->gflops_per_second =
                    seconds == 0.0 ? 0.0 : double(hv_progress->total_flops) / seconds / 1.0e9;
                progress.emit(progress_effective_hamiltonian_flops(*hv_progress));
            }
            const double wall = seconds_since(update_started);
            const auto& phase_seconds = phases.finish(wall);
            const auto segments = Timeline::current().take();
            auto rank_telemetry = collect_rank_telemetry(phase_seconds, segments, split_timing);
            if (execution.phase_timing != nullptr)
                execution.phase_timing->updates.push_back(
                    {.root = averaged ? std::nullopt : std::optional{roots.front().root_index},
                     .sweep = sweep,
                     .direction = direction,
                     .bond = first,
                     .phase_wall_seconds = phase_seconds,
                     .segment_seconds = segments,
                     .gpu_action = std::move(gpu_action),
                     .ci_deas = std::move(ci_record),
                     .rank_telemetry = std::move(rank_telemetry),
                     .svd_qr_retries = vm::linalg::svd_qr_retries() - svd_qr_retries});
            for (std::size_t root = 0U; root < nroots; ++root) {
                auto update = make_update(root);
                const auto truncation = local.truncation(root);
                update.retained_bond_dimension = truncation.bond_dimension;
                update.retained_full_bond_dimension = local.retained_full_dimension(rightward);
                update.discarded_weight = truncation.discarded_weight;
                update.discarded_fraction = truncation.discarded_fraction;
                update.capacity_discarded_weight = truncation.capacity_discarded_weight;
                update.maximum_limited = truncation.maximum_limited;
                update.wall_seconds = wall;
                update.stability_gap = stability_gap;
                roots[root].updates.push_back(update);
                if (!ground)
                    account(roots[root], update);
                maximum_residuals[root] = std::max(maximum_residuals[root], last_residuals[root]);
                maximum_discarded[root] =
                    std::max(maximum_discarded[root], truncation.discarded_weight);
            }
            if (averaged) {
                if (progress.has_callback()) {
                    StateAvgUpdateCompleteProgress event;
                    event.sweep_index = sweep;
                    event.direction = direction;
                    event.bond_index = first;
                    event.requested_bond_dimension = cap;
                    event.retained_bond_dimension =
                        roots.front().updates.back().retained_bond_dimension;
                    event.wall_seconds = wall;
                    event.stability_gap = stability_gap;
                    if (phases.enabled())
                        event.phase_wall_seconds = phase_seconds;
                    for (const auto& root : roots) {
                        const auto& update = root.updates.back();
                        event.energies.push_back(update.energy);
                        event.independent_residual_norms.push_back(
                            update.independent_residual_norm);
                        event.physical_h_napplies.push_back(update.physical_h_napplies);
                    }
                    progress.emit(event);
                }
            } else {
                const auto& update = roots.front().updates.back();
                progress.emit(progress_update_complete(
                    {.sweep_index = sweep,
                     .direction = direction,
                     .bond_index = first,
                     .requested_bond_dimension = cap,
                     .retained_bond_dimension = update.retained_bond_dimension,
                     .physical_h_napplies = update.physical_h_napplies,
                     .energy = update.energy,
                     .independent_residual_norm = update.independent_residual_norm,
                     .wall_seconds = wall,
                     .phase_wall_seconds =
                         phases.enabled() ? std::optional{phase_seconds} : std::nullopt,
                     .stability_gap = stability_gap}));
            }
            local.finish_update();
        });
        OperationRegion finalize_region(OperationPhase::solve_finalize);
        const auto finalize_started = Clock::now();
        auto measurement = local.measure(*route, core_energy);
        state.energies = measurement.energies;
        state.norm_squared = measurement.norm_squared;
        double objective = state.energies.front();
        if (averaged) {
            objective = 0.0;
            for (std::size_t root = 0U; root < nroots; ++root)
                objective = std::fma(weights[root], state.energies[root], objective);
        }
        {
            OperationRegion synchronization_region(OperationPhase::synchronization);
            route->synchronize();
        }
        // Under several ranks the run summary is rank 0's: every rank reports its own main
        // thread's segments of the sweep.
        if (const auto* ranks = vm::execution::world();
            execution.phase_timing != nullptr && ranks != nullptr && ranks->size() > 1U) {
            dmrg_detail::SegmentSeconds main{};
            for (auto u = timed_from; u < execution.phase_timing->updates.size(); ++u)
                for (std::size_t i = 0U; i < main.size(); ++i)
                    main[i] += execution.phase_timing->updates[u].segment_seconds[i];
            std::string line = "rank " + std::to_string(ranks->rank()) + " sweep " +
                               std::to_string(sweep) + " segments (s):";
            for (std::size_t i = 0U; i < main.size(); ++i)
                if (main[i] >= 0.05) { // numeric-literal: print threshold, seconds
                    // Appends, not one `+` chain: GCC 12 reports a false -Wrestrict on the chain.
                    line += ' ';
                    line += dmrg_detail::segment_names[i];
                    line += '=';
                    line += std::to_string(main[i]).substr(0U, 6U);
                }
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        if (execution.phase_timing != nullptr)
            execution.phase_timing->sweep_finalize_wall_seconds += seconds_since(finalize_started);
        if (!averaged) {
            if (!measurement.contraction_valid)
                throw std::runtime_error(
                    std::string(
                        ground ? "sweep produced a nonfinite or nonpositive MPS/MPO contraction"
                               : "SU2 orthogonal sweep contraction is nonfinite") +
                    ": sweep " + vm::base::text(sweep) + ", squared norm " +
                    vm::base::text(measurement.norm_squared));
            local.assess(measurement);
            // The endpoint expectation is of the state after the last split, the local energy of
            // the state before it: they agree up to the truncation error, which is first order in
            // the discarded weight, so the identity is checked only where that is negligible.
            const auto& updates = roots.front().updates;
            const bool endpoint_exact = updates.empty() || updates.back().discarded_weight <=
                                                               rayleigh_consistency_tolerance;
            if (endpoint_exact && !finite_relative_consistent(objective, last_energies.front(),
                                                              rayleigh_consistency_tolerance)) {
                const auto bond_context =
                    updates.empty() ? std::string{}
                                    : ", bond=" + vm::base::text(updates.back().bond_index);
                if (!ground)
                    throw std::runtime_error(
                        "SU2 orthogonal physical/objective consistency failed: objective " +
                        vm::base::text(objective) + ", local energy " +
                        vm::base::text(last_energies.front()) + ", tolerance " +
                        vm::base::text(rayleigh_consistency_tolerance) + bond_context);
                throw std::runtime_error(
                    "sweep energy disagrees with the global Rayleigh contraction: endpoint=" +
                    vm::base::text(objective) + ", local=" + vm::base::text(last_energies.front()) +
                    bond_context);
            }
        }
        const auto delta = state.objectives.round_trip_delta(objective);
        const bool objective_converged =
            sweep_converged(sweep + 1U,
                            extrapolating                       ? 0U
                            : capabilities.converge_after_noise ? converging_sweeps(opts)
                                                                : 1U,
                            delta, opts.energy_tol, !rightward);
        bool residual_accepted = true;
        if (publication == SweepPublication::constrained)
            residual_accepted = local_residual_accepted(true, objective, last_residuals.front(),
                                                        execution.eigensolver.tolerance);
        state.converged = objective_converged && residual_accepted &&
                          measurement.overlap_accepted && measurement.order_accepted;
        state.objective_ever_converged |= objective_converged;
        std::optional<StabilityCheckProgress> stability;
        if (state.stability.pending) {
            stability = tally_stability(std::span(roots.front().updates).subspan(update_start),
                                        opts.energy_tol);
            for (auto& root : roots)
                *root.instabilities += stability->instabilities;
            if (stability->instabilities > 0U)
                state.converged = false;
            state.stability.verified = stability->instabilities == 0U;
            state.stability.pending = false;
        } else if (!extrapolating && opts.stability_check && capabilities.stability &&
                   state.converged && !state.stability.verified) {
            state.converged = false;
            state.stability.pending = true;
        }
        state.stability.instabilities = roots.front().instabilities.value_or(0U);
        const double sweep_wall = seconds_since(sweep_started);
        std::size_t maximum_retained = 0U;
        double maximum_fraction = 0.0;
        for (std::size_t update = update_start; update < roots.front().updates.size(); ++update) {
            maximum_retained =
                std::max(maximum_retained, roots.front().updates[update].retained_bond_dimension);
            maximum_fraction =
                std::max(maximum_fraction, roots.front().updates[update].discarded_fraction);
        }
        for (std::size_t root = 0U; root < nroots; ++root) {
            RootSweepTrace trace;
            trace.root_index = roots[root].root_index;
            trace.sweep_index = sweep;
            trace.requested_bond_dimension = cap;
            trace.energy = state.energies[root];
            trace.energy_delta =
                ground ? delta : state.root_energies[root].round_trip_delta(state.energies[root]);
            state.root_energies[root].push(state.energies[root]);
            trace.objective = objective;
            trace.objective_delta = delta;
            trace.objective_kind = roots[root].objective_kind;
            trace.maximum_independent_residual_norm = maximum_residuals[root];
            trace.maximum_discarded_weight = maximum_discarded[root];
            trace.objective_converged = objective_converged;
            trace.residual_accepted = residual_accepted;
            trace.overlap_accepted = measurement.overlap_accepted;
            trace.order_accepted = measurement.order_accepted;
            trace.converged = state.converged;
            trace.wall_seconds = sweep_wall;
            if (ground) {
                trace.extrapolation = extrapolating;
                trace.nupdates = roots.front().updates.size() - update_start;
            }
            if (publication == SweepPublication::constrained) {
                trace.absolute_normalized_overlaps = measurement.overlaps;
                trace.maximum_absolute_normalized_overlap = measurement.maximum_overlap;
                roots[root].absolute_normalized_overlaps = measurement.overlaps;
            }
            if (stability)
                trace.stability_instabilities = stability->instabilities;
            roots[root].sweeps.push_back(trace);
            roots[root].energy = state.energies[root];
            if (!averaged)
                roots[root].norm = std::sqrt(measurement.norm_squared);
            if (!ground)
                roots[root].objective = objective;
            if (!averaged)
                roots[root].wall_seconds = seconds_since(started);
        }
        const auto earlier = state.objectives.previous;
        // Checkpoint records and progress callbacks see the completed sweep before they can
        // interrupt the run. The writer is common to every local representation.
        if (!ground)
            state.objectives.push(objective);
        if (execution.chkp != nullptr) {
            auto& runtime = *execution.chkp;
            record_sweep(runtime, roots);
            if (!extrapolating && runtime.options != nullptr && runtime.options->output) {
                OperationRegion checkpoint_region(OperationPhase::checkpoint_write);
                if (publication == SweepPublication::constrained)
                    runtime.roots->objective_ever_converged = state.objective_ever_converged;
                const auto norm2 = local.checkpoint_state(sweep + 1U, state, runtime);
                const auto metadata = make_wavefunction_metadata(Sym::su2, opts.orbital_order,
                                                                 prepared.irreps(), norm2);
                write_chkp(runtime, *runtime.identity, metadata, sites, prepared.irreps(),
                           prepared.target(), sweep + 1U, objective, earlier, state.converged,
                           state.stability);
            }
            commit_sweep_result(runtime);
        }
        if (averaged) {
            if (progress.has_callback()) {
                StateAvgSweepCompleteProgress event;
                event.sweep_index = sweep;
                event.requested_bond_dimension = cap;
                event.maximum_retained_bond_dimension = maximum_retained;
                event.energies = state.energies;
                event.maximum_independent_residual_norms = maximum_residuals;
                event.wall_seconds = sweep_wall;
                event.converged = !warmup && state.converged;
                event.stability = stability;
                progress.emit(event);
            }
        } else
            progress.emit(progress_sweep_complete(
                {.sweep_index = sweep,
                 .requested_bond_dimension = cap,
                 .maximum_retained_bond_dimension = maximum_retained,
                 .energy = objective,
                 .maximum_independent_residual_norm = maximum_residuals.front(),
                 .wall_seconds = sweep_wall,
                 .converged = state.converged,
                 .stability = stability}));
        if (ground)
            state.objectives.push(objective);
        if (!state.converged || warmup)
            continue;
        if (extrapolation == nullptr || !opts.extrapolate.enabled())
            break;
        auto& root = roots.front();
        ExtrapolationPoint point;
        point.bond_dim = cap;
        point.retained_bond_dim = maximum_retained;
        point.energy = objective;
        point.discarded_fraction = maximum_fraction;
        point.sweeps = extrapolating ? extrapolation->sweeps : root.sweeps.size();
        if (extrapolating) {
            root.extrapolation->points.push_back(point);
            progress.emit(ExtrapolationPointProgress{.bond_dimension = cap,
                                                     .sweeps = extrapolation->sweeps,
                                                     .energy = objective,
                                                     .discarded_fraction = maximum_fraction});
            extrapolation->sweeps = 0U;
            state.objectives = {};
            if (++extrapolation->point == extrapolation->caps.size())
                break;
            continue;
        }
        root.extrapolation.emplace();
        root.extrapolation->automatic = opts.extrapolate.automatic;
        root.extrapolation->points.push_back(point);
        if (maximum_fraction <=
            std::max(opts.discarded_weight_cutoff, negligible_discarded_fraction)) {
            root.extrapolation->skipped = true;
            root.extrapolation->complete = true;
            root.extrapolation->energy = objective;
            root.extrapolation->error = 0.0;
            break;
        }
        extrapolation->caps = opts.extrapolate.automatic
                                  ? automatic_extrapolation_bond_dims(maximum_retained)
                                  : opts.extrapolate.bond_dims;
        if (extrapolation->caps.empty())
            break;
        extrapolation->reference.emplace(SweepExtrapolation::Reference{});
        for (const auto& site : sites)
            extrapolation->reference->sites.push_back(site.clone());
        extrapolation->reference->norm_squared = measurement.norm_squared;
        extrapolation->reference->energy = objective;
        progress.emit(ExtrapolationBeginProgress{.reference_bond_dimension = maximum_retained,
                                                 .bond_dimensions = extrapolation->caps,
                                                 .automatic = opts.extrapolate.automatic});
        state.objectives = {};
    }
    CurrentUpdate::set({});
}
} // namespace vibemaquis::dmrg_detail

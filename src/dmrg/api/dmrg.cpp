#include "vibemaquis/dmrg.hpp"
#include "base/host_memory.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "io/fcidump.hpp"

#include "dmrg/api/application.hpp"
#include "dmrg/measurement/rdm_measurement.hpp"
#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/multi_root_engine.hpp"
#include "dmrg/run/noise_schedule.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/support/weights.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"
#include "vibemaquis/progress.hpp"
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>
#ifdef VM_ENABLE_CUDA
#include "dmrg/backend/cuda/device.hpp"
#endif
#include "dmrg/run/scalar_solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

namespace vibemaquis {

dmrg_detail::OperationClock*& dmrg_detail::active_operation() noexcept {
    static thread_local OperationClock* clock = nullptr;
    return clock;
}
OperationTiming& dmrg_detail::completed_operation() noexcept {
    static thread_local OperationTiming timing;
    return timing;
}

namespace {

using Clock = std::chrono::steady_clock;

std::vector<double> validated_weights(std::span<const double> weights, std::size_t nroots) {
    using dmrg_detail::WeightFailure;
    try {
        return dmrg_detail::normalize_weights(weights, nroots,
                                              dmrg_detail::WeightSupport::positive);
    } catch (const dmrg_detail::WeightError& error) {
        switch (error.failure()) {
        case WeightFailure::count:
            throw dmrg_detail::ValidationError("StateAvg weight count must equal nroots (" +
                                               std::string(error.what()) + ")");
        case WeightFailure::value:
        case WeightFailure::support:
            throw dmrg_detail::ValidationError("StateAvg weights must be finite and positive (" +
                                               std::string(error.what()) + ")");
        case WeightFailure::underflow:
            throw dmrg_detail::ValidationError("StateAvg normalized weight underflowed to zero (" +
                                               std::string(error.what()) + ")");
        case WeightFailure::normalization:
            break;
        }
        throw dmrg_detail::ValidationError("StateAvg weight normalization failed (" +
                                           std::string(error.what()) + ")");
    }
}

std::vector<double> validate(const DMRGOpts& opts, MultiRootMethod method) {
    dmrg_detail::validate_common_request_controls(opts);
    if (opts.warmup_roots >= 2U && opts.nroots > 1U)
        throw dmrg_detail::ValidationError(
            "dmrg.init.warmup.roots >= 2 requires dmrg.roots.count = 1: warmup roots " +
            vm::base::text(opts.warmup_roots) + ", roots count " + vm::base::text(opts.nroots));
    if (opts.execution.backend != Backend::CPU && opts.execution.backend != Backend::CUDA)
        throw dmrg_detail::ValidationError(
            "backend is invalid: " + vm::base::text(static_cast<int>(opts.execution.backend)) +
            ", expected CPU or CUDA");
    // The CPU backend runs on one process; several ranks would each repeat the whole run.
    if (const auto* world = vm::execution::world();
        opts.execution.backend == Backend::CPU && world != nullptr && world->size() > 1U)
        throw dmrg_detail::ValidationError(
            "several MPI ranks need backend = \"cuda\": " + vm::base::text(world->size()) +
            " ranks with backend = \"cpu\"");
    if (opts.execution.backend == Backend::CUDA) {
#ifndef VM_ENABLE_CUDA
        throw dmrg_detail::ValidationError("CUDA backend is not available in this build");
#else
        if (!opts.execution.gpu_devices.empty())
            validate_cuda_devices(opts.execution.gpu_devices);
#endif
    }

    if (opts.nroots == 1U && !opts.weights.empty())
        throw dmrg_detail::ValidationError("weights are invalid when nroots is one: " +
                                           vm::base::text(opts.weights.size()) + " weights given");
    if (opts.nroots > 1U && opts.extrapolate.enabled())
        throw dmrg_detail::ValidationError(
            "dmrg.extrapolation.bond_dims is valid only for one root: dmrg.roots.count is " +
            vm::base::text(opts.nroots));
    if (opts.nroots > 1U && method == MultiRootMethod::sequential && !opts.weights.empty())
        throw dmrg_detail::ValidationError(
            "weights are valid only for StateAvg: " + vm::base::text(opts.weights.size()) +
            " weights given with the sequential method");

    if (opts.nroots > 1U && method == MultiRootMethod::state_avg && !opts.weights.empty())
        return validated_weights(opts.weights, opts.nroots);
    return {};
}

// Notes on results to treat with care: what stopped or limited the run, and what to change.
std::vector<RunWarning> run_warnings(const DMRGOpts& opts, const DMRGResult& result) {
    const auto scientific = [](double value) {
        std::array<char, 32> text{};
        std::snprintf(text.data(), text.size(), "%.1e", value);
        return std::string(text.data());
    };
    const auto noise_sweeps = dmrg_detail::noise_sweeps(opts.noise);
    std::vector<RunWarning> warnings;
    if (opts.nroots > 1U && opts.excited_method == MultiRootMethod::sequential)
        warnings.emplace_back(WarningKind::experimental_method,
                              "excited_method \"sequential\" is experimental: roots can come out "
                              "of order or converge to states that are not eigenstates; check "
                              "them against \"state_avg\"");
    for (const auto& root : result.roots) {
        if (root.sweeps.empty())
            continue;
        const std::string prefix =
            result.roots.size() > 1U ? "Root " + std::to_string(root.root_index) + ": " : "";
        // The run's own last sweep, before any extrapolation sweeps.
        const auto& last = *std::find_if(root.sweeps.rbegin(), std::prev(root.sweeps.rend()),
                                         [](const auto& sweep) { return !sweep.extrapolation; });
        if (root.status == Status::max_sweeps) {
            warnings.emplace_back(
                WarningKind::max_sweeps,
                prefix + "max sweeps reached (with ΔE = " +
                    (last.energy_delta ? scientific(*last.energy_delta) : std::string("n/a")) +
                    "); energy is unconverged");
        }
        // The cap, not the cutoff, decided some of the final sweep's truncations.
        std::size_t limited = 0U;
        double fraction = 0.0;
        for (const auto& update : root.updates)
            if (update.sweep_index == last.sweep_index && update.maximum_limited) {
                ++limited;
                fraction = std::max(fraction, update.discarded_fraction);
            }
        if (limited > 0U)
            warnings.emplace_back(WarningKind::bond_dimension_limit,
                                  prefix + "Bond dim hit max at " + std::to_string(limited) +
                                      " bonds of the final sweep (with discarded fraction " +
                                      scientific(fraction) + " > cutoff " +
                                      scientific(opts.discarded_weight_cutoff) +
                                      "); energy may be unconverged, consider increasing it");
        // The largest rise between two sweeps without noise in the same direction (one round
        // trip apart) at one bond dimension: the two directions truncate differently, so
        // consecutive sweeps differ by a gap that is not a rise.
        double rise = 0.0;
        std::size_t after = 0U;
        for (std::size_t sweep = 2U; sweep < root.sweeps.size(); ++sweep) {
            const auto& before = root.sweeps[sweep - 2U];
            const auto& current = root.sweeps[sweep];
            if (before.sweep_index < noise_sweeps || current.extrapolation ||
                before.requested_bond_dimension != current.requested_bond_dimension)
                continue;
            if (const double change = current.energy - before.energy;
                change > opts.energy_tol && change > rise) {
                rise = change;
                after = sweep;
            }
        }
        if (rise > 0.0)
            warnings.emplace_back(
                WarningKind::energy_increase,
                prefix + "Energy rose (" + scientific(rise) + " between sweeps " +
                    std::to_string(root.sweeps[after - 2U].sweep_index) + " and " +
                    std::to_string(root.sweeps[after].sweep_index) +
                    " at D = " + std::to_string(root.sweeps[after].requested_bond_dimension) +
                    "); likely truncation, consider increasing bond dim");
        if (const auto& extrapolation = root.extrapolation;
            extrapolation && !extrapolation->skipped) {
            const auto& points = extrapolation->points;
            const auto bond_dim = [](const ExtrapolationPoint& point) {
                return "Bond Dim " + std::to_string(point.bond_dim);
            };
            if (!extrapolation->complete)
                warnings.emplace_back(WarningKind::extrapolation,
                                      prefix + "Extrapolation stopped at max_sweeps after " +
                                          std::to_string(points.size() - 1U) +
                                          " points; consider raising dmrg.sweeps.max");
            if (!extrapolation->energy) {
                warnings.emplace_back(
                    WarningKind::extrapolation,
                    prefix + "Extrapolation fit unavailable: too few distinct points, unresolved "
                             "discarded-fraction spread, excessive energy-tolerance amplification, "
                             "or nonfinite outputs");
            } else {
                if (*extrapolation->r_squared < 0.99) {
                    std::array<char, 32> text{};
                    std::snprintf(text.data(), text.size(), "%.3f", *extrapolation->r_squared);
                    warnings.emplace_back(WarningKind::extrapolation,
                                          prefix + "Extrapolation: R² = " + text.data() +
                                              " < 0.99; the points are not linear in the discarded "
                                              "fraction, so the error may be optimistic");
                }
                for (std::size_t point = 1U; point < points.size(); ++point)
                    if (points[point].discarded_fraction <= points[point - 1U].discarded_fraction)
                        warnings.emplace_back(
                            WarningKind::extrapolation,
                            prefix + "Extrapolation: max discarded does not grow from " +
                                bond_dim(points[point - 1U]) + " to " + bond_dim(points[point]) +
                                "; a point may be trapped");
                std::string outliers;
                double largest = 0.0;
                for (const auto& point : points)
                    if (point.residual && *extrapolation->error > 0.0 &&
                        std::abs(*point.residual) > *extrapolation->error / 5.0) {
                        if (!outliers.empty())
                            outliers += ", ";
                        outliers += std::to_string(point.bond_dim);
                        largest = std::max(largest, std::abs(*point.residual));
                    }
                if (!outliers.empty()) {
                    std::string warning = prefix;
                    warning += "Extrapolation: points at Bond Dim ";
                    warning += outliers;
                    warning += " deviate from the fit by up to ";
                    warning += scientific(largest);
                    warning += " Eh (> error/5); a point may be trapped";
                    warnings.emplace_back(WarningKind::extrapolation, std::move(warning));
                }
            }
        }
    }
    return warnings;
}

void clear_wavefunctions(DMRGResult& result) noexcept {
    for (auto& root : result.roots)
        root.wf.reset();
}

} // namespace

std::string_view to_string(Sym symmetry) noexcept {
    switch (symmetry) {
    case Sym::su2:
        return "su2";
    }
    return "unknown";
}

std::string_view to_string(MultiRootMethod method) noexcept {
    switch (method) {
    case MultiRootMethod::sequential:
        return "sequential";
    case MultiRootMethod::state_avg:
        return "state_avg";
    }
    return "unknown";
}

std::string_view to_string(RootObjective objective) noexcept {
    switch (objective) {
    case RootObjective::physical:
        return "physical";
    case RootObjective::constrained:
        return "constrained";
    case RootObjective::state_avg:
        return "state_avg";
    }
    return "unknown";
}

std::string_view to_string(WarningKind kind) noexcept {
    switch (kind) {
    case WarningKind::max_sweeps:
        return "max_sweeps";
    case WarningKind::bond_dimension_limit:
        return "bond_dimension_limit";
    case WarningKind::energy_increase:
        return "energy_increase";
    case WarningKind::extrapolation:
        return "extrapolation";
    case WarningKind::experimental_method:
        return "experimental_method";
    case WarningKind::restart:
        return "restart";
    }
    return "unknown";
}

std::string_view to_string(RestartKind kind) noexcept {
    switch (kind) {
    case RestartKind::continued:
        return "continued";
    case RestartKind::started:
        return "started";
    }
    return "unknown";
}

void detail::DMRGFrontendAccess::set_prepared_input(DMRGOpts& opts, PreparedInput input) noexcept {
    opts.prepared_input_ = std::move(input);
}

const detail::DMRGFrontendAccess::PreparedInput&
detail::DMRGFrontendAccess::prepared_input(const DMRGOpts& opts) noexcept {
    return opts.prepared_input_;
}

void detail::DMRGFrontendAccess::attach_fcidump_input(DMRGOpts& opts,
                                                      dmrg_detail::ParsedInput&& input) {
    set_prepared_input(opts, std::make_shared<const dmrg_detail::ParsedInput>(std::move(input)));
}
void detail::DMRGFrontendAccess::attach_direct_input(DMRGOpts& opts,
                                                     dmrg_detail::ParsedInput&& input) {
    attach_fcidump_input(opts, std::move(input));
}

std::vector<std::size_t> detail::DMRGFrontendAccess::fiedler_order(const DMRGResult& result,
                                                                   std::span<const double> weights,
                                                                   const Execution& execution,
                                                                   std::vector<double>* entropies) {
    const auto l = result.input.nsites;
    if (!weights.empty() && weights.size() != result.roots.size())
        throw std::runtime_error(
            "one Fiedler weight per root is required: " + vm::base::text(weights.size()) +
            " weights for " + vm::base::text(result.roots.size()) + " roots");
    // Relative to the largest, so a sum of large weights cannot overflow.
    const double largest =
        weights.empty() ? 1.0 : *std::max_element(weights.begin(), weights.end());
    double total = 0.0;
    for (std::size_t root = 0; root < result.roots.size(); ++root)
        total += weights.empty() ? 1.0 : weights[root] / largest;
    std::vector<double> mutual(l * l, 0.0);
    if (entropies != nullptr)
        entropies->assign(l, 0.0);
    for (std::size_t root = 0; root < result.roots.size(); ++root) {
        if (!result.roots[root].wf)
            throw std::runtime_error("a root has no wavefunction: root " + vm::base::text(root));
        const auto information = orb_q_info(*result.roots[root].wf, execution);
        const auto mutual_tensor = information.mutual_info();
        const auto values = mutual_tensor.values();
        const double weight = (weights.empty() ? 1.0 : weights[root] / largest) / total;
        if (entropies != nullptr) {
            const auto entropy = information.s1();
            for (std::size_t i = 0; i < l; ++i)
                (*entropies)[i] += weight * entropy.values()[i];
        }
        for (std::size_t i = 0; i < mutual.size(); ++i)
            mutual[i] += weight * values[i];
    }
    return measurement_detail::fiedler_order(mutual, l);
}

void detail::DMRGFrontendAccess::validate_common_controls(const DMRGOpts& opts) {
    dmrg_detail::validate_common_request_controls(opts);
}

void set_communicator(std::optional<int> mpi_fortran_handle) {
    (void)vm::execution::attach_world(mpi_fortran_handle);
}

WF detail::DMRGFrontendAccess::load_wf(std::string_view path, std::optional<std::size_t> root) {
    return vibemaquis::load_wf(path, root);
}

namespace {
DMRGResult run_impl(const DMRGOpts& given, DMRGResult output,
                    dmrg_detail::ScalarPhaseTiming* phase_timing,
                    const std::function<void(std::string_view)>& result_commit = {},
                    std::string_view result_configuration = {}) noexcept;

// What the request leaves to the FCIDUMP and a pre-run: the spin (absent: |MS2|) and, for
// fiedler_order with no orbital_order, the Fiedler order (a restart keeps its checkpoint's).
// The FCIDUMP is parsed once, for the run too. A failed pre-run is returned: it is the run's
// result. `ordering_seconds` is the time the order took.
std::optional<DMRGResult>
resolve_opts(DMRGOpts& opts, double& ordering_seconds, const dmrg_detail::ParsedInput& input,
             std::unique_ptr<dmrg_detail::CheckpointReader>& restart_reader) {
    const bool fiedler =
        opts.fiedler_order && opts.orbital_order.empty() && opts.init_method != InitMethod::chkp;
    const bool ci_deas = opts.init_method == InitMethod::ci_deas;
    if (!fiedler && !ci_deas)
        return std::nullopt;
    const auto started = Clock::now();
    const auto seconds = [&] {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    if (opts.chkp.restart) {
        dmrg_detail::OperationRegion phase(OperationPhase::checkpoint_load_validate);
        const dmrg_detail::CheckpointReadLimits limits{
            input.integrals.norb, opts.max_bond_dims.size(), opts.min_bond_dims.size()};
        restart_reader =
            std::make_unique<dmrg_detail::CheckpointReader>(opts.chkp.restart->string(), limits);
        const auto& stored = restart_reader->metadata();
        opts.orbital_order.assign(stored.identity.orbital_order.begin(),
                                  stored.identity.orbital_order.end());
        ordering_seconds = seconds();
        return std::nullopt;
    }
    // Never above the run's own largest bond dimension.
    const auto pilot_dim = opts.fiedler_bond_dim.value_or(512U);
    const auto bond_dim = opts.max_bond_dims.empty()
                              ? pilot_dim
                              : std::min(pilot_dim, *std::max_element(opts.max_bond_dims.begin(),
                                                                      opts.max_bond_dims.end()));
    auto pre = opts;
    if (!detail::DMRGFrontendAccess::prepared_input(pre))
        detail::DMRGFrontendAccess::attach_fcidump_input(
            pre, dmrg_detail::load_dmrg_input(opts, &input));
    pre.fiedler_order = false;
    pre.fiedler_bond_dim.reset();
    if (ci_deas) {
        pre.init_method = InitMethod::random;
        pre.init_ci_deas_excitation_level = DMRGOpts{}.init_ci_deas_excitation_level;
    }
    pre.warmup_roots = 1U;
    pre.max_bond_dims = {bond_dim};
    // The run's floor must not exceed the pre-run's cap.
    for (auto& floor : pre.min_bond_dims)
        floor = std::min(floor, bond_dim);
    pre.noise.resize(std::min<std::size_t>(pre.noise.size(), 2U));
    pre.stability_check = false;
    pre.extrapolate = {};
    // Sweeps until its first round-trip check (sweep 6, or 4 without noise), which an unbounded
    // energy tolerance passes.
    pre.energy_tol = std::numeric_limits<double>::max();
    pre.max_sweeps = 8U;
    pre.chkp = {};
    pre.progress_callback = nullptr;
    if (pre.nroots > 1U && pre.excited_method != MultiRootMethod::state_avg) {
        pre.excited_method = MultiRootMethod::state_avg;
        pre.weights.clear();
    }
    auto result = vibemaquis::run(pre);
    if (!published(result.status)) {
        result.message =
            (fiedler ? "Fiedler ordering pre-run: " : "CI-DEAS entropy pilot: ") + result.message;
        return result;
    }
    // Each root's mutual information, averaged with the state-average weights (equal otherwise).
    if (fiedler) {
        std::vector<double> entropies;
        opts.orbital_order = detail::DMRGFrontendAccess::fiedler_order(
            result, pre.weights, opts.execution, ci_deas ? &entropies : nullptr);
        if (ci_deas)
            detail::DMRGFrontendAccess::set_ci_deas_pilot(opts, std::move(entropies), seconds());
        ordering_seconds = seconds();
    } else {
        const auto info = orb_q_info(*result.roots.front().wf, opts.execution);
        const auto entropy = info.s1();
        std::vector<double> entropies(entropy.values().size());
        for (std::size_t i = 0U; i < entropies.size(); ++i)
            entropies[opts.orbital_order.empty() ? i : opts.orbital_order[i]] = entropy.values()[i];
        detail::DMRGFrontendAccess::set_ci_deas_pilot(opts, std::move(entropies), seconds());
    }
    return std::nullopt;
}

void record_failure(DMRGResult& output, std::exception_ptr error) noexcept {
    try {
        std::rethrow_exception(std::move(error));
    } catch (const dmrg_detail::ValidationError& error) {
        output.status = Status::validation_failed;
        output.message = error.what();
    } catch (const dmrg_detail::LocalConvergenceError& error) {
        output.status = Status::local_nonconvergence;
        output.message = error.what() + dmrg_detail::CurrentUpdate::suffix();
    } catch (const std::bad_alloc& error) {
        output.status = Status::runtime_failed;
        output.message = std::string("host memory allocation failed (") + error.what() + "; " +
                         vm::base::host_memory() + ")" + dmrg_detail::CurrentUpdate::suffix();
    } catch (const std::exception& error) {
        output.status = Status::runtime_failed;
        output.message = error.what() + dmrg_detail::CurrentUpdate::suffix();
    } catch (...) {
        output.status = Status::runtime_failed;
        output.message = "unknown DMRG facade failure" + dmrg_detail::CurrentUpdate::suffix();
    }
}

DMRGResult run_impl(const DMRGOpts& given, DMRGResult output,
                    dmrg_detail::ScalarPhaseTiming* phase_timing,
                    const std::function<void(std::string_view)>& result_commit,
                    std::string_view result_configuration) noexcept {
    dmrg_detail::OperationScope operation(OperationPhase::cleanup);
    const auto started = Clock::now();
    const auto finish = [&] { dmrg_detail::record_operation(output, operation.snapshot()); };
    try {
        [&] {
            dmrg_detail::ScalarPhaseTiming owned_timing;
            if (phase_timing == nullptr)
                phase_timing = &owned_timing;
            auto opts = [&] {
                dmrg_detail::OperationRegion input_region(OperationPhase::input);
                return given;
            }(); // its spin and orbital order resolved below
            auto input_request = dmrg_detail::prepare_dmrg_input(
                opts, detail::DMRGFrontendAccess::prepared_input(opts).get(),
                output.excited_method);
            output.checkpoint_fallback_reason = input_request.checkpoint_fallback_reason;
            double ordering_seconds = 0.0;
            std::unique_ptr<dmrg_detail::CheckpointReader> restart_reader;
            std::optional<DMRGResult> failed;
            {
                dmrg_detail::OperationRegion region(OperationPhase::preparation);
                failed = resolve_opts(opts, ordering_seconds, input_request.input, restart_reader);
            }
            if (failed) {
                failed->checkpoint_fallback_reason = std::move(output.checkpoint_fallback_reason);
                output = std::move(*failed);
                return;
            }
            const vm::linalg::SingleThreadedBlas single_threaded_blas;
            auto runtime = dmrg_detail::make_chkp_runtime(&opts.chkp, &opts.source);
            dmrg_detail::initialize_result_session(runtime, phase_timing, result_commit,
                                                   result_configuration);
            dmrg_detail::RootSetControl root_control(started, opts.progress_callback);
            auto prepared =
                dmrg_detail::prepare_su2_dmrg(opts, std::move(input_request), output.input);
            auto prepared_start = prepared.take_checkpoint();
            prepared.record_orbital_ordering(ordering_seconds, restart_reader != nullptr);
            phase_timing->preparation = prepared.timing();
            auto context = dmrg_detail::make_run_context(opts, runtime);
            context.initial_checkpoint = prepared_start ? &*prepared_start : nullptr;
            runtime.reader = std::move(restart_reader);
            std::optional<dmrg_detail::StateCapture> initial;
            const auto counts = dmrg_detail::run_root_counts(opts);
            if (counts.warmup != 0U) {
                const auto warm_started = Clock::now();
                dmrg_detail::OperationRegion warm_region(OperationPhase::warmup);
                auto warm = opts;
                const auto dim = opts.warmup_bond_dim.value_or(opts.max_bond_dims.front());
                warm.nroots = counts.warmup;
                warm.max_bond_dims = {dim};
                warm.min_bond_dims = {dim};
                warm.max_sweeps = opts.warmup_sweeps;
                warm.stability_check = false;
                warm.extrapolate = {};
                dmrg_detail::ChkpRuntime warm_runtime;
                auto warm_context = context;
                warm_context.chkp = &warm_runtime;
                warm_context.phase_timing = nullptr;
                initial.emplace();
                warm_context.state_capture = &*initial;
                DMRGResult averaged;
                averaged.input = output.input;
                averaged.weights = dmrg_detail::normalize_weights(
                    {}, warm.nroots, dmrg_detail::WeightSupport::positive);
                root_control.emit(WarmupBeginProgress{warm.nroots, warm.max_sweeps, dim});
                dmrg_detail::solve_state_avg(prepared, warm, root_control, warm_context, averaged,
                                             true, opts.max_bond_dims.front());
                if (averaged.warmup)
                    averaged.warmup->wall_seconds =
                        std::chrono::duration<double>(Clock::now() - warm_started).count();
                runtime.record.warmup = std::move(averaged.warmup);
                runtime.sweep_origin = opts.warmup_sweeps % 2U;
                context.initial_state = &*initial;
            }
            if (output.excited_method == MultiRootMethod::sequential) {
                dmrg_detail::solve_sequential(prepared, opts, root_control, context, output);
            } else {
                if (output.weights.empty())
                    output.weights = dmrg_detail::normalize_weights(
                        {}, opts.nroots, dmrg_detail::WeightSupport::positive);
                dmrg_detail::solve_state_avg(prepared, opts, root_control, context, output);
            }
            output.warnings = run_warnings(opts, output);
            output.warnings.insert(output.warnings.end(), runtime.restart_warnings.begin(),
                                   runtime.restart_warnings.end());
        }();
    } catch (...) {
        record_failure(output, std::current_exception());
    }
    dmrg_detail::CurrentUpdate::set({}); // a failed run's update must not name the next run's
    if (!published(output.status)) {
        clear_wavefunctions(output);
        if (output.excited_method == MultiRootMethod::state_avg) {
            for (auto& root : output.roots) {
                root.status = output.status;
                root.message = output.message;
            }
        } else if (!output.roots.empty() &&
                   (given.nroots == 1U || !succeeded(output.roots.back().status))) {
            output.roots.back().status = output.status;
            output.roots.back().message = output.message;
        }
    }
    finish();
    return output;
}
} // namespace

OperationTiming last_operation_timing() noexcept {
    return dmrg_detail::completed_operation();
}

DMRGResult run(const DMRGOpts& opts) noexcept {
    return detail::DMRGFrontendAccess::run(opts, nullptr);
}

bool detail::DMRGFrontendAccess::validate_controls(const DMRGOpts& opts,
                                                   DMRGResult& output) noexcept {
    output.symmetry = Sym::su2;
    output.excited_method = opts.excited_method;
    if (dmrg_detail::callback_active()) {
        output.status = Status::busy;
        output.message = "DMRG calls from a progress callback are not allowed";
        return false;
    }
    try {
        dmrg_detail::OperationRegion preparation(OperationPhase::preparation);
        output.excited_method = dmrg_detail::root_method(opts);
        output.weights = validate(opts, output.excited_method);
        return true;
    } catch (...) {
        record_failure(output, std::current_exception());
        return false;
    }
}

DMRGResult detail::DMRGFrontendAccess::run_validated(const DMRGOpts& opts,
                                                     DMRGResult output) noexcept {
    return run_impl(opts, std::move(output), nullptr);
}

DMRGResult
detail::DMRGFrontendAccess::run(const DMRGOpts& opts, dmrg_detail::ScalarPhaseTiming* phase_timing,
                                const std::function<void(std::string_view)>& result_commit,
                                std::string_view result_configuration) noexcept {
    dmrg_detail::OperationScope operation(OperationPhase::cleanup);
    DMRGResult output;
    if (validate_controls(opts, output))
        output =
            run_impl(opts, std::move(output), phase_timing, result_commit, result_configuration);
    dmrg_detail::record_operation(output, operation.snapshot());
    return output;
}

} // namespace vibemaquis

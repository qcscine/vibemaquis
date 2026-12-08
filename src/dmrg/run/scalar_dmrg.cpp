#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "vibemaquis/dmrg.hpp"

#include "dmrg/roots/root_publication.hpp"
#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/run/su2_sweep_route.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/support/errors.hpp"
#include "linalg/host.hpp"
#include "solver/local_eigensolver.hpp"

#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/run/multi_root_engine.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "io/integral_identity.hpp"
#include "vibemaquis/progress.hpp"
#include <cstdint>
#include <exception>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis {

dmrg_detail::WFMetadata dmrg_detail::make_wavefunction_metadata(const ::vibemaquis::DMRGOpts& opts,
                                                                std::span<const PG> irreps,
                                                                double norm_squared) {
    return make_wavefunction_metadata(Sym::su2, opts.orbital_order, irreps, norm_squared);
}

namespace {
using Clock = std::chrono::steady_clock;
using dmrg_detail::ValidationError;
constexpr double overlap_tolerance = 1.0e-8;
constexpr double root_order_tolerance = 1.0e-9;
} // namespace

dmrg_detail::Su2PreparedDMRG::~Su2PreparedDMRG() {
    OperationRegion cleanup(OperationPhase::cleanup);
    {
        OperationRegion host(OperationDetail::cleanup_host);
        coefficient_plan_.reset();
    }
    {
        OperationRegion threads(OperationDetail::cleanup_threads);
        executor_.reset();
    }
}

dmrg_detail::Su2PreparedDMRG dmrg_detail::prepare_su2_dmrg(::vibemaquis::DMRGOpts& opts,
                                                           PreparedDMRGInput request,
                                                           InputSummary& input) {
    const auto elapsed = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    OperationRegion preparation_region(OperationPhase::preparation);
    Su2PreparedDMRG prepared;
    const auto started = Clock::now();
    validate_order(opts.orbital_order, request.input.integrals.norb);
    request.input.integrals =
        permute_integrals(std::move(request.input.integrals), opts.orbital_order);
    if (!opts.orbital_order.empty()) {
        std::vector<PG> permuted;
        permuted.reserve(request.irreps.size());
        for (const auto orbital : opts.orbital_order)
            permuted.push_back(request.irreps[orbital]);
        request.irreps = std::move(permuted);
    }
    auto& parsed = request.input;
    const double input_seconds = request.input_seconds;
    const double checkpoint_seconds = request.checkpoint_seconds;
    prepared.checkpoint_ = std::move(request.checkpoint);
    {
        input.nsites = parsed.integrals.norb;
        input.header_nelec = parsed.integrals.nelec;
        input.header_ms2 = parsed.integrals.ms2;
        input.one_body_nrecords = parsed.one_body_nrecords;
        input.two_body_nrecords = parsed.two_body_nrecords;
        for (std::size_t i = 0; i < parsed.integrals.norb; ++i)
            input.orbital_order.push_back(opts.orbital_order.empty() ? i : opts.orbital_order[i]);
        if (opts.init_method == InitMethod::occ) {
            for (const auto orbital : input.orbital_order)
                prepared.init_occ_.push_back(opts.init_occ[orbital]);
        }
        prepared.integral_identity_ = chkp_integral_identity(opts, parsed.integrals);
        for (std::size_t i = 0U; i < parsed.integrals.norb; ++i)
            prepared.one_body_diagonal_.push_back(parsed.integrals.one_body(i, i));
        if (parsed.integrals.norb == 1U) {
            const auto electrons = parsed.integrals.nelec;
            prepared.one_site_energy_ =
                parsed.integrals.core_energy +
                static_cast<double>(electrons) * parsed.integrals.one_body(0U, 0U) +
                (electrons == 2 ? parsed.integrals.two_body(0U, 0U, 0U, 0U) : 0.0);
        }
        prepared.irreps_ = std::move(request.irreps);
        input.orbital_irreps.reserve(prepared.irreps_.size());
        for (const auto irrep : prepared.irreps_)
            input.orbital_irreps.push_back(irrep.irrep + 1U); // ORBSYM numbering

        prepared.executor_ = std::make_shared<vm::execution::TaskExecutor>(
            vm::execution::resolve_cpu_threads(opts.execution.cpu_threads));
        prepared.algebra_.reserve(prepared.irreps_.size());
        prepared.physical_.reserve(prepared.irreps_.size());
        for (const auto irrep : prepared.irreps_) {
            prepared.algebra_.emplace_back(irrep);
            prepared.physical_.push_back(prepared.algebra_.back().physical_index());
        }
        prepared.target_ = request.target;
        const auto counts = run_root_counts(opts);
        try {
            prepared.topology_ = make_su2_topology(prepared.physical_, prepared.target_);
            const auto dimension = exact_su2_sector_dimension(*prepared.topology_);
            if (prepared.physical_.size() == 1U && dimension != 1U)
                throw ValidationError(
                    "one-orbital SU2 target sector is not uniquely determined: sector dimension " +
                    vm::base::text(dimension) + ", expected 1");
            const auto nroots = std::max(opts.nroots, counts.warmup);
            if (nroots > dimension)
                throw ValidationError("requested roots exceed the exact SU2 sector dimension: " +
                                      vm::base::text(nroots) + " roots, dimension " +
                                      vm::base::text(dimension));
            (void)make_charge_legal_bonds(prepared.physical_, prepared.target_,
                                          opts.max_bond_dims.front(), prepared.init_occ_,
                                          *prepared.topology_);
        } catch (const std::invalid_argument& error) {
            throw ValidationError(error.what());
        }
        for (const auto roots : {counts.sweep, counts.warmup})
            if (roots != 0U && !prepared.capacities_.contains(roots))
                prepared.capacities_.emplace(
                    roots, make_su2_legal_bond_capacities(*prepared.topology_, roots));
    }

    prepared.timing_.input_transform_validate_wall_seconds =
        request.wall_seconds + elapsed(started) - input_seconds - checkpoint_seconds;
    (void)Timeline::current().take();
    Timeline::current().begin();
    const auto lowering_started = Clock::now();
    auto terms = lower_integrals(parsed.integrals, prepared.irreps_, prepared.executor_.get());
    parsed.integrals = {};
    prepared.timing_.lowering_wall_seconds = elapsed(lowering_started);
    prepared.timing_.lowering_segment_seconds = Timeline::current().take();
    prepared.timing_.input_wall_seconds = input_seconds;
    {
        Timeline::current().begin();
        auto [plan, seconds] = make_coefficient_plan(prepared.irreps_, terms, prepared.executor_);
        prepared.coefficient_plan_ = std::move(plan);
        prepared.timing_.coefficient_plan_wall_seconds = seconds;
        prepared.timing_.coefficient_plan_segment_seconds = Timeline::current().take();
    }
    prepared.timing_.total_wall_seconds =
        request.wall_seconds + elapsed(started) - checkpoint_seconds;
    return prepared;
}

dmrg_detail::RunContext dmrg_detail::make_run_context(const DMRGOpts& opts, ChkpRuntime& runtime) {
    RunContext context;
    context.eigensolver.max_iterations = static_cast<int>(opts.davidson_max_iterations);
    context.eigensolver.tolerance = opts.davidson_tol;
    context.phase_timing = runtime.timing;
    context.chkp = &runtime;
    context.engine = std::make_shared<RunEngine>(opts.execution);
    return context;
}

void dmrg_detail::validate_final_normalized_gram(PlannedBackend& backend,
                                                 std::span<const StateCapture> captures,
                                                 std::span<const LocalAlgebra> algebra) {
    const std::size_t nroots = captures.size();
    std::vector<std::vector<MpsTensor>> states(nroots);
    std::vector<double> norms(nroots);
    for (std::size_t root = 0U; root < nroots; ++root) {
        const auto normalize = [root](MpsTensor& site) {
            const double norm = site.norm();
            if (!std::isfinite(norm) || !(norm > 0.0))
                throw std::runtime_error("final root-set Gram norm is invalid: root " +
                                         vm::base::text(root) + " norm " + vm::base::text(norm));
            // Direct division also works when the norm's reciprocal is unrepresentable.
            for (auto& block : site.data().blocks())
                for (std::size_t i = 0U; i < block.values.size(); ++i)
                    block.values.data()[i] /= norm;
        };
        auto& state = states[root];
        for (const auto& site : std::get<Su2RetainedState>(captures[root].state).sites) {
            state.push_back(site.clone());
            normalize(state.back());
        }
        // Keep a unit centre as gauges move, rather than multiplying site normalization factors.
        for (std::size_t site = 0U; site + 1U < state.size(); ++site) {
            const auto gauge = state[site].left_normalize();
            state[site + 1U].absorb_left_gauge(gauge);
            normalize(state[site + 1U]);
        }
        norms[root] = overlap(backend, state, state, algebra);
        if (!std::isfinite(norms[root]) || !(norms[root] > 0.0))
            throw std::runtime_error("final root-set Gram norm is invalid: root " +
                                     vm::base::text(root) + " normalized squared norm " +
                                     vm::base::text(norms[root]));
    }
    std::vector<double> gram(nroots * nroots, 0.0);
    for (std::size_t i = 0U; i < nroots; ++i) {
        gram[i * nroots + i] = 1.0;
        for (std::size_t j = 0U; j < i; ++j) {
            const double normalized = overlap(backend, states[i], states[j], algebra) /
                                      std::sqrt(norms[i]) / std::sqrt(norms[j]);
            if (!std::isfinite(normalized))
                throw std::runtime_error("final root-set Gram overlap is nonfinite: roots " +
                                         vm::base::text(j) + " and " + vm::base::text(i) +
                                         " normalized overlap " + vm::base::text(normalized));
            gram[i * nroots + j] = normalized;
            gram[j * nroots + i] = normalized;
        }
    }
    if (!normalized_gram_has_full_rank(gram, nroots))
        throw ValidationError(
            "final root-set Gram matrix lost numerical rank: " + vm::base::text(nroots) + " roots");
}

bool dmrg_detail::normalized_gram_has_full_rank(std::span<const double> gram, std::size_t nroots) {
    if (nroots == 0U || nroots > gram.size() / nroots || gram.size() != nroots * nroots)
        throw std::invalid_argument(
            "normalized Gram dimensions mismatch: " + vm::base::text(nroots) + " roots, " +
            vm::base::text(gram.size()) + " entries");
    const double threshold = 64.0 * std::numeric_limits<double>::epsilon() *
                             static_cast<double>(std::max<std::size_t>(1U, nroots));
    std::vector<double> cholesky(nroots * nroots, 0.0);
    const auto check_finite = [nroots](double value, std::size_t i) {
        if (!std::isfinite(value))
            throw std::runtime_error("final root-set Gram factor is nonfinite: row " +
                                     vm::base::text(i) + " of " + vm::base::text(nroots) +
                                     ", value " + vm::base::text(value));
    };
    for (std::size_t i = 0U; i < nroots; ++i)
        for (std::size_t j = 0U; j <= i; ++j) {
            check_finite(gram[i * nroots + j], i);
            cholesky[i + j * nroots] = gram[i * nroots + j];
        }
    const int info =
        vm::linalg::cholesky_factor_lower({cholesky.data(), nroots, nroots, 1U, nroots});
    if (info > 0)
        return false;
    for (std::size_t i = 0U; i < nroots; ++i) {
        const double diagonal = cholesky[i + i * nroots];
        check_finite(diagonal, i);
        if (diagonal <= std::sqrt(threshold))
            return false;
    }
    return true;
}

void dmrg_detail::solve_sequential(const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                                   RootSetControl& root_control, RunContext context,
                                   DMRGResult& output) {
    OperationRegion setup_region(OperationPhase::solve_setup);
    auto& runtime = *context.chkp;
    {
        std::vector<StateCapture> accepted;
        std::vector<double> energies;
        std::vector<double> norms;
        accepted.reserve(opts.nroots);
        energies.reserve(opts.nroots);
        norms.reserve(opts.nroots);
        output.roots.reserve(opts.nroots);
        if (runtime.options != nullptr || runtime.result_commit ||
            opts.init_method == InitMethod::chkp)
            begin_chkp_session(
                runtime, opts, prepared.integral_identity(), prepared.irreps(), prepared.target(),
                context.initial_checkpoint,
                {.method = CheckpointMethod::sequential, .nroots = opts.nroots, .weights = {}});
        runtime.record.input = output.input;
        runtime.record.checkpoint_fallback_reason = output.checkpoint_fallback_reason;
        output.warmup = runtime.record.warmup;
        if (context.initial_state != nullptr) {
            const auto& state = std::get<Su2RetainedState>(context.initial_state->state);
            const std::array<RootResult, 1U> initial_root{};
            record_sweep(runtime, initial_root);
            if (runtime.output)
                write_chkp(runtime, *runtime.identity, context.initial_state->metadata, state.sites,
                           state.irreps, state.target, 0U,
                           output.warmup->sweeps.back().energies[output.warmup->selected_root], {},
                           false);
            commit_sweep_result(runtime);
            root_control.emit(WarmupCompleteProgress{
                output.warmup->selected_root,
                output.warmup->sweeps.back().energies[output.warmup->selected_root],
                output.warmup->wall_seconds});
        }
        if (runtime.restart)
            output.restart = runtime.restart->kind;
        // The roots a checkpoint already accepted come back as they were written; the run
        // continues its active root.
        std::size_t first_root = 0U;
        if (runtime.restart) {
            if (runtime.restart->roots) {
                auto& restored = *runtime.restart->roots;
                first_root = restored.active_root;
                for (std::size_t root = 0U; root < first_root; ++root) {
                    root_control.emit(progress_root_transition(ProgressStage::root_begin, root));
                    RootResult result;
                    result.root_index = root;
                    result.status = restored.accepted_converged[root] != 0U ? Status::converged
                                                                            : Status::max_sweeps;
                    result.message = "SU2 sequential root restored from its checkpoint";
                    result.objective_kind =
                        root == 0U ? RootObjective::physical : RootObjective::constrained;
                    result.energy = restored.accepted_energies[root];
                    result.objective = result.energy;
                    result.norm = std::sqrt(restored.accepted[root].metadata.norm_squared);
                    result.local_niterations = 0U;
                    output.roots.push_back(std::move(result));
                    norms.push_back(restored.accepted[root].metadata.norm_squared);
                    energies.push_back(restored.accepted_energies[root]);
                    accepted.push_back(std::move(restored.accepted[root]));
                    root_control.emit(progress_root_transition(ProgressStage::root_accepted, root));
                }
            }
        }
        // The checkpoint holds the accepted roots beside the active one.
        const auto record_accepted = [&] {
            if (!runtime.roots)
                return;
            runtime.record.roots = output.roots;
            auto& section = *runtime.roots;
            section.accepted.clear();
            for (const auto& capture : accepted)
                section.accepted.emplace_back(std::get<Su2RetainedState>(capture.state).sites);
            section.accepted_norms = norms;
            section.accepted_energies = energies;
            section.accepted_converged.clear();
            for (std::size_t root = 0U; root < accepted.size(); ++root)
                section.accepted_converged.push_back(succeeded(output.roots[root].status) ? 1U
                                                                                          : 0U);
            section.active_root = accepted.size();
            section.objective_ever_converged = false;
        };
        record_accepted();

        if (first_root == 0U) {
            if (opts.nroots > 1U)
                root_control.emit(progress_root_transition(ProgressStage::root_begin, 0U));
            StateCapture root_zero_capture;
            auto execution = context;
            execution.state_capture = &root_zero_capture;
            output.roots.emplace_back();
            run_su2_ground_root(prepared, opts, root_control, output, execution);
            const auto& reported_root_zero = output.roots.back();
            if (!published(reported_root_zero.status)) {
                output.status = reported_root_zero.status;
                output.message = reported_root_zero.message;
                return;
            }
            accepted.push_back(std::move(root_zero_capture));
            energies.push_back(*reported_root_zero.energy);
            norms.push_back(accepted.back().metadata.norm_squared);
            if (opts.nroots > 1U)
                root_control.emit(progress_root_transition(ProgressStage::root_accepted, 0U));
            runtime.restart.reset();
            record_accepted();
        }

        for (std::size_t root = std::max<std::size_t>(first_root, 1U); root < opts.nroots; ++root) {
            root_control.emit(progress_root_transition(ProgressStage::root_begin, root));
            output.roots.emplace_back();
            output.roots.back().root_index = root;
            output.roots.back().objective_kind = RootObjective::constrained;
            std::vector<std::span<const MpsTensor>> references;
            references.reserve(accepted.size());
            for (const auto& capture : accepted)
                references.emplace_back(std::get<Su2RetainedState>(capture.state).sites);
            const auto seed = root_seed(context.seed, static_cast<std::uint64_t>(root));
            const auto make_execution = [&] {
                auto execution = context;
                execution.seed = seed;
                return execution;
            };
            auto solved = run_su2_orthogonal_root(
                prepared, opts, references, norms, root, overlap_tolerance, root_order_tolerance,
                energies.back(), root_control, make_execution(), output.roots.back());
            runtime.restart.reset();
            const auto& reported_root = output.roots.back();
            if (!published(reported_root.status)) {
                output.status = reported_root.status;
                output.message = reported_root.message;
                return;
            }
            StateCapture capture;
            capture.metadata = make_wavefunction_metadata(Sym::su2, opts.orbital_order,
                                                          prepared.irreps(), solved.norm_squared);
            capture.state = Su2RetainedState{
                std::move(solved.state),
                std::vector<PG>(prepared.irreps().begin(), prepared.irreps().end()),
                prepared.target()};
            norms.push_back(solved.norm_squared);
            energies.push_back(*reported_root.energy);
            accepted.push_back(std::move(capture));
            root_control.emit(progress_root_transition(ProgressStage::root_accepted, root));
            record_accepted();
        }
        OperationRegion publication_region(OperationPhase::publication);
        if (opts.nroots == 1U) {
            auto& metadata = accepted.front().metadata;
            metadata.energy = output.roots.front().energy;
            metadata.converged = succeeded(output.roots.front().status);
            output.roots.front().wf = detail::WFAccess::make(std::move(accepted.front()));
            output.status = output.roots.front().status;
            output.message = output.roots.front().message;
            return;
        }
        root_control.emit(progress_final_gram_begin());
        {
            OperationRegion validation_region(OperationPhase::final_validation);
            dmrg_detail::validate_final_normalized_gram(context.engine->get(), accepted,
                                                        prepared.algebra());
        }
        root_control.emit(FinalGramCompleteProgress{});
        detail::RootPublication::publish(output, std::move(accepted), root_order_tolerance);
    }
}

} // namespace vibemaquis

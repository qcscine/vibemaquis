#include "checkpoint_session.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "base/atomic_file.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/communicator.hpp"
#include "io/checkpoint.hpp"
#include "io/integral_identity.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace vibemaquis::dmrg_detail {

ChkpRuntime make_chkp_runtime(const ChkpOpts* options, const FcidumpSource* source) {
    const bool enabled =
        options != nullptr && (options->restart.has_value() || options->output.has_value());
    const auto malformed = [](const std::optional<std::filesystem::path>& path) {
        return path && path->native().find('\0') != std::filesystem::path::string_type::npos;
    };
    if (enabled && (malformed(options->restart) || malformed(options->output)))
        throw ValidationError(std::string("checkpoint path is malformed: ") +
                              (malformed(options->restart) ? "restart" : "output") +
                              " path contains a NUL byte");
    if (enabled && options->output && source != nullptr) {
        if (const auto* path = std::get_if<FcidumpPath>(source);
            path != nullptr && std::filesystem::absolute(*options->output).lexically_normal() ==
                                   std::filesystem::absolute(path->value).lexically_normal())
            throw ValidationError("checkpoint output is the FCIDUMP input: " +
                                  options->output->string());
    }
    std::optional<ChkpReservation> output;
    {
        if (enabled && options->output) {
            output.emplace(*options->output);
        }
    }
    ChkpRuntime runtime;
    runtime.options = enabled ? options : nullptr;
    runtime.output = std::move(output);
    return runtime;
}

void initialize_result_session(ChkpRuntime& runtime, ScalarPhaseTiming* timing,
                               const std::function<void(std::string_view)>& result_commit,
                               std::string_view configuration) {
    runtime.result_commit = result_commit;
    runtime.configuration = configuration;
    runtime.timing = timing != nullptr ? timing : &runtime.owned_timing;
}

void record_sweep(ChkpRuntime& runtime, std::span<const RootResult> roots) {
    if ((runtime.options == nullptr || !runtime.options->output) && !runtime.result_commit)
        return;
    {

        for (const auto& root : roots) {
            if (runtime.record.roots.size() <= root.root_index)
                runtime.record.roots.resize(root.root_index + 1U);
            auto& saved = runtime.record.roots[root.root_index];
            saved = root;
            if (!saved.sweeps.empty()) {
                const auto& last = saved.sweeps.back();
                saved.objective = last.objective;
                saved.maximum_independent_residual_norm = last.maximum_independent_residual_norm;
                if (last.converged)
                    saved.energy = last.energy;
            }
        }
        record_operation(runtime.record, operation_snapshot());
        OperationRegion output_region(OperationPhase::result_output);
        runtime.pending_record = vm::io::dmrg_result_to_yaml(runtime.record, runtime.timing,
                                                             runtime.configuration, nullptr, true);
    }
}

void commit_sweep_result(ChkpRuntime& runtime) {
    {
        if (runtime.result_commit) {
            OperationRegion output_region(OperationPhase::result_output);
            runtime.result_commit(runtime.pending_record);
        }
    }
}

std::string chkp_integral_identity(const ::vibemaquis::DMRGOpts& opts,
                                   const FcidumpData& integrals) {
    const auto encoding = point_group_encoding(integrals);
    return integral_identity(integrals,
                             encoding == PointGroupEncoding::c1 ? "c1" : "fcidump_orbsym",
                             *opts.sector.spin_twice, opts.sector.irrep);
}

RestartIdentity chkp_identity(const ::vibemaquis::DMRGOpts& opts, const std::string& integrals,
                              std::size_t nsites, const ChkpRoots& roots) {
    RestartIdentity out;
    out.method = roots.method;
    out.nroots = roots.nroots;
    out.weights = roots.weights;
    out.integral_identity = integrals;
    if (opts.orbital_order.empty()) {
        for (std::size_t site = 0U; site < nsites; ++site)
            out.orbital_order.push_back(site);
    } else {
        out.orbital_order.assign(opts.orbital_order.begin(), opts.orbital_order.end());
    }
    out.max_bond_schedule.assign(opts.max_bond_dims.begin(), opts.max_bond_dims.end());
    out.min_bond_schedule.assign(opts.min_bond_dims.begin(), opts.min_bond_dims.end());
    out.min_sweeps = 1U;
    out.max_sweeps = opts.max_sweeps;
    out.energy_tolerance = opts.energy_tol;
    out.truncation_cutoff = opts.discarded_weight_cutoff;
    out.davidson_max_iterations = opts.davidson_max_iterations;
    out.davidson_tolerance = opts.davidson_tol;
    out.seed = deterministic_seed;
    out.noise = opts.noise;
    out.stability_check = opts.stability_check;
    return out;
}

void begin_chkp_session(ChkpRuntime& runtime, const ::vibemaquis::DMRGOpts& opts,
                        const std::string& integrals, std::span<const PG> irreps,
                        ReducedCharge target, RestartState* prepared_start,
                        const ChkpRoots& roots) {
    if (roots.nroots > 1U)
        runtime.roots.emplace();
    {
        OperationRegion identity_region(OperationPhase::restart_identity);
        runtime.identity.emplace(chkp_identity(opts, integrals, irreps.size(), roots));
    }
    runtime.record.excited_method = roots.method == CheckpointMethod::state_avg
                                        ? MultiRootMethod::state_avg
                                        : MultiRootMethod::sequential;
    runtime.record.weights = roots.weights;
    const bool start = opts.init_method == InitMethod::chkp;
    if (!start && (runtime.options == nullptr || !runtime.options->restart))
        return;
    OperationRegion load_region(OperationPhase::checkpoint_load_validate);
    const auto path = start ? opts.init_chkp : runtime.options->restart->string();
    if (start && prepared_start == nullptr)
        throw ValidationError("checkpoint initialization requires an explicit prepared state");
    auto restart =
        start ? std::move(*prepared_start)
        : runtime.reader
            ? runtime.reader->read(&*runtime.identity, false, {}, vm::execution::world())
            : read_checkpoint(path, &*runtime.identity, false, {}, vm::execution::world());
    runtime.reader.reset();
    std::optional<OperationRegion> validation_detail(std::in_place,
                                                     OperationDetail::checkpoint_validation);
    if (!start) {
        const auto& state = std::get<Su2RetainedState>(restart.capture.state);
        validate_checkpoint_sector(state.irreps, state.target, irreps, target, path);
    }
    // A continued history merges the stored record's operation timing: older records stop here,
    // not after the sweeps.
    if (!start && !restart.summary.operation_timing)
        throw ValidationError("checkpoint predates the operation-timing result record; its "
                              "history cannot be continued (start a new run): " +
                              path);
    runtime.sweep_origin = restart.sweep_origin;
    runtime.record.restart = restart.kind;
    runtime.record.warmup = restart.summary.warmup;
    if (runtime.timing != nullptr)
        runtime.timing->restart_record = restart.result_record;
    // What the restart does that the options do not show.
    if (restart.kind == RestartKind::continued) {
        const auto sweep = std::to_string(restart.next_sweep);
        if (restart.recorded_converged && !restart.changed.empty()) {
            std::string keys;
            for (const auto& key : restart.changed)
                keys += (keys.empty() ? "" : ", ") + key;
            runtime.restart_warnings.emplace_back(WarningKind::restart,
                                                  "the checkpoint had converged; changes to " +
                                                      keys + " make the run sweep again");
        }
        if (!restart.converged && restart.next_sweep >= opts.max_sweeps)
            runtime.restart_warnings.emplace_back(
                WarningKind::restart, "the checkpoint already completed " + sweep +
                                          " sweeps = dmrg.sweeps.max; raise it to continue");
        if (std::ranges::any_of(
                std::span(opts.noise).first(std::min(opts.noise.size(), restart.next_sweep)),
                [](double amplitude) { return amplitude > 0.0; }))
            runtime.restart_warnings.emplace_back(
                WarningKind::restart, "the restart continues at sweep " + sweep +
                                          ": dmrg.sweeps.noise entries before it are not "
                                          "applied (the schedules count sweeps across "
                                          "restarts)");
    }
    runtime.restart.emplace(std::move(restart));
    // The output holds the restart's state until a sweep replaces it: a run with no sweeps left
    // (converged, or at max_sweeps) still writes the checkpoint it was asked for.
    validation_detail.reset();
    const auto output = runtime.options != nullptr ? runtime.options->output : std::nullopt;
    if (!start && output &&
        std::filesystem::absolute(*output).lexically_normal() !=
            std::filesystem::absolute(path).lexically_normal()) {
        OperationRegion copy_region(OperationPhase::checkpoint_copy);
        vm::base::AtomicFile copy(*output);
        std::filesystem::copy_file(path, copy.temporary_path(),
                                   std::filesystem::copy_options::overwrite_existing);
        copy.commit();
    }
}

namespace {
template <class Site, class Target>
void write_session_checkpoint(ChkpRuntime& runtime, const RestartIdentity& identity,
                              const WFMetadata& metadata, std::span<const Site> sites,
                              std::span<const PG> irreps, Target target, std::size_t next_sweep,
                              double energy, std::optional<double> earlier_energy, bool converged,
                              StabilityCursor stability) {
    if (!runtime.output || runtime.options == nullptr || !runtime.options->output)
        throw std::logic_error(
            std::string("checkpoint output has no owned reservation: ") +
            (!runtime.output ? "no reservation" : "no output path in the options") +
            ", next sweep " + vm::base::text(next_sweep));
    const auto* roots = runtime.roots ? &*runtime.roots : nullptr;
    write_checkpoint(*runtime.output, identity, metadata, sites, irreps, target,
                     {.next_sweep = next_sweep,
                      .sweep_origin = runtime.sweep_origin,
                      .energy = energy,
                      .earlier_energy = earlier_energy,
                      .converged = converged,
                      .stability = stability,
                      .result_record = runtime.pending_record},
                     roots);
    // A converged write is the run's last unless later sequential roots remain.
    const bool finished =
        converged && (roots == nullptr || identity.method == CheckpointMethod::state_avg ||
                      roots->active_root + 1U == identity.nroots);
    const auto output = *runtime.options->output;
    runtime.output.reset();
    if (!finished)
        runtime.output.emplace(output);
}
} // namespace

void write_chkp(ChkpRuntime& runtime, const RestartIdentity& identity, const WFMetadata& metadata,
                std::span<const MpsTensor> sites, std::span<const PG> irreps, ReducedCharge target,
                std::size_t next_sweep, double energy, std::optional<double> earlier_energy,
                bool converged, StabilityCursor stability) {
    {
        OperationRegion write_region(OperationPhase::checkpoint_write);
        write_session_checkpoint(runtime, identity, metadata, sites, irreps, target, next_sweep,
                                 energy, earlier_energy, converged, stability);
    }
}

} // namespace vibemaquis::dmrg_detail

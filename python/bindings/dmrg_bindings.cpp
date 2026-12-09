#include "binding_helpers.hpp"
#include "bindings.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "frontend/configuration.hpp"
#include "vibemaquis/dmrg.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <utility>

namespace nb = nanobind;
using namespace binding_detail;
using namespace vibemaquis;

namespace {

struct PythonOperation {
    explicit PythonOperation(const std::string& phase) {
        const auto found = std::ranges::find(vibemaquis::operation_phase_names, phase);
        if (found == vibemaquis::operation_phase_names.end())
            throw nb::value_error("unknown operation phase");
        clock = std::make_unique<vibemaquis::dmrg_detail::OperationScope>(
            static_cast<vibemaquis::OperationPhase>(found -
                                                    vibemaquis::operation_phase_names.begin()));
    }
    std::unique_ptr<vibemaquis::dmrg_detail::OperationScope> clock;
    nb::object result = nb::none();
};
int exact_int(const nb::handle& value, const char* name) {
    const auto result = exact_long(value, name);
    if (result < std::numeric_limits<int>::min() || result > std::numeric_limits<int>::max())
        throw value_error(std::string(name) + " is out of range");
    return static_cast<int>(result);
}
} // namespace

void register_dmrg_bindings(nb::module_& module) {
    nb::class_<PythonOperation>(module, "_Operation")
        .def(nb::init<const std::string&>())
        .def(
            "__enter__", [](PythonOperation& self) -> PythonOperation& { return self; },
            nb::rv_policy::reference)
        .def("capture",
             [](PythonOperation& self, nb::object result) { self.result = std::move(result); })
        .def(
            "__exit__",
            [](PythonOperation& self, nb::handle, nb::handle, nb::handle) {
                if (nb::isinstance<vibemaquis::DMRGResult>(self.result))
                    vibemaquis::dmrg_detail::record_operation(
                        nb::cast<vibemaquis::DMRGResult&>(self.result), self.clock->snapshot());
                self.clock.reset();
            },
            nb::arg().none(), nb::arg().none(), nb::arg().none());
    nb::enum_<Sym>(module, "Sym", "Wavefunction symmetry backend.")
        .value("SU2", Sym::su2, "Spin-adapted SU(2) representation.");
    nb::enum_<Backend>(module, "Backend", "Execution backend.")
        .value("CPU", Backend::CPU, "Host CPU execution.")
        .value("CUDA", Backend::CUDA, "Source-built CUDA GPU execution.");
    nb::enum_<MultiRootMethod>(module, "MultiRootMethod",
                               "Algorithm used to optimize one or more roots.")
        .value("SEQUENTIAL", MultiRootMethod::sequential,
               "Optimize roots sequentially with constraints on earlier roots.")
        .value("STATE_AVG", MultiRootMethod::state_avg,
               "Optimize all roots with a shared state-averaged objective.");
    nb::enum_<RootObjective>(module, "RootObjective",
                             "Meaning of an objective reported in solver telemetry.")
        .value("PHYSICAL", RootObjective::physical, "Physical energy of one root.")
        .value("CONSTRAINED", RootObjective::constrained,
               "Sequential-root objective with orthogonality constraints.")
        .value("STATE_AVG", RootObjective::state_avg,
               "Weighted state-averaged objective shared by all roots.");
    nb::enum_<RestartKind>(module, "RestartKind", "How a run used its restart checkpoint.")
        .value("CONTINUED", RestartKind::continued,
               "Same Hamiltonian: the run continued the checkpoint's sweeps.")
        .value("STARTED", RestartKind::started,
               "Explicit checkpoint initialization: the checkpoint's MPS started a "
               "new run.");
    nb::enum_<Status>(module, "Status", "Final run or root status; CONVERGED is success.")
        .value("CONVERGED", Status::converged, "All required acceptance gates passed.")
        .value("VALIDATION_FAILED", Status::validation_failed,
               "Input, sector, or consistency validation failed.")
        .value("LOCAL_NONCONVERGENCE", Status::local_nonconvergence,
               "A local eigensolve did not converge.")
        .value("MAX_SWEEPS", Status::max_sweeps,
               "The sweep limit was reached before global convergence.")
        .value("RUNTIME_FAILED", Status::runtime_failed,
               "Another allocation, numerical, callback, or internal failure occurred.")
        .value("BUSY", Status::busy, "Synchronous reentry was rejected.");
    nb::enum_<SweepDirection>(module, "SweepDirection", "Bond traversal direction.")
        .value("LEFT_TO_RIGHT", SweepDirection::left_to_right,
               "Visit bonds in increasing zero-based order.")
        .value("RIGHT_TO_LEFT", SweepDirection::right_to_left,
               "Visit bonds in decreasing zero-based order.");

    nb::class_<Su2Sector>(module, "SU2Sector", "Target sector: total 2S and irrep.")
        .def(
            "__init__",
            [](Su2Sector* self, const nb::object& spin_twice, const nb::object& irrep) {
                new (self) Su2Sector{spin_twice.is_none()
                                         ? std::nullopt
                                         : std::optional(exact_int(spin_twice, "spin_twice")),
                                     exact_int(irrep, "irrep")};
            },
            nb::arg("spin_twice") = nb::none(), nb::arg("irrep") = 1,
            "Create a sector with target total spin 2S (None: |MS2| of the FCIDUMP) and irrep "
            "(1-8, FCIDUMP ORBSYM numbering).")
        .def_prop_ro(
            "spin_twice", [](const Su2Sector& value) { return value.spin_twice; },
            "Target total spin multiplied by two (2S); None: |MS2| of the FCIDUMP.")
        .def_prop_ro(
            "irrep", [](const Su2Sector& value) { return value.irrep; },
            "Target irrep, 1-8 in the FCIDUMP ORBSYM numbering.");

    auto input =
        nb::class_<InputSummary>(module, "InputSummary", "Summary of the validated FCIDUMP input.");
    readonly(input, "nsites", &InputSummary::nsites, "Number of spatial orbitals (sites).");
    readonly(input, "header_nelec", &InputSummary::header_nelec,
             "Electron count from the FCIDUMP NELEC header.");
    readonly(input, "header_ms2", &InputSummary::header_ms2,
             "Twice the spin projection from the FCIDUMP MS2 header.");
    input.def_prop_ro(
        "orbital_irreps",
        [](const InputSummary& value) { return tuple_copy(value.orbital_irreps); },
        "Orbital irreps in calculation order, numbered as the FCIDUMP ORBSYM (1-8).");
    readonly(input, "one_body_nrecords", &InputSummary::one_body_nrecords,
             "Number of parsed one-body integral records.");
    readonly(input, "two_body_nrecords", &InputSummary::two_body_nrecords,
             "Number of parsed two-body integral records.");
    input.def_prop_ro(
        "orbital_order", [](const InputSummary& value) { return tuple_copy(value.orbital_order); },
        "The run's orbital order: the input orbital at each site (0-based).");

    auto update = nb::class_<RootUpdateTrace>(module, "RootUpdateTrace",
                                              "Telemetry for one local bond update.");
    readonly(update, "root_index", &RootUpdateTrace::root_index,
             "Zero-based index of the root being optimized.");
    readonly(update, "sweep_index", &RootUpdateTrace::sweep_index, "Zero-based sweep index.");
    readonly(update, "bond_index", &RootUpdateTrace::bond_index,
             "Zero-based bond index updated during this step.");
    readonly(update, "direction", &RootUpdateTrace::direction,
             "Direction in which the sweep traversed the bond.");
    readonly(update, "requested_bond_dimension", &RootUpdateTrace::requested_bond_dimension,
             "Bond-dimension cap requested for this update.");
    readonly(update, "retained_bond_dimension", &RootUpdateTrace::retained_bond_dimension,
             "Symmetry-reduced bond dimension retained after truncation.");
    readonly(update, "retained_full_bond_dimension", &RootUpdateTrace::retained_full_bond_dimension,
             "Full symmetry-expanded bond dimension retained after truncation.");
    readonly(update, "energy", &RootUpdateTrace::energy,
             "Physical energy of this root after the update.");
    readonly(update, "objective", &RootUpdateTrace::objective,
             "Value minimized by the local solve.");
    readonly(update, "objective_kind", &RootUpdateTrace::objective_kind,
             "Meaning of objective: physical, constrained, or state averaged.");
    readonly(update, "independent_residual_norm", &RootUpdateTrace::independent_residual_norm,
             "Independently evaluated residual norm after the local solve.");
    readonly(update, "nconstraints", &RootUpdateTrace::nconstraints,
             "Number of orthogonality constraints, when applicable.");
    readonly(update, "numerical_constraint_rank", &RootUpdateTrace::numerical_constraint_rank,
             "Numerical rank of the constraint space, when applicable.");
    readonly(update, "maximum_constraint_leakage", &RootUpdateTrace::maximum_constraint_leakage,
             "Largest post-solve constraint overlap, when applicable.");
    readonly(update, "discarded_weight", &RootUpdateTrace::discarded_weight,
             "Absolute weight removed by truncation.");
    readonly(update, "discarded_fraction", &RootUpdateTrace::discarded_fraction,
             "Fraction of the pre-truncation weight that was removed.");
    readonly(update, "capacity_discarded_weight", &RootUpdateTrace::capacity_discarded_weight,
             "Density eigenweight or squared singular weight excluded by exact sector capacities.");
    readonly(update, "maximum_limited", &RootUpdateTrace::maximum_limited,
             "Whether the bond-dimension cap, not the discarded-weight cutoff, decided the "
             "truncation.");
    readonly(update, "local_niterations", &RootUpdateTrace::local_niterations,
             "Iterations used by the local eigensolver, when reported.");
    readonly(update, "physical_h_napplies", &RootUpdateTrace::physical_h_napplies,
             "Physical Hamiltonian applications used by this update.");
    readonly(update, "independent_residual_napplies",
             &RootUpdateTrace::independent_residual_napplies,
             "Hamiltonian applications used for independent residual checks.");
    readonly(update, "nsolves", &RootUpdateTrace::nsolves,
             "Number of local eigensolver invocations, when reported.");
    readonly(update, "stability_gap", &RootUpdateTrace::stability_gap,
             "In a stability sweep, the lowest orthogonal energy minus the solved energy.");
    readonly(update, "wall_seconds", &RootUpdateTrace::wall_seconds,
             "Wall-clock time spent in this update, in seconds.");

    auto sweep = nb::class_<RootSweepTrace>(module, "RootSweepTrace",
                                            "End-of-sweep telemetry for one root.");
    readonly(sweep, "root_index", &RootSweepTrace::root_index,
             "Zero-based index of the root summarized by this sweep.");
    readonly(sweep, "sweep_index", &RootSweepTrace::sweep_index, "Zero-based sweep index.");
    readonly(sweep, "requested_bond_dimension", &RootSweepTrace::requested_bond_dimension,
             "Bond-dimension cap requested for this sweep.");
    readonly(sweep, "energy", &RootSweepTrace::energy,
             "Physical root energy at the end of the sweep.");
    readonly(
        sweep, "energy_delta", &RootSweepTrace::energy_delta,
        "Absolute physical energy change from two directional sweeps earlier, when available.");
    readonly(sweep, "objective_kind", &RootSweepTrace::objective_kind,
             "Meaning of objective: physical, constrained, or state averaged.");
    readonly(sweep, "objective_delta", &RootSweepTrace::objective_delta,
             "Absolute objective change from two directional sweeps earlier, when available.");
    readonly(sweep, "objective", &RootSweepTrace::objective,
             "Objective value at the end of the sweep.");
    readonly(sweep, "maximum_independent_residual_norm",
             &RootSweepTrace::maximum_independent_residual_norm,
             "Largest independently evaluated residual norm in the sweep.");
    sweep.def_prop_ro(
        "absolute_normalized_overlaps",
        [](const RootSweepTrace& value) { return tuple_copy(value.absolute_normalized_overlaps); },
        "Absolute normalized overlaps with earlier roots.");
    readonly(sweep, "maximum_absolute_normalized_overlap",
             &RootSweepTrace::maximum_absolute_normalized_overlap,
             "Largest value in absolute_normalized_overlaps, or zero when empty.");
    readonly(sweep, "maximum_discarded_weight", &RootSweepTrace::maximum_discarded_weight,
             "Largest discarded weight among the sweep's updates, when reported.");
    readonly(sweep, "nupdates", &RootSweepTrace::nupdates,
             "Number of local bond updates completed, when reported.");
    readonly(sweep, "stability_instabilities", &RootSweepTrace::stability_instabilities,
             "In a stability sweep, the bonds at which a lower state was found.");
    readonly(sweep, "objective_converged", &RootSweepTrace::objective_converged,
             "Whether the objective-change criterion passed.");
    readonly(sweep, "residual_accepted", &RootSweepTrace::residual_accepted,
             "Whether the residual criterion passed.");
    readonly(sweep, "overlap_accepted", &RootSweepTrace::overlap_accepted,
             "Whether overlap constraints passed.");
    readonly(sweep, "order_accepted", &RootSweepTrace::order_accepted,
             "Whether the requested root ordering passed.");
    readonly(sweep, "converged", &RootSweepTrace::converged,
             "Whether all required convergence criteria passed.");
    readonly(sweep, "wall_seconds", &RootSweepTrace::wall_seconds,
             "Wall-clock time spent in this sweep, in seconds.");
    readonly(sweep, "extrapolation", &RootSweepTrace::extrapolation,
             "Whether this sweep belongs to the extrapolation phase after convergence.");

    auto point = nb::class_<ExtrapolationPoint>(
        module, "ExtrapolationPoint", "One extrapolation point: a converged energy at a cap.");
    readonly(point, "bond_dim", &ExtrapolationPoint::bond_dim,
             "Bond-dimension cap of the point (multiplets).");
    readonly(point, "retained_bond_dim", &ExtrapolationPoint::retained_bond_dim,
             "Largest bond dimension the point's final sweep kept.");
    readonly(point, "energy", &ExtrapolationPoint::energy,
             "Energy at the end of the point's final sweep.");
    readonly(point, "discarded_fraction", &ExtrapolationPoint::discarded_fraction,
             "Largest discarded fraction of the point's final sweep.");
    readonly(point, "sweeps", &ExtrapolationPoint::sweeps,
             "Sweeps run at this point (for the first point, the run's own sweeps).");
    readonly(point, "residual", &ExtrapolationPoint::residual,
             "Energy minus the fitted line at this point, when fitted.");

    auto extrapolation = nb::class_<Extrapolation>(
        module, "Extrapolation",
        "Energy extrapolation of a ground-state root in its largest discarded fraction.");
    readonly(extrapolation, "automatic", &Extrapolation::automatic,
             "Whether the points were chosen automatically.");
    extrapolation.def_prop_ro(
        "points", [](const Extrapolation& value) { return tuple_copy(value.points); },
        "The converged run (first) and each point in sweep order.");
    readonly(extrapolation, "skipped", &Extrapolation::skipped,
             "The converged run discarded nothing above the cutoff; E0 is its energy.");
    readonly(extrapolation, "complete", &Extrapolation::complete,
             "Whether every requested point converged within max_sweeps.");
    readonly(extrapolation, "energy", &Extrapolation::energy,
             "Extrapolated energy E0, when fitted or skipped.");
    readonly(extrapolation, "error", &Extrapolation::error, "Error estimate of E0.");
    readonly(extrapolation, "slope", &Extrapolation::slope,
             "Fitted slope dE/d(discarded fraction).");
    readonly(extrapolation, "r_squared", &Extrapolation::r_squared,
             "Coefficient of determination of the fit.");

    nb::class_<WF>(module, "WF", "Copyable immutable owner of a retained wavefunction.")
        .def_prop_ro("valid", &WF::valid, "Whether this handle owns a retained wavefunction.")
        .def_prop_ro("norbitals", &WF::norbitals,
                     "Number of spatial orbitals, or zero when invalid.")
        .def_prop_ro("symmetry", &WF::symmetry, "Symmetry backend, or None when invalid.")
        .def_prop_ro("energy", &WF::energy,
                     "Energy the run (or checkpoint) recorded for this state, or None.")
        .def_prop_ro("converged", &WF::converged,
                     "Whether this state's root converged, or None when unknown.")
        .def_prop_ro("root", &WF::root, "This state's root (0-based).")
        .def_prop_ro(
            "bond_dims", [](const WF& value) { return tuple_copy(value.bond_dims()); },
            "Retained multiplets per internal cut in site order.")
        .def_prop_ro(
            "orbital_order", [](const WF& value) { return tuple_copy(value.orbital_order()); },
            "The orbital order: the input orbital at each site (0-based).");

    auto root = nb::class_<RootResult>(module, "RootResult",
                                       "Per-root outcome; its diagnostics outlive a failure.");
    readonly(root, "root_index", &RootResult::root_index, "Zero-based index of this root.");
    readonly(root, "status", &RootResult::status, "Final status of this root.");
    readonly(root, "energy", &RootResult::energy,
             "Physical energy of the last completed sweep; None before the first.");
    readonly(root, "wf", &RootResult::wf,
             "Immutable wavefunction, when the run converged or stopped at max_sweeps.");
    readonly(root, "objective_kind", &RootResult::objective_kind,
             "Objective used to optimize this root.");
    readonly(root, "message", &RootResult::message, "Human-readable status or failure detail.");
    readonly(root, "norm", &RootResult::norm,
             "Norm of the final candidate wavefunction, when available.");
    readonly(root, "objective", &RootResult::objective,
             "Final value of objective_kind, when available.");
    readonly(root, "maximum_independent_residual_norm",
             &RootResult::maximum_independent_residual_norm,
             "Largest independently evaluated residual norm over the root solve.");
    root.def_prop_ro(
        "absolute_normalized_overlaps",
        [](const RootResult& value) { return tuple_copy(value.absolute_normalized_overlaps); },
        "Final absolute normalized overlaps with earlier roots.");
    readonly(root, "physical_h_napplies", &RootResult::physical_h_napplies,
             "Total physical Hamiltonian applications used for this root.");
    readonly(root, "independent_residual_napplies", &RootResult::independent_residual_napplies,
             "Total Hamiltonian applications used for independent residual checks.");
    readonly(root, "local_niterations", &RootResult::local_niterations,
             "Total local eigensolver iterations, when reported.");
    readonly(root, "initial_requested_bond_dimension",
             &RootResult::initial_requested_bond_dimension,
             "Bond-dimension cap requested during initial wavefunction construction.");
    readonly(root, "initial_retained_bond_dimension", &RootResult::initial_retained_bond_dimension,
             "Symmetry-reduced dimension retained by initial wavefunction construction.");
    readonly(root, "initial_retained_full_bond_dimension",
             &RootResult::initial_retained_full_bond_dimension,
             "Full symmetry-expanded dimension retained during initial construction.");
    readonly(root, "initial_structural_minimum_exceeded_cap",
             &RootResult::initial_structural_minimum_exceeded_cap,
             "Whether the initial symmetry-required minimum exceeded the requested cap.");
    readonly(root, "instabilities", &RootResult::instabilities,
             "Bonds at which the stability check found a lower state; None without the check.");
    readonly(root, "extrapolation", &RootResult::extrapolation,
             "Energy extrapolation, when requested.");
    readonly(root, "wall_seconds", &RootResult::wall_seconds,
             "Wall-clock time spent solving this root, in seconds.");
    root.def_prop_ro(
        "sweeps", [](const RootResult& value) { return tuple_copy(value.sweeps); },
        "Detailed end-of-sweep telemetry in execution order.");
    root.def_prop_ro(
        "updates", [](const RootResult& value) { return tuple_copy(value.updates); },
        "Detailed local-update telemetry in execution order.");

    auto warmup_sweep = nb::class_<WarmupSweep>(module, "WarmupSweep",
                                                "One directional state-averaged warm-up sweep.");
    readonly(warmup_sweep, "sweep_index", &WarmupSweep::sweep_index, "Directional sweep index.");
    readonly(warmup_sweep, "wall_seconds", &WarmupSweep::wall_seconds, "Sweep wall time.");
    warmup_sweep.def_prop_ro(
        "energies", [](const WarmupSweep& value) { return tuple_copy(value.energies); },
        "Physical endpoint energy of every warm-up root.");
    auto warmup = nb::class_<WarmupResult>(module, "WarmupResult",
                                           "Warm-up history, separate from the single-root run.");
    readonly(warmup, "bond_dim", &WarmupResult::bond_dim, "Fixed warm-up cap and floor.");
    readonly(warmup, "selected_root", &WarmupResult::selected_root,
             "Zero-based selected root index.");
    readonly(warmup, "wall_seconds", &WarmupResult::wall_seconds, "Warm-up wall time.");
    warmup.def_prop_ro(
        "sweeps", [](const WarmupResult& value) { return tuple_copy(value.sweeps); },
        "Directional warm-up sweeps in execution order.");
    nb::enum_<WarningKind>(module, "WarningKind", "Machine-readable category of a run warning.")
        .value("MAX_SWEEPS", WarningKind::max_sweeps)
        .value("BOND_DIMENSION_LIMIT", WarningKind::bond_dimension_limit)
        .value("ENERGY_INCREASE", WarningKind::energy_increase)
        .value("EXTRAPOLATION", WarningKind::extrapolation)
        .value("EXPERIMENTAL_METHOD", WarningKind::experimental_method)
        .value("RESTART", WarningKind::restart)
        .def("__str__", [](WarningKind kind) { return to_string(kind); });
    auto warning =
        nb::class_<RunWarning>(module, "RunWarning", "Categorized run diagnostic.")
            .def(nb::init<WarningKind, std::string>(), nb::arg("kind"), nb::arg("message"));
    readonly(warning, "kind", &RunWarning::kind, "Machine-readable warning category.");
    readonly(warning, "message", &RunWarning::message, "Human-readable diagnostic.");

    auto result = nb::class_<DMRGResult>(
        module, "DMRGResult",
        "Complete run outcome; roots may be empty when preflight fails before root work.",
        nb::is_weak_referenceable());
    readonly(result, "status", &DMRGResult::status, "Final run status; only CONVERGED is success.");
    readonly(result, "symmetry", &DMRGResult::symmetry, "Symmetry backend used by the run.");
    readonly(result, "excited_method", &DMRGResult::excited_method,
             "Multi-root algorithm selected after option resolution.");
    readonly(result, "message", &DMRGResult::message,
             "Human-readable run status or failure detail.");
    readonly(result, "input", &DMRGResult::input,
             "Validated FCIDUMP summary, or defaults if validation failed earlier.");
    readonly(result, "warmup", &DMRGResult::warmup, "State-averaged warm-up history, or None.");
    readonly(result, "checkpoint_fallback_reason", &DMRGResult::checkpoint_fallback_reason,
             "Why optional checkpoint initialization selected a fresh start; empty otherwise.");
    readonly(result, "restart", &DMRGResult::restart,
             "How the run used its restart checkpoint, or None without a restart.");
    result.def_prop_ro(
        "weights", [](const DMRGResult& value) { return tuple_copy(value.weights); },
        "Normalized state-average weights, otherwise empty.");
    result.def_prop_ro(
        "roots", [](const DMRGResult& value) { return tuple_copy(value.roots); },
        "Attempted per-root outcomes in ascending root-index order; may be empty after preflight "
        "failure.");
    nb::class_<OperationTiming> operation(
        module, "OperationTiming", "Exclusive host wall intervals for one public operation.");
    operation.def_prop_ro(
        "snapshot_boundary",
        [](const OperationTiming& value) { return std::string(value.snapshot_boundary); },
        "Where the timing was taken, e.g. `api_return`.");
    operation.def_prop_ro(
        "wall_seconds", [](const OperationTiming& value) { return value.wall_seconds(); },
        "The operation's wall time: its phases' sum, in seconds.");
    operation.def_prop_ro(
        "seconds",
        [](const OperationTiming& value) {
            nb::dict fields;
            for (std::size_t i = 0; i < value.seconds.size(); ++i)
                fields[nb::str(operation_phase_names[i].data())] = value.seconds[i];
            return fields;
        },
        "Seconds by exclusive phase.");
    operation.def_prop_ro(
        "detail_seconds",
        [](const OperationTiming& value) {
            nb::dict fields;
            for (std::size_t i = 0; i < value.detail_seconds.size(); ++i)
                fields[nb::str(operation_detail_names[i].data())] = value.detail_seconds[i];
            return fields;
        },
        "Coarse nested checkpoint and cleanup seconds, including unattributed remainders.");
    readonly(result, "wall_seconds", &DMRGResult::wall_seconds,
             "Wall-clock time of the operation, in seconds.");
    readonly(result, "operation", &DMRGResult::operation,
             "`wall_seconds` split into exclusive phases.");
    module.def(
        "last_operation_timing", &last_operation_timing,
        "Last completed operation on the calling thread, including load, compress and RDM calls.");
    result.def_prop_ro(
        "warnings", [](const DMRGResult& value) { return tuple_copy(value.warnings); },
        "Notes on results to treat with care: a limit was hit, the energy rose between sweeps, "
        "or nothing guarded against an excited state.");

    module.def(
        "load_wf",
        [](const nb::object& path, std::optional<std::size_t> root) {
            const auto text = filesystem_path_text(path);
            std::error_code error;
            const auto status = std::filesystem::status(text, error);
            if (error || status.type() != std::filesystem::file_type::regular) {
                const auto detail = error ? error.message() : "not a regular file";
                throw vm::frontend::FrontendIoError("cannot read checkpoint " + text + ": " +
                                                    detail);
            }
            std::ifstream readable(text, std::ios::binary);
            if (!readable)
                throw vm::frontend::FrontendIoError("cannot read checkpoint " + text);
            readable.close();
            nb::gil_scoped_release release;
            return vibemaquis::detail::DMRGFrontendAccess::load_wf(text, root);
        },
        nb::arg("path"), nb::arg("root") = nb::none(),
        "Load and validate one root's wavefunction (root, 0-based, for a multi-root checkpoint) "
        "for offline measurement.");
    module.def(
        "_set_communicator",
        [](std::optional<int> handle) { vibemaquis::set_communicator(handle); },
        nb::arg("handle").none(),
        "This build has no MPI support; a non-None communicator handle is rejected.");
}

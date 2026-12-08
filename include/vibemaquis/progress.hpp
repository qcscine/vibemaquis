#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#ifndef VIBEMAQUIS_API
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(VIBEMAQUIS_STATIC_DEFINE)
#define VIBEMAQUIS_API
#elif defined(vibemaquis_EXPORTS)
#define VIBEMAQUIS_API __declspec(dllexport)
#else
#define VIBEMAQUIS_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#define VIBEMAQUIS_API __attribute__((visibility("default")))
#else
#define VIBEMAQUIS_API
#endif
#endif

namespace vibemaquis {

/** @brief Final status of a DMRG run or root. */
enum class Status {
    converged,            ///< All required convergence and validation gates passed.
    validation_failed,    ///< Input, sector, or consistency validation failed.
    local_nonconvergence, ///< A local eigensolve did not satisfy its convergence contract.
    max_sweeps,           ///< The sweep limit was reached before global convergence.
    runtime_failed, ///< Another allocation, numerical, callback, or internal failure occurred.
    busy,           ///< Synchronous reentry or conflicting use was rejected.
};

/** @brief Direction in which a sweep traverses bonds. */
enum class SweepDirection {
    left_to_right, ///< Visit bonds in increasing zero-based order.
    right_to_left  ///< Visit bonds in decreasing zero-based order.
};

/** @brief Return whether a status represents accepted success. */
[[nodiscard]] constexpr bool succeeded(Status status) noexcept {
    return status == Status::converged;
}
/** @brief Whether a run with this status ended at a sweep's end and publishes its roots' energies
 * and wavefunctions: converged, or stopped at max_sweeps. */
[[nodiscard]] constexpr bool published(Status status) noexcept {
    return status == Status::converged || status == Status::max_sweeps;
}

/** @brief Return the stable lowercase name of a status. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(Status status) noexcept;
/** @brief Return the stable lowercase name of a sweep direction. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(SweepDirection direction) noexcept;

/** @brief Stable vocabulary for the stages represented by ProgressEvent. */
enum class ProgressStage {
    preflight_complete,           ///< Solver input preparation has completed.
    right_boundary_step_begin,    ///< One initial right-boundary contraction step begins.
    right_boundary_step_complete, ///< One initial right-boundary contraction step completes.
    matvec_progress,              ///< Scalar local effective-Hamiltonian application progress.
    effective_hamiltonian_flops,  ///< Operation and timing telemetry for a scalar local solve.
    local_nonconvergence,         ///< A local eigensolve failed to converge.
    update_complete,              ///< One scalar local bond update completed.
    sweep_complete,               ///< One scalar sweep completed.
    dmrg_end,                     ///< A converged scalar DMRG solve ended.
    root_begin,                   ///< Sequential optimization of one root begins.
    root_accepted,                ///< One sequentially optimized root was accepted.
    projected_matvec_progress,    ///< Projected sequential effective-H application progress.
    final_gram_begin,             ///< Final sequential root Gram check begins.
    final_gram_complete,          ///< Final sequential root Gram check completes.
    warmup_begin,                 ///< State-averaged warm-up begins.
    warmup_complete,              ///< Warm-up selects the single-root initial state.
    state_avg_begin,              ///< State-averaged optimization begins.
    state_avg_update_complete,    ///< One shared state-averaged bond update completes.
    state_avg_gram_complete,      ///< One state-averaged Gram evaluation completes.
    state_avg_sweep_complete,     ///< One state-averaged sweep completes.
    extrapolation_begin,          ///< The extrapolation phase after convergence begins.
    extrapolation_point,          ///< One extrapolation point converged.
};

/** @brief Payload emitted after input preflight succeeds. */
struct PreflightCompleteProgress {
    /// Number of DMRG lattice sites.
    std::size_t nsites = 0;
    /// Constructed MPO virtual-bond dimensions, including both scalar boundaries.
    std::vector<std::size_t> mpo_bond_dimensions;
};

/** @brief Common payload for one initial right-boundary contraction step. */
struct BoundaryStepProgress {
    /// Zero-based site being contracted.
    std::size_t site_index = 0;
    /// Wall time since solve or root-set execution began, in seconds.
    double elapsed_seconds = 0.0;
    /// Wall time since this site step began, in seconds.
    double step_elapsed_seconds = 0.0;
    /// Input boundary block count for this site step.
    std::size_t input_boundary_nblocks = 0;
    /// Input boundary scalar count for this site step.
    std::size_t input_boundary_nscalars = 0;
    /// Output boundary blocks of the step (zero when it begins).
    std::size_t output_boundary_nblocks = 0;
    /// Output boundary scalars of the step (zero when it begins).
    std::size_t output_boundary_nscalars = 0;
};
/** @brief Marker payload for the beginning of a right-boundary site step. */
struct RightBoundaryStepBeginProgress : BoundaryStepProgress {};
/** @brief Marker payload for completion of a right-boundary site step. */
struct RightBoundaryStepCompleteProgress : BoundaryStepProgress {};

/** @brief Scalar local effective-Hamiltonian application progress. */
struct MatvecProgress {
    /// Zero-based sweep index.
    std::size_t sweep_index = 0;
    /// Zero-based bond index.
    std::size_t bond_index = 0;
    /// One-based application count within the current local solve.
    std::size_t nmatvecs = 0;
};

/** @brief Per-apply operation model and cumulative timing for one scalar local solve. */
struct EffectiveHamiltonianFlopsProgress {
    /// Zero-based sweep index.
    std::size_t sweep_index = 0;
    /// Zero-based bond index.
    std::size_t bond_index = 0;
    /// First contraction-stage multiply-accumulates per Hamiltonian application.
    std::size_t first_stage_mac_per_apply = 0;
    /// Second contraction-stage multiply-accumulates per Hamiltonian application.
    std::size_t second_stage_mac_per_apply = 0;
    /// Total scheduled output buckets per application.
    std::size_t output_nbuckets = 0;
    /// Scheduled output buckets with nonzero work per application.
    std::size_t active_output_nbuckets = 0;
    /// Largest multiply-accumulate cost of one output bucket per application.
    std::size_t maximum_bucket_cost = 0;
    /// Sum of output-bucket costs per application.
    std::size_t total_bucket_cost = 0;
    /// Worker lanes selected for the contraction.
    std::size_t selected_nlanes = 0;
    /// Predicted largest lane load in multiply-accumulates per application.
    std::size_t predicted_maximum_lane_load = 0;
    /// Total multiply-accumulates per Hamiltonian application.
    std::size_t total_mac_per_apply = 0;
    /// Total floating-point operations per application, counting one MAC as two FLOPs.
    std::size_t total_flops_per_apply = 0;
    /// Hamiltonian applications included in the cumulative totals for this local solve.
    std::size_t napplies = 0;
    /// Cumulative multiply-accumulates across napplies applications.
    std::size_t total_mac = 0;
    /// Cumulative floating-point operations across napplies applications.
    std::size_t total_flops = 0;
    /// Cumulative wall time of those applications, in seconds.
    double apply_wall_seconds = 0.0;
    /// total_flops divided by apply_wall_seconds, in billions of FLOPs per second.
    double gflops_per_second = 0.0;
};

/** @brief Payload identifying a local eigensolve that did not converge. */
struct LocalNonconvergenceProgress {
    /// Zero-based sweep index.
    std::size_t sweep_index = 0;
    /// Zero-based bond index.
    std::size_t bond_index = 0;
};

/** @brief Host-observed phases for one completed single-root SU(2) update. */
struct UpdatePhaseWallSecondsProgress {
    double update = 0.0;
    double merge = 0.0;
    double descriptor = 0.0;
    double diagonal = 0.0;
    double local_solve = 0.0;
    double white = 0.0;
    double split = 0.0;
    double gauge = 0.0;
    double boundary = 0.0;
    double unattributed = 0.0;
};

/** @brief Payload emitted after one scalar local bond update. */
struct UpdateCompleteProgress {
    /// Zero-based sweep index.
    std::size_t sweep_index = 0;
    /// Sweep traversal direction.
    SweepDirection direction = SweepDirection::left_to_right;
    /// Zero-based bond index.
    std::size_t bond_index = 0;
    /// Requested and retained symmetry-appropriate bond dimensions.
    std::size_t requested_bond_dimension = 0;
    std::size_t retained_bond_dimension = 0;
    /// Physical Hamiltonian applications used by this update.
    std::size_t physical_h_napplies = 0;
    /// Physical energy after the update.
    double energy = 0.0;
    /// Independently evaluated local residual norm.
    double independent_residual_norm = 0.0;
    /// Full update wall time in seconds.
    double wall_seconds = 0.0;
    /// Available only for single-root SU(2) execution.
    std::optional<UpdatePhaseWallSecondsProgress> phase_wall_seconds;
    /// In a stability sweep, the lowest energy orthogonal to the solution minus the solved
    /// energy; negative means a lower state was found and replaced the solution.
    std::optional<double> stability_gap;
};

/** @brief Stability-check outcome of one sweep. */
struct StabilityCheckProgress {
    /// Bonds probed.
    std::size_t bonds = 0;
    /// Bonds at which a lower state was found and replaced the solution.
    std::size_t instabilities = 0;
    /// Most negative stability gap and its zero-based bond, when instabilities is positive.
    double largest_drop = 0.0;
    std::size_t largest_drop_bond = 0;
};

/** @brief Payload emitted after one scalar sweep. */
struct SweepCompleteProgress {
    /// Zero-based sweep index.
    std::size_t sweep_index = 0;
    /// Requested cap and largest retained bond dimension in the sweep.
    std::size_t requested_bond_dimension = 0;
    std::size_t maximum_retained_bond_dimension = 0;
    /// Physical energy at the end of the sweep.
    double energy = 0.0;
    /// Largest independent local residual in the sweep.
    double maximum_independent_residual_norm = 0.0;
    /// Full sweep wall time in seconds.
    double wall_seconds = 0.0;
    /// Whether all scalar sweep convergence criteria passed.
    bool converged = false;
    /// Present for a stability sweep.
    std::optional<StabilityCheckProgress> stability;
};

/** @brief Payload emitted at the converged end of a scalar DMRG solve. */
struct DMRGEndProgress {
    /// Scalar solve status.
    Status status = Status::runtime_failed;
};

/** @brief Payload emitted when sequential optimization of a root begins. */
struct RootBeginProgress {
    /// Zero-based root index.
    std::size_t root_index = 0;
};
/** @brief Payload emitted when a sequentially optimized root is accepted. */
struct RootAcceptedProgress {
    /// Zero-based root index.
    std::size_t root_index = 0;
};

/** @brief Projected sequential effective-Hamiltonian application progress. */
struct ProjectedMatvecProgress {
    /// Zero-based root index.
    std::size_t root_index = 0;
    /// Zero-based sweep index.
    std::size_t sweep_index = 0;
    /// Zero-based bond index.
    std::size_t bond_index = 0;
    /// One-based application count within the current local solve.
    std::size_t nmatvecs = 0;
};

/** @brief Empty marker emitted before the final sequential Gram check. */
struct FinalGramBeginProgress {};
/** @brief Empty marker emitted after the final sequential Gram check. */
struct FinalGramCompleteProgress {};
/** @brief Fresh single-root warm-up begins. */
struct WarmupBeginProgress {
    std::size_t nroots = 0U, sweeps = 0U, bond_dim = 0U;
};
/** @brief Warm-up selection before the single-root schedule starts. */
struct WarmupCompleteProgress {
    std::size_t selected_root = 0U;
    double energy = 0.0, wall_seconds = 0.0;
};
/** @brief Empty marker emitted when state-averaged optimization begins. */
struct StateAvgBeginProgress {};
/** @brief Shared state-averaged bond update with one physical value per root. */
struct StateAvgUpdateCompleteProgress {
    std::size_t sweep_index = 0;
    SweepDirection direction = SweepDirection::left_to_right;
    std::size_t bond_index = 0;
    std::size_t requested_bond_dimension = 0;
    std::size_t retained_bond_dimension = 0;
    std::vector<double> energies;
    std::vector<double> independent_residual_norms;
    std::vector<std::size_t> physical_h_napplies;
    double wall_seconds = 0.0;
    /// Phase timing of the shared update when the run records it.
    std::optional<UpdatePhaseWallSecondsProgress> phase_wall_seconds;
    /// In a stability sweep, the lowest energy orthogonal to every root minus the highest root's.
    std::optional<double> stability_gap;
};
/** @brief Empty marker emitted after one state-averaged Gram evaluation. */
struct StateAvgGramCompleteProgress {};
/** @brief State-averaged sweep completion with one physical value per root. */
struct StateAvgSweepCompleteProgress {
    std::size_t sweep_index = 0;
    std::size_t requested_bond_dimension = 0;
    std::size_t maximum_retained_bond_dimension = 0;
    std::vector<double> energies;
    std::vector<double> maximum_independent_residual_norms;
    double wall_seconds = 0.0;
    bool converged = false;
    /// Present for a stability sweep.
    std::optional<StabilityCheckProgress> stability;
};
/** @brief Emitted when the extrapolation phase begins after the ground state converged. */
struct ExtrapolationBeginProgress {
    /// Largest bond dimension the converged run kept.
    std::size_t reference_bond_dimension = 0;
    /// Bond-dimension caps of the points, in sweep order.
    std::vector<std::size_t> bond_dimensions;
    /// Whether the points were chosen automatically.
    bool automatic = false;
};
/** @brief Emitted when one extrapolation point converged. */
struct ExtrapolationPointProgress {
    /// Bond-dimension cap of the point.
    std::size_t bond_dimension = 0;
    /// Sweeps run at the point.
    std::size_t sweeps = 0;
    /// Energy at the end of the point's final sweep.
    double energy = 0.0;
    /// Largest discarded fraction of the point's final sweep.
    double discarded_fraction = 0.0;
};
/**
 * @brief Live solver telemetry emitted synchronously while a run is in progress.
 *
 * The active alternative identifies the stage and carries only data available
 * at emission time. Use DMRGResult, not a terminal event, for the final outcome.
 */
using ProgressEvent = std::variant<
    PreflightCompleteProgress, RightBoundaryStepBeginProgress, RightBoundaryStepCompleteProgress,
    MatvecProgress, EffectiveHamiltonianFlopsProgress, LocalNonconvergenceProgress,
    UpdateCompleteProgress, SweepCompleteProgress, DMRGEndProgress, RootBeginProgress,
    RootAcceptedProgress, ProjectedMatvecProgress, FinalGramBeginProgress,
    FinalGramCompleteProgress, WarmupBeginProgress, WarmupCompleteProgress, StateAvgBeginProgress,
    StateAvgUpdateCompleteProgress, StateAvgGramCompleteProgress, StateAvgSweepCompleteProgress,
    ExtrapolationBeginProgress, ExtrapolationPointProgress>;

/** @brief Optional metadata added when a ProgressEvent is serialized. */
struct ProgressContext {
    /// Caller-supplied event sequence number.
    std::size_t sequence = 0;
    /// Zero-based root index, when the event belongs to one root.
    std::optional<std::size_t> root_index;
};

/** @brief Return the stage corresponding to the active event alternative. */
[[nodiscard]] VIBEMAQUIS_API ProgressStage progress_stage(const ProgressEvent& event) noexcept;
/** @brief Return the event's explicit zero-based root index, when present. */
[[nodiscard]] VIBEMAQUIS_API std::optional<std::size_t>
progress_root_index(const ProgressEvent& event) noexcept;
/**
 * @brief Serialize one event as a self-contained JSON object.
 * @param context Optional caller metadata included as sequence and context_root_index.
 * @return JSON text without a trailing newline.
 */
[[nodiscard]] VIBEMAQUIS_API std::string
progress_event_to_json(const ProgressEvent& event,
                       std::optional<ProgressContext> context = std::nullopt);

/** @brief Synchronous callback invoked with each emitted ProgressEvent. */
using ProgressCallback = std::function<void(const ProgressEvent&)>;

} // namespace vibemaquis

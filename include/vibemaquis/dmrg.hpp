#pragma once

#include "vibemaquis/progress.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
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

/** @brief An FCIDUMP source read from a filesystem path. */
struct FcidumpPath {
    /** @brief Store the path; the file is read and validated by run(). */
    explicit FcidumpPath(std::filesystem::path value) : value(std::move(value)) {}
    /// Path to the FCIDUMP file.
    std::filesystem::path value;
};

/** @brief An FCIDUMP source supplied as owned text. */
struct FcidumpText {
    /** @brief Store FCIDUMP text for later validation by run(). */
    explicit FcidumpText(std::string value) : value(std::move(value)) {}
    /// Complete FCIDUMP contents.
    std::string value;
};

/** @brief Owned FCIDUMP input represented by either a path or in-memory text. */
using FcidumpSource = std::variant<FcidumpPath, FcidumpText>;

namespace detail {
class DMRGAccess;
class DMRGFrontendAccess;
} // namespace detail
namespace dmrg_detail {
struct ParsedInput;
}
struct DMRGResult;

/** @brief Symmetry backend used to represent the wavefunction. */
enum class Sym : std::uint8_t {
    su2 ///< Spin-adapted SU(2) representation.
};

/** @brief Execution backend used for local effective-H work. */
enum class Backend : std::uint8_t { CPU, CUDA };

/** @brief Where a run or a measurement executes: the settings of TOML's `[dmrg.execution]`. */
struct Execution {
    /// CPU execution or source-built CUDA execution.
    Backend backend = Backend::CPU;
    /// CUDA device indices this process drives, each at most once; ignored for CPU execution.
    /// Empty selects every visible device.
    std::vector<std::size_t> gpu_devices{};
    /// Total host lanes; zero selects platform-detected automatic concurrency.
    std::size_t cpu_threads = 0U;
    /// MB of host memory this process may use, as PySCF's max_memory: stored boundaries stay in
    /// memory up to it less what the process holds when the work starts.
    std::size_t max_memory = 4000U;
    /// Directory for stored boundaries beyond max_memory. Empty: nothing is written to disk and
    /// a run that needs more memory stops with an error naming max_memory and scratch_dir.
    std::string scratch_dir{};
};

/** @brief Try checkpoint initialization, otherwise keep the configured fresh initialization.
 * Available through the C++ and direct Python options; it does not change the checkpoint format.
 */
struct CheckpointStart {
    std::string path;
    /// If set, an accepted checkpoint uses the final reachable cap/floor, no noise, stability
    /// check or extrapolation, and at most this many sweeps (capped by DMRGOpts::max_sweeps).
    std::optional<std::size_t> max_sweeps = {};
    /// Energy tolerance for that short schedule; absent keeps DMRGOpts::energy_tol.
    std::optional<double> energy_tol = {};
    /// A caller-known incompatibility absent from checkpoint metadata (e.g. PySCF group name).
    std::string fallback_reason = {};
};

/** @brief How a fresh run allocates its initial bond sectors. */
enum class InitMethod {
    random, ///< Full-space allocation with random initial tensors (default).
    occ,    ///< Occupation-prior allocation with random initial tensors.
    chkp,   ///< Start a new run from checkpoint wavefunctions.
    ci_deas ///< Entropy-prioritized CI environments during the first directional sweep.
};

/** @brief Algorithm used to optimize one or more roots. */
enum class MultiRootMethod : std::uint8_t {
    sequential, ///< Optimize roots sequentially with constraints on earlier roots.
    state_avg   ///< Optimize all roots with a shared state-averaged objective.
};

/** @brief Meaning of an objective value reported in solver telemetry. */
enum class RootObjective : std::uint8_t {
    physical,    ///< Physical energy of one root.
    constrained, ///< Sequential-root objective including orthogonality constraints.
    state_avg    ///< Weighted state-averaged objective shared by all roots.
};

/** @brief How a run used its restart checkpoint. */
enum class RestartKind : std::uint8_t {
    continued, ///< Same Hamiltonian: the run continued the checkpoint's sweeps.
    started    ///< Explicit checkpoint initialization started a new run from its MPS.
};

/** @brief Return the stable public name of a symmetry backend. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(Sym) noexcept;
/** @brief Return the stable public name of a multi-root method. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(MultiRootMethod) noexcept;
/** @brief Return the stable public name of a root objective. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(RootObjective) noexcept;
/** @brief Return the stable public name of a restart kind. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(RestartKind) noexcept;

/** @brief Target sector for the spin-adapted SU(2) backend. */
struct Su2Sector {
    /// Target total spin multiplied by two (2S); absent: |MS2| of the FCIDUMP.
    std::optional<int> spin_twice;
    /// Target irrep, 1-8 in the FCIDUMP ORBSYM (Molpro) numbering; 1 without ORBSYM.
    int irrep = 1;
};

/**
 * @brief Bond dimensions of the extrapolation points of a ground-state run.
 *
 * After the run converges at its final bond dimension, it sweeps on at each point's smaller
 * bond dimension in turn, without noise or the stability check, until the point's energy
 * converges, and fits E = E0 + slope * discarded to the converged and the points' energies and
 * largest discarded fractions. The returned state, energy, RDMs and checkpoint stay those of the
 * converged final bond dimension. Off when neither automatic nor bond_dims is set.
 */
struct Extrapolate {
    /// Points at the converged retained bond dimension times 0.8, 0.64, 0.512 and 0.4096.
    bool automatic = false;
    /// Explicit points (multiplets), strictly decreasing, below the final max_bond_dims entry.
    std::vector<std::size_t> bond_dims;
    /// Whether extrapolation is requested.
    [[nodiscard]] bool enabled() const noexcept { return automatic || !bond_dims.empty(); }
};

/**
 * @brief Optional complete-sweep checkpoint input and output paths.
 *
 * A restart resumes the same Hamiltonian and weights, orbitals, irreps, electron count,
 * spin, orbital order, root count and method. Sweep counters continue; solver control
 * changes other than max_sweeps clear convergence (a run warning names them).
 */
struct ChkpOpts {
    /// Checkpoint to restart from, or no restart when absent.
    std::optional<std::filesystem::path> restart;
    /// Destination for complete-sweep checkpoints, or no output when absent.
    std::optional<std::filesystem::path> output;
};

/**
 * @brief Owned configuration for one DMRG run.
 *
 * run() validates all scalar and cross-field constraints and reports failures in
 * DMRGResult rather than throwing.
 */
struct DMRGOpts {
    DMRGOpts() = default;
    /** @brief Construct options from an owned FCIDUMP source and target sector. */
    DMRGOpts(FcidumpSource source, Su2Sector sector) : source(std::move(source)), sector(sector) {}

    /// FCIDUMP path or owned FCIDUMP text.
    FcidumpSource source = FcidumpText{""};
    /// Target quantum-number sector and symmetry backend.
    Su2Sector sector{0};

    /// Zero-based permutation of all input orbitals; empty keeps input order.
    std::vector<std::size_t> orbital_order;
    /// With orbital_order empty: order the orbitals by the Fiedler vector of the roots' mutual
    /// information from a pre-run at fiedler_bond_dim (the same target, the first two noise
    /// amplitudes, no stability check, until its first round-trip check). A restart keeps its
    /// checkpoint's order. The order used is in DMRGResult::input.orbital_order.
    bool fiedler_order = false;
    /// Bond dimension of the Fiedler or CI-DEAS pre-run (default 512), capped at the largest
    /// max_bond_dims entry. Without fiedler_order, CI-DEAS keeps orbital_order (or input order).
    std::optional<std::size_t> fiedler_bond_dim;
    /// Initial wavefunction or bond-sector allocation; restarts require random and no occupations.
    InitMethod init_method = InitMethod::random;
    /// Optional checkpoint attempt; init_method and its settings describe the fresh fallback.
    std::optional<CheckpointStart> checkpoint_start;
    /// Required with init_method == InitMethod::occ, empty otherwise.
    /// Spin-summed occupations in input FCIDUMP order: one finite value in [0,2] per orbital,
    /// summing to N within 1e-8 * max(1,N), with positive target prior weight.
    std::vector<double> init_occ;
    /// Required only with init_method == InitMethod::chkp: input checkpoint path.
    std::string init_chkp;
    /// Optional zero-based checkpoint root; requires chkp initialization and a single-root run.
    std::optional<std::size_t> init_chkp_root;
    /// Maximum CI-DEAS environment holes and particles relative to the reference; raised if
    /// needed. Nondefault values require init_method == InitMethod::ci_deas.
    int init_ci_deas_excitation_level = 2;
    /// Positive bond-dimension caps (multiplets) used as the sweep schedule; entry s caps
    /// directional sweep s and the last entry repeats.
    std::vector<std::size_t> max_bond_dims{64U, 128U, 256U, 512U};
    /// Positive bond-dimension floors (multiplets), scheduled like max_bond_dims: a split keeps
    /// at least this many multiplets, filling with zero-weight ones past the nonzero weights,
    /// when the bond has them (dynamic block state selection's minimum). Each entry must not
    /// exceed the cap of the same sweep.
    std::vector<std::size_t> min_bond_dims{1U};
    /// Equal-weight StateAvg roots used before a fresh single-root run; one disables warm-up.
    std::size_t warmup_roots = 1U;
    /// Number of directional warm-up sweeps, independent of max_sweeps.
    std::size_t warmup_sweeps = 4U;
    /// Fixed warm-up cap and floor; absent uses max_bond_dims.front().
    std::optional<std::size_t> warmup_bond_dim;
    /// Maximum number of complete sweeps: a guard; runs normally stop at `energy_tol`.
    std::size_t max_sweeps = 1000U;
    /// Absolute convergence tolerance on the energy change between consecutive sweeps in the
    /// same direction (a round trip).
    double energy_tol = 1.0e-8;
    /// Maximum discarded Schmidt-weight fraction in [0, 1]:
    /// each split keeps the fewest multiplets meeting it, within min_bond_dims and max_bond_dims.
    double discarded_weight_cutoff = 1.0e-10;
    /// Maximum cumulative Davidson iterations across restarts for each local eigensolve.
    std::size_t davidson_max_iterations = 1000U;
    /// Absolute normalized local Davidson residual tolerance (‖r‖ ≤ davidson_tol).
    double davidson_tol = 1.0e-5;
    /// Relative random-wavefunction noise prefactors, one finite nonnegative entry per leading
    /// directional sweep, except its last bond. The added vector's norm relative to the root
    /// is half the prefactor times that root's previous maximum discarded weight (one before
    /// the first sweep), then the root is normalized and split by ordinary SVD.
    /// Empty disables; a zero prefactor or previous weight leaves the vector unchanged.
    /// Convergence is declared only from the third noise-free sweep after the last positive entry;
    /// a smaller max_sweeps stops the run unconverged.
    std::vector<double> noise;
    /// After each sweep that would converge, sweep once more and probe every bond for a lower
    /// state orthogonal to the solution (a second-order stability check). A lower state replaces
    /// the solution and the sweeps continue. Single-root runs and sequential root zero; StateAvg
    /// probes for a state orthogonal to every root and below the highest one, which replaces it.
    /// Off by default.
    bool stability_check = false;
    /// Where the run executes.
    Execution execution;
    /// Optional synchronous callback invoked with live progress events.
    ProgressCallback progress_callback;

    /// Positive number of requested roots.
    std::size_t nroots = 1U;
    /// Multi-root algorithm: state averaging by default, projected sequential roots on request.
    MultiRootMethod excited_method = MultiRootMethod::state_avg;
    /// State-average weights; empty requests equal weights.
    std::vector<double> weights;
    /// Restart and checkpoint-output configuration.
    ChkpOpts chkp;
    /// Energy extrapolation in the discarded weight after the ground state converges; off by
    /// default and only for one root.
    Extrapolate extrapolate;

private:
    friend class detail::DMRGFrontendAccess;
    std::shared_ptr<const dmrg_detail::ParsedInput> prepared_input_;
    std::vector<double> ci_deas_entropies_; // input orbital order
    double ci_deas_pilot_seconds_ = 0.0;
};

/** @brief Summary of the validated FCIDUMP input used by a run. */
struct InputSummary {
    /// Number of DMRG lattice sites.
    std::size_t nsites = 0U;
    /// Electron count from the FCIDUMP NELEC header.
    int header_nelec = 0;
    /// Twice the spin projection from the FCIDUMP MS2 header.
    int header_ms2 = 0;
    /// Orbital irreps in calculation order, numbered as the FCIDUMP ORBSYM (1-8).
    std::vector<unsigned> orbital_irreps;
    /// Number of parsed one-body integral records.
    std::size_t one_body_nrecords = 0U;
    /// Number of parsed two-body integral records.
    std::size_t two_body_nrecords = 0U;
    /// The run's orbital order: the input orbital at each site (0-based).
    std::vector<std::size_t> orbital_order;
};

/**
 * @brief Telemetry for one local optimization and truncation at one bond.
 *
 * Entries appear in execution order in RootResult::updates.
 */
struct RootUpdateTrace {
    /// Zero-based index of the root being optimized.
    std::size_t root_index = 0U;
    /// Zero-based sweep index.
    std::size_t sweep_index = 0U;
    /// Zero-based bond index updated during this step.
    std::size_t bond_index = 0U;
    /// Direction in which the sweep traversed the bond.
    SweepDirection direction = SweepDirection::left_to_right;
    /// Bond-dimension cap requested for this update.
    std::size_t requested_bond_dimension = 0U;
    /// Symmetry-reduced bond dimension retained after truncation.
    std::size_t retained_bond_dimension = 0U;
    /// Full symmetry-expanded bond dimension retained after truncation.
    std::size_t retained_full_bond_dimension = 0U;

    /// Physical energy of this root after the update.
    double energy = 0.0;
    /// Value minimized by the local solve.
    double objective = 0.0;
    /// Meaning of objective: physical, constrained, or state averaged.
    RootObjective objective_kind = RootObjective::physical;
    /// Independently evaluated residual norm after the local solve.
    double independent_residual_norm = 0.0;
    /// Number of orthogonality constraints, when applicable.
    std::optional<std::size_t> nconstraints;
    /// Numerical rank of the constraint space, when applicable.
    std::optional<std::size_t> numerical_constraint_rank;
    /// Largest post-solve constraint overlap, when applicable.
    std::optional<double> maximum_constraint_leakage;

    /// Absolute weight removed by truncation.
    double discarded_weight = 0.0;
    /// Fraction of the pre-truncation weight that was removed.
    double discarded_fraction = 0.0;
    /// Squared singular weight excluded by exact sector capacities.
    /// Noise-free single-root sweeps with orthonormal environments exclude only roundoff.
    double capacity_discarded_weight = 0.0;
    /// Whether the bond-dimension cap, not discarded_weight_cutoff, decided the truncation.
    bool maximum_limited = false;
    /// Iterations used by the local eigensolver, when reported.
    std::optional<std::size_t> local_niterations;
    /// Physical Hamiltonian applications used by this update.
    std::size_t physical_h_napplies = 0U;
    /// Hamiltonian applications used for independent residual checks.
    std::size_t independent_residual_napplies = 0U;
    /// Number of local eigensolver invocations, when reported.
    std::optional<std::size_t> nsolves;
    /// In a stability sweep, the lowest energy orthogonal to the solution minus the solved energy;
    /// negative means a lower state was found and replaced the solution.
    std::optional<double> stability_gap;
    /// Wall-clock time spent in this update, in seconds.
    double wall_seconds = 0.0;
};

/**
 * @brief End-of-sweep telemetry for one root.
 *
 * Entries include convergence decisions and sweep-wide maxima and appear in
 * execution order in RootResult::sweeps.
 */
struct RootSweepTrace {
    /// Zero-based index of the root summarized by this sweep.
    std::size_t root_index = 0U;
    /// Zero-based sweep index.
    std::size_t sweep_index = 0U;
    /// Bond-dimension cap requested for this sweep.
    std::size_t requested_bond_dimension = 0U;
    /// Physical root energy at the end of the sweep.
    double energy = 0.0;
    /// Change in physical energy from the sweep a round trip earlier (two sweeps back, in the
    /// same direction), when available.
    std::optional<double> energy_delta;
    /// Objective value at the end of the sweep.
    double objective = 0.0;
    /// Change in objective from the preceding sweep, when available.
    std::optional<double> objective_delta;
    /// Meaning of objective: physical, constrained, or state averaged.
    RootObjective objective_kind = RootObjective::physical;
    /// Largest independently evaluated residual norm in the sweep.
    double maximum_independent_residual_norm = 0.0;
    /// Absolute normalized overlaps with earlier roots.
    std::vector<double> absolute_normalized_overlaps;
    /// Largest value in absolute_normalized_overlaps, or zero when empty.
    double maximum_absolute_normalized_overlap = 0.0;
    /// Largest discarded weight among the sweep's updates, when reported.
    std::optional<double> maximum_discarded_weight;
    /// Number of local bond updates completed, when reported.
    std::optional<std::size_t> nupdates;
    /// In a stability sweep, the bonds at which a lower state was found; absent otherwise.
    std::optional<std::size_t> stability_instabilities;
    /// Whether the objective-change criterion passed.
    bool objective_converged = false;
    /// Whether the residual criterion passed.
    bool residual_accepted = false;
    /// Whether overlap constraints passed.
    bool overlap_accepted = false;
    /// Whether the requested root ordering passed.
    bool order_accepted = false;
    /// Whether all required convergence criteria passed.
    bool converged = false;
    /// Wall-clock time spent in this sweep, in seconds.
    double wall_seconds = 0.0;
    /// Whether this sweep belongs to the extrapolation phase after convergence.
    bool extrapolation = false;
};

/** @brief One extrapolation point: a converged energy at a bond-dimension cap. */
struct ExtrapolationPoint {
    /// Bond-dimension cap of the point (multiplets).
    std::size_t bond_dim = 0U;
    /// Largest bond dimension the point's final sweep kept.
    std::size_t retained_bond_dim = 0U;
    /// Energy at the end of the point's final sweep.
    double energy = 0.0;
    /// Largest discarded fraction of the point's final sweep.
    double discarded_fraction = 0.0;
    /// Sweeps run at this point (for the first point, the run's own sweeps).
    std::size_t sweeps = 0U;
    /// Energy minus the fitted line at this point, when fitted.
    std::optional<double> residual;
};

/** @brief Energy extrapolation of a ground-state root in its largest discarded fraction. */
struct Extrapolation {
    /// Whether the points were chosen automatically.
    bool automatic = false;
    /// The converged run (first) and each point in sweep order.
    std::vector<ExtrapolationPoint> points;
    /// The converged run discarded nothing above the cutoff, so E0 is its energy, exactly.
    bool skipped = false;
    /// Whether every requested point converged within max_sweeps (false while they still run).
    bool complete = false;
    /// Extrapolated energy E0, when fitted or skipped.
    std::optional<double> energy;
    /// Error estimate: the larger of |E0 - E(converged)| / 5 and the change of E0 without the
    /// point of largest discarded fraction; zero when skipped.
    std::optional<double> error;
    /// Fitted slope dE/d(discarded fraction).
    std::optional<double> slope;
    /// Coefficient of determination of the fit.
    std::optional<double> r_squared;
};

namespace detail {
class WFAccess;
class DenseRDMTensorAccess;
class PackedRDM3Access;
class OrbQInfoTensorAccess;
class OrbQInfoAccess;
} // namespace detail

/**
 * @brief Copyable immutable owner of a retained wavefunction.
 *
 * Copies share const storage. A WF remains usable after its originating result
 * is destroyed. Measurement functions reject an invalid WF.
 */
class WF {
public:
    /// @name Shared-owner value semantics
    /// @{
    VIBEMAQUIS_API WF(const WF&) noexcept;
    VIBEMAQUIS_API WF(WF&&) noexcept;
    VIBEMAQUIS_API WF& operator=(const WF&) noexcept;
    VIBEMAQUIS_API WF& operator=(WF&&) noexcept;
    VIBEMAQUIS_API ~WF();
    /// @}
    /** @brief Return whether this handle owns a retained wavefunction. */
    [[nodiscard]] VIBEMAQUIS_API bool valid() const noexcept;
    /** @brief Return the number of spatial orbitals, or zero when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::size_t norbitals() const noexcept;
    /** @brief Return the symmetry backend, or no value when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::optional<Sym> symmetry() const noexcept;
    /** @brief Return the energy the run (or checkpoint) recorded for this state, if any.
     *  A compressed copy has none. */
    [[nodiscard]] VIBEMAQUIS_API std::optional<double> energy() const noexcept;
    /** @brief Return whether this state's root converged, if known (not for compressed copies). */
    [[nodiscard]] VIBEMAQUIS_API std::optional<bool> converged() const noexcept;
    /** @brief Return this state's root (0-based). */
    [[nodiscard]] VIBEMAQUIS_API std::size_t root() const noexcept;
    /** @brief Return the orbital order: the input orbital at each site (0-based). */
    [[nodiscard]] VIBEMAQUIS_API std::vector<std::size_t> orbital_order() const;
    /** @brief Retained multiplets per internal bond in site order; empty when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::vector<std::size_t> bond_dims() const;

private:
    friend class detail::WFAccess;
    WF() noexcept;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/**
 * @brief Load an immutable wavefunction from a validated HDF5 checkpoint.
 * @param path Path encoded as a string view; it need not be null terminated.
 * @param root The root (0-based) of a multi-root checkpoint; absent or 0 for a single-root one.
 * @return A valid owning wavefunction handle.
 * @throws std::invalid_argument if the path or checkpoint contents are invalid, or `root` is not
 * one the checkpoint holds.
 */
[[nodiscard]] VIBEMAQUIS_API WF load_wf(std::string_view path,
                                        std::optional<std::size_t> root = std::nullopt);

/**
 * @brief Return a normalized copy truncated to at most bond_dim SU(2) multiplets per bond.
 *
 * Canonicalizes the MPS, then makes one SVD truncation sweep without Hamiltonian
 * applications or energy optimization. The input state and orbital order are preserved.
 * @param bond_dim Positive maximum number of retained multiplets.
 * @param execution Where the truncation SVDs run, as in a run; the default is the CPU.
 * @throws std::invalid_argument for an invalid wavefunction or zero bond_dim.
 * @throws std::runtime_error for contention or a nonfinite or zero-norm state.
 */
[[nodiscard]] VIBEMAQUIS_API WF compress(const WF&, std::size_t bond_dim,
                                         const Execution& execution = {});

/** @brief One prefix charge sector of a bond's spin-averaged spectrum. */
struct SchmidtSector {
    int spin_twice = 0;          ///< Twice the prefix spin.
    int particle_number = 0;     ///< Prefix electron count.
    int irrep = 1;               ///< Prefix irrep, 1-8 in FCIDUMP ORBSYM (Molpro) numbering.
    std::vector<double> weights; ///< Descending weights per member of each multiplet.
};

/** @brief Spectrum and entropy of one internal cut, in MPS site order. */
struct SchmidtSpectrum {
    std::vector<SchmidtSector> sectors;
    std::size_t reduced_dim = 0; ///< Number of stored multiplets, including zero weights.
    std::size_t full_dim = 0;    ///< Sum of (spin_twice + 1) times the sector dimension.
    double entropy = 0.0;        ///< -sum (spin_twice + 1) * p * ln(p), omitting zero weights.
};

/**
 * @brief Left-block spectrum of the spin-averaged state, without modifying or truncating it.
 *
 * Cut i separates sites [0,i] from [i+1,L-1]; site j holds orbital_order()[j].
 * A reduced singular value sigma contributes p = sigma^2 / ((2S+1) * sum sigma^2)
 * per member, so sum (2S+1)*p = 1. Returns L-1 records; entropy uses natural logs.
 * For singlets this is the full Schmidt spectrum and entanglement entropy. For non-singlets
 * the spin-averaged state is mixed, so left and right block entropies can differ.
 * @throws std::invalid_argument for an invalid retained SU2 state.
 * @throws std::runtime_error for contention or a nonfinite or zero-norm state.
 */
[[nodiscard]] VIBEMAQUIS_API std::vector<SchmidtSpectrum>
schmidt_spectrum(const WF&, const Execution& execution = {});

/**
 * @brief Distribute the runs that follow over the ranks of an MPI communicator.
 * @param mpi_fortran_handle The communicator's Fortran handle (`MPI_Comm_c2f`; mpi4py:
 * `comm.py2f()`), or none: every process runs alone again. Launch one process per GPU, with one
 * visible GPU per process, on one node or across nodes (`backend = "cuda"`); every rank makes the
 * same calls and gets the same results. MPI must be initialized by the caller with at least
 * `MPI_THREAD_SERIALIZED`.
 * @throws std::runtime_error without an MPI build, or when MPI is not initialized.
 */
VIBEMAQUIS_API void set_communicator(std::optional<int> mpi_fortran_handle);

/**
 * @brief Copyable immutable owning tensor of row-major binary64 RDM values.
 *
 * Shapes are (L,L) for rank one, (L,L,L,L) for rank two, and (L,L,L,L,L,L) for a
 * PackedRDM3 expansion. Values and axes use original FCIDUMP orbital order.
 */
class DenseRDMTensor {
public:
    /// @name Shared-owner value semantics
    /// @{
    VIBEMAQUIS_API DenseRDMTensor(const DenseRDMTensor&) noexcept;
    VIBEMAQUIS_API DenseRDMTensor(DenseRDMTensor&&) noexcept;
    VIBEMAQUIS_API DenseRDMTensor& operator=(const DenseRDMTensor&) noexcept;
    VIBEMAQUIS_API DenseRDMTensor& operator=(DenseRDMTensor&&) noexcept;
    VIBEMAQUIS_API ~DenseRDMTensor();
    /// @}
    /** @brief Return whether this handle owns a measured tensor. */
    [[nodiscard]] VIBEMAQUIS_API bool valid() const noexcept;
    /** @brief Return the particle rank, or zero when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::uint8_t particle_rank() const noexcept;
    /** @brief Return L, the number of spatial orbitals, or zero when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::size_t norbitals() const noexcept;
    /** @brief Return tensor extents; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const std::size_t> shape() const noexcept;
    /** @brief Return row-major byte strides; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const std::size_t> byte_strides() const noexcept;
    /** @brief Return read-only contiguous values; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const double> values() const noexcept;

private:
    friend class detail::DenseRDMTensorAccess;
    DenseRDMTensor() noexcept;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};
/** @brief Dense 1- and 2-RDM results returned together by rdm12(). */
struct RDM12 {
    /// Spin-traced spatial 1-RDM with shape (L,L).
    DenseRDMTensor rdm1;
    /// Spin-traced spatial 2-RDM with shape (L,L,L,L).
    DenseRDMTensor rdm2;
};

/**
 * @brief Copyable immutable symmetric packed spin-traced spatial 3-RDM.
 *
 * Holds `G[t,u,v,x,y,z] = Σ ⟨a†t a†v a†y az ax au⟩` (spins summed over each pair) in
 * original FCIDUMP orbital order, or a quantity with the same pair-permutation symmetry
 * such as the Fock-contracted 4-RDM. Element (t,u,v,x,y,z) is stored once per
 * permutation of its three pairs (t,u), (v,x), (y,z): with pair numbers `p·L + q` sorted
 * as i1 ≥ i2 ≥ i3, its position is `C(i1+2,3) + C(i2+1,2) + i3`, so the storage holds
 * `C(L²+2,3)` values.
 */
class PackedRDM3 {
public:
    /// @name Shared-owner value semantics
    /// @{
    VIBEMAQUIS_API PackedRDM3(const PackedRDM3&) noexcept;
    VIBEMAQUIS_API PackedRDM3(PackedRDM3&&) noexcept;
    VIBEMAQUIS_API PackedRDM3& operator=(const PackedRDM3&) noexcept;
    VIBEMAQUIS_API PackedRDM3& operator=(PackedRDM3&&) noexcept;
    VIBEMAQUIS_API ~PackedRDM3();
    /// @}
    /** @brief Return whether this handle owns measured values. */
    [[nodiscard]] VIBEMAQUIS_API bool valid() const noexcept;
    /** @brief Return L, the number of spatial orbitals, or zero when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::size_t norbitals() const noexcept;
    /** @brief Return the packed values; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const double> values() const noexcept;
    /**
     * @brief Return one element.
     * @throws std::out_of_range for an orbital index outside [0, L).
     * @throws std::logic_error when invalid.
     */
    [[nodiscard]] VIBEMAQUIS_API double operator()(std::size_t t, std::size_t u, std::size_t v,
                                                   std::size_t x, std::size_t y,
                                                   std::size_t z) const;
    /**
     * @brief Expand to a rank-three (L,L,L,L,L,L) dense tensor.
     * @throws std::length_error when the tensor exceeds the memory available to the process.
     * @throws std::logic_error when invalid.
     */
    [[nodiscard]] VIBEMAQUIS_API DenseRDMTensor to_dense() const;
    /** @brief Return the number of packed values for L orbitals. */
    [[nodiscard]] VIBEMAQUIS_API static std::size_t packed_size(std::size_t norbitals);
    /**
     * @brief Return the packed position of element (t,u,v,x,y,z).
     * @throws std::out_of_range for an orbital index outside [0, L).
     */
    [[nodiscard]] VIBEMAQUIS_API static std::size_t packed_offset(std::size_t norbitals,
                                                                  std::size_t t, std::size_t u,
                                                                  std::size_t v, std::size_t x,
                                                                  std::size_t y, std::size_t z);

private:
    friend class detail::PackedRDM3Access;
    PackedRDM3() noexcept;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/**
 * @brief One selected SU(2) rank-3 or rank-4 RDM index.
 *
 * Indices are zero-based original-FCIDUMP orbital indices. Six entries select
 * particle rank three and eight entries select particle rank four.
 */
using RDMIndex = std::variant<std::array<std::size_t, 6>, std::array<std::size_t, 8>>;

/**
 * @brief Measure the dense spin-traced spatial 1-RDM of a valid WF.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API DenseRDMTensor rdm1(const WF&, const Execution& execution = {});
/**
 * @brief Measure the dense spin-traced spatial 2-RDM of a valid WF.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API DenseRDMTensor rdm2(const WF&, const Execution& execution = {});
/**
 * @brief Measure dense spin-traced spatial 1- and 2-RDMs of a valid WF.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API RDM12 rdm12(const WF&, const Execution& execution = {});
/**
 * @brief Measure request-ordered selected SU(2) rank-3/rank-4 RDM elements.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @return One value per input index in the same order.
 * @throws std::exception for unsupported symmetry, invalid indices, contention, or failure.
 */
[[nodiscard]] VIBEMAQUIS_API std::vector<double> selected_rdms(const WF&, std::span<const RDMIndex>,
                                                               const Execution& execution = {});

/** @brief A 3-RDM and its Fock-contracted 4-RDM, returned together by rdm3_fock(). */
struct RDM3Fock {
    /// `Σ ⟨a†t a†v a†y az ax au⟩`.
    PackedRDM3 rdm3;
    /// `Σw ew ⟨a†t a†v a†y a†w aw az ax au⟩` for the supplied orbital energies `ew`.
    PackedRDM3 fock_contracted_rdm4;
};

/**
 * @brief Measure the packed spin-traced spatial 3-RDM of a valid WF.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API PackedRDM3 rdm3(const WF&, const Execution& execution = {});
/**
 * @brief Measure the packed 3-RDM and the 4-RDM contracted with a diagonal Fock operator.
 *
 * `fock_diagonal` holds one orbital energy per orbital in original FCIDUMP order; the
 * contraction assumes the Fock operator is diagonal in these orbitals (quasi-canonical).
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::invalid_argument when `fock_diagonal` has the wrong length or is nonfinite.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API RDM3Fock rdm3_fock(const WF&, std::span<const double> fock_diagonal,
                                                const Execution& execution = {});

/**
 * @brief Return the real normalized overlap <bra|ket> / sqrt(<bra|bra><ket|ket>).
 *
 * overlap(wf, wf) is one for every valid WF, including states stored with nonunit norm.
 * Compatibility and execution requirements are the same as transition_rdm12(), including
 * the target sector.
 * @throws std::invalid_argument when the WFs are incompatible.
 * @throws std::exception for invalid state, contention, allocation or contraction failure.
 */
[[nodiscard]] VIBEMAQUIS_API double overlap(const WF& bra, const WF& ket,
                                            const Execution& execution = {});

/**
 * @brief Measure dense spin-traced spatial transition 1- and 2-RDMs <bra|...|ket>.
 *
 * `rdm1[p,q] = sum_s <bra| p+_s q_s |ket>` and `rdm2[p,q,r,s] = sum <bra| p+ r+ s q |ket>`,
 * divided by `sqrt(<bra|bra><ket|ket>)`, in input orbital order. Swapping bra and ket
 * transposes every (creator, annihilator) pair. The two WFs must share orbitals, orbital
 * order, irreps and target state (spin, electrons, irrep); they may come from different solves
 * and have different bond dimensions.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::invalid_argument when the WFs are incompatible.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API RDM12 transition_rdm12(const WF& bra, const WF& ket,
                                                    const Execution& execution = {});

/**
 * @brief Measure the packed spin-traced spatial transition 3-RDM
 * `G[t,u,v,x,y,z] = sum <bra| t+ v+ y+ z x u |ket>` (see transition_rdm12()).
 *
 * Every slot is measured: with bra != ket the transposed element is the reversed transition.
 * @throws std::invalid_argument when the WFs are incompatible.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API PackedRDM3 transition_rdm3(const WF& bra, const WF& ket,
                                                        const Execution& execution = {});

/**
 * @brief Measure the packed transition 3-RDM and the Fock-contracted transition 4-RDM
 * `sum_w e_w sum <bra| t+ v+ y+ w+ w z x u |ket>` (see transition_rdm3()).
 * @throws std::invalid_argument when the WFs are incompatible or `fock_diagonal` has the wrong
 * length or is nonfinite.
 * @throws std::exception (std::runtime_error, std::invalid_argument, std::length_error, ...)
 *         for invalid state, request, contention, allocation or measurement failure.
 */
[[nodiscard]] VIBEMAQUIS_API RDM3Fock transition_rdm3_fock(const WF& bra, const WF& ket,
                                                           std::span<const double> fock_diagonal,
                                                           const Execution& execution = {});

/** @brief Convention used to reduce orbital quantum-information observables. */
enum class OrbQInfoConvention : std::uint8_t {
    su2_multiplet_average ///< Average over the SU(2) spin multiplet.
};

/** @brief Return the stable lowercase name of an orbital-information convention. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(OrbQInfoConvention) noexcept;

/** @brief Copyable immutable owning tensor of row-major binary64 orbital information. */
class OrbQInfoTensor {
public:
    /// @name Empty construction and shared-owner value semantics
    /// @{
    VIBEMAQUIS_API OrbQInfoTensor() noexcept;
    VIBEMAQUIS_API OrbQInfoTensor(const OrbQInfoTensor&) noexcept;
    VIBEMAQUIS_API OrbQInfoTensor(OrbQInfoTensor&&) noexcept;
    VIBEMAQUIS_API OrbQInfoTensor& operator=(const OrbQInfoTensor&) noexcept;
    VIBEMAQUIS_API OrbQInfoTensor& operator=(OrbQInfoTensor&&) noexcept;
    VIBEMAQUIS_API ~OrbQInfoTensor();
    /// @}
    /** @brief Return whether this handle owns measured values. */
    [[nodiscard]] VIBEMAQUIS_API bool valid() const noexcept;
    /** @brief Return tensor extents; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const std::size_t> shape() const noexcept;
    /** @brief Return row-major byte strides; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const std::size_t> byte_strides() const noexcept;
    /** @brief Return read-only contiguous values; the view lives as long as this object. */
    [[nodiscard]] VIBEMAQUIS_API std::span<const double> values() const noexcept;

private:
    friend class detail::OrbQInfoTensorAccess;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/**
 * @brief Copyable immutable result of orbital quantum-information measurement.
 *
 * Tensor axes and the Fiedler permutation use zero-based original-FCIDUMP
 * orbital order. Optional metadata is absent when it is not defined by the
 * retained symmetry representation.
 */
class OrbQInfo {
public:
    /// @name Shared-owner value semantics
    /// @{
    VIBEMAQUIS_API OrbQInfo(const OrbQInfo&) noexcept;
    VIBEMAQUIS_API OrbQInfo(OrbQInfo&&) noexcept;
    VIBEMAQUIS_API OrbQInfo& operator=(const OrbQInfo&) noexcept;
    VIBEMAQUIS_API OrbQInfo& operator=(OrbQInfo&&) noexcept;
    VIBEMAQUIS_API ~OrbQInfo();
    /// @}
    /** @brief Return whether this handle owns a complete measurement. */
    [[nodiscard]] VIBEMAQUIS_API bool valid() const noexcept;
    /** @brief Return L, the number of spatial orbitals, or zero when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::size_t norbitals() const noexcept;
    /** @brief Return the symmetry backend, or no value when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::optional<Sym> symmetry() const noexcept;
    /** @brief Return the measurement convention, or no value when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::optional<OrbQInfoConvention> convention() const noexcept;
    /** @brief Return 2S for SU(2), or no value when invalid. */
    [[nodiscard]] VIBEMAQUIS_API std::optional<int> total_spin_twice() const noexcept;
    /** @brief Return one-orbital entropy with shape (L). */
    [[nodiscard]] VIBEMAQUIS_API OrbQInfoTensor s1() const noexcept;
    /** @brief Return two-orbital entropy with shape (L,L). */
    [[nodiscard]] VIBEMAQUIS_API OrbQInfoTensor s2() const noexcept;
    /** @brief Return half mutual information with shape (L,L). */
    [[nodiscard]] VIBEMAQUIS_API OrbQInfoTensor mutual_info() const noexcept;
    /** @brief Return the zero-based Fiedler permutation; the view follows this object's lifetime.
     */
    [[nodiscard]] VIBEMAQUIS_API std::span<const std::size_t> fiedler_order() const noexcept;

private:
    friend class detail::OrbQInfoAccess;
    OrbQInfo() noexcept;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

/**
 * @brief Measure orbital quantum information and a Fiedler ordering.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::exception for invalid state, contention, allocation, or numerical failure.
 */
[[nodiscard]] VIBEMAQUIS_API OrbQInfo orb_q_info(const WF&, const Execution& execution = {});

/**
 * @brief Attempted outcome and retained telemetry for one requested root.
 *
 * A root's energy is its last completed sweep's, kept whatever happened later. Its
 * wavefunction is published when the run ended at a sweep's end (published(status)).
 */
struct RootResult {
    /// Zero-based index of this root.
    std::size_t root_index = 0U;
    /// Final status of this root.
    Status status = Status::runtime_failed;
    /// Physical energy of the root's last completed sweep; absent before the first.
    std::optional<double> energy;
    /// Immutable wavefunction, when the run ended at a sweep's end (published(status)).
    std::optional<WF> wf;
    /// Objective used to optimize this root.
    RootObjective objective_kind = RootObjective::physical;
    /// Human-readable status or failure detail.
    std::string message;
    /// Detailed end-of-sweep telemetry in execution order.
    std::vector<RootSweepTrace> sweeps;
    /// Detailed local-update telemetry in execution order.
    std::vector<RootUpdateTrace> updates;
    /// Norm of the final candidate wavefunction, when available.
    std::optional<double> norm;
    /// Final value of objective_kind, when available.
    std::optional<double> objective;
    /// Largest independently evaluated residual norm over the root solve.
    std::optional<double> maximum_independent_residual_norm;
    /// Final absolute normalized overlaps with earlier roots.
    std::vector<double> absolute_normalized_overlaps;
    /// Total physical Hamiltonian applications used for this root.
    std::size_t physical_h_napplies = 0U;
    /// Total Hamiltonian applications used for independent residual checks.
    std::size_t independent_residual_napplies = 0U;
    /// Total local eigensolver iterations, when reported.
    std::optional<std::size_t> local_niterations;
    /// Bond-dimension cap requested during initial wavefunction construction.
    std::optional<std::size_t> initial_requested_bond_dimension;
    /// Symmetry-reduced dimension retained by initial wavefunction construction.
    std::optional<std::size_t> initial_retained_bond_dimension;
    /// Full symmetry-expanded dimension retained during initial construction.
    std::optional<std::size_t> initial_retained_full_bond_dimension;
    /// Whether the initial symmetry-required minimum exceeded the requested cap.
    std::optional<bool> initial_structural_minimum_exceeded_cap;
    /// Bonds at which the stability check found a lower state; absent without the check.
    std::optional<std::size_t> instabilities;
    /// Energy extrapolation, when requested.
    std::optional<Extrapolation> extrapolation;
    /// Wall-clock time spent solving this root, in seconds.
    double wall_seconds = 0.0;
};

/** @brief One directional state-averaged warm-up sweep. */
struct WarmupSweep {
    std::size_t sweep_index = 0U;
    std::vector<double> energies;
    double wall_seconds = 0.0;
};

/** @brief Warm-up history, separate from the single-root optimization. */
struct WarmupResult {
    std::size_t bond_dim = 0U;
    /// Zero-based index of the lowest-energy root in the final warm-up sweep.
    std::size_t selected_root = 0U;
    std::vector<WarmupSweep> sweeps;
    double wall_seconds = 0.0;
};

/** @brief Exclusive host wall intervals for one CLI or public API operation. */
enum class OperationPhase {
    input,
    preparation,
    restart_identity,
    checkpoint_load_validate,
    checkpoint_copy,
    warmup,
    solve_setup,
    solve_sweeps,
    solve_finalize,
    publication,
    final_validation,
    checkpoint_write,
    compression,
    measurements,
    measurement_write,
    result_output,
    progress_output,
    cleanup,
    mpi_initialize,
    synchronization,
    mpi_finalize,
    unaccounted,
    count
};
inline constexpr std::array<std::string_view, static_cast<std::size_t>(OperationPhase::count)>
    operation_phase_names{
        {"input",           "preparation",  "restart_identity",  "checkpoint_load_validate",
         "checkpoint_copy", "warmup",       "solve_setup",       "solve_sweeps",
         "solve_finalize",  "publication",  "final_validation",  "checkpoint_write",
         "compression",     "measurements", "measurement_write", "result_output",
         "progress_output", "cleanup",      "mpi_initialize",    "synchronization",
         "mpi_finalize",    "unaccounted"}};

// Coarse nested detail; these intervals do not add to the operation wall time.
enum class OperationDetail {
    checkpoint_metadata,
    checkpoint_read,
    checkpoint_validation,
    checkpoint_norm_algebra,
    checkpoint_norm_engine,
    checkpoint_norm_overlap,
    checkpoint_norm_planning,
    checkpoint_norm_execution,
    cleanup_route,
    cleanup_engine,
    cleanup_gpu_work,
    cleanup_factorizations,
    cleanup_gpu_workers,
    cleanup_gpu_pool,
    cleanup_communicators,
    cleanup_host,
    cleanup_threads,
    cleanup_unattributed,
    checkpoint_unattributed,
    count
};
inline constexpr std::array<std::string_view, static_cast<std::size_t>(OperationDetail::count)>
    operation_detail_names{"checkpoint_metadata",
                           "checkpoint_read",
                           "checkpoint_validation",
                           "checkpoint_norm_algebra",
                           "checkpoint_norm_engine",
                           "checkpoint_norm_overlap",
                           "checkpoint_norm_planning",
                           "checkpoint_norm_execution",
                           "cleanup_route",
                           "cleanup_engine",
                           "cleanup_gpu_work",
                           "cleanup_factorizations",
                           "cleanup_gpu_workers",
                           "cleanup_gpu_pool",
                           "cleanup_communicators",
                           "cleanup_host",
                           "cleanup_threads",
                           "cleanup_unattributed",
                           "checkpoint_unattributed"};

struct OperationTiming {
    std::string_view snapshot_boundary = "api_return";
    std::array<double, static_cast<std::size_t>(OperationPhase::count)> seconds{};
    std::array<double, static_cast<std::size_t>(OperationDetail::count)> detail_seconds{};
    /// The operation's wall time: its exclusive phases' sum.
    [[nodiscard]] double wall_seconds() const noexcept {
        double total = 0.0;
        for (const double s : seconds)
            total += s;
        return total;
    }
};

/** @brief Last completed operation on this thread, including standalone WF operations. */
[[nodiscard]] VIBEMAQUIS_API OperationTiming last_operation_timing() noexcept;

/** @brief Machine-readable category of a run warning. */
enum class WarningKind : std::uint8_t {
    max_sweeps,
    bond_dimension_limit,
    energy_increase,
    extrapolation,
    experimental_method,
    restart
};

/** @brief A categorized diagnostic with a human-readable message. */
struct RunWarning {
    WarningKind kind;
    std::string message;
};

/** @brief Stable result-record spelling of a warning category. */
[[nodiscard]] VIBEMAQUIS_API std::string_view to_string(WarningKind) noexcept;

/**
 * @brief Complete outcome of one DMRG run.
 *
 * Inspect status before consuming root wavefunctions. roots contains the
 * per-root outcomes with available diagnostics and may be empty when preflight
 * fails before root work begins.
 */
struct DMRGResult {
    /// Final status of the overall run.
    Status status = Status::runtime_failed;
    /// Symmetry backend used by the run.
    Sym symmetry = Sym::su2;
    /// Multi-root algorithm selected after option resolution.
    MultiRootMethod excited_method = MultiRootMethod::sequential;
    /// Human-readable run status or failure detail.
    std::string message;
    /// Validated FCIDUMP summary, or a default value if validation failed earlier.
    InputSummary input;
    /// Normalized state-average weights; empty for sequential runs.
    std::vector<double> weights;
    /// Attempted per-root outcomes in ascending index order; possibly empty after preflight
    /// failure.
    std::vector<RootResult> roots;
    /// State-averaged warm-up, including history recovered from a continued checkpoint.
    std::optional<WarmupResult> warmup;
    /// How the run resumed or started from a checkpoint; absent for a fresh initialization.
    std::optional<RestartKind> restart;
    /// Nonempty when checkpoint_start selected fresh initialization; restart is then absent.
    std::string checkpoint_fallback_reason;
    /// Wall-clock time of the operation, through its return boundary, in seconds.
    double wall_seconds = 0.0;
    /// `wall_seconds` split into exclusive phases.
    OperationTiming operation;
    /// Notes on results to treat with care: a sweep or bond-dimension limit was hit, the energy
    /// rose between sweeps, or nothing guarded against an excited state.
    std::vector<RunWarning> warnings;
};

/**
 * @brief Execute one validated DMRG request synchronously.
 * @param opts Owned source, sector, controls, and optional callback for the run.
 *
 * All expected validation, convergence, callback, allocation, and runtime
 * failures are returned through DMRGResult::status and message. No wavefunction
 * is reported on aggregate failure.
 */
[[nodiscard]] VIBEMAQUIS_API DMRGResult run(const DMRGOpts& opts) noexcept;

/**
 * @brief Measure the weighted root-ensemble spatial 1-RDM of a successful result.
 * @param weights One finite nonnegative weight per root with positive total. When empty, StateAvg
 * results use their stored optimizer weights and Sequential results use equal weights.
 * @param execution Where the measurement runs; the default is the CPU with automatic lanes.
 * @throws std::exception if the result, weights, request, or measurement is invalid.
 */
[[nodiscard]] VIBEMAQUIS_API DenseRDMTensor rdm1(const DMRGResult&,
                                                 std::span<const double> weights = {},
                                                 const Execution& execution = {});
/** @brief Measure the weighted root-ensemble spatial 2-RDM of a successful result. */
[[nodiscard]] VIBEMAQUIS_API DenseRDMTensor rdm2(const DMRGResult&,
                                                 std::span<const double> weights = {},
                                                 const Execution& execution = {});
/** @brief Measure weighted root-ensemble spatial 1- and 2-RDMs together. */
[[nodiscard]] VIBEMAQUIS_API RDM12 rdm12(const DMRGResult&, std::span<const double> weights = {},
                                         const Execution& execution = {});

} // namespace vibemaquis

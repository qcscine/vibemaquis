from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from os import PathLike
from typing import Any, Literal

OverrideValue = bool | int | float | str | Sequence[int | float] | Sequence[Sequence[int]]

__version__: str

class ConfigurationError(ValueError):
    """Invalid frontend configuration, source contents, or option combination."""

class FrontendIOError(OSError):
    """Filesystem failure while reading, writing, or resolving frontend paths."""

class Sym(Enum):
    """Spin-adapted SU(2) wavefunction symmetry."""

    SU2 = ...

class Backend(Enum):
    """Execution backend: host CPU or source-built CUDA GPU."""

    CPU = ...
    CUDA = ...

class MultiRootMethod(Enum):
    """Sequential constrained-root or shared state-averaged optimization."""

    SEQUENTIAL = ...
    STATE_AVG = ...

class RootObjective(Enum):
    """Physical, constrained, or shared state-averaged objective meaning."""

    PHYSICAL = ...
    CONSTRAINED = ...
    STATE_AVG = ...

class RestartKind(Enum):
    """How a run used its restart checkpoint."""

    CONTINUED = ...
    STARTED = ...

class WarningKind(Enum):
    """Machine-readable category of a run warning."""

    MAX_SWEEPS = ...
    BOND_DIMENSION_LIMIT = ...
    ENERGY_INCREASE = ...
    EXTRAPOLATION = ...
    EXPERIMENTAL_METHOD = ...
    RESTART = ...

    def __str__(self) -> str: ...

class RunWarning:
    """Categorized run diagnostic."""

    def __init__(self, kind: WarningKind, message: str) -> None: ...
    @property
    def kind(self) -> WarningKind:
        """Machine-readable warning category."""
        ...
    @property
    def message(self) -> str:
        """Human-readable diagnostic."""
        ...

class Status(Enum):
    """Final run or root status; only CONVERGED represents accepted success."""

    CONVERGED = ...
    VALIDATION_FAILED = ...
    LOCAL_NONCONVERGENCE = ...
    MAX_SWEEPS = ...
    RUNTIME_FAILED = ...
    BUSY = ...

class SweepDirection(Enum):
    """Increasing or decreasing traversal of zero-based bond indices."""

    LEFT_TO_RIGHT = ...
    RIGHT_TO_LEFT = ...

class SU2Sector:
    """Target sector: total 2S and irrep."""

    def __init__(self, spin_twice: int | None = None, irrep: int = 1) -> None:
        """Create a sector with target total spin 2S (None: |MS2| of the FCIDUMP) and irrep."""
        ...
    @property
    def spin_twice(self) -> int | None:
        """Target total spin multiplied by two (2S); None: |MS2| of the FCIDUMP."""
        ...
    @property
    def irrep(self) -> int:
        """Target irrep, 1-8 in the FCIDUMP ORBSYM numbering."""
        ...

class Execution:
    """Where a run or a measurement executes: the settings of TOML's [dmrg.execution]."""

    def __init__(
        self,
        *,
        backend: Backend | Literal["cpu", "cuda"] = Backend.CPU,
        gpu_devices: Iterable[int] | None = None,
        cpu_threads: int = 0,
        max_memory: int | str = 4000,
        scratch_dir: str | PathLike[str] | None = None,
    ) -> None: ...
    @property
    def backend(self) -> Backend:
        """CPU execution or source-built CUDA execution."""
        ...
    @property
    def gpu_devices(self) -> tuple[int, ...]:
        """CUDA device indices; empty selects every visible device. Ignored for CPU execution."""
        ...
    @property
    def cpu_threads(self) -> int:
        """Total host lanes; zero selects platform-detected automatic concurrency."""
        ...
    @property
    def max_memory(self) -> int:
        """MB of host memory this process may use, as PySCF's max_memory."""
        ...
    @property
    def scratch_dir(self) -> str | None:
        """Directory for stored boundaries beyond max_memory; None writes nothing to disk."""
        ...

class CheckpointStart:
    """Optional checkpoint initialization with a configured fresh fallback."""

    def __init__(
        self,
        path: str | PathLike[str],
        *,
        max_sweeps: int | None = None,
        energy_tol: float | None = None,
        fallback_reason: str = "",
    ) -> None: ...
    @property
    def path(self) -> str:
        """Checkpoint input path."""
        ...
    @property
    def max_sweeps(self) -> int | None:
        """Accepted checkpoint short-schedule cap; None uses the full schedule."""
        ...
    @property
    def energy_tol(self) -> float | None:
        """Short-schedule energy tolerance; None keeps the run's value."""
        ...
    @property
    def fallback_reason(self) -> str:
        """Caller-known incompatibility; nonempty skips the checkpoint."""
        ...

class DMRGOpts:
    """Immutable options for a direct run or resolved TOML configuration."""

    @property
    def checkpoint_start(self) -> CheckpointStart | None:
        """Optional checkpoint attempt alongside the configured fresh method."""
        ...
    def __init__(
        self,
        *,
        sector: SU2Sector = ...,
        orbital_order: Iterable[int] | Literal["fiedler"] | None = None,
        fiedler_bond_dim: int | None = None,
        init_method: Literal["random", "occ", "ci_deas", "chkp"] = "random",
        init_occ: Iterable[float] | None = None,
        init_ci_deas_excitation_level: int | None = None,
        init_chkp: str | PathLike[str] | None = None,
        init_chkp_root: int | None = None,
        checkpoint_start: CheckpointStart | None = None,
        max_bond_dims: Iterable[int] | None = None,
        min_bond_dims: Iterable[int] | None = None,
        warmup_roots: int = 1,
        warmup_sweeps: int = 4,
        warmup_bond_dim: int | None = None,
        max_sweeps: int = 1000,
        energy_tol: float = 1e-8,
        discarded_weight_cutoff: float = 1e-10,
        davidson_max_iterations: int = 1000,
        davidson_tol: float = 1e-5,
        noise: Iterable[float] | None = None,
        stability_check: bool = False,
        execution: Execution | None = None,
        nroots: int = 1,
        excited_method: MultiRootMethod | Literal["state_avg", "sequential"] = (
            MultiRootMethod.STATE_AVG
        ),
        weights: Iterable[float] | None = None,
        restart: str | PathLike[str] | None = None,
        chkp: str | PathLike[str] | None = None,
        extrapolate: str | Iterable[int] | None = None,
    ) -> None:
        """Create direct-run options; cross-field validation occurs during run().

        init_ci_deas_excitation_level defaults to 2; only accepted with init_method="ci_deas".
        """
        ...

    @staticmethod
    def from_toml(
        path: str | PathLike[str], overrides: Mapping[str, OverrideValue] | None = None
    ) -> DMRGOpts:
        """Resolve a TOML configuration and optional dotted-key overrides."""
        ...
    @property
    def sector(self) -> SU2Sector:
        """Target quantum-number sector and symmetry backend."""
        ...
    @property
    def orbital_order(self) -> tuple[int, ...]:
        """Zero-based orbital permutation; empty keeps input order."""
        ...
    @property
    def init_ci_deas_excitation_level(self) -> int:
        """Initial environment excitation restriction (default 2)."""
        ...
    @property
    def fiedler_bond_dim(self) -> int | None:
        """Entropy pre-run bond dimension (Fiedler ordering or CI-DEAS), capped at the largest
        max_bond_dims entry, or None."""
        ...
    @property
    def init_method(self) -> Literal["random", "occ", "ci_deas", "chkp"]:
        """Initial allocation: random (default), occ, ci_deas or chkp. Restarts require random."""
        ...
    @property
    def init_chkp(self) -> str:
        """Checkpoint path for a new run; empty otherwise."""
    @property
    def init_chkp_root(self) -> int | None:
        """Zero-based checkpoint root for a single-root start."""
    @property
    def init_occ(self) -> tuple[float, ...]:
        """Spin-summed occupations in FCIDUMP order: NORB finite values in [0,2], sum N
        within 1e-8 * max(1,N), and positive target weight. Follow reordering. Required
        with init_method=occ; empty otherwise. Rejected on restart."""
        ...
    @property
    def max_bond_dims(self) -> tuple[int, ...]:
        """Positive bond-dimension cap schedule (multiplets)."""
        ...
    @property
    def min_bond_dims(self) -> tuple[int, ...]:
        """Positive bond-dimension floor schedule (multiplets), never above the cap."""
        ...
    @property
    def warmup_roots(self) -> int:
        """Equal-weight warm-up roots; one disables."""
        ...
    @property
    def warmup_sweeps(self) -> int:
        """Directional warm-up sweeps, separate from the main schedule."""
        ...
    @property
    def warmup_bond_dim(self) -> int:
        """Fixed warm-up cap and floor; defaults to the first max_bond_dims entry."""
        ...
    @property
    def max_sweeps(self) -> int:
        """Maximum number of complete sweeps."""
        ...
    @property
    def energy_tol(self) -> float:
        """Absolute sweep-energy convergence tolerance."""
        ...
    @property
    def discarded_weight_cutoff(self) -> float:
        """Maximum cumulative discarded Schmidt-weight fraction in [0, 1]."""
        ...
    @property
    def davidson_max_iterations(self) -> int:
        """Maximum Davidson iterations for each local eigensolve."""
        ...
    @property
    def davidson_tol(self) -> float:
        """Absolute normalized local Davidson residual tolerance."""
        ...
    @property
    def noise(self) -> tuple[float, ...]:
        """White density weight a of each leading directional sweep; finite, nonnegative; empty disables."""
        ...
    @property
    def stability_check(self) -> bool:
        """Whether converged sweeps are followed by a stability check of every bond."""
        ...
    @property
    def execution(self) -> Execution:
        """Where the run executes: backend, GPU devices, host lanes and host-memory budget."""
        ...
    @property
    def nroots(self) -> int:
        """Positive number of requested roots."""
        ...
    @property
    def excited_method(self) -> MultiRootMethod:
        """State-averaged (default) or sequential root algorithm."""
        ...
    @property
    def weights(self) -> tuple[float, ...]:
        """State-average weights; empty requests equal weights."""
        ...
    @property
    def restart(self) -> str | None:
        """Checkpoint restart path, or None."""
        ...
    @property
    def chkp(self) -> str | None:
        """Complete-sweep checkpoint output path, or None."""
        ...
    @property
    def extrapolate(self) -> str | tuple[int, ...] | None:
        """Extrapolation points: "auto", a tuple of bond dims, or None when off."""
        ...
    @property
    def toml_path(self) -> str | None:
        """Resolved TOML path, or None for direct options."""
        ...
    @property
    def fcidump_path(self) -> str | None:
        """Resolved FCIDUMP path, or None for direct options."""
        ...
    @property
    def verbosity(self) -> str | None:
        """Resolved frontend verbosity name, or None for direct options."""
        ...

class InputSummary:
    """Summary of the validated FCIDUMP input."""

    @property
    def nsites(self) -> int:
        """Number of DMRG lattice sites."""
        ...
    @property
    def header_nelec(self) -> int:
        """Electron count from the FCIDUMP NELEC header."""
        ...
    @property
    def header_ms2(self) -> int:
        """Twice the spin projection from the FCIDUMP MS2 header."""
        ...
    @property
    def orbital_irreps(self) -> tuple[int, ...]:
        """Orbital irreps in calculation order, numbered as the FCIDUMP ORBSYM (1-8)."""
        ...
    @property
    def one_body_nrecords(self) -> int:
        """Number of parsed one-body integral records."""
        ...
    @property
    def two_body_nrecords(self) -> int:
        """Number of parsed two-body integral records."""
        ...
    @property
    def orbital_order(self) -> tuple[int, ...]:
        """The run's orbital order: the input orbital at each site (0-based)."""
        ...

class RootUpdateTrace:
    """Telemetry for one local bond update; indices are zero-based."""

    @property
    def root_index(self) -> int:
        """Zero-based index of the root being optimized."""
        ...
    @property
    def sweep_index(self) -> int:
        """Zero-based sweep index."""
        ...
    @property
    def bond_index(self) -> int:
        """Zero-based bond index updated during this step."""
        ...
    @property
    def direction(self) -> SweepDirection:
        """Direction in which the sweep traversed the bond."""
        ...
    @property
    def requested_bond_dimension(self) -> int:
        """Bond-dimension cap requested for this update."""
        ...
    @property
    def retained_bond_dimension(self) -> int:
        """Symmetry-reduced bond dimension retained after truncation."""
        ...
    @property
    def retained_full_bond_dimension(self) -> int:
        """Full symmetry-expanded bond dimension retained after truncation."""
        ...
    @property
    def energy(self) -> float:
        """Physical energy of this root after the update."""
        ...
    @property
    def objective(self) -> float:
        """Value minimized by the local solve."""
        ...
    @property
    def objective_kind(self) -> RootObjective:
        """Meaning of objective: physical, constrained, or state averaged."""
        ...
    @property
    def independent_residual_norm(self) -> float:
        """Independently evaluated residual norm after the local solve."""
        ...
    @property
    def nconstraints(self) -> int | None:
        """Number of orthogonality constraints, when applicable."""
        ...
    @property
    def numerical_constraint_rank(self) -> int | None:
        """Numerical rank of the constraint space, when applicable."""
        ...
    @property
    def maximum_constraint_leakage(self) -> float | None:
        """Largest post-solve constraint overlap, when applicable."""
        ...
    @property
    def discarded_weight(self) -> float:
        """Absolute weight removed by truncation."""
        ...
    @property
    def discarded_fraction(self) -> float:
        """Fraction of the pre-truncation weight that was removed."""
        ...
    @property
    def capacity_discarded_weight(self) -> float:
        """Density eigenweight or squared singular weight excluded by exact sector capacities."""
        ...
    @property
    def maximum_limited(self) -> bool:
        """Whether the bond-dimension cap, not the discarded-weight cutoff, decided the truncation."""
        ...
    @property
    def local_niterations(self) -> int | None:
        """Iterations used by the local eigensolver, when reported."""
        ...
    @property
    def physical_h_napplies(self) -> int:
        """Physical Hamiltonian applications used by this update."""
        ...
    @property
    def independent_residual_napplies(self) -> int:
        """Hamiltonian applications used for independent residual checks."""
        ...
    @property
    def nsolves(self) -> int | None:
        """Number of local eigensolver invocations, when reported."""
        ...
    @property
    def stability_gap(self) -> float | None:
        """In a stability sweep, the lowest orthogonal energy minus the solved energy."""
        ...
    @property
    def wall_seconds(self) -> float:
        """Wall-clock time spent in this update, in seconds."""
        ...

class RootSweepTrace:
    """End-of-sweep telemetry for one root; indices are zero-based."""

    @property
    def root_index(self) -> int:
        """Zero-based index of the root summarized by this sweep."""
        ...
    @property
    def sweep_index(self) -> int:
        """Zero-based sweep index."""
        ...
    @property
    def requested_bond_dimension(self) -> int:
        """Bond-dimension cap requested for this sweep."""
        ...
    @property
    def energy(self) -> float:
        """Physical root energy at the end of the sweep."""
        ...
    @property
    def energy_delta(self) -> float | None:
        """Absolute physical energy change from two directional sweeps earlier, when available."""
        ...
    @property
    def objective(self) -> float:
        """Objective value at the end of the sweep."""
        ...
    @property
    def objective_delta(self) -> float | None:
        """Absolute objective change from two directional sweeps earlier, when available."""
        ...
    @property
    def objective_kind(self) -> RootObjective:
        """Meaning of objective: physical, constrained, or state averaged."""
        ...
    @property
    def maximum_independent_residual_norm(self) -> float:
        """Largest independently evaluated residual norm in the sweep."""
        ...
    @property
    def absolute_normalized_overlaps(self) -> tuple[float, ...]:
        """Absolute normalized overlaps with earlier roots."""
        ...
    @property
    def maximum_absolute_normalized_overlap(self) -> float:
        """Largest value in absolute_normalized_overlaps, or zero when empty."""
        ...
    @property
    def maximum_discarded_weight(self) -> float | None:
        """Largest discarded weight among the sweep's updates, when reported."""
        ...
    @property
    def nupdates(self) -> int | None:
        """Number of local bond updates completed, when reported."""
        ...
    @property
    def stability_instabilities(self) -> int | None:
        """In a stability sweep, the bonds at which a lower state was found."""
        ...
    @property
    def objective_converged(self) -> bool:
        """Whether the objective-change criterion passed."""
        ...
    @property
    def residual_accepted(self) -> bool:
        """Whether the residual criterion passed."""
        ...
    @property
    def overlap_accepted(self) -> bool:
        """Whether overlap constraints passed."""
        ...
    @property
    def order_accepted(self) -> bool:
        """Whether the requested root ordering passed."""
        ...
    @property
    def converged(self) -> bool:
        """Whether all required convergence criteria passed."""
        ...
    @property
    def wall_seconds(self) -> float:
        """Wall-clock time spent in this sweep, in seconds."""
        ...
    @property
    def extrapolation(self) -> bool:
        """Whether this sweep belongs to the extrapolation phase after convergence."""
        ...

class ExtrapolationPoint:
    """One extrapolation point: a converged energy at a cap."""

    @property
    def bond_dim(self) -> int:
        """Bond-dimension cap of the point (multiplets)."""
        ...
    @property
    def retained_bond_dim(self) -> int:
        """Largest bond dimension the point's final sweep kept."""
        ...
    @property
    def energy(self) -> float:
        """Energy at the end of the point's final sweep."""
        ...
    @property
    def discarded_fraction(self) -> float:
        """Largest discarded fraction of the point's final sweep."""
        ...
    @property
    def sweeps(self) -> int:
        """Sweeps run at this point (for the first point, the run's own sweeps)."""
        ...
    @property
    def residual(self) -> float | None:
        """Energy minus the fitted line at this point, when fitted."""
        ...

class Extrapolation:
    """Energy extrapolation of a ground-state root in its largest discarded fraction."""

    @property
    def automatic(self) -> bool:
        """Whether the points were chosen automatically."""
        ...
    @property
    def points(self) -> tuple[ExtrapolationPoint, ...]:
        """The converged run (first) and each point in sweep order."""
        ...
    @property
    def skipped(self) -> bool:
        """The converged run discarded nothing above the cutoff; E0 is its energy."""
        ...
    @property
    def complete(self) -> bool:
        """Whether every requested point converged within max_sweeps."""
        ...
    @property
    def energy(self) -> float | None:
        """Extrapolated energy E0, when fitted or skipped."""
        ...
    @property
    def error(self) -> float | None:
        """Error estimate of E0."""
        ...
    @property
    def slope(self) -> float | None:
        """Fitted slope dE/d(discarded fraction)."""
        ...
    @property
    def r_squared(self) -> float | None:
        """Coefficient of determination of the fit."""
        ...

class WF:
    """Copyable immutable owner of a retained wavefunction."""

    @property
    def valid(self) -> bool:
        """Whether this handle owns a retained wavefunction."""
        ...
    @property
    def norbitals(self) -> int:
        """Number of spatial orbitals, or zero when invalid."""
        ...
    @property
    def symmetry(self) -> Sym | None:
        """Symmetry backend, or None when invalid."""
        ...
    @property
    def energy(self) -> float | None:
        """Energy the run (or checkpoint) recorded for this state; None after compress."""
        ...
    @property
    def converged(self) -> bool | None:
        """Whether this state's root converged; None when unknown or after compress."""
        ...
    @property
    def root(self) -> int:
        """This state's root (0-based)."""
        ...
    @property
    def bond_dims(self) -> tuple[int, ...]:
        """Retained multiplets per internal cut in site order."""
        ...
    @property
    def orbital_order(self) -> tuple[int, ...]:
        """The orbital order: the input orbital at each site (0-based)."""
        ...

class RootResult:
    """Per-root outcome; its diagnostics outlive a failure."""

    @property
    def root_index(self) -> int:
        """Zero-based index of this root."""
        ...
    @property
    def status(self) -> Status:
        """Final status of this root."""
        ...
    @property
    def energy(self) -> float | None:
        """Physical energy of the last completed sweep; None before the first."""
        ...
    @property
    def wf(self) -> WF | None:
        """Immutable wavefunction, when the run converged or stopped at max_sweeps."""
        ...
    @property
    def objective_kind(self) -> RootObjective:
        """Objective used to optimize this root."""
        ...
    @property
    def message(self) -> str:
        """Human-readable status or failure detail."""
        ...
    @property
    def norm(self) -> float | None:
        """Norm of the final candidate wavefunction, when available."""
        ...
    @property
    def objective(self) -> float | None:
        """Final value of objective_kind, when available."""
        ...
    @property
    def maximum_independent_residual_norm(self) -> float | None:
        """Largest independently evaluated residual norm over the root solve."""
        ...
    @property
    def absolute_normalized_overlaps(self) -> tuple[float, ...]:
        """Final absolute normalized overlaps with earlier roots."""
        ...
    @property
    def physical_h_napplies(self) -> int:
        """Total physical Hamiltonian applications used for this root."""
        ...
    @property
    def independent_residual_napplies(self) -> int:
        """Total Hamiltonian applications used for independent residual checks."""
        ...
    @property
    def local_niterations(self) -> int | None:
        """Total local eigensolver iterations, when reported."""
        ...
    @property
    def initial_requested_bond_dimension(self) -> int | None:
        """Bond-dimension cap requested during initial wavefunction construction."""
        ...
    @property
    def initial_retained_bond_dimension(self) -> int | None:
        """Symmetry-reduced dimension retained by initial wavefunction construction."""
        ...
    @property
    def initial_retained_full_bond_dimension(self) -> int | None:
        """Full symmetry-expanded dimension retained during initial construction."""
        ...
    @property
    def initial_structural_minimum_exceeded_cap(self) -> bool | None:
        """Whether the initial symmetry-required minimum exceeded the requested cap."""
        ...
    @property
    def instabilities(self) -> int | None:
        """Bonds at which the stability check found a lower state; None without the check."""
        ...
    @property
    def extrapolation(self) -> Extrapolation | None:
        """Energy extrapolation, when requested."""
        ...
    @property
    def wall_seconds(self) -> float:
        """Wall-clock time spent solving this root, in seconds."""
        ...
    @property
    def sweeps(self) -> tuple[RootSweepTrace, ...]:
        """Detailed end-of-sweep telemetry in execution order."""
        ...
    @property
    def updates(self) -> tuple[RootUpdateTrace, ...]:
        """Detailed local-update telemetry in execution order."""
        ...

class WarmupSweep:
    """One directional state-averaged warm-up sweep."""

    @property
    def sweep_index(self) -> int:
        """Zero-based directional sweep index."""
        ...
    @property
    def energies(self) -> tuple[float, ...]:
        """Physical endpoint energy of every warm-up root."""
        ...
    @property
    def wall_seconds(self) -> float:
        """Wall-clock time in seconds."""
        ...

class WarmupResult:
    """Warm-up history, separate from the single-root run."""

    @property
    def bond_dim(self) -> int:
        """Fixed warm-up cap and floor."""
        ...
    @property
    def selected_root(self) -> int:
        """Zero-based selected root index."""
        ...
    @property
    def sweeps(self) -> tuple[WarmupSweep, ...]:
        """Directional warm-up sweeps in execution order."""
        ...
    @property
    def wall_seconds(self) -> float:
        """Wall-clock time in seconds."""
        ...

class OperationTiming:
    """Exclusive host wall intervals for one public operation."""

    @property
    def snapshot_boundary(self) -> str:
        """Where the timing was taken, e.g. `api_return`."""
        ...
    @property
    def wall_seconds(self) -> float:
        """The operation's wall time: its phases' sum, in seconds."""
        ...
    @property
    def seconds(self) -> dict[str, float]:
        """Seconds by exclusive phase."""
        ...
    @property
    def detail_seconds(self) -> dict[str, float]:
        """Coarse nested checkpoint and cleanup seconds, including unattributed remainders."""
        ...

def last_operation_timing() -> OperationTiming:
    """Last completed operation on this thread, including standalone measurements."""
    ...

class DMRGResult:
    """Complete run outcome; roots may be empty when preflight fails before root work."""

    @property
    def checkpoint_fallback_reason(self) -> str:
        """Why optional checkpoint initialization selected a fresh start; empty otherwise."""
        ...
    @property
    def status(self) -> Status:
        """Final status of the overall run."""
        ...
    @property
    def symmetry(self) -> Sym:
        """Symmetry backend used by the run."""
        ...
    @property
    def excited_method(self) -> MultiRootMethod:
        """Multi-root algorithm selected after option resolution."""
        ...
    @property
    def message(self) -> str:
        """Human-readable run status or failure detail."""
        ...
    @property
    def input(self) -> InputSummary:
        """Validated FCIDUMP summary, or defaults if validation failed earlier."""
        ...
    @property
    def warmup(self) -> WarmupResult | None:
        """State-averaged warm-up history, or None."""
        ...
    @property
    def restart(self) -> RestartKind | None:
        """How the run used its restart checkpoint, or None without a restart."""
        ...
    @property
    def weights(self) -> tuple[float, ...]:
        """Normalized state-average weights; empty for sequential runs."""
        ...
    @property
    def roots(self) -> tuple[RootResult, ...]:
        """Attempted per-root outcomes in index order.

        The tuple may be empty when preflight fails before root work.
        """
        ...
    @property
    def wall_seconds(self) -> float:
        """Wall-clock time of the operation, in seconds."""
        ...
    @property
    def operation(self) -> OperationTiming:
        """`wall_seconds` split into exclusive phases."""
        ...
    @property
    def warnings(self) -> tuple[RunWarning, ...]:
        """Notes on results to treat with care, as printed after a run."""
        ...

class DenseRDMTensor:
    """Read-only row-major binary64 particle-RDM tensor in input orbital order."""

    @property
    def valid(self) -> bool:
        """Whether measured storage is present."""
        ...
    @property
    def particle_rank(self) -> int:
        """Particle rank, or zero when invalid."""
        ...
    @property
    def norbitals(self) -> int:
        """Number L of spatial orbitals."""
        ...
    @property
    def shape(self) -> tuple[int, ...]:
        """Tensor extents: (L, L), (L, L, L, L) or (L,)*6."""
        ...
    @property
    def byte_strides(self) -> tuple[int, ...]:
        """Row-major byte strides."""
        ...

class PackedRDM3:
    """Read-only symmetric packed spin-traced 3-RDM in input orbital order."""

    @property
    def valid(self) -> bool:
        """Whether measured storage is present."""
        ...
    @property
    def norbitals(self) -> int:
        """Number L of spatial orbitals."""
        ...
    @property
    def values(self) -> Any:
        """Read-only zero-copy packed values."""
        ...
    def __getitem__(self, index: tuple[int, int, int, int, int, int]) -> float:
        """One element (t, u, v, x, y, z)."""
        ...
    def to_dense(self) -> DenseRDMTensor:
        """Expand to a rank-three dense tensor of shape (L,)*6."""
        ...

class OrbQInfoConvention(Enum):
    """SU(2) multiplet-average convention."""

    SU2_MULTIPLET_AVERAGE = ...

class OrbQInfoTensor:
    """Read-only row-major binary64 orbital-information tensor."""

    @property
    def valid(self) -> bool:
        """Whether measured storage is present."""
        ...
    @property
    def shape(self) -> tuple[int, ...]:
        """Tensor extents: (L,) or (L, L)."""
        ...
    @property
    def byte_strides(self) -> tuple[int, ...]:
        """Row-major byte strides."""
        ...

class OrbQInfo:
    """Orbital quantum information and a zero-based Fiedler permutation."""

    @property
    def valid(self) -> bool:
        """Whether the complete measurement is present."""
        ...
    @property
    def norbitals(self) -> int:
        """Number L of spatial orbitals."""
        ...
    @property
    def symmetry(self) -> Sym | None:
        """Wavefunction symmetry backend, or None when invalid."""
        ...
    @property
    def convention(self) -> OrbQInfoConvention | None:
        """Measurement convention, or None when invalid."""
        ...
    @property
    def total_spin_twice(self) -> int | None:
        """Total 2S for SU(2), otherwise None."""
        ...

    @property
    def s1(self) -> OrbQInfoTensor:
        """One-orbital entropy with shape (L,)."""
        ...
    @property
    def s2(self) -> OrbQInfoTensor:
        """Two-orbital entropy with shape (L, L)."""
        ...
    @property
    def mutual_info(self) -> OrbQInfoTensor:
        """Half mutual information with shape (L, L)."""
        ...
    @property
    def fiedler_order(self) -> tuple[int, ...]:
        """Zero-based Fiedler permutation in original FCIDUMP order."""
        ...

def load_wf(path: str | PathLike[str], root: int | None = None) -> WF:
    """Load and validate one root's wavefunction (``root``, 0-based, for a multi-root checkpoint).

    Continuing the :func:`vibemaquis.run` session, ``state.h5`` is the file
    written by ``DMRGOpts(chkp="state.h5")``.
    Reloading needs neither the FCIDUMP nor a new solver run:

    >>> import vibemaquis as vm
    >>> wf = vm.load_wf("state.h5")
    >>> density = vm.rdm1(wf, execution=vm.Execution(cpu_threads=1))
    """
    ...

def _set_communicator(handle: int | None) -> None:
    """This build has no MPI support; a non-None communicator handle is rejected."""
    ...

def _run(
    source: str | PathLike[str] | DMRGOpts,
    opts: DMRGOpts | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[DMRGResult, BaseException | None]: ...
def _compress(wf: WF, bond_dim: int, execution: Execution | None = None) -> WF: ...
def _rdm1(wf: WF, execution: Execution | None = None) -> DenseRDMTensor: ...
def _rdm2(wf: WF, execution: Execution | None = None) -> DenseRDMTensor: ...
def _rdm12(wf: WF, execution: Execution | None = None) -> tuple[DenseRDMTensor, DenseRDMTensor]: ...
def _rdm3(wf: WF, execution: Execution | None = None) -> PackedRDM3: ...
def _rdm3_fock(
    wf: WF, fock_diagonal: Sequence[float] | None, execution: Execution | None = None
) -> tuple[PackedRDM3, PackedRDM3]: ...
def _overlap(bra: WF, ket: WF, execution: Execution | None = None) -> float: ...
def _transition_rdm12(
    bra: WF, ket: WF, execution: Execution | None = None
) -> tuple[DenseRDMTensor, DenseRDMTensor]: ...
def _transition_rdm3(bra: WF, ket: WF, execution: Execution | None = None) -> PackedRDM3: ...
def _transition_rdm3_fock(
    bra: WF, ket: WF, fock_diagonal: Sequence[float] | None, execution: Execution | None = None
) -> tuple[PackedRDM3, PackedRDM3]: ...
def _selected_rdms(
    wf: WF,
    indices: Iterable[
        tuple[int, int, int, int, int, int] | tuple[int, int, int, int, int, int, int, int]
    ],
    execution: Execution | None = None,
) -> tuple[float, ...]: ...
def _result_rdm1(
    result: DMRGResult, weights: Sequence[float] | None, execution: Execution | None = None
) -> DenseRDMTensor: ...
def _result_rdm2(
    result: DMRGResult, weights: Sequence[float] | None, execution: Execution | None = None
) -> DenseRDMTensor: ...
def _result_rdm12(
    result: DMRGResult, weights: Sequence[float] | None, execution: Execution | None = None
) -> tuple[DenseRDMTensor, DenseRDMTensor]: ...
def _orb_q_info(wf: WF, execution: Execution | None = None) -> OrbQInfo: ...
def _run_integrals(
    h1e: object,
    eri: object,
    *,
    norb: int,
    nelec: int,
    ms2: int,
    ecore: float,
    orbsym: list[int] | tuple[int, ...],
    group_name: str,
    opts: DMRGOpts,
    progress: object | None = None,
    verbosity: str = "sweep",
) -> tuple[DMRGResult, BaseException | None]: ...

class _Operation:
    def __init__(self, phase: str) -> None: ...
    def __enter__(self) -> _Operation: ...
    def capture(self, result: DMRGResult) -> None: ...
    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None: ...

class SchmidtSector:
    """One prefix charge sector of a bond's spin-averaged spectrum."""

    @property
    def spin_twice(self) -> int:
        """Twice the prefix spin."""
        ...
    @property
    def particle_number(self) -> int:
        """Prefix electron count."""
        ...
    @property
    def irrep(self) -> int:
        """Prefix irrep, 1-8 in the FCIDUMP ORBSYM (Molpro) numbering."""
        ...
    @property
    def weights(self) -> tuple[float, ...]:
        """Descending weights per member of each multiplet."""
        ...

class SchmidtSpectrum:
    """Spectrum, stored dimensions and entropy of one internal cut."""

    @property
    def sectors(self) -> tuple[SchmidtSector, ...]:
        """Prefix charge sectors and weights."""
        ...
    @property
    def reduced_dim(self) -> int:
        """Number of stored multiplets, including zero weights."""
        ...
    @property
    def full_dim(self) -> int:
        """Number of magnetic substates, including zero weights."""
        ...
    @property
    def entropy(self) -> float:
        """Left-block entropy with natural logarithms."""
        ...

def _schmidt_spectrum(
    wf: WF, execution: Execution | None = None
) -> tuple[SchmidtSpectrum, ...]: ...

"""Synchronous Python frontend for vibemaquis."""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import wraps
from os import PathLike
from typing import Protocol, TypeAlias, overload

import numpy as np
from numpy.typing import NDArray

from . import _core
from ._core import (
    WF,
    Backend,
    CheckpointStart,
    ConfigurationError,
    DMRGOpts,
    DMRGResult,
    Execution,
    Extrapolation,
    ExtrapolationPoint,
    FrontendIOError,
    InputSummary,
    MultiRootMethod,
    OperationTiming,
    OrbQInfoConvention,
    PackedRDM3,
    RestartKind,
    RootObjective,
    RootResult,
    RootSweepTrace,
    RootUpdateTrace,
    RunWarning,
    Status,
    SU2Sector,
    SweepDirection,
    Sym,
    WarmupResult,
    WarmupSweep,
    WarningKind,
    last_operation_timing,
)

__version__: str = _core.__version__  # from project(VERSION) in CMakeLists.txt

# Booleans, numbers, strings, numeric arrays and [bra, ket] pair lists (measure.trdm*).
OverrideValue: TypeAlias = (
    bool | int | float | str | Sequence[int | float] | Sequence[Sequence[int]]
)
ProgressCallback: TypeAlias = Callable[[str], None]
RDMIndex: TypeAlias = (
    tuple[int, int, int, int, int, int] | tuple[int, int, int, int, int, int, int, int]
)
Array: TypeAlias = NDArray[np.float64]

# The Execution each run used: measuring its result reuses it unless one is given.
_RUN_EXECUTIONS: weakref.WeakKeyDictionary[DMRGResult, Execution] = weakref.WeakKeyDictionary()


@dataclass(frozen=True, slots=True, eq=False)
class OrbQInfo:
    """Orbital quantum information as read-only NumPy arrays."""

    valid: bool
    norbitals: int
    symmetry: Sym | None
    convention: OrbQInfoConvention | None
    total_spin_twice: int | None
    s1: Array
    s2: Array
    mutual_info: Array
    fiedler_order: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class SchmidtSector:
    """One prefix sector, with FCIDUMP ORBSYM irrep (1-8) and weights per spin member."""

    spin_twice: int
    particle_number: int
    irrep: int
    weights: Array


@dataclass(frozen=True, slots=True, eq=False)
class SchmidtSpectrum:
    """Spectrum, stored dimensions and entropy of one internal cut."""

    sectors: tuple[SchmidtSector, ...]
    reduced_dim: int
    full_dim: int
    entropy: float


def schmidt_spectrum(wf: WF, *, execution: Execution | None = None) -> tuple[SchmidtSpectrum, ...]:
    """Return the spin-averaged left-block spectrum, in MPS cut order, without truncation.

    Sector weights are read-only NumPy arrays. Each weight p occurs spin_twice+1
    times in the full spectrum; entropy uses natural logarithms. For singlets this
    is the Schmidt spectrum and entanglement entropy. For non-singlets the state
    is mixed, so left and right block entropies can differ.
    """
    spectra = []
    for cut in _core._schmidt_spectrum(wf, execution):
        sectors = []
        for sector in cut.sectors:
            weights = np.asarray(sector.weights, dtype=np.float64)
            weights.flags.writeable = False
            sectors.append(
                SchmidtSector(sector.spin_twice, sector.particle_number, sector.irrep, weights)
            )
        spectra.append(SchmidtSpectrum(tuple(sectors), cut.reduced_dim, cut.full_dim, cut.entropy))
    return tuple(spectra)


class VibemaquisError(Exception):
    """Base class for Python presentation-layer errors."""


class RunError(VibemaquisError):
    """A completed solver run whose status is a failure."""

    def __init__(self, message: str, result: DMRGResult) -> None:
        super().__init__(message)
        self.result = result


class ValidationFailedError(RunError):
    """The DMRG request or scalable consistency validation was rejected."""


class LocalNonconvergenceError(RunError):
    """A local eigensolve did not converge."""


class MaxSweepsError(RunError):
    """Sweep convergence was not reached by the configured limit."""


class RuntimeFailedError(RunError):
    """The solver run failed for another runtime reason."""


class ConcurrentExecutionError(RunError):
    """A solve was reentered synchronously from its progress callback."""


class ProgressCallbackError(RunError):
    """A progress callback raised; ``result`` contains partial telemetry."""


_STATUS_ERRORS: dict[Status, type[RunError]] = {
    Status.VALIDATION_FAILED: ValidationFailedError,
    Status.LOCAL_NONCONVERGENCE: LocalNonconvergenceError,
    Status.MAX_SWEEPS: MaxSweepsError,
    Status.RUNTIME_FAILED: RuntimeFailedError,
    Status.BUSY: ConcurrentExecutionError,
}


def _raise_run_failure(result: DMRGResult) -> None:
    raise _STATUS_ERRORS[result.status](result.message, result)


def _timed_operation(phase: str):
    def decorate(function):
        @wraps(function)
        def timed(*args, **kwargs):
            with _core._Operation(phase) as operation:
                try:
                    value = function(*args, **kwargs)
                except RunError as error:
                    operation.capture(error.result)
                    raise
                if isinstance(value, DMRGResult):
                    operation.capture(value)
                elif args:
                    result = getattr(args[0], "result", None)
                    if isinstance(result, DMRGResult):
                        operation.capture(result)
                return value

        return timed

    return decorate


@overload
def run(
    source: str | PathLike[str],
    opts: DMRGOpts | None = None,
    progress: ProgressCallback | None = None,
    raise_on_failure: bool = True,
) -> DMRGResult: ...


@overload
def run(
    source: DMRGOpts,
    opts: None = None,
    progress: ProgressCallback | None = None,
    raise_on_failure: bool = True,
) -> DMRGResult: ...


@_timed_operation("input")
def run(
    source: str | PathLike[str] | DMRGOpts,
    opts: DMRGOpts | None = None,
    progress: ProgressCallback | None = None,
    raise_on_failure: bool = True,
) -> DMRGResult:
    """Run a direct FCIDUMP request or resolved ``DMRGOpts.from_toml`` snapshot.

    An FCIDUMP path without ``opts`` runs with the default ``DMRGOpts()``.

    Solver work is synchronous and releases the GIL. By default every status
    except :attr:`Status.CONVERGED` raises a status-specific :class:`RunError`
    whose ``result`` retains available diagnostics. Set ``raise_on_failure`` to
    ``False`` to inspect that result directly. A progress callback exception
    raises :class:`ProgressCallbackError` with the original exception chained.

    Assuming ``FCIDUMP`` exists in the current directory, run the solver and
    save a single-root checkpoint to ``state.h5``:

    >>> import vibemaquis as vm
    >>> opts = vm.DMRGOpts(
    ...     max_bond_dims=(128, 256), max_sweeps=20, chkp="state.h5",
    ...     execution=vm.Execution(cpu_threads=1),
    ... )
    >>> result = vm.run("FCIDUMP", opts)
    >>> status = result.status
    >>> root = result.roots[0]
    >>> energy = root.energy
    >>> wf = root.wf
    """
    if type(raise_on_failure) is not bool:
        raise TypeError("raise_on_failure must be exactly bool")
    if opts is None and not isinstance(source, DMRGOpts):
        opts = DMRGOpts()  # a bare FCIDUMP path runs with the defaults
    result, callback_error = _core._run(source, opts, progress)
    _RUN_EXECUTIONS[result] = (source if isinstance(source, DMRGOpts) else opts).execution
    with _core._Operation("result_output"):
        if callback_error is not None:
            error = ProgressCallbackError("progress callback failed", result)
            raise error from callback_error
        with _core._Operation("progress_output"):
            for warning in result.warnings:  # the CLI's "! Warn:" lines
                warnings.warn(warning.message, RuntimeWarning, stacklevel=2)
        if raise_on_failure and result.status != Status.CONVERGED:
            _raise_run_failure(result)
        return result


@_timed_operation("checkpoint_load_validate")
def load_wf(path: str | PathLike[str], root: int | None = None) -> WF:
    """Load one root's wavefunction from a checkpoint (``root``, 0-based, for a multi-root one).

    The state carries the checkpoint's ``energy``, ``converged`` flag, ``root`` and
    ``orbital_order``; a root that had not converged loads with a ``RuntimeWarning``.
    """
    wf = _core.load_wf(path, root)
    if wf.converged is False:
        warnings.warn(
            f"checkpoint root {wf.root} had not converged (energy {wf.energy}); "
            "it is the state of its last complete sweep",
            RuntimeWarning,
            stacklevel=2,
        )
    return wf


@_timed_operation("compression")
def compress(wf: WF, bond_dim: int, *, execution: Execution | None = None) -> WF:
    """Return a normalized copy with at most ``bond_dim`` SU(2) multiplets per bond.

    Canonicalizes the MPS and makes one SVD truncation sweep, without energy
    optimization. The input wavefunction and its orbital order are preserved. The
    truncation SVDs run on ``execution`` (default: the CPU with automatic lanes).

    Continuing the :func:`run` session with its converged ``result``,
    compress the retained state and measure the copy:

    >>> import vibemaquis as vm
    >>> wf = result.roots[0].wf
    >>> small = vm.compress(wf, bond_dim=1, execution=opts.execution)
    >>> one, two = vm.rdm12(small, execution=opts.execution)

    Truncation can change the energy and densities; this does not reoptimize
    the compressed state.
    """
    return _core._compress(wf, bond_dim, execution)


def _array(tensor: object) -> Array:
    return np.asarray(tensor)


def _rdm_source(
    source: WF | DMRGResult,
    weights: Sequence[float] | None,
    execution: Execution | None,
    wf_measurement: Callable[[WF, Execution | None], object],
    result_measurement: Callable[[DMRGResult, Sequence[float] | None, Execution | None], object],
) -> object:
    if isinstance(source, WF):
        if weights is not None:
            raise TypeError("weights are only valid when measuring a DMRGResult")
        return wf_measurement(source, execution)
    if isinstance(source, DMRGResult):
        if execution is None:
            execution = _RUN_EXECUTIONS.get(source)
        return result_measurement(source, weights, execution)
    raise TypeError("RDM source must be a WF or DMRGResult")


@_timed_operation("measurements")
def rdm1(
    source: WF | DMRGResult,
    weights: Sequence[float] | None = None,
    *,
    execution: Execution | None = None,
) -> Array:
    """Measure a read-only spatial 1-RDM in original FCIDUMP orbital order.

    A :class:`WF` source measures that state. A successful :class:`DMRGResult`
    source measures its incoherent weighted root mixture; omitted weights use
    stored StateAvg weights or equal Sequential weights. A result from :func:`run`
    is measured with that run's ``execution`` unless ``execution`` is given.
    """
    return _array(_rdm_source(source, weights, execution, _core._rdm1, _core._result_rdm1))


@_timed_operation("measurements")
def rdm2(
    source: WF | DMRGResult,
    weights: Sequence[float] | None = None,
    *,
    execution: Execution | None = None,
) -> Array:
    """Measure a read-only spatial 2-RDM in original FCIDUMP orbital order."""
    return _array(_rdm_source(source, weights, execution, _core._rdm2, _core._result_rdm2))


@_timed_operation("measurements")
def rdm12(
    source: WF | DMRGResult,
    weights: Sequence[float] | None = None,
    *,
    execution: Execution | None = None,
) -> tuple[Array, Array]:
    """Measure read-only spatial 1- and 2-RDMs together in input orbital order."""
    one, two = _rdm_source(source, weights, execution, _core._rdm12, _core._result_rdm12)
    return _array(one), _array(two)


@_timed_operation("measurements")
def rdm3(wf: WF, *, execution: Execution | None = None) -> PackedRDM3:
    r"""Measure the packed spin-traced spatial 3-RDM in input orbital order.

    .. math::

        G_{tuvxyz} = \sum_{\sigma\tau\upsilon}
        \langle a^\dagger_{t\sigma} a^\dagger_{v\tau} a^\dagger_{y\upsilon}
        a_{z\upsilon} a_{x\tau} a_{u\sigma} \rangle.

    Spins are summed per pair. The result's ``values`` are read-only and zero-copy,
    ``result[t, u, v, x, y, z]`` returns one element, and
    ``np.asarray(result.to_dense())`` the (L,)*6 tensor.
    """
    return _core._rdm3(wf, execution)


@_timed_operation("measurements")
def rdm3_fock(
    wf: WF, fock_diagonal: Sequence[float], *, execution: Execution | None = None
) -> tuple[PackedRDM3, PackedRDM3]:
    r"""Measure the packed 3-RDM and the Fock-contracted 4-RDM.

    ``fock_diagonal`` holds one orbital energy :math:`e_w` per input orbital of a
    diagonal (quasi-canonical) Fock operator; the second result is

    .. math::

        \sum_w e_w \sum_{\sigma\tau\upsilon\omega}
        \langle a^\dagger_{t\sigma} a^\dagger_{v\tau} a^\dagger_{y\upsilon}
        a^\dagger_{w\omega} a_{w\omega} a_{z\upsilon} a_{x\tau} a_{u\sigma} \rangle.
    """
    return _core._rdm3_fock(wf, fock_diagonal, execution)


@_timed_operation("measurements")
def overlap(bra: WF, ket: WF, *, execution: Execution | None = None) -> float:
    """Return the real normalized overlap <bra|ket> / sqrt(<bra|bra><ket|ket>).

    ``overlap(wf, wf)`` is one for every valid WF, including nonunit stored states.
    Compatibility and execution requirements are the same as :func:`trdm12`,
    including matching target sectors. Different bond dimensions are allowed.
    """
    return _core._overlap(bra, ket, execution)


@_timed_operation("measurements")
def trdm12(bra: WF, ket: WF, *, execution: Execution | None = None) -> tuple[Array, Array]:
    r"""Measure spatial transition 1- and 2-RDMs in input orbital order.

    .. math::

        \mathrm{rdm1}_{pq} &= \sum_\sigma
        \langle \mathrm{bra} | a^\dagger_{p\sigma} a_{q\sigma} | \mathrm{ket} \rangle, \\
        \mathrm{rdm2}_{pqrs} &= \sum_{\sigma\tau}
        \langle \mathrm{bra} | a^\dagger_{p\sigma} a^\dagger_{r\tau}
        a_{s\tau} a_{q\sigma} | \mathrm{ket} \rangle,

    divided by :math:`\sqrt{\langle \mathrm{bra}|\mathrm{bra}\rangle
    \langle \mathrm{ket}|\mathrm{ket}\rangle}`. Both wavefunctions must share orbitals,
    orbital order, irreps and target state; they may have different bond dimensions.
    Swapping bra and ket transposes every (creator, annihilator) pair.
    """
    one, two = _core._transition_rdm12(bra, ket, execution)
    return _array(one), _array(two)


@_timed_operation("measurements")
def trdm3(bra: WF, ket: WF, *, execution: Execution | None = None) -> PackedRDM3:
    r"""Measure the packed transition 3-RDM.

    .. math::

        \sum_{\sigma\tau\upsilon}
        \langle \mathrm{bra} | a^\dagger_{t\sigma} a^\dagger_{v\tau} a^\dagger_{y\upsilon}
        a_{z\upsilon} a_{x\tau} a_{u\sigma} | \mathrm{ket} \rangle.

    Every slot is measured; see :func:`trdm12` for the requirements.
    """
    return _core._transition_rdm3(bra, ket, execution)


@_timed_operation("measurements")
def trdm3_fock(
    bra: WF, ket: WF, fock_diagonal: Sequence[float], *, execution: Execution | None = None
) -> tuple[PackedRDM3, PackedRDM3]:
    r"""Measure the packed transition 3-RDM and Fock-contracted transition 4-RDM.

    The second result is

    .. math::

        \sum_w e_w \sum_{\sigma\tau\upsilon\omega}
        \langle \mathrm{bra} | a^\dagger_{t\sigma} a^\dagger_{v\tau} a^\dagger_{y\upsilon}
        a^\dagger_{w\omega} a_{w\omega} a_{z\upsilon} a_{x\tau} a_{u\sigma}
        | \mathrm{ket} \rangle.
    """
    return _core._transition_rdm3_fock(bra, ket, fock_diagonal, execution)


@_timed_operation("measurements")
def selected_rdms(
    wf: WF, indices: Iterable[RDMIndex], *, execution: Execution | None = None
) -> tuple[float, ...]:
    """Measure request-ordered selected SU(2) rank-3/rank-4 RDM elements.

    Each six- or eight-element tuple contains zero-based input-orbital indices.
    """
    return _core._selected_rdms(wf, indices, execution)


@_timed_operation("measurements")
def orb_q_info(wf: WF, *, execution: Execution | None = None) -> OrbQInfo:
    """Measure orbital quantum information and a Fiedler ordering.

    ``s1``, ``s2``, and half ``mutual_info`` are read-only zero-copy NumPy
    arrays. Invalid states, contention, and numerical failures raise.
    """
    value = _core._orb_q_info(wf, execution)
    return OrbQInfo(
        valid=value.valid,
        norbitals=value.norbitals,
        symmetry=value.symmetry,
        convention=value.convention,
        total_spin_twice=value.total_spin_twice,
        s1=_array(value.s1),
        s2=_array(value.s2),
        mutual_info=_array(value.mutual_info),
        fiedler_order=value.fiedler_order,
    )


class MPICommunicator(Protocol):
    """The part of an mpi4py communicator ``set_communicator`` reads."""

    def Get_size(self) -> int: ...  # noqa: N802 (mpi4py's name)
    def py2f(self) -> int: ...


def set_communicator(comm: MPICommunicator | None) -> None:
    """Distribute the runs that follow over the ranks of an mpi4py communicator.

    ``vm.set_communicator(MPI.COMM_WORLD)`` once, then runs and PySCF calculations with ``DMRGCI``
    as usual; launch with ``mpirun -n 2 python script.py`` and configure MPI placement
    for one process per GPU, with one visible GPU per process, on one node or across nodes.
    Every rank runs the whole script and gets the same results. Runs need ``backend = "cuda"``
    and a build with MPI (``CMAKE_ARGS="-DVM_ENABLE_CUDA=ON -DVM_ENABLE_MPI=ON"``, against the
    MPI mpi4py uses). Without a communicator, or with ``None``, every process runs alone.
    """
    _core._set_communicator(None if comm is None or comm.Get_size() == 1 else comm.py2f())


__all__ = [
    "Backend",
    "CheckpointStart",
    "ConcurrentExecutionError",
    "ConfigurationError",
    "DMRGOpts",
    "DMRGResult",
    "Execution",
    "Extrapolation",
    "ExtrapolationPoint",
    "FrontendIOError",
    "InputSummary",
    "LocalNonconvergenceError",
    "MaxSweepsError",
    "MultiRootMethod",
    "OperationTiming",
    "OrbQInfo",
    "OrbQInfoConvention",
    "PackedRDM3",
    "ProgressCallbackError",
    "RDMIndex",
    "RestartKind",
    "RootObjective",
    "RootResult",
    "RootSweepTrace",
    "RootUpdateTrace",
    "RunError",
    "RunWarning",
    "RuntimeFailedError",
    "SU2Sector",
    "SchmidtSector",
    "SchmidtSpectrum",
    "Status",
    "SweepDirection",
    "Sym",
    "ValidationFailedError",
    "VibemaquisError",
    "WF",
    "WarmupResult",
    "WarmupSweep",
    "WarningKind",
    "compress",
    "last_operation_timing",
    "load_wf",
    "orb_q_info",
    "overlap",
    "rdm1",
    "rdm12",
    "rdm2",
    "rdm3",
    "rdm3_fock",
    "run",
    "schmidt_spectrum",
    "selected_rdms",
    "set_communicator",
    "trdm12",
    "trdm3",
    "trdm3_fock",
]

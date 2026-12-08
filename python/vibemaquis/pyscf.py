from __future__ import annotations

import math
import operator
import os
import shutil
import sys
import tempfile
import threading
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import (
    _core,
    _raise_run_failure,
    _timed_operation,
    rdm1,
    rdm3,
    rdm12,
    trdm3,
    trdm12,
)

_GROUPS = ("c1", "ci", "c2", "cs", "d2", "c2v", "c2h", "d2h")
_DEFAULTS = _core.DMRGOpts()
_DEFAULT_EXECUTION_MEMORY = _core.Execution().max_memory


def _warn(message: str) -> None:
    """Issue a RuntimeWarning at the first caller outside VibeMaquis and PySCF."""
    skip = [os.path.dirname(__file__)]
    pyscf = sys.modules.get("pyscf")
    if pyscf is not None and getattr(pyscf, "__file__", None):
        skip.append(os.path.dirname(pyscf.__file__))
    frame, level = sys._getframe(1), 2
    while frame is not None and frame.f_code.co_filename.startswith(tuple(skip)):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, RuntimeWarning, stacklevel=level)


_SUMMARY_HEADER = (
    f"{'DMRG solve':>10}  {'kind':<7}  {'E':>16}  {'sweeps':>6}  {'Bond Dim':>9}  {'time':>8}"
)

_KERNEL_KEYS = {"verbose", "max_memory", "orbsym", "wfnsym", "tol", "fciRestart", "nroots"}


def _dmrg_solvers(*active: Any) -> Any:
    """Visit every DMRG solver in a possibly nested PySCF state-average wrapper once."""
    pending, seen = list(active), set()
    while pending:
        solver = pending.pop()
        if id(solver) in seen:
            continue
        seen.add(id(solver))
        if isinstance(solver, DMRGCI):
            yield solver
        pending.extend(getattr(solver, "fcisolvers", ()))


def _rdm_keywords(kwargs: dict[str, Any]) -> None:
    if kwargs:
        raise TypeError(f"unexpected RDM keyword {sorted(kwargs)[0]!r}")


def _integer(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        result = int(operator.index(value))
    except TypeError as error:
        raise TypeError(f"{name} must implement the integer protocol") from error
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}; received {result}")
    return result


def _index(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} entries must be integers")
    try:
        return int(operator.index(value))
    except TypeError as error:
        raise TypeError(f"{name} entries must be integers") from error


def _real(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, (bool, complex, str, bytes, bytearray)):
        raise TypeError(f"{name} must implement the real-number protocol")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{name} must implement the real-number protocol") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _sequence(
    value: Any, name: str, *, positive: bool = False, index_metadata: bool = False
) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an integer sequence or one-dimensional buffer")
    source = value
    view = None
    try:
        view = memoryview(value)
    except TypeError:
        pass
    if view is not None:
        try:
            if view.ndim != 1:
                raise ValueError(
                    f"{name} buffer must be one-dimensional; received ndim={view.ndim}"
                )
            if view.suboffsets and any(offset >= 0 for offset in view.suboffsets):
                raise TypeError(f"{name} indirect buffers are unsupported")
            if view.shape[0] > 1 and view.strides[0] == 0:
                raise ValueError(f"{name} buffer elements overlap")
            source = view.tolist()
        finally:
            view.release()
    convert = _index if index_metadata else _integer
    try:
        result = tuple(convert(item, name) for item in source)
    except TypeError as error:
        raise TypeError(f"{name} must contain integer-protocol values") from error
    if not result:
        raise ValueError(f"{name} must not be empty")
    if positive and any(item <= 0 for item in result):
        raise ValueError(f"{name} entries must be positive")
    return result


def _enum(value: Any, kind: Any, name: str) -> Any:
    """The enum, or its TOML spelling (``"cuda"``, ``"sequential"``)."""
    if isinstance(value, str) and value == value.lower() and value.upper() in kind.__members__:
        return kind[value.upper()]
    if not isinstance(value, kind):
        raise TypeError(f"{name} must be {kind.__name__} or its TOML name")
    return value


def _weights(value: Any) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError("weights must be a sequence of real numbers")
    try:
        items = list(value)
    except TypeError as error:
        raise TypeError("weights must be a sequence of real numbers") from error
    return tuple(_real(item, "weights") for item in items)


def _group(value: Any) -> str:
    if type(value) is not str:
        raise TypeError("groupname must be exactly str")
    result = value.lower()
    if result not in _GROUPS:
        raise NotImplementedError(
            f"point group received {value!r}; expected one of {', '.join(_GROUPS)}"
        )
    return result


def _irreps(group: str) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """FCIDUMP (Molpro) label and name of each PySCF irrep ID, from PySCF's own tables."""
    if group == "c1":
        return (1,), ("A",)
    from pyscf.symm import param

    key = group.capitalize()
    ids = param.IRREP_ID_TABLE[key]
    return tuple(param.IRREP_ID_MOLPRO[key]), tuple(sorted(ids, key=ids.__getitem__))


def _logger(value: Any) -> None:
    if value is None:
        return
    try:
        _integer(value, "verbose")
        return
    except TypeError:
        pass
    try:
        level = value.verbose
        stream = value.stdout
        write = stream.write
    except AttributeError as error:
        raise TypeError("verbose logger must expose .verbose and .stdout.write") from error
    _integer(level, "verbose logger .verbose")
    if not callable(write):
        raise TypeError("verbose logger must have integer .verbose and callable .stdout.write")


def _path(value: Any, name: str) -> str | None:
    if value is None:
        return None
    try:
        result = os.fspath(value)
    except TypeError as error:
        raise TypeError(f"{name} must be str, os.PathLike[str], or None") from error
    if type(result) is not str:
        raise TypeError(f"{name} must resolve to str, not bytes")
    return result


@dataclass(frozen=True, slots=True)
class DMRGState:
    """Opaque immutable PySCF state token returned by :meth:`DMRGCI.kernel`.

    Tokens belong to the solver instance that created them and may be passed
    back to that instance's RDM methods. ``wf`` exposes the retained immutable
    VibeMaquis wavefunction for direct measurements.
    """

    _owner: object
    _wf: Any
    _norb: int
    _nelec: tuple[int, int]
    _spin: int
    _solve: int = 0
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def wf(self) -> Any:
        """Retained immutable VibeMaquis wavefunction."""
        return self._wf


class DMRGCI:
    """Restricted duck-typed PySCF FCI solver backed by VibeMaquis DMRG.

    Constructor controls are ``mol``; the ``max_bond_dims`` and ``min_bond_dims`` sweep schedules;
    ``max_sweeps``, ``energy_tol``, and ``discarded_weight_cutoff``; local Davidson
    limits ``davidson_max_iterations`` and ``davidson_tol``; the ``noise`` policy and
    ``stability_check``; ``orbital_order``; ``init_method``, ``init_occ``,
    ``init_ci_deas_excitation_level``, ``init_chkp`` and ``init_chkp_root``;
    ``execution`` (backend, GPU devices and host lanes); the multi-root
    ``excited_method`` and its ``weights``; target
    ``spin``, ``wfnsym``, and ``groupname``; and optional scalar ``restart`` and
    ``chkp`` paths. These reach the solver as one ``DMRGOpts``, validated as for a
    direct run.

    By default (``excited_method=MultiRootMethod.STATE_AVG``) a multi-root solve optimizes its
    roots in one state-averaged basis under ``weights`` (equal when ``None``). PySCF's
    ``state_average_`` sets ``weights`` and ``nroots`` on its solver wrapper, so the
    solver then averages under the CASSCF weights. ``MultiRootMethod.SEQUENTIAL``
    instead optimizes each root apart with the full bond dimension and leaves the
    averaging to PySCF.

    PySCF may mutate ``orbsym`` (orbital irrep indices), ``nroots``, and
    ``wfnsym`` before ``kernel``. After a solve, ``converged`` reports accepted
    success and ``result`` retains the solver result. Presentation attributes
    ``mol``, ``stdout``, ``verbose``, and ``max_memory`` follow the PySCF solver
    protocol and are refreshed by ``reset``; ``max_memory`` (MB, or the ``kernel``
    argument, which PySCF passes as the memory it has left) bounds the host memory a solve keeps
    boundaries in. Beyond it boundaries go to ``execution.scratch_dir`` when that is set, and
    otherwise the solve stops with an error naming both settings.

    ``kernel`` returns scalar energy/state or multi-root energy-array/state-list
    pairs. ``make_rdm1``, ``make_rdm1s``, ``make_rdm12``, ``make_rdm123`` and the transition
    ``trans_rdm1``, ``trans_rdm12`` and ``trans_rdm123`` accept only state tokens
    produced by this solver. ``dump_flags`` writes concise settings and returns ``self``.
    Both one-step ``mc.kernel()`` and two-step ``mc.mc2step()`` CASSCF are supported.
    :func:`DMRGSCF` also attaches the dmrgscf restart scheduler.

    Every solve writes a checkpoint (``chkp``, or a private file under ``TMPDIR``).
    ``approx_kernel`` always requests the restart schedule. ``kernel`` uses it when
    ``_restart`` or ``fciRestart=True`` requests it; otherwise PySCF's ``ci0=True``
    sentinel or this solver's latest states warm-start the full user schedule.
    ``fciRestart=False`` forces a fresh full schedule. The constructor's ``restart=``
    path still resumes an identical run, independently of those initialization paths.

    For a minimal H2 CASCI calculation, replace PySCF's active-space solver:

    >>> from pyscf import gto, mcscf, scf
    >>> from vibemaquis import Execution
    >>> from vibemaquis.pyscf import DMRGCI
    >>> mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    >>> mf = scf.RHF(mol).run()
    >>> mc = mcscf.CASCI(mf, 2, 2)
    >>> mc.fcisolver = DMRGCI(mol, max_bond_dims=(8,), execution=Execution(cpu_threads=1))
    >>> _ = mc.kernel()
    >>> mc.fcisolver.converged
    True
    >>> density = mc.fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas)
    >>> density.shape
    (2, 2)
    """

    def __init__(
        self,
        mol: Any = None,
        *,
        max_bond_dims: Any = None,
        min_bond_dims: Any = None,
        warmup_roots: int = _DEFAULTS.warmup_roots,
        warmup_sweeps: int = _DEFAULTS.warmup_sweeps,
        warmup_bond_dim: int | None = None,
        max_sweeps: int = _DEFAULTS.max_sweeps,
        approx_max_sweeps: int = 6,
        restart_max_sweeps: int = 8,
        dmrg_switch_tol: float = 1e-3,
        energy_tol: float = _DEFAULTS.energy_tol,
        discarded_weight_cutoff: float = _DEFAULTS.discarded_weight_cutoff,
        davidson_max_iterations: int = _DEFAULTS.davidson_max_iterations,
        davidson_tol: float = _DEFAULTS.davidson_tol,
        noise: Any = None,
        stability_check: bool = _DEFAULTS.stability_check,
        orbital_order: Any = None,
        fiedler_bond_dim: int | None = None,
        init_method: str = "random",
        init_chkp: os.PathLike[str] | str | None = None,
        init_chkp_root: int | None = None,
        init_occ: Any = None,
        init_ci_deas_excitation_level: int | None = None,
        execution: Any = None,
        excited_method: Any = _DEFAULTS.excited_method,
        nroots: int = 1,
        weights: Any = None,
        spin: int | None = None,
        wfnsym: int | str | None = None,
        groupname: str | None = None,
        restart: os.PathLike[str] | str | None = None,
        chkp: os.PathLike[str] | str | None = None,
        extrapolate: Any = None,
    ) -> None:
        """Configure a PySCF-compatible DMRG solver.

        Args:
            mol: Optional PySCF-like object supplying presentation metadata,
                spin, and point-group name.
            max_bond_dims: Positive bond-dimension cap schedule (multiplets); defaults to
                ``(64, 128, 256, 512)``.
            min_bond_dims: Positive bond-dimension floor schedule (multiplets), never above
                the cap of the same sweep; defaults to ``(1,)``.
            max_sweeps: Positive maximum number of complete sweeps.
            approx_max_sweeps: Positive sweep limit for approximate micro-iteration solves.
            restart_max_sweeps: Positive sweep limit for scheduled kernel restarts.
                Both restart limits are capped at max_sweeps.
            dmrg_switch_tol: Positive orbital-gradient threshold for restart_scheduler_.
            energy_tol: Positive sweep-energy convergence tolerance.
            discarded_weight_cutoff: Maximum cumulative discarded Schmidt-weight
                fraction in ``[0, 1]``.
            davidson_max_iterations: Positive local Davidson iteration limit.
            davidson_tol: Positive absolute normalized local Davidson residual tolerance.
            noise: Optional finite nonnegative relative random-wavefunction noise prefactors per
                leading directional sweep; ``None`` or an empty sequence disables them.
                Added-vector relative norm is half the prefactor times the preceding
                sweep maximum discarded weight (one before the first sweep).
            stability_check: Probe every bond for a lower state after the sweeps converge;
                off by default.
            orbital_order: Optional zero-based permutation of the active orbitals, or
                ``"fiedler"`` to order them by a pre-run (a restart keeps the checkpoint's).
            fiedler_bond_dim: Optional bond dimension of the Fiedler or CI-DEAS pre-run
                (default 512).
            init_method: Initial allocation, "random" (default), "occ", "ci_deas" or "chkp".
                Restarts require "random" and no occupations.
            init_chkp: Checkpoint MPS path used until a successful solve supplies a latest checkpoint.
                Failed attempts and copied solvers keep the seed; later warm/short starts use the latest MPS.
            init_chkp_root: Optional zero-based checkpoint root for a single-root start.
            init_ci_deas_excitation_level: Nonnegative CI-DEAS environment excitation
                limit (default 2); accepted only with init_method="ci_deas".
            init_occ: Required only with init_method="occ": spin-summed
                occupations in the supplied active-orbital order, one finite value in [0,2]
                per orbital, sum N within 1e-8 * max(1,N), with positive target weight.
                Follow orbital reordering.
            execution: Optional :class:`Execution` for the solves and their RDMs; ``None``
                runs on the CPU with automatic lanes. Its ``max_memory`` is replaced by
                PySCF's ``max_memory`` (a warning says so when they differ).
            excited_method: Multi-root algorithm, state-averaged (default) or sequential
                (experimental: it warns).
            nroots: Number of roots solved by a plain ``kernel`` call (default 1); PySCF's
                ``state_average_`` sets it itself.
            weights: Optional state-average weights for ``excited_method=STATE_AVG``, one per
                root of a multi-root solve.
            spin: Optional target ``2S``; otherwise |nalpha - nbeta| of an electron pair, else
                ``mol.spin`` or the electron parity. Assigning ``solver.spin`` later has the
                same effect; ``None`` restores the default.
            wfnsym: Optional PySCF irrep index or name.
            groupname: Optional supported Abelian point-group name.
            restart: Optional scalar checkpoint path to restart.
            chkp: Optional scalar checkpoint output path.
            extrapolate: ``"auto"`` or decreasing bond dims: after a single-root solve
                converges, extrapolate its energy in the discarded fraction. The solve's
                energy and state stay those of the final bond dimension;
                ``extrapolated_energy`` holds E0 after ``kernel``.
        """
        self.max_bond_dims = (
            _DEFAULTS.max_bond_dims
            if max_bond_dims is None
            else _sequence(max_bond_dims, "max_bond_dims", positive=True)
        )
        self.min_bond_dims = (
            _DEFAULTS.min_bond_dims
            if min_bond_dims is None
            else _sequence(min_bond_dims, "min_bond_dims", positive=True)
        )
        self.warmup_roots = _integer(warmup_roots, "warmup_roots", minimum=1)
        self.warmup_sweeps = _integer(warmup_sweeps, "warmup_sweeps", minimum=1)
        self.warmup_bond_dim = (
            None
            if warmup_bond_dim is None
            else _integer(warmup_bond_dim, "warmup_bond_dim", minimum=1)
        )
        self.max_sweeps = _integer(max_sweeps, "max_sweeps", minimum=1)
        self.approx_max_sweeps = _integer(approx_max_sweeps, "approx_max_sweeps", minimum=1)
        self.restart_max_sweeps = _integer(restart_max_sweeps, "restart_max_sweeps", minimum=1)
        self.dmrg_switch_tol = _real(dmrg_switch_tol, "dmrg_switch_tol", positive=True)
        self.davidson_max_iterations = _integer(
            davidson_max_iterations, "davidson_max_iterations", minimum=1
        )
        self.energy_tol = _real(energy_tol, "energy_tol", positive=True)
        self.discarded_weight_cutoff = _real(
            discarded_weight_cutoff, "discarded_weight_cutoff", nonnegative=True
        )
        if self.discarded_weight_cutoff > 1:
            raise ValueError("discarded_weight_cutoff must not exceed one")
        self.davidson_tol = _real(davidson_tol, "davidson_tol", positive=True)
        self.noise = (
            None
            if noise is None
            else tuple(_real(amplitude, "noise", nonnegative=True) for amplitude in noise)
        )
        if not isinstance(stability_check, bool):
            raise TypeError("stability_check must be a bool")
        self.stability_check = stability_check
        initialization = _core.DMRGOpts(
            init_method=init_method,
            init_chkp=init_chkp,
            init_chkp_root=init_chkp_root,
            init_occ=init_occ,
            init_ci_deas_excitation_level=init_ci_deas_excitation_level,
            warmup_roots=self.warmup_roots,
            restart=restart,
        )
        self.init_chkp = initialization.init_chkp or None
        self.init_chkp_root = initialization.init_chkp_root
        self.init_method = initialization.init_method
        self.init_occ = initialization.init_occ if self.init_method == "occ" else None
        self.init_ci_deas_excitation_level = initialization.init_ci_deas_excitation_level
        self.orbital_order = (
            orbital_order
            if orbital_order is None
            or (isinstance(orbital_order, str) and orbital_order == "fiedler")
            else _sequence(orbital_order, "orbital_order", index_metadata=True)
        )
        self.fiedler_bond_dim = (
            None
            if fiedler_bond_dim is None
            else _integer(fiedler_bond_dim, "fiedler_bond_dim", minimum=1)
        )
        if execution is not None and not isinstance(execution, _core.Execution):
            raise TypeError("execution must be Execution or None")
        self.execution = _core.Execution() if execution is None else execution
        self.excited_method = _enum(excited_method, _core.MultiRootMethod, "excited_method")
        self.weights = None if weights is None else _weights(weights)
        self._explicit_group = groupname is not None
        self.spin = spin
        self.wfnsym = self._validate_wfnsym(wfnsym)
        self.groupname = None if groupname is None else _group(groupname)
        self.restart, self.chkp = _path(restart, "restart"), _path(chkp, "chkp")
        if extrapolate is None or (isinstance(extrapolate, str) and extrapolate == "auto"):
            self.extrapolate = extrapolate
        elif isinstance(extrapolate, str):
            raise ValueError('extrapolate must be None, "auto" or a sequence of bond dims')
        else:
            self.extrapolate = _sequence(extrapolate, "extrapolate", positive=True)
        self.orbsym, self._owner = None, object()
        self.nroots = _integer(nroots, "nroots", minimum=1)
        self._memory_warned = False
        # Latest successful checkpoint and group name (not carried by FCIDUMP metadata).
        self._solves, self._warm_directory, self._latest = 0, None, None
        self._checkpoint_owner = weakref.ref(self)
        self.converged, self.result, self.extrapolated_energy = False, None, None
        self.mol, self.stdout, self.verbose, self.max_memory = None, None, 0, 4000
        self.reset(mol)

    @staticmethod
    def _validate_wfnsym(value: Any) -> int | str | None:
        if value is None or type(value) is str:
            return value
        result = _index(value, "wfnsym")
        if result < 0:
            raise ValueError("wfnsym must be nonnegative")
        return result

    def _presentation(self, mol: Any) -> None:
        stdout = getattr(mol, "stdout", None) if mol is not None else None
        verbose = getattr(mol, "verbose", 0) if mol is not None else 0
        memory = getattr(mol, "max_memory", 4000) if mol is not None else 4000
        if stdout is not None and not callable(getattr(stdout, "write", None)):
            raise TypeError("mol.stdout must be None or expose callable write")
        verbose = _integer(verbose, "mol.verbose")
        _real(memory, "mol.max_memory", nonnegative=True)
        self.stdout, self.verbose, self.max_memory = stdout, verbose, memory

    @property
    def spin(self) -> int | None:
        """Target ``2S``. An assigned value survives resets; ``None`` restores the default."""
        return self._spin

    @spin.setter
    def spin(self, value: Any) -> None:
        self._spin = None if value is None else _integer(value, "spin", minimum=0)
        self._explicit_spin = value is not None

    def reset(self, mol: Any = None) -> DMRGCI:
        """Refresh molecule-derived metadata and clear the last result.

        Explicit constructor ``spin`` and ``groupname`` values remain authoritative.
        Returns ``self`` as expected by PySCF solver objects.
        """
        if mol is not None:
            self.mol = mol
        self._presentation(self.mol)
        for solver in _dmrg_solvers(self):
            solver._restart = False
        if not self._explicit_spin:
            value = getattr(self.mol, "spin", None) if self.mol is not None else None
            self._spin = None if value is None else _integer(value, "mol.spin", minimum=0)
        if not self._explicit_group:
            value = getattr(self.mol, "groupname", None) if self.mol is not None else None
            self.groupname = None if value is None else _group(value)
        self.converged, self.result, self.extrapolated_energy = False, None, None
        self._last_converged = False
        return self

    def _output(self, verbose: Any) -> tuple[Any, int]:
        """Select the stream and PySCF level from None, an integer or a logger."""
        _logger(verbose)
        if verbose is None:
            return self.stdout, self.verbose
        try:
            return self.stdout, _integer(verbose, "verbose")
        except TypeError:
            return verbose.stdout, verbose.verbose

    def _progress(self, verbose: Any) -> dict[str, Any]:
        """CLI tables on PySCF's stream: sweeps at INFO, bonds at DEBUG, timings above."""
        stream, level = self._output(verbose)
        if stream is None or level is None or level < 4:
            return {}
        return {"progress": stream, "verbosity": ("sweep", "site", "timing")[min(level, 6) - 4]}

    def dump_flags(self, verbose: Any = None) -> DMRGCI:
        """Write the concise solver configuration to a PySCF-compatible stream."""
        stream, level = self._output(verbose)
        # Printed from PySCF's INFO level up, as its own solvers do.
        if stream is not None and level is not None and level >= 4:
            # One setting per line, as PySCF's own solvers print theirs.
            settings = {
                "max_bond_dims": self.max_bond_dims,
                "min_bond_dims": self.min_bond_dims,
                "cpu_threads": self.execution.cpu_threads or "one per core",
                "max_sweeps": self.max_sweeps,
                "energy_tol": self.energy_tol,
                "backend": self.execution.backend.name,
                "excited_method": self.excited_method.name,
                "extrapolate": "off" if self.extrapolate is None else self.extrapolate,
                "chkp": self.chkp or "none",
                "restart": self.restart or "none",
            }
            header = "******** VibeMaquis DMRGCI ********"
            lines = [header, *(f"{name} = {value}" for name, value in settings.items())]
            lines.append("*" * len(header))
            stream.write("\n".join(lines) + "\n")
        return self

    def _electrons(
        self, norb: Any, nelec: Any, target_spin: int | None = None
    ) -> tuple[int, int, int, int]:
        norbitals = _integer(norb, "norb", minimum=1)
        spin = self.spin if target_spin is None else target_spin
        if isinstance(nelec, tuple):
            if len(nelec) != 2:
                raise TypeError("nelec tuple must contain exactly two integers")
            nalpha = _integer(nelec[0], "nalpha", minimum=0)
            nbeta = _integer(nelec[1], "nbeta", minimum=0)
            ms2 = nalpha - nbeta
            # An (nalpha, nbeta) pair states the projection; mol.spin only defaults the pair.
            if target_spin is None and not self._explicit_spin:
                spin = None
            chosen = abs(ms2) if spin is None else _integer(spin, "spin", minimum=0)
        else:
            total = _integer(nelec, "nelec", minimum=0)
            chosen = total % 2 if spin is None else _integer(spin, "spin", minimum=0)
            if (total + chosen) % 2:
                raise ValueError("nelec and spin must have equal parity")
            nalpha, nbeta, ms2 = (total + chosen) // 2, (total - chosen) // 2, chosen
        total = nalpha + nbeta
        if nalpha > norbitals or nbeta > norbitals or total > 2 * norbitals:
            raise ValueError("electron count is outside the active space")
        if not (abs(ms2) <= chosen <= min(total, 2 * norbitals - total)) or (chosen - ms2) % 2:
            raise ValueError("spin is incompatible with the electron projection")
        return nalpha, nbeta, ms2, chosen

    def _symmetry(self, norb: int, orbsym: Any, wfnsym: Any) -> tuple[str, list[int], int]:
        group = "c1" if self.groupname is None else _group(self.groupname)
        mapping, names = _irreps(group)
        source = self.orbsym if orbsym is None else orbsym
        if source is None:
            if group != "c1":
                raise ValueError("orbsym is required for non-C1 calculations")
            ids = (0,) * norb
        else:
            ids = _sequence(source, "orbsym", index_metadata=True)
            if len(ids) != norb:
                raise ValueError(
                    f"orbsym length received {len(ids)} for group {group}; expected norb={norb}"
                )
        for orbital, item in enumerate(ids):
            if item < 0 or item >= len(mapping):
                raise ValueError(
                    f"orbsym[{orbital}] received PySCF irrep {item} for group {group}; "
                    f"expected one of 0..{len(mapping) - 1} ({', '.join(names)})"
                )
        target = self.wfnsym if wfnsym is None else self._validate_wfnsym(wfnsym)
        if target is None:
            target_id = 0
        elif type(target) is str:
            try:
                target_id = names.index(target)
            except ValueError as error:
                raise ValueError(
                    f"wfnsym received irrep name {target!r} for group {group}; "
                    f"expected one of {', '.join(names)}"
                ) from error
        else:
            target_id = _index(target, "wfnsym")
        if target_id < 0 or target_id >= len(mapping):
            raise ValueError(
                f"wfnsym received PySCF irrep {target_id} for group {group}; "
                f"expected one of 0..{len(mapping) - 1} ({', '.join(names)})"
            )
        return group, [mapping[item] for item in ids], mapping[target_id]

    def kernel(
        self,
        h1e: Any,
        eri: Any,
        norb: Any,
        nelec: Any,
        ci0: Any = None,
        ecore: Any = 0.0,
        **kwargs: Any,
    ) -> tuple[float, DMRGState] | tuple[Any, list[DMRGState]]:
        """Solve active-space integrals using the supported PySCF FCI protocol.

        Returns ``(energy, state)`` for one root or a NumPy energy array and
        list of states for multiple roots. ``h1e``/``eri`` use PySCF integral
        conventions; ``norb``, ``nelec``, symmetry metadata, and supported
        keyword overrides are validated before the DMRG solve. A solve that stops at
        ``max_sweeps`` returns its last sweep's energies and states with a warning
        (``converged`` is ``False``); any other failure raises the corresponding
        top-level :class:`RunError`. ``fciRestart=None`` follows ``_restart``;
        an explicit bool overrides it. A matching checkpoint uses the restart
        schedule documented in :meth:`approx_kernel`, capped at ``restart_max_sweeps``
        and ``max_sweeps``. Otherwise use the full schedule, warm-starting only for
        ``ci0=True`` or this solver's latest states. ``fciRestart=False`` forces fresh.
        """
        return self._kernel(h1e, eri, norb, nelec, ci0, ecore, False, **kwargs)

    def approx_kernel(
        self,
        h1e: Any,
        eri: Any,
        norb: Any,
        nelec: Any,
        ci0: Any = None,
        ecore: Any = 0.0,
        **kwargs: Any,
    ) -> tuple[float, DMRGState] | tuple[Any, list[DMRGState]]:
        """Solve a one-step CASSCF micro iteration from the latest matching MPS.

        Restart schedules map dmrgscf's sweep ``tol`` to ``energy_tol``. Block's
        local ``tol/10`` has no new mapping: retain the user's absolute residual
        ``davidson_tol`` (default 1e-5). Cap and floor use the last entry the full
        schedule would reach: index ``min(max_sweeps, len(schedule)) - 1``.
        Disable noise, stability probes and extrapolation, and use at most
        ``approx_max_sweeps`` (kernel:
        ``restart_max_sweeps``) two-site sweeps, capped by ``max_sweeps``.
        dmrgscf/Block uses one-site restart sweeps. Without a compatible checkpoint,
        run the full user schedule. ``ci0`` does not select the checkpoint; a passed
        ``fciRestart`` is ignored, as in dmrgscf. Stopping at the approximate sweep
        cap is quiet and preserves the last successful solve's ``converged`` flag when the
        short schedule ran; a capped fresh fallback warns and is unconverged.
        Sequential multi-root approximate solves are unsupported; use state-averaged
        roots or two-step ``mc.mc2step()``.
        """
        kwargs["fciRestart"] = True
        return self._kernel(h1e, eri, norb, nelec, ci0, ecore, True, **kwargs)

    def restart_scheduler_(self) -> Any:
        """Return dmrgscf's callback switching restart schedules on small gradients/densities."""

        def callback(envs: dict[str, Any]) -> None:
            active = envs["casscf"].fcisolver
            # mc1step updates CAS DMs before its micro callback; mc2step calls back before
            # CASCI. Both have a post-CASCI callback too, so do not re-arm in the last macro.
            terminal = envs.get("conv", False) or (
                envs.get("imacro", 0) >= envs["casscf"].max_cycle_macro
            )
            for solver in _dmrg_solvers(active):
                solver._restart = bool(
                    not terminal
                    and (
                        envs["norm_gorb"] < solver.dmrg_switch_tol
                        or ("norm_ddm" in envs and envs["norm_ddm"] < 10 * solver.dmrg_switch_tol)
                    )
                )

        return callback

    @_timed_operation("input")
    def _kernel(
        self,
        h1e: Any,
        eri: Any,
        norb: Any,
        nelec: Any,
        ci0: Any,
        ecore: Any,
        approximate: bool,
        /,
        **kwargs: Any,
    ) -> tuple[float, DMRGState] | tuple[Any, list[DMRGState]]:
        pending_restart = self._restart
        previous_converged = self._last_converged
        self.converged, self.result, self.extrapolated_energy = False, None, None
        if "max_cycle" in kwargs:
            raise NotImplementedError(
                "max_cycle is unsupported; use approx_kernel for approximate CI solves"
            )
        unknown = set(kwargs) - _KERNEL_KEYS
        if unknown:
            raise TypeError(f"unexpected kernel keyword {sorted(unknown)[0]!r}")
        nroots = _integer(
            kwargs["nroots"] if "nroots" in kwargs else self.nroots, "nroots", minimum=1
        )
        if approximate and nroots > 1 and self.excited_method == _core.MultiRootMethod.SEQUENTIAL:
            raise NotImplementedError(
                "approx_kernel does not support sequential multi-root solves; "
                "use state-averaged roots or two-step mc.mc2step()"
            )
        restart_request = kwargs.get("fciRestart")
        if restart_request is not None and type(restart_request) is not bool:
            raise TypeError("fciRestart must be None or bool")
        scheduled = pending_restart if restart_request is None else restart_request
        warm_requested = (
            self._warm_start(ci0, nroots)
            if not scheduled and restart_request is None and not self.restart
            else False
        )
        _logger(kwargs.get("verbose"))
        if kwargs.get("max_memory") is None:
            memory = _real(self.max_memory, "max_memory", nonnegative=True)
        else:
            # PySCF passes what it has left (its max_memory less current use) and the engine
            # subtracts current use again, so add it back.
            from pyscf import lib

            left = _real(kwargs["max_memory"], "max_memory", nonnegative=True)
            memory = left + lib.current_memory()[0]
        call_tol = (
            self.energy_tol
            if kwargs.get("tol") is None
            else _real(kwargs["tol"], "tol", positive=True)
        )
        norbitals = _integer(norb, "norb", minimum=1)
        ecore = _real(ecore, "ecore")
        max_sweeps = _integer(self.max_sweeps, "max_sweeps", minimum=1)
        max_dims = _sequence(self.max_bond_dims, "max_bond_dims", positive=True)
        min_dims = _sequence(self.min_bond_dims, "min_bond_dims", positive=True)
        nalpha, nbeta, ms2, spin = self._electrons(norbitals, nelec)
        group, internal_orbsym, irrep = self._symmetry(
            norbitals, kwargs.get("orbsym"), kwargs.get("wfnsym")
        )
        checkpoint = self._checkpoint()
        integrals = dict(
            norb=norbitals,
            nelec=nalpha + nbeta,
            ms2=ms2,
            ecore=ecore,
            orbsym=internal_orbsym,
            group_name=group,
        )
        # State-average weights serve a state-averaged multi-root solve; a sequential one
        # optimizes each root apart and PySCF averages its results.
        averaged = nroots > 1 and self.excited_method == _core.MultiRootMethod.STATE_AVG
        # One weight per root: a mismatch is a root-count mistake, not something to drop.
        if self.weights is not None and len(_weights(self.weights)) != nroots:
            raise ValueError(
                f"weights has {len(_weights(self.weights))} entries but the solve has {nroots} "
                "root(s): set DMRGCI(nroots=...) or use mc.state_average_(...)"
            )
        explicit_memory = self.execution.max_memory
        if (
            not self._memory_warned
            and explicit_memory != _DEFAULT_EXECUTION_MEMORY
            and explicit_memory != int(memory)
        ):
            self._memory_warned = True
            _warn(
                f"Execution.max_memory ({explicit_memory} MB) is replaced by PySCF's "
                f"max_memory ({int(memory)} MB); set mol.max_memory or mc.max_memory instead"
            )
        checkpoint_start = None
        if not self.restart and (scheduled or warm_requested) and self._latest is not None:
            previous_path, previous_group = self._latest
            restart_sweeps, restart_energy_tol = None, None
            if scheduled:
                limit_name = "approx_max_sweeps" if approximate else "restart_max_sweeps"
                restart_sweeps = _integer(getattr(self, limit_name), limit_name, minimum=1)
                restart_energy_tol = _real(self.energy_tol, "energy_tol", positive=True)
            checkpoint_start = _core.CheckpointStart(
                previous_path,
                max_sweeps=restart_sweeps,
                energy_tol=restart_energy_tol,
                fallback_reason=(
                    f"point group changed from {previous_group} to {group}"
                    if previous_group != group
                    else ""
                ),
            )
        init_method = (
            "random"
            if self.init_method == "chkp" and self._latest is not None
            else self.init_method
        )
        opts = _core.DMRGOpts(
            checkpoint_start=checkpoint_start,
            sector=_core.SU2Sector(spin, irrep),
            orbital_order=self.orbital_order,
            fiedler_bond_dim=self.fiedler_bond_dim,
            init_method=init_method,
            init_chkp=self.init_chkp if init_method == "chkp" else None,
            init_chkp_root=self.init_chkp_root if init_method == "chkp" else None,
            init_occ=self.init_occ,
            init_ci_deas_excitation_level=(
                self.init_ci_deas_excitation_level if self.init_method == "ci_deas" else None
            ),
            max_bond_dims=max_dims,
            min_bond_dims=min_dims,
            warmup_roots=self.warmup_roots,
            warmup_sweeps=self.warmup_sweeps,
            warmup_bond_dim=self.warmup_bond_dim,
            max_sweeps=max_sweeps,
            energy_tol=call_tol,
            discarded_weight_cutoff=self.discarded_weight_cutoff,
            davidson_max_iterations=self.davidson_max_iterations,
            davidson_tol=self.davidson_tol,
            noise=self.noise,
            stability_check=self.stability_check,
            execution=self._execution(memory),
            nroots=nroots,
            excited_method=self.excited_method,
            weights=_weights(self.weights) if averaged and self.weights is not None else None,
            restart=self.restart,
            chkp=checkpoint,
            extrapolate=self.extrapolate,
        )
        progress = self._progress(kwargs.get("verbose"))
        result, callback_error = _core._run_integrals(
            h1e,
            eri,
            **integrals,
            opts=opts,
            **progress,
        )
        self.result = result
        if result.status == _core.Status.VALIDATION_FAILED and callback_error is None:
            _raise_run_failure(result)
        short_restart = (
            checkpoint_start is not None
            and scheduled
            and result.restart == _core.RestartKind.STARTED
        )
        successful = result.status in (_core.Status.CONVERGED, _core.Status.MAX_SWEEPS)
        self._restart = pending_restart if scheduled and successful and not short_restart else False
        self._latest = None
        self._solves += 1
        if callback_error is not None:
            self._restart = False
            raise callback_error
        with _core._Operation("result_output"):
            capped_approx = (
                approximate and short_restart and result.status == _core.Status.MAX_SWEEPS
            )
            stream, level = self._output(kwargs.get("verbose"))
            logged = stream is not None and level is not None and level >= 2  # PySCF's WARN

            def warn(message: str) -> None:
                # PySCF's log when it shows warnings, a Python warning when it is quiet.
                if logged:
                    stream.write(f"WARN: {message}\n")
                else:
                    _warn(message)

            with _core._Operation("progress_output"):
                for warning in result.warnings:
                    if not (capped_approx and warning.kind == _core.WarningKind.MAX_SWEEPS):
                        warn(warning.message)
                if self.result.status == _core.Status.MAX_SWEEPS:
                    # As PySCF does: warn and return the unconverged result so CASSCF goes on.
                    if not capped_approx:
                        warn(f"{self.result.message}; using the last sweep's energy")
                elif result.status != _core.Status.CONVERGED:
                    _raise_run_failure(self.result)
            if len(result.roots) != nroots or any(
                root.energy is None or root.wf is None for root in result.roots
            ):
                raise RuntimeError("DMRG solve returned an incomplete root set")
            converged = (
                previous_converged if capped_approx else result.status == _core.Status.CONVERGED
            )
            if stream is not None and level is not None and level >= 3:  # PySCF's NOTE
                # Header on the first solve; from INFO on, sweep tables split the rows.
                if self._solves == 1 or level >= 4:
                    stream.write(_SUMMARY_HEADER + "\n")
                stream.write(self._summary(result, approximate))
            self._latest = (checkpoint, group)
            if nroots == 1:
                root = result.roots[0]
                if root.extrapolation is not None:
                    self.extrapolated_energy = root.extrapolation.energy
                token = DMRGState(
                    self._owner, root.wf, norbitals, (nalpha, nbeta), spin, self._solves
                )
                self.converged = self._last_converged = converged
                return root.energy, token
            energies = np.asarray([root.energy for root in result.roots], dtype=np.float64)
            tokens = [
                DMRGState(self._owner, root.wf, norbitals, (nalpha, nbeta), spin, self._solves)
                for root in result.roots
            ]
            self.converged = self._last_converged = converged
            return energies, tokens

    def _summary(self, result: Any, approximate: bool) -> str:
        """Table rows for one solve: kind, energy, sweeps run, final bond dimension, time.

        One-step CASSCF micro iterations solve PySCF's orbital-response model Hamiltonian, so
        their energies are not total energies: their kind is ``micro``, indented under ``full``. Extra roots get
        energy-only rows.
        """
        sweeps = [root.sweeps[-1] for root in result.roots if root.sweeps]
        last = max((sweep.sweep_index for sweep in sweeps), default=None)
        retained = max(
            (
                update.retained_bond_dimension
                for root in result.roots
                for update in root.updates
                if update.sweep_index == last
            ),
            default=0,
        )
        requested = max((sweep.requested_bond_dimension for sweep in sweeps), default=0)
        nsweeps = max((len(root.sweeps) for root in result.roots), default=0)
        status = "" if result.status == _core.Status.CONVERGED else f"  {result.status.name}"
        energy = result.roots[0].energy
        rows = [
            f"{self._solves:>10}  {'  micro' if approximate else 'full':<7}  {energy:>16.10f}"
            f"  {nsweeps:>6}  {f'{retained}/{requested}':>9}  {result.wall_seconds:>6.2f} s{status}"
        ]
        rows += [f"{'':>10}  {'':<7}  {root.energy:>16.10f}" for root in result.roots[1:]]
        return "".join(row + "\n" for row in rows)

    def _checkpoint(self) -> str:
        """Detach copied checkpoint metadata before the instance's first solve/write."""
        if self._checkpoint_owner() is not self:
            self._warm_directory, self._latest = None, None
            self._checkpoint_owner = weakref.ref(self)
        if self.chkp:
            return self.chkp
        if self._warm_directory is None:
            self._warm_directory = tempfile.mkdtemp(prefix="vibemaquis-pyscf-")
            # Removed with this solver, without TemporaryDirectory's implicit-cleanup warning.
            weakref.finalize(self, shutil.rmtree, self._warm_directory, ignore_errors=True)
        return os.path.join(self._warm_directory, "state.h5")

    def _warm_start(self, ci0: Any, nroots: int) -> bool:
        """Whether PySCF's sentinel or this solver's latest tokens request the full schedule."""
        if isinstance(ci0, (list, tuple)) and ci0 and all(isinstance(x, bool) for x in ci0):
            ci0 = all(ci0)
        if ci0 is None or isinstance(ci0, bool):
            return ci0 is True
        states = list(ci0) if isinstance(ci0, (list, tuple)) else [ci0]
        if not states or not all(isinstance(state, DMRGState) for state in states):
            raise NotImplementedError(
                "ci0 must be None, a PySCF bool sentinel, or this solver's own states; "
                "other CI vectors cannot start a DMRG run"
            )
        return len(states) == nroots and all(
            state._owner is self._owner and state._solve == self._solves for state in states
        )

    def _token(
        self, state: Any, norb: Any, nelec: Any, *, spin_projection: bool = False
    ) -> DMRGState:
        if not isinstance(state, DMRGState):
            raise TypeError("state must be a VibeMaquis DMRG state token")
        if state._owner is not self._owner:
            raise ValueError(
                f"state token owner received {id(state._owner)}; expected {id(self._owner)}"
            )
        if not state.wf.valid:
            raise ValueError(
                "state token validity received wavefunction.valid=False; expected True"
            )
        norbitals = _integer(norb, "norb", minimum=1)
        nalpha, nbeta, _, _ = self._electrons(norbitals, nelec, state._spin)
        electrons_match = (
            nalpha + nbeta == sum(state._nelec)
            if spin_projection
            else (nalpha, nbeta) == state._nelec
        )
        if norbitals != state._norb or not electrons_match:
            raise ValueError(
                "state token metadata received "
                f"norb={state._norb}, nelec={state._nelec}; call expected "
                f"norb={norbitals}, nelec={(nalpha, nbeta)}"
            )
        return state

    def _execution(self, memory: float | None = None) -> _core.Execution:
        """The solver's execution with PySCF's ``max_memory`` (MB) as its host budget."""
        budget = self.max_memory if memory is None else memory
        return _core.Execution(
            backend=self.execution.backend,
            gpu_devices=self.execution.gpu_devices,
            cpu_threads=self.execution.cpu_threads,
            max_memory=int(budget),
            scratch_dir=self.execution.scratch_dir,
        )

    def _rdm1(self, token: DMRGState) -> Any:
        with token._lock:
            if "rdm12" in token._cache:
                return token._cache["rdm12"][0]
            if "rdm1" not in token._cache:
                token._cache["rdm1"] = rdm1(token.wf, execution=self._execution())
            return token._cache["rdm1"]

    def _rdm12(self, token: DMRGState) -> tuple[Any, Any]:
        with token._lock:
            if "rdm12" not in token._cache:
                token._cache["rdm12"] = rdm12(token.wf, execution=self._execution())
            return token._cache["rdm12"]

    def spin_square(self, state: Any, norb: Any, nelec: Any) -> tuple[float, float]:
        """Return ``<S^2>`` and ``2S+1`` of a matching state token: exact for SU(2) states."""
        spin = self._token(state, norb, nelec)._spin / 2
        return spin * (spin + 1), 2 * spin + 1

    def make_rdm1(
        self, state: Any, norb: Any, nelec: Any, link_index: Any = None, **kwargs: Any
    ) -> Any:
        """Return the PySCF spin-traced spatial 1-RDM for a matching state token."""
        _rdm_keywords(kwargs)
        result = self._rdm1(self._token(state, norb, nelec))
        return np.asarray(result)

    def make_rdm1s(
        self, state: Any, norb: Any, nelec: Any, link_index: Any = None, **kwargs: Any
    ) -> tuple[Any, Any]:
        """Return alpha/beta 1-RDMs for the state's total S and requested projection M.

        IJQC 109, 3552 Eq. (3), scaled by M/S away from the highest-weight state.
        The reordered spatial 2-RDM is dm2[p,q,r,s] = <p^+ r^+ s q>, so the
        exchange contraction is einsum('pkkq->pq', dm2), as in dmrgscf.
        """
        _rdm_keywords(kwargs)
        token = self._token(state, norb, nelec, spin_projection=True)
        nalpha, nbeta, ms2, spin = self._electrons(norb, nelec, token._spin)
        # Bypass PySCF's state-average overrides: they call us separately for each root.
        if spin == 0 or ms2 == 0:
            dm1 = np.asarray(self._rdm1(token))
            return dm1 / 2, dm1 / 2
        dm1, dm2 = (np.asarray(rdm) for rdm in self._rdm12(token))
        dm1n = (2 - (nalpha + nbeta) / 2) * dm1 - np.einsum("pkkq->pq", dm2)
        dm1n *= (ms2 / spin) / (spin / 2 + 1)
        return (dm1 + dm1n) / 2, (dm1 - dm1n) / 2

    def make_rdm12(
        self,
        state: Any,
        norb: Any,
        nelec: Any,
        link_index: Any = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Return PySCF spin-traced spatial 1- and reordered 2-RDM arrays."""
        _rdm_keywords(kwargs)
        one, two = self._rdm12(self._token(state, norb, nelec))
        return np.asarray(one), np.asarray(two)

    def make_rdm123(
        self,
        state: Any,
        norb: Any,
        nelec: Any,
        link_index: Any = None,
        **kwargs: Any,
    ) -> tuple[Any, Any, Any]:
        """Return PySCF spin-traced spatial 1-, reordered 2-, and reordered 3-RDM arrays."""
        _rdm_keywords(kwargs)
        token = self._token(state, norb, nelec)
        one, two = self._rdm12(token)
        with token._lock:
            if "rdm3" not in token._cache:
                token._cache["rdm3"] = rdm3(token.wf, execution=self._execution())
            three = token._cache["rdm3"]
        return np.asarray(one), np.asarray(two), np.asarray(three.to_dense())

    def _transition_tokens(
        self, cibra: Any, ciket: Any, norb: Any, nelec: Any, kwargs: dict[str, Any]
    ) -> tuple[DMRGState, DMRGState]:
        _rdm_keywords(kwargs)
        return self._token(cibra, norb, nelec), self._token(ciket, norb, nelec)

    def trans_rdm1(
        self, cibra: Any, ciket: Any, norb: Any, nelec: Any, link_index: Any = None, **kwargs: Any
    ) -> Any:
        r"""Return the PySCF spin-traced spatial transition 1-RDM.

        .. math::

            \mathrm{dm1}_{pq} = \langle \mathrm{bra} | a^\dagger_q a_p | \mathrm{ket} \rangle.
        """
        bra, ket = self._transition_tokens(cibra, ciket, norb, nelec, kwargs)
        one, _ = trdm12(bra.wf, ket.wf, execution=self._execution())
        return np.ascontiguousarray(np.asarray(one).T)

    def trans_rdm12(
        self, cibra: Any, ciket: Any, norb: Any, nelec: Any, link_index: Any = None, **kwargs: Any
    ) -> tuple[Any, Any]:
        r"""Return PySCF transition 1- and reordered 2-RDMs.

        PySCF conventions (spin-traced, spatial):

        .. math::

            \mathrm{dm1}_{pq} &= \langle \mathrm{bra} | a^\dagger_q a_p | \mathrm{ket} \rangle, \\
            \mathrm{dm2}_{pqrs} &= \langle \mathrm{bra} | a^\dagger_p a^\dagger_r a_s a_q
            | \mathrm{ket} \rangle.
        """
        bra, ket = self._transition_tokens(cibra, ciket, norb, nelec, kwargs)
        one, two = trdm12(bra.wf, ket.wf, execution=self._execution())
        return np.ascontiguousarray(np.asarray(one).T), np.asarray(two)

    def trans_rdm123(
        self, cibra: Any, ciket: Any, norb: Any, nelec: Any, link_index: Any = None, **kwargs: Any
    ) -> tuple[Any, Any, Any]:
        r"""Return PySCF transition 1-, reordered 2- and reordered 3-RDMs.

        As :meth:`trans_rdm12`, with

        .. math::

            \mathrm{dm3}_{pqrstu} = \langle \mathrm{bra} | a^\dagger_p a^\dagger_r a^\dagger_t
            a_u a_s a_q | \mathrm{ket} \rangle.
        """
        bra, ket = self._transition_tokens(cibra, ciket, norb, nelec, kwargs)
        one, two = trdm12(bra.wf, ket.wf, execution=self._execution())
        three = trdm3(bra.wf, ket.wf, execution=self._execution())
        return (
            np.ascontiguousarray(np.asarray(one).T),
            np.asarray(two),
            np.asarray(three.to_dense()),
        )


def DMRGSCF(
    mf: Any,
    norb: Any,
    nelec: Any,
    maxM: int = 1000,
    tol: float = 1e-8,
    *args: Any,
    spin: int | None = None,
    execution: Any = None,
    max_sweeps: int | None = None,
    noise: Any = None,
    orbital_order: Any = None,
    chkp: os.PathLike[str] | str | None = None,
    extrapolate: Any = None,
    **kwargs: Any,
) -> Any:
    """Build one-step (density-fitted when mf is) CASSCF with the restart scheduler.

    Extra positional arguments are ``ncore, frozen`` in either branch. DF-only
    ``auxbasis`` is a keyword. ``spin``, ``execution``, ``max_sweeps``, ``noise``,
    ``orbital_order``, ``chkp`` and ``extrapolate`` configure the solver as in
    :class:`DMRGCI`; other keywords configure PySCF's CASSCF factory.
    Adjust additional DMRG settings on ``mc.fcisolver`` after construction.
    """
    from pyscf import mcscf

    if getattr(mf, "with_df", None):
        mc = mcscf.DFCASSCF(mf, norb, nelec, kwargs.pop("auxbasis", None), *args, **kwargs)
    else:
        mc = mcscf.CASSCF(mf, norb, nelec, *args, **kwargs)
    solver = {
        name: value
        for name, value in (
            ("max_sweeps", max_sweeps),
            ("noise", noise),
            ("orbital_order", orbital_order),
            ("chkp", chkp),
            ("extrapolate", extrapolate),
        )
        if value is not None
    }
    mc.fcisolver = DMRGCI(
        mf.mol, max_bond_dims=(maxM,), energy_tol=tol, spin=spin, execution=execution, **solver
    )
    mc.callback = mc.fcisolver.restart_scheduler_()
    return mc


__all__ = ["DMRGCI", "DMRGState", "DMRGSCF"]

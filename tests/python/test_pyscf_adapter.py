# ruff: noqa: E501, E701, E702, I001
from __future__ import annotations
import gc
import io
import inspect
import mmap
import os
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import vibemaquis as vm
import vibemaquis.pyscf as adapter
from vibemaquis.pyscf import DMRGCI


def _integrals(layout: str = "fourfold", order: str = "C") -> tuple[np.ndarray, np.ndarray]:
    h1 = np.array([[-1.0, 0.0], [0.0, -0.45]], order=order)
    pair = np.array([[0.7, 0.12, 0.08], [0.12, 0.55, 0.04], [0.08, 0.04, 0.6]])
    if layout == "fourfold":
        return h1, pair
    if layout == "eightfold":
        return h1, pair[np.tril_indices(3)]
    full = np.empty((2, 2, 2, 2))
    for i, j, k, ell in np.ndindex(full.shape):
        p, q = (
            max(i, j) * (max(i, j) + 1) // 2 + min(i, j),
            max(k, ell) * (max(k, ell) + 1) // 2 + min(k, ell),
        )
        full[i, j, k, ell] = pair[p, q]
    return h1, full


_OPTION_NAMES = (
    "sector",
    "orbital_order",
    "max_bond_dims",
    "min_bond_dims",
    "max_sweeps",
    "energy_tol",
    "discarded_weight_cutoff",
    "davidson_max_iterations",
    "davidson_tol",
    "nroots",
    "excited_method",
    "weights",
    "restart",
    "chkp",
)


def _controls(call: dict[str, object]) -> dict[str, object]:
    """One bridge call's arguments, with its DMRGOpts unpacked for comparison."""
    opts = call["opts"]
    assert isinstance(opts, vm.DMRGOpts)
    unpacked = {name: getattr(opts, name) for name in _OPTION_NAMES}
    unpacked["sector"] = opts.sector.spin_twice
    execution = opts.execution
    unpacked["execution"] = (execution.backend, execution.gpu_devices, execution.cpu_threads)
    return {key: value for key, value in call.items() if key != "opts"} | unpacked


def _solver(**kwargs: object) -> DMRGCI:
    controls: dict[str, object] = {
        "max_bond_dims": (4,),
        "max_sweeps": 4,
        "noise": (),
        "stability_check": False,
        "energy_tol": 1e-8,
    }
    return DMRGCI(**(controls | kwargs))


class Exporter:
    def __init__(self, value: np.ndarray) -> None:
        self.value, self.releases = value, 0

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self.value)

    def __release_buffer__(self, view: memoryview) -> None:
        self.releases += 1


def test_direct_integral_entry_accepts_scalar_and_one_dimensional_buffer_protocols() -> None:
    h1, eri = _integrals()
    controls = {
        "norb": np.int64(2),
        "nelec": np.int32(2),
        "ms2": np.int16(0),
        "ecore": np.float32(0.0),
        "orbsym": memoryview(np.array([1, 1], dtype=np.int32)),
        "group_name": "c1",
        "opts": vm.DMRGOpts(
            sector=vm.SU2Sector(np.int16(0)),
            max_bond_dims=memoryview(np.array([4], dtype=np.int32)),
            execution=vm.Execution(cpu_threads=np.int8(1)),
            max_sweeps=np.int8(4),
            noise=(),
            stability_check=False,
            energy_tol=np.float32(1e-6),
            discarded_weight_cutoff=np.float32(0.0),
            davidson_max_iterations=np.int16(96),
            davidson_tol=np.float64(1e-12),
        ),
    }
    result, error = adapter._core._run_integrals(h1, eri, **controls)
    assert error is None
    assert result.status == vm.Status.CONVERGED
    for key, value, error in (
        ("norb", True, TypeError),
        ("ecore", 1j, TypeError),
        ("norb", 0, ValueError),
        ("nelec", 1 << 63, ValueError),
        ("ms2", 1 << 31, ValueError),
        ("orbsym", (1 << 31, 1), ValueError),
        ("group_name", None, TypeError),
        ("verbosity", None, TypeError),
        ("orbsym", np.ones((1, 2), dtype=np.int32), ValueError),
        ("opts", None, TypeError),
    ):
        with pytest.raises(error) as caught:
            adapter._core._run_integrals(h1, eri, **(controls | {key: value}))


def test_one_orbital_exact_sectors_use_prepared_sessions() -> None:
    h1 = np.array([[-1.25]])
    eri = np.array([[[[0.70]]]])
    for nelec in ((0, 0), (1, 0), (1, 1)):
        electrons = sum(nelec)
        solver = _solver(spin=nelec[0] - nelec[1])
        energy, state = solver.kernel(h1, eri, 1, nelec, ecore=0.40)
        expected = 0.40 - 1.25 * electrons + (0.70 if electrons == 2 else 0.0)
        assert energy == pytest.approx(expected, abs=2e-12)
        assert solver.result.status == vm.Status.CONVERGED
        assert solver.result.roots[0].updates == ()
        assert solver.result.roots[0].sweeps == ()
        assert solver.result.roots[0].physical_h_napplies == 0
        one, two = solver.make_rdm12(state, 1, nelec)
        assert one.reshape(-1)[0] == pytest.approx(electrons)
        assert two.reshape(-1)[0] == pytest.approx(electrons * (electrons - 1))


def test_numpy_is_required_while_pyscf_import_stays_lazy() -> None:
    script = """import importlib.abc,sys
class B(importlib.abc.MetaPathFinder):
 def find_spec(self,n,path=None,target=None):
  if n.startswith('pyscf'): raise AssertionError(n)
sys.meta_path.insert(0,B());import vibemaquis,vibemaquis.pyscf
assert 'numpy' in sys.modules and 'pyscf' not in sys.modules"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-c", script], cwd="/tmp", check=True, env=env)


def test_extrapolate_reaches_the_core_and_reports_the_extrapolated_energy() -> None:
    assert DMRGCI().extrapolate is None and DMRGCI().extrapolated_energy is None
    assert DMRGCI(extrapolate=(8, 4)).extrapolate == (8, 4)
    with pytest.raises(ValueError, match="extrapolate"):
        DMRGCI(extrapolate="yes")
    # Two orbitals at bond dimension four are exact: nothing is discarded, so E0 is the energy.
    solver = _solver(extrapolate="auto")
    energy, _ = solver.kernel(*_integrals(), 2, (1, 1))
    extrapolation = solver.result.roots[0].extrapolation
    assert extrapolation is not None and extrapolation.automatic and extrapolation.skipped
    assert solver.extrapolated_energy == energy
    with pytest.raises(vm.ValidationFailedError, match="valid only for one root"):
        _solver(extrapolate="auto").kernel(*_integrals(), 2, (1, 1), nroots=2)


def test_unresolved_extrapolation_leaves_energy_none(monkeypatch: pytest.MonkeyPatch) -> None:
    result = SimpleNamespace(
        status=vm.Status.CONVERGED,
        input=SimpleNamespace(orbital_order=(0, 1)),
        warnings=[],
        roots=[
            SimpleNamespace(
                energy=-1.0,
                wf=SimpleNamespace(valid=True),
                extrapolation=SimpleNamespace(energy=None),
            )
        ],
    )
    monkeypatch.setattr(adapter._core, "_run_integrals", lambda *args, **kwargs: (result, None))
    solver = _solver(extrapolate="auto")
    solver.extrapolated_energy = -2.0
    energy, _ = solver.kernel(*_integrals(), 2, (1, 1))
    assert energy == -1.0 and solver.extrapolated_energy is None


def test_constructor_controls_reset_logger_and_dump_flags() -> None:
    assert list(inspect.signature(DMRGCI).parameters) == [
        "mol",
        "max_bond_dims",
        "min_bond_dims",
        "warmup_roots",
        "warmup_sweeps",
        "warmup_bond_dim",
        "max_sweeps",
        "approx_max_sweeps",
        "restart_max_sweeps",
        "dmrg_switch_tol",
        "energy_tol",
        "discarded_weight_cutoff",
        "davidson_max_iterations",
        "davidson_tol",
        "noise",
        "stability_check",
        "orbital_order",
        "fiedler_bond_dim",
        "init_method",
        "init_chkp",
        "init_chkp_root",
        "init_occ",
        "init_ci_deas_excitation_level",
        "execution",
        "excited_method",
        "nroots",
        "weights",
        "spin",
        "wfnsym",
        "groupname",
        "restart",
        "chkp",
        "extrapolate",
    ]
    defaults = DMRGCI()
    assert {n for n, v in DMRGCI.__dict__.items() if callable(v) and not n.startswith("_")} == {
        "reset",
        "dump_flags",
        "kernel",
        "approx_kernel",
        "restart_scheduler_",
        "make_rdm1s",
        "make_rdm1",
        "make_rdm12",
        "make_rdm123",
        "spin_square",
        "trans_rdm1",
        "trans_rdm12",
        "trans_rdm123",
    }
    assert defaults.max_bond_dims == vm.DMRGOpts().max_bond_dims
    assert defaults.discarded_weight_cutoff == vm.DMRGOpts().discarded_weight_cutoff
    assert defaults.execution.cpu_threads == vm.DMRGOpts().execution.cpu_threads
    assert (defaults.warmup_roots, defaults.warmup_sweeps, defaults.warmup_bond_dim) == (1, 4, None)
    assert defaults.davidson_max_iterations == 1000 and defaults.davidson_tol == 1e-5
    assert defaults.max_sweeps == 1000 and defaults.energy_tol == 1e-8
    assert defaults.approx_max_sweeps == 6 and defaults.restart_max_sweeps == 8
    assert defaults.dmrg_switch_tol == 1e-3
    assert defaults._restart is False
    assert defaults.execution.backend == vm.Backend.CPU
    assert (
        defaults.excited_method == vm.MultiRootMethod.STATE_AVG and defaults.orbital_order is None
    )
    assert defaults.nroots == 1 and not defaults.converged
    assert defaults.result is None and not hasattr(defaults, "last_copy_telemetry")
    for retired in (
        "maxM",
        "bond_dimensions",
        "maxIter",
        "tol",
        "min_sweeps",
        "truncation_cutoff",
        "max_iterations",
        "eigensolver_tolerance",
        "seed",
        "rayleigh_consistency_tolerance",
    ):
        assert not hasattr(defaults, retired)
    assert "reorder" not in inspect.signature(DMRGCI.make_rdm12).parameters
    assert "reorder" not in inspect.signature(DMRGCI.make_rdm123).parameters

    class Stream:
        def __init__(self) -> None:
            self.text = ""

        def write(self, text: str) -> None:
            self.text += text

    mol = SimpleNamespace(stdout=Stream(), verbose=4, max_memory=256.0, spin=0, groupname="C1")
    solver = DMRGCI(mol, max_bond_dims=(8,), max_sweeps=3, noise=(), stability_check=False)
    assert solver.max_bond_dims == (8,) and solver.stdout is mol.stdout
    assert (solver.verbose, solver.max_memory, solver.spin, solver.groupname) == (4, 256.0, 0, "c1")
    assert solver.dump_flags() is solver and "max_bond_dims = (8,)" in mol.stdout.text
    assert "cpu_threads = one per core" in mol.stdout.text
    assert "extrapolate = off" in mol.stdout.text
    assert "chkp = none" in mol.stdout.text and "restart = none" in mol.stdout.text
    replacement = SimpleNamespace(
        stdout=Stream(), verbose=2, max_memory=128, spin=2, groupname="D2h"
    )
    solver.result = object()
    assert solver.reset(replacement) is solver and (
        solver.groupname,
        solver.spin,
        solver.result,
    ) == ("d2h", 2, None)
    retained = solver.mol
    solver.reset()
    assert solver.mol is retained
    for bad in (True, 1.0, 0, -1):
        with pytest.raises((TypeError, ValueError)):
            DMRGCI(max_bond_dims=bad)
    for kwargs, error, match in [
        ({"max_bond_dims": np.array([4], dtype=np.int64)}, None, ""),
        ({"execution": 1}, TypeError, "Execution"),
        ({"energy_tol": float("nan")}, ValueError, "finite"),
        ({"discarded_weight_cutoff": 2.0}, ValueError, "exceed"),
    ]:
        if error is None:
            assert DMRGCI(**kwargs).max_bond_dims == (4,)
        else:
            with pytest.raises(error, match=match):
                DMRGCI(**kwargs)
    assert (indexed := DMRGCI(wfnsym=np.int64(0)).wfnsym) == 0 and type(indexed) is int
    assert DMRGCI(max_bond_dims=(np.int64(4),), energy_tol=np.float32(1e-8)).max_bond_dims == (4,)
    bad_mol = SimpleNamespace(stdout=object(), verbose=0, max_memory=1, spin=0, groupname="C1")
    with pytest.raises(TypeError, match="mol.stdout"):
        DMRGCI(bad_mol)
    bad_mol.stdout, bad_mol.verbose = None, True
    with pytest.raises(TypeError):
        DMRGCI(bad_mol)


def test_logger_protocol_and_kernel_rejections_happen_before_ingestion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    success = SimpleNamespace(
        restart=None,
        status=vm.Status.CONVERGED,
        input=SimpleNamespace(orbital_order=(0, 1)),
        warnings=[],
        wall_seconds=0.0,
        roots=[
            SimpleNamespace(
                energy=-1.0,
                wf=SimpleNamespace(valid=True),
                extrapolation=None,
                sweeps=(),
                updates=(),
            )
        ],
    )

    def capture(*args: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return success, None

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    solver, (h1, eri) = _solver(), _integrals()
    logger = SimpleNamespace(verbose=3, stdout=SimpleNamespace(write=lambda text: None))
    for verbose in (None, 3, logger):
        solver.kernel(h1, eri, 2, (1, 1), verbose=verbose)
    solver.kernel(h1, eri, 2, (1, 1), max_memory=None)
    solver.kernel(h1, eri, 2, (1, 1), max_memory=0.25)
    assert solver.converged and solver.result is success
    assert len(calls) == 5 and all(_controls(call) == _controls(calls[0]) for call in calls[1:])
    assert _controls(calls[0])["execution"] == (vm.Backend.CPU, (), 0)
    assert [call["opts"].execution.max_memory for call in calls[:4]] == [4000] * 4
    from pyscf import lib

    # A kernel max_memory is what PySCF has left: the process's current use is added back.
    assert calls[4]["opts"].execution.max_memory >= int(0.9 * lib.current_memory()[0])
    assert "davidson_workspace_bytes" not in _controls(calls[0])
    reached = len(calls)
    for value in (
        object(),
        SimpleNamespace(verbose=1),
        SimpleNamespace(verbose=True, stdout=logger.stdout),
        SimpleNamespace(verbose=1, stdout=SimpleNamespace(write=1)),
    ):
        with pytest.raises(TypeError):
            solver.kernel(h1, eri, 2, (1, 1), verbose=value)
    for value in (True, object(), -1.0, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            solver.kernel(h1, eri, 2, (1, 1), max_memory=value)
    with pytest.raises(NotImplementedError):
        solver.kernel(h1, eri, 2, (1, 1), max_cycle=None)
    with pytest.raises(TypeError, match="not bool"):
        solver.kernel(h1, eri, 2, (1, 1), nroots=True)
    for kwargs in ({"weights": None}, {"root": 0}):
        with pytest.raises(TypeError, match="unexpected"):
            solver.kernel(h1, eri, 2, (1, 1), **kwargs)
    for restart in (0, 1, "no"):
        with pytest.raises(TypeError):
            solver.kernel(h1, eri, 2, (1, 1), fciRestart=restart)
    with pytest.raises(TypeError, match="unexpected"):
        solver.kernel(h1, eri, 2, (1, 1), mystery=1)
    assert len(calls) == reached
    # A call that raised leaves no earlier success standing.
    assert not solver.converged and solver.result is None


def test_kernel_refuses_foreign_ci0_and_starts_stale_states_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver, calls = _solver(), []
    stale = adapter.DMRGState(solver._owner, SimpleNamespace(valid=True), 2, (1, 1), 0)

    def capture(*args: object, **kwargs: object) -> object:
        calls.append(kwargs["opts"].restart)
        raise RuntimeError("stop after ingestion")

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    with pytest.raises(NotImplementedError, match="other CI vectors cannot start a DMRG run"):
        solver.kernel(*_integrals(), 2, (1, 1), ci0=object())
    assert not calls
    # No earlier solve to restart from: a fresh start. State-averaged two-step CASSCF passes one
    # sentinel per root.
    for ci0 in (stale, True, False, [True, True]):
        with pytest.raises(RuntimeError, match="stop after ingestion"):
            solver.kernel(*_integrals(), 2, (1, 1), ci0=ci0)
    assert calls == [None, None, None, None]


def test_nroots_keyword_precedence_and_multi_root_token_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wavefunctions = [SimpleNamespace(valid=True), SimpleNamespace(valid=True)]
    multi_root = SimpleNamespace(
        restart=None,
        status=vm.Status.CONVERGED,
        input=SimpleNamespace(orbital_order=(0, 1)),
        warnings=[],
        roots=[
            SimpleNamespace(energy=-1.5, wf=wavefunctions[0]),
            SimpleNamespace(energy=-0.75, wf=wavefunctions[1]),
        ],
    )
    captured: dict[str, object] = {}

    def succeed(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return (multi_root, None)

    monkeypatch.setattr(adapter._core, "_run_integrals", succeed)
    solver = _solver()
    solver.nroots = 3
    energies, tokens = solver.kernel(*_integrals(), 2, (1, 1), nroots=np.int64(2))
    assert captured["opts"].nroots == 2
    assert isinstance(energies, np.ndarray) and energies.dtype == np.float64
    assert energies.tolist() == [-1.5, -0.75]
    assert [token.wf for token in tokens] == wavefunctions
    assert tokens[0]._cache is not tokens[1]._cache and solver.result is multi_root


def test_solver_controls_reach_the_core_as_one_dmrg_opts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[vm.DMRGOpts] = []

    def capture(*args: object, **kwargs: object) -> object:
        opts = kwargs["opts"]
        captured.append(opts)
        roots = [
            SimpleNamespace(energy=-1.0 - root, wf=SimpleNamespace(valid=True), extrapolation=None)
            for root in range(opts.nroots)
        ]
        return (
            SimpleNamespace(
                restart=None,
                status=vm.Status.CONVERGED,
                input=SimpleNamespace(orbital_order=opts.orbital_order or (0, 1)),
                warnings=[],
                roots=roots,
            ),
            None,
        )

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    averaged = _solver(
        orbital_order=(1, 0),
        init_method="occ",
        init_occ=(1.8, 0.2),
        execution=vm.Execution(cpu_threads=2, gpu_devices=(0,)),
        excited_method=vm.MultiRootMethod.STATE_AVG,
        weights=(1, 3),
    )
    averaged.kernel(*_integrals(), 2, (1, 1), nroots=2)
    opts = captured[-1]
    assert opts.sector.spin_twice == 0 and opts.nroots == 2
    assert opts.orbital_order == (1, 0) and opts.max_bond_dims == (4,)
    assert opts.init_method == "occ"
    assert opts.init_occ == (1.8, 0.2)
    assert opts.execution.cpu_threads == 2 and opts.execution.backend == vm.Backend.CPU
    assert opts.execution.gpu_devices == (0,)
    assert opts.excited_method == vm.MultiRootMethod.STATE_AVG and opts.weights == (1.0, 3.0)
    # Weights need one root each; sequential roots are averaged by PySCF, not the core.
    with pytest.raises(ValueError, match="2 entries but the solve has 1 root"):
        averaged.kernel(*_integrals(), 2, (1, 1))
    assert _solver(nroots=2, weights=(1, 3)).nroots == 2
    sequential = _solver(excited_method=vm.MultiRootMethod.SEQUENTIAL, weights=(1, 3))
    sequential.kernel(*_integrals(), 2, (1, 1), nroots=2)
    assert (
        captured[-1].excited_method == vm.MultiRootMethod.SEQUENTIAL and captured[-1].weights == ()
    )
    assert _solver().execution.gpu_devices == () and _solver().weights is None
    for name, value in (
        ("execution", "cpu"),  # an Execution, not its backend
        ("excited_method", "STATE_AVG"),
        ("weights", "13"),
    ):
        with pytest.raises((TypeError, ValueError)):
            _solver(**{name: value})


def test_toml_names_numpy_reals_and_exact_spin_square() -> None:
    assert vm.Execution(backend="cpu").backend == vm.Backend.CPU
    assert vm.DMRGOpts(excited_method="sequential").excited_method == (
        vm.MultiRootMethod.SEQUENTIAL
    )
    with pytest.raises(ValueError, match="cpu"):
        vm.Execution(backend="CUDA")
    with pytest.raises(TypeError):
        vm.Execution(gpu_devices=(True,))
    solver = _solver(execution=vm.Execution(backend="cpu"), excited_method="state_avg")
    assert solver.execution.backend == vm.Backend.CPU
    _, token = solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.spin_square(token, 2, (1, 1)) == (0.0, 1.0)
    rdm3, f4 = vm.rdm3_fock(token.wf, np.zeros(2))  # NumPy arrays are real sequences
    assert rdm3.norbitals == f4.norbitals == 2
    with pytest.raises(TypeError, match="fock_diagonal"):
        vm.rdm3_fock(token.wf, "ab")


def test_state_averaged_kernel_optimizes_roots_under_core_weights() -> None:
    solver = _solver(max_sweeps=4, excited_method=vm.MultiRootMethod.STATE_AVG, weights=(1.0, 3.0))
    energies, tokens = solver.kernel(*_integrals(), 2, (1, 1), nroots=2)
    assert solver.result.excited_method == vm.MultiRootMethod.STATE_AVG
    assert solver.result.weights == pytest.approx((0.25, 0.75))
    assert len(tokens) == 2 and tokens[0].wf is not tokens[1].wf
    # Two orbitals at bond dimension four span the complete space, so both methods agree.
    sequential = _solver(max_sweeps=4, excited_method=vm.MultiRootMethod.SEQUENTIAL)
    sequential_energies, _ = sequential.kernel(*_integrals(), 2, (1, 1), nroots=2)
    assert sequential.result.excited_method == vm.MultiRootMethod.SEQUENTIAL
    assert np.max(np.abs(energies - sequential_energies)) < 1e-8


def test_prepared_multi_root_rdms_and_chkp_restart_parity(tmp_path: Path) -> None:
    h1, eri = _integrals()
    solver = _solver(max_sweeps=4)
    energies, tokens = solver.kernel(h1, eri, 2, (1, 1), nroots=2)
    assert energies.dtype == np.float64 and np.all(np.diff(energies) >= -1e-9)
    assert len(tokens) == 2 and tokens[0].wf is not tokens[1].wf
    rdms = [solver.make_rdm12(token, 2, (1, 1)) for token in tokens]
    assert all(np.trace(dm1) == pytest.approx(2.0, abs=1e-10) for dm1, _ in rdms)
    assert all(token._cache.keys() == {"rdm12"} for token in tokens)

    path = tmp_path / "prepared.h5"
    uninterrupted = _solver(max_sweeps=4, chkp=path)
    energy, token = uninterrupted.kernel(h1, eri, 2, (1, 1))
    assert path.is_file()
    restarted = _solver(max_sweeps=4, restart=path, chkp=path)
    restart_energy, restart_token = restarted.kernel(h1, eri, 2, (1, 1))
    assert restart_energy == pytest.approx(energy, abs=1e-12)
    for actual, expected in zip(
        restarted.make_rdm12(restart_token, 2, (1, 1)),
        uninterrupted.make_rdm12(token, 2, (1, 1)),
        strict=True,
    ):
        assert np.max(np.abs(actual - expected)) < 1e-12
    with pytest.raises(vm.ValidationFailedError, match="checkpoint identity is incompatible"):
        _solver(max_sweeps=4, restart=path).kernel(h1, eri, 2, (1, 1), nroots=2)
    # A multi-root checkpoint restarts the same root set.
    roots_path = tmp_path / "roots.h5"
    roots_energies, _ = _solver(max_sweeps=4, chkp=roots_path).kernel(h1, eri, 2, (1, 1), nroots=2)
    assert roots_path.is_file()
    restarted_energies, _ = _solver(max_sweeps=4, restart=roots_path).kernel(
        h1, eri, 2, (1, 1), nroots=2
    )
    assert np.max(np.abs(restarted_energies - roots_energies)) < 1e-12


def test_electron_spin_and_all_finite_group_mappings() -> None:
    pytest.importorskip("pyscf")
    expected = {
        "C1": ((1,), ("A",)),
        "Ci": ((1, 2), ("Ag", "Au")),
        "C2": ((1, 2), ("A", "B")),
        "Cs": ((1, 2), ("A'", 'A"')),
        "D2": ((1, 4, 3, 2), ("A", "B1", "B2", "B3")),
        "C2v": ((1, 4, 2, 3), ("A1", "A2", "B1", "B2")),
        "C2h": ((1, 4, 2, 3), ("Ag", "Bg", "Au", "Bu")),
        "D2h": ((1, 4, 6, 7, 8, 5, 3, 2), ("Ag", "B1g", "B2g", "B3g", "Au", "B1u", "B2u", "B3u")),
    }
    for group, (mapping, names) in expected.items():
        assert adapter._irreps(group.lower()) == (mapping, names)
        solver = _solver(groupname=group)
        solver.orbsym = np.arange(len(mapping), dtype=np.int64)
        for target, name in enumerate(names):
            assert solver._symmetry(len(mapping), None, name) == (
                group.lower(),
                list(mapping),
                mapping[target],
            )
            assert solver._symmetry(len(mapping), None, np.int64(target))[2] == mapping[target]
    assert _solver(groupname="D2h")._symmetry(1, [np.int64(6)], "B2u") == ("d2h", [3], 3)
    for group in ("Dooh", "Coov", "SO3", "C3v", "unknown"):
        with pytest.raises(NotImplementedError):
            _solver(groupname=group)
    assert _solver(spin=0)._electrons(2, 2) == (1, 1, 0, 0)
    assert _solver()._electrons(2, (0, 1)) == (0, 1, -1, 1)
    singlet = SimpleNamespace(spin=0, groupname=None)  # a molecule's spin only defaults the pair
    assert _solver(mol=singlet)._electrons(4, (3, 1)) == (3, 1, 2, 2)
    assert _solver(mol=singlet)._electrons(4, 4) == (2, 2, 0, 0)
    for action, match in (
        (lambda: _solver(spin=1)._electrons(2, 2), "parity"),
        (lambda: _solver()._electrons(2, (3, 0)), "active space"),
        (lambda: _solver(groupname="D2h")._symmetry(2, None, None), "orbsym"),
        (lambda: _solver(groupname="C2")._symmetry(2, (0, 2), None), "received.*expected"),
    ):
        with pytest.raises(ValueError, match=match):
            action()


def test_all_integral_layouts_copy_fallback_immutability_and_energy() -> None:
    outcomes = []
    for layout in ("full", "fourfold", "eightfold"):
        for order in ("C", "F"):
            h1, eri = _integrals(layout, order)
            if order == "F" and eri.ndim > 1:
                eri = np.asfortranarray(eri)
            before = h1.copy(order="K"), eri.copy(order="K")
            energy, token = _solver().kernel(h1, eri, 2, (1, 1), ecore=0.31)
            assert token.wf.valid
            assert np.array_equal(h1, before[0]) and np.array_equal(eri, before[1])
            outcomes.append(energy)
    assert np.ptp(outcomes) < 1e-12

    h1, eri = _integrals()
    for dtype in (np.float16, np.float32, np.int16, ">f8"):
        converted_h1, converted_eri = h1.astype(dtype), eri.astype(dtype)
        before = converted_h1.copy(), converted_eri.copy()
        _, token = _solver().kernel(converted_h1, converted_eri, 2, (1, 1))
        assert token.wf.valid and np.array_equal(converted_h1, before[0])
        assert np.array_equal(converted_eri, before[1])

    unaligned = np.frombuffer(bytearray(33), dtype=np.float64, count=4, offset=1).reshape(2, 2)
    unaligned[:] = h1
    padded = np.zeros((2, 4), dtype=np.float32)[:, ::2]
    padded[:] = h1
    for safe in (unaligned, h1[::-1, ::-1], padded):
        assert _solver().kernel(safe, eri, 2, (1, 1))[1].wf.valid

    no_core = _solver().kernel(*_integrals(), 2, (1, 1))[0]
    with_core = _solver().kernel(*_integrals(), 2, (1, 1), ecore=0.31)[0]
    assert with_core - no_core == pytest.approx(0.31, abs=1e-12)


def test_buffers_reject_inappropriate_overlap_nonfinite_and_report_context() -> None:
    solver, (h1, eri) = _solver(), _integrals()
    for source, other, first in [(h1, eri, True), (eri, h1, False)]:
        for bad in (source.astype(np.bool_), source.astype(np.complex128), source.astype(object)):
            args = (bad, other) if first else (other, bad)
            with pytest.raises(TypeError, match="bool, complex, object"):
                solver.kernel(*args, 2, (1, 1))
    overlap = np.lib.stride_tricks.as_strided(h1[:1, :1], shape=(2, 2), strides=(0, 0))
    with pytest.raises(ValueError, match="overlap"):
        solver.kernel(overlap, eri, 2, (1, 1))
    for bad, expected in (
        (np.zeros((2, 3)), "h1e shape received"),
        (np.zeros((4,)), "ERI shape received"),
    ):
        with pytest.raises(ValueError, match=expected):
            solver.kernel(bad, eri, 2, (1, 1)) if bad.ndim == 2 else solver.kernel(
                h1, bad, 2, (1, 1)
            )
    nonfinite = h1.copy()
    nonfinite[0, 0] = np.inf
    with pytest.raises(ValueError, match="direct integral input contains a nonfinite"):
        solver.kernel(nonfinite, eri, 2, (1, 1))
    with pytest.raises(ValueError, match="nonfinite.*flat index 0"):
        solver.kernel(nonfinite.astype(np.float32), eri, 2, (1, 1))
    asymmetric = h1.copy()
    asymmetric[0, 1] = 1e-4
    for values in (asymmetric, asymmetric.astype(np.float32)):
        with pytest.raises(ValueError, match=r"first mate \(0,1\)=.*expected \(1,0\)="):
            solver.kernel(values, eri, 2, (1, 1))
    d2 = _solver(groupname="C2", wfnsym="A")
    d2.orbsym = np.array([0, 1])
    forbidden = h1.copy()
    forbidden[0, 1] = forbidden[1, 0] = 1e-4
    with pytest.raises(vm.ValidationFailedError, match=r"orbitals \(0,1\).*orbital irreps=\(1,2\)"):
        d2.kernel(forbidden, eri, 2, (1, 1))


def test_allocation_validation_does_not_retry_with_owned_copy() -> None:
    norb = 40_000
    size = norb * norb * 8
    with tempfile.TemporaryFile() as backing:
        backing.truncate(size)
        with mmap.mmap(backing.fileno(), size, access=mmap.ACCESS_READ) as mapped:
            h1 = np.ndarray((norb, norb), dtype=np.float64, buffer=mapped)
            solver = _solver()
            solver.orbsym = np.zeros(norb, dtype=np.int8)
            with pytest.raises(
                ValueError, match="two-body integral owner exceeds container capacity"
            ):
                solver.kernel(h1, np.zeros(1), norb, (1, 1))
            del h1


def test_pep3118_malformed_indirect_and_failure_releases() -> None:
    tb = pytest.importorskip("_testbuffer", reason="CPython test buffer exporter unavailable")
    h1, eri = _integrals()
    base = tb.ndarray([0.0] * 4, shape=(2, 2), format="d")
    malformed = [
        *(
            tb.ndarray(([()] if fmt == "8x" else [0]) * 4, shape=(2, 2), format=fmt)
            for fmt in ("8x", "1d")
        ),
        *(tb.ndarray(base, getbuf=x) for x in (0, 8, 24)),
        tb.ndarray([0.0] * 4, shape=(2, 2), format="d", flags=tb.ND_PIL),
    ]
    for value in malformed:
        solver = _solver()
        with pytest.raises(TypeError):
            solver.kernel(value, eri, 2, (1, 1))
        assert solver.result is None
    if sys.version_info < (3, 12):
        return
    first = Exporter(h1)
    with pytest.raises(TypeError):
        _solver().kernel(first, object(), 2, (1, 1))
    bad_format = Exporter(h1.astype(np.float32))
    assert _solver().kernel(bad_format, eri, 2, (1, 1))[1].wf.valid
    asymmetric = h1.copy()
    asymmetric[0, 1] = 1e-3
    bad_h1, retained_eri = Exporter(asymmetric), Exporter(eri)
    with pytest.raises(ValueError, match="symmetry"):
        _solver().kernel(bad_h1, retained_eri, 2, (1, 1))
    assert first.releases == bad_format.releases == bad_h1.releases == retained_eri.releases == 1


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="Python-level buffer exporters require Python 3.12 or newer",
)
def test_inputs_not_retained_solver_releases_gil_and_rdm_output_owns_lifetime() -> None:
    h1, eri = _integrals()
    released = threading.Event()
    count = 0

    class SignalExporter(Exporter):
        def __release_buffer__(self, view: memoryview) -> None:
            nonlocal count
            super().__release_buffer__(view)
            count += 1
            if count == 2:
                released.set()

    he, ee = SignalExporter(h1), SignalExporter(eri)
    refs = weakref.ref(he), weakref.ref(ee)
    ready, begin, stop = threading.Event(), threading.Event(), threading.Event()
    advances = after = 0

    def heartbeat() -> None:
        nonlocal advances, after
        ready.set()
        begin.wait()
        while not stop.is_set():
            advances += 1
            after += released.is_set()

    thread = threading.Thread(target=heartbeat)
    thread.start()
    assert ready.wait(2)
    previous_interval = sys.getswitchinterval()
    try:
        # Ordinary interpreter time-slicing cannot satisfy this assertion.
        sys.setswitchinterval(1.0)
        before = advances
        begin.set()
        solver = _solver(max_sweeps=4)
        deadline = time.monotonic() + 0.5
        while advances == before and time.monotonic() < deadline:
            _, state = solver.kernel(he, ee, 2, (1, 1))
        progressed = advances - before
    finally:
        sys.setswitchinterval(previous_interval)
        stop.set()
        thread.join(2)
    assert released.is_set() and progressed > 0 and after > 0
    del he, ee, h1, eri
    gc.collect()
    assert refs[0]() is refs[1]() is None
    dm1, dm2 = solver.make_rdm12(state, 2, (1, 1))
    cached = state._cache["rdm12"]
    assert dm1.shape == (2, 2) and dm1.strides == (16, 8) and not dm1.flags.writeable
    assert dm2.shape == (2, 2, 2, 2) and dm2.strides == (64, 32, 16, 8) and not dm2.flags.writeable
    for array, tensor in ((dm1, cached[0]), (dm2, cached[1])):
        view = np.asarray(memoryview(tensor))
        assert np.shares_memory(array, view)
        assert array.__array_interface__["data"][0] == view.__array_interface__["data"][0]
    copies = dm1.copy(), dm2.copy()
    del cached, view, tensor, state, solver
    gc.collect()
    assert np.array_equal(dm1, copies[0]) and np.array_equal(dm2, copies[1])
    with pytest.raises(ValueError):
        dm1[0, 0] = 0


def test_cold_tokens_old_state_cross_solver_signed_nelec_and_rdm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver, (h1, eri) = _solver(), _integrals()
    _, first = solver.kernel(h1, eri, 2, (1, 1))
    one, two, measured = np.arange(4.0).reshape(2, 2), np.arange(16.0).reshape(2, 2, 2, 2), []
    second_one, second_two = one + 100, two + 100

    def sentinel_rdm1(wf: object, execution: object = None) -> object:
        measured.append((wf, "rdm1"))
        return one if wf is first.wf else second_one

    def sentinel_rdm12(wf: object, execution: object = None) -> tuple[object, object]:
        measured.append((wf, "rdm12"))
        if wf is first.wf:
            return one, two
        assert wf is second.wf
        return second_one, second_two

    monkeypatch.setattr(adapter, "rdm1", sentinel_rdm1)
    monkeypatch.setattr(adapter, "rdm12", sentinel_rdm12)
    changed = h1.copy()
    changed[0, 0] -= 0.1
    _, second = solver.kernel(changed, eri, 2, (1, 1))
    assert solver.make_rdm1(first, 2, (1, 1)) is one
    old, latest = solver.make_rdm12(first, 2, (1, 1)), solver.make_rdm12(second, 2, (1, 1))
    assert old == (one, two) and latest == (second_one, second_two)
    assert measured == [
        (first.wf, "rdm1"),
        (first.wf, "rdm12"),
        (second.wf, "rdm12"),
    ]
    assert solver.make_rdm1(first, 2, (1, 1)) is one
    assert solver.make_rdm12(first, 2, (1, 1))[0] is one
    assert solver.make_rdm1(second, 2, (1, 1)) is second_one and len(measured) == 3
    for action, error, match in [
        (lambda: _solver().make_rdm1(first, 2, (1, 1)), ValueError, "received.*expected"),
        (lambda: solver.make_rdm1(first, 2, 0), ValueError, "metadata"),
        (lambda: solver.make_rdm1(object(), 2, (1, 1)), TypeError, "state"),
        (
            lambda: solver.make_rdm12(first, 2, (1, 1), reorder=False),
            TypeError,
            "unexpected.*reorder",
        ),
    ]:
        with pytest.raises(error, match=match):
            action()
    doublet_solver = _solver(spin=1)
    _, doublet = doublet_solver.kernel(h1, eri, 2, (1, 0))
    with pytest.raises(ValueError, match="metadata"):
        doublet_solver.make_rdm1(doublet, 2, (0, 1))
    assert old[0][0, 1] == 1 and old[1][0, 1, 0, 1] == 5


def test_fake_total_energy_token_metadata_and_solver_failure_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver, (h1, eri), captured = _solver(), _integrals(), {}

    def succeed(*args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return (
            SimpleNamespace(
                restart=None,
                status=vm.Status.CONVERGED,
                input=SimpleNamespace(orbital_order=(0, 1)),
                warnings=[],
                roots=[
                    SimpleNamespace(
                        energy=-7.25, wf=SimpleNamespace(valid=True), extrapolation=None
                    )
                ],
            ),
            None,
        )

    monkeypatch.setattr(adapter._core, "_run_integrals", succeed)
    energy, state = solver.kernel(h1, eri, 2, (1, 1), ecore=4.0, tol=1e-4, ci0=False)
    assert energy == -7.25 and captured["ecore"] == 4 and captured["opts"].energy_tol == 1e-4
    assert state.wf.valid and state._nelec == (1, 1)
    assert all(not hasattr(state, name) for name in ("owner", "norb", "nelec", "spin", "identity"))
    assert solver.kernel(h1, eri, 2, (1, 1), ci0=True)[0] == -7.25
    failures = [
        (vm.Status.VALIDATION_FAILED, vm.ValidationFailedError),
        (vm.Status.LOCAL_NONCONVERGENCE, vm.LocalNonconvergenceError),
        (vm.Status.RUNTIME_FAILED, vm.RuntimeFailedError),
        (vm.Status.BUSY, vm.ConcurrentExecutionError),
    ]
    for status, exception in failures:
        solver._restart = True
        generation = solver._solves
        result = SimpleNamespace(restart=None, status=status, message="failed", warnings=[])
        monkeypatch.setattr(
            adapter._core,
            "_run_integrals",
            lambda *args, result=result, **kwargs: (result, None),
        )
        with pytest.raises(exception) as caught:
            solver.kernel(h1, eri, 2, (1, 1))
        assert caught.value.result is result
        assert not solver.converged
        if status == vm.Status.VALIDATION_FAILED:
            assert solver._restart and solver._solves == generation
        else:
            assert not solver._restart and solver._latest is None
            assert solver._solves == generation + 1
    # Stopped at max_sweeps: the last sweep's energy and state come back, with a warning.
    stopped = SimpleNamespace(
        restart=None,
        status=vm.Status.MAX_SWEEPS,
        input=SimpleNamespace(orbital_order=(0, 1)),
        message="sweep convergence was not reached before max_sweeps",
        warnings=[
            vm.RunWarning(
                vm.WarningKind.MAX_SWEEPS,
                "max sweeps reached (with ΔE = n/a); energy is unconverged",
            )
        ],
        roots=[SimpleNamespace(energy=-7.5, wf=SimpleNamespace(valid=True), extrapolation=None)],
    )
    monkeypatch.setattr(adapter._core, "_run_integrals", lambda *args, **kwargs: (stopped, None))
    stream = io.StringIO()
    solver.stdout, solver.verbose = stream, 2
    energy, state = solver.kernel(h1, eri, 2, (1, 1))
    assert energy == -7.5 and state.wf.valid and not solver.converged
    assert "WARN: sweep convergence was not reached before max_sweeps" in stream.getvalue()
    assert "WARN: max sweeps reached (with ΔE = n/a); energy is unconverged" in stream.getvalue()


def test_warmup_controls_reach_direct_options(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = _solver(warmup_roots=3, warmup_sweeps=2, warmup_bond_dim=4)
    captured = []

    def run(*args, **kwargs):
        captured.append(kwargs["opts"])
        raise RuntimeError("warm-up controls captured")

    monkeypatch.setattr(adapter._core, "_run_integrals", run)
    with pytest.raises(RuntimeError, match="warm-up controls captured"):
        solver.kernel(np.zeros((2, 2)), np.zeros((2, 2, 2, 2)), 2, (1, 1))
    assert len(captured) == 1
    assert (captured[0].warmup_roots, captured[0].warmup_sweeps, captured[0].warmup_bond_dim) == (
        3,
        2,
        4,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"init_method": "invalid"},
        {"init_method": "occ"},
        {"init_occ": (1.8, 0.2)},
        {"init_method": "occ", "init_occ": (1.8, 0.2), "restart": "unused.vmchk"},
    ],
)
def test_initialization_controls_are_validated_before_kernel(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DMRGCI(**kwargs)


def test_ci_deas_controls_reach_core(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[vm.DMRGOpts] = []

    def capture(*args: object, **kwargs: object) -> object:
        opts = kwargs["opts"]
        captured.append(opts)
        return (
            SimpleNamespace(
                restart=None,
                status=vm.Status.CONVERGED,
                input=SimpleNamespace(orbital_order=(0, 1)),
                warnings=[],
                roots=[
                    SimpleNamespace(energy=-1.0, wf=SimpleNamespace(valid=True), extrapolation=None)
                ],
            ),
            None,
        )

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    solver = _solver(init_method="ci_deas", init_ci_deas_excitation_level=0)
    solver.kernel(*_integrals(), 2, (1, 1))
    assert captured[0].init_method == "ci_deas"
    assert captured[0].init_ci_deas_excitation_level == 0
    assert DMRGCI(init_method="ci_deas").init_ci_deas_excitation_level == 2
    with pytest.raises(ValueError, match="requires init_method=ci_deas"):
        DMRGCI(init_ci_deas_excitation_level=2)
    with pytest.raises(ValueError, match="fresh single-root"):
        DMRGCI(init_method="ci_deas", warmup_roots=2)


def test_checkpoint_initialization_and_restart_schedule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "start.h5"
    _solver(chkp=checkpoint).kernel(*_integrals(), 2, (1, 1))
    captured: list[vm.DMRGOpts] = []

    def capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs["opts"])
        raise RuntimeError("captured")

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    solver = _solver(init_method="chkp", init_chkp=checkpoint, init_chkp_root=1)
    with pytest.raises(RuntimeError, match="captured"):
        solver.kernel(*_integrals(), 2, (1, 1))
    assert captured[-1].init_chkp == str(checkpoint)
    assert captured[-1].init_chkp_root == 1
    solver = _solver(init_method="occ", init_occ=(1.8, 0.2), warmup_roots=2)
    solver._latest = (
        str(checkpoint),
        "c1",
    )
    with pytest.raises(RuntimeError, match="captured"):
        solver.kernel(*_integrals(), 2, (1, 1), ci0=False, fciRestart=True)
    opts = captured[-1]
    assert opts.init_method == "occ" and opts.checkpoint_start.path == str(checkpoint)
    assert opts.restart is None and opts.init_chkp_root is None
    assert opts.init_occ == (1.8, 0.2) and opts.warmup_roots == 2


@pytest.mark.parametrize("approximate", [False, True])
def test_restart_schedule_and_checkpoint_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, approximate: bool
) -> None:
    checkpoint = tmp_path / "state.h5"
    _solver(chkp=checkpoint).kernel(*_integrals(), 2, (1, 1))
    solver = _solver(
        max_bond_dims=(2, 8),
        min_bond_dims=(1, 2),
        max_sweeps=19,
        approx_max_sweeps=3,
        restart_max_sweeps=5,
        stability_check=True,
        davidson_tol=2e-5,
        noise=(1e-3,),
        energy_tol=1e-8,
        init_method="occ",
        init_occ=(1.8, 0.2),
    )
    import h5py

    for latest, mismatch in (
        ((str(checkpoint), "c1"), False),
        ((str(checkpoint), "c2"), True),
        (None, True),
    ):
        solver._restart, solver._latest = True, latest
        (solver.approx_kernel if approximate else solver.kernel)(
            *_integrals(), 2, (1, 1), ci0=False, tol=1e-3, max_memory=123
        )
        assert (solver.result.restart is None) == mismatch
        assert solver._restart == mismatch
        with h5py.File(solver._latest[0]) as stored:
            identity = stored["identity"]
            assert identity["max_sweeps"][()] == (19 if mismatch else (3 if approximate else 5))
            assert tuple(identity["max_bond_schedule"]) == ((2, 8) if mismatch else (8,))
            assert tuple(identity["min_bond_schedule"]) == ((1, 2) if mismatch else (2,))
            assert identity["stability_check"][()] == mismatch
            assert identity["davidson_tolerance"][()] == 2e-5
            assert identity["energy_tolerance"][()] == (1e-3 if mismatch else 1e-8)


def test_hybrid_warm_starts_only_latest_tokens_and_small_rotations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "state.h5"
    _solver(chkp=checkpoint).kernel(*_integrals(), 2, (1, 1))
    solver = _solver(
        max_bond_dims=(2, 8),
        min_bond_dims=(1, 2),
        max_sweeps=13,
        noise=(1e-3,),
        stability_check=True,
    )
    solver._solves = 2
    latest = adapter.DMRGState(solver._owner, SimpleNamespace(valid=True), 2, (1, 1), 0, 2)
    stale = adapter.DMRGState(solver._owner, latest.wf, 2, (1, 1), 0, 1)
    foreign = adapter.DMRGState(object(), latest.wf, 2, (1, 1), 0, 2)
    captured = []

    def capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs["opts"])
        raise RuntimeError("captured")

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    for ci0, warm in (
        (None, False),
        (False, False),
        (True, True),
        (latest, True),
        ([latest], True),
        ([True, True], True),
        ([True, False], False),
        (stale, False),
        (foreign, False),
    ):
        solver._solves = 2
        solver._latest = (
            str(checkpoint),
            "c1",
        )
        with pytest.raises(RuntimeError, match="captured"):
            solver.kernel(*_integrals(), 2, (1, 1), ci0=ci0)
        opts = captured[-1]
        assert (opts.checkpoint_start is not None) == warm
        assert opts.init_method == "random"
        assert opts.max_sweeps == 13 and opts.max_bond_dims == (2, 8)
        assert opts.min_bond_dims == (1, 2) and opts.noise == (1e-3,) and opts.stability_check
    solver._restart = True
    solver._latest = (
        str(checkpoint),
        "c1",
    )
    with pytest.raises(RuntimeError, match="captured"):
        solver.kernel(*_integrals(), 2, (1, 1), ci0=True, fciRestart=False)
    assert captured[-1].init_method == "random" and captured[-1].max_sweeps == 13


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("mismatch", ["spin", "nelec", "nroots", "excited_method"])
def test_both_checkpoint_paths_use_core_identity(
    tmp_path: Path, scheduled: bool, mismatch: str
) -> None:
    solver = _solver(
        chkp=tmp_path / "state.h5",
        spin=0 if mismatch == "spin" else None,
        excited_method=vm.MultiRootMethod.SEQUENTIAL
        if mismatch == "excited_method"
        else vm.MultiRootMethod.STATE_AVG,
    )
    nroots = 1 if mismatch in ("spin", "nelec") else 2
    solver.kernel(*_integrals(), 2, (1, 1), nroots=nroots)
    solver._restart = scheduled
    nelec = (1, 1)
    if mismatch == "spin":
        solver.spin = 2
    elif mismatch == "nelec":
        nelec = (1, 0)
    elif mismatch == "nroots":
        nroots = 3
    else:
        solver.excited_method = vm.MultiRootMethod.STATE_AVG
    solver.kernel(*_integrals(), 2, nelec, ci0=True, nroots=nroots)
    assert solver.result.restart is None
    reason = {
        "spin": "target electrons, spin or irrep",
        "nelec": "target electrons, spin or irrep",
        "nroots": "root count",
        "excited_method": "multi-root method",
    }[mismatch]
    assert reason in solver.result.checkpoint_fallback_reason
    assert solver.result.status == vm.Status.CONVERGED


@pytest.mark.parametrize("mode", ["warm", "restart", "approximate"])
def test_corrupt_checkpoint_metadata_records_fresh_fallback(tmp_path: Path, mode: str) -> None:
    import h5py

    checkpoint = tmp_path / "state.h5"
    solver = _solver(chkp=checkpoint, max_sweeps=13)
    solver.kernel(*_integrals(), 2, (1, 1))
    # The old sector tuple never checked stored convergence controls.
    with h5py.File(checkpoint, "r+") as stored:
        stored["identity/stability_check"][()] = 2
    solver._latest = (str(checkpoint), "c1")
    solve = solver.approx_kernel if mode == "approximate" else solver.kernel
    solve(*_integrals(), 2, (1, 1), ci0=True, fciRestart=(True if mode == "restart" else None))
    assert solver.result.restart is None
    assert "checkpoint schema is invalid" in solver.result.checkpoint_fallback_reason


@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("max_sweeps,limit", [(2, 5), (7, 3)])
def test_restart_sweep_limits_are_capped_by_the_full_solve_limit(
    tmp_path: Path, approximate: bool, max_sweeps: int, limit: int
) -> None:
    checkpoint = tmp_path / "state.h5"
    _solver(chkp=checkpoint).kernel(*_integrals(), 2, (1, 1))
    solver = _solver(max_sweeps=max_sweeps, restart_max_sweeps=limit, approx_max_sweeps=limit)
    solver._latest = (
        str(checkpoint),
        "c1",
    )
    solver._restart = True
    (solver.approx_kernel if approximate else solver.kernel)(*_integrals(), 2, (1, 1))
    import h5py

    with h5py.File(solver._latest[0]) as stored:
        assert stored["identity/max_sweeps"][()] == min(max_sweeps, limit)
    assert solver.result.restart == vm.RestartKind.STARTED


@pytest.mark.parametrize("key", ["restart_sweeps", "approximate"])
@pytest.mark.parametrize("approximate", [False, True])
def test_private_solve_controls_are_not_public_keywords(key: str, approximate: bool) -> None:
    solver = _solver()
    with pytest.raises(TypeError, match="unexpected kernel keyword"):
        (solver.approx_kernel if approximate else solver.kernel)(
            *_integrals(), 2, (1, 1), **{key: 0}
        )


@pytest.mark.parametrize("spin,nelec", [(0, (1, 1)), (2, (1, 1))])
def test_zero_spin_density_needs_only_rdm1(
    monkeypatch: pytest.MonkeyPatch, spin: int, nelec: tuple[int, int]
) -> None:
    solver = _solver(spin=spin)
    state = adapter.DMRGState(solver._owner, SimpleNamespace(valid=True), 2, (1, 1), spin)
    dm1 = np.array([[1.1, 0.2], [0.2, 0.9]])
    measured = []

    def one(*args: object, **kwargs: object) -> object:
        measured.append("rdm1")
        return dm1

    def two(*args: object, **kwargs: object) -> object:
        pytest.fail("zero spin density must not measure rdm2")

    monkeypatch.setattr(adapter, "rdm1", one)
    monkeypatch.setattr(adapter, "rdm12", two)
    token_calls = []
    validate = solver._token

    def token(*args, **kwargs):
        token_calls.append(args[0])
        return validate(*args, **kwargs)

    monkeypatch.setattr(solver, "_token", token)
    alpha, beta = solver.make_rdm1s(state, 2, nelec)
    np.testing.assert_array_equal(alpha, dm1 / 2)
    np.testing.assert_array_equal(beta, dm1 / 2)
    assert measured == ["rdm1"] and token_calls == [state]
    with pytest.raises(TypeError, match="unexpected RDM keyword"):
        solver.make_rdm1s(state, 2, nelec, mystery=True)


@pytest.mark.parametrize(
    "envs,expected",
    [
        ({"norm_gorb": 1e-4}, True),
        ({"norm_gorb": 1.0, "norm_ddm": 1e-3}, True),
        ({"norm_gorb": 1e-3, "norm_ddm": 1e-2}, False),
        ({"norm_gorb": 1.0}, False),
    ],
)
def test_restart_scheduler_resets_flag(envs: dict, expected: bool) -> None:
    solver = _solver()
    solver._restart = not expected
    solver.restart_scheduler_()(
        {"casscf": SimpleNamespace(fcisolver=solver, max_cycle_macro=40), **envs}
    )
    assert solver._restart is expected


@pytest.mark.parametrize(
    "controls",
    [
        {"approx_max_sweeps": 0},
        {"approx_max_sweeps": True},
        {"restart_max_sweeps": 0},
        {"restart_max_sweeps": True},
        {"restart_max_sweeps": 1.5},
        {"dmrg_switch_tol": 0},
        {"dmrg_switch_tol": float("nan")},
    ],
)
def test_restart_controls_validate(controls: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        _solver(**controls)


def test_reset_drops_pending_request_and_dump_flags_only_prints() -> None:
    solver = _solver()
    callback = solver.restart_scheduler_()
    mc = SimpleNamespace(fcisolver=solver, max_cycle_macro=40)
    callback({"casscf": mc, "norm_gorb": 1e-4})
    assert solver._restart
    solver.dump_flags()
    assert solver._restart
    solver.reset()
    assert not solver._restart
    callback({"casscf": mc, "norm_gorb": 1e-4, "conv": True})
    assert not solver._restart


@pytest.mark.parametrize("scheduled", [False, True])
def test_identical_run_resume_takes_precedence_over_both_checkpoint_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scheduled: bool
) -> None:
    checkpoint = tmp_path / "state.h5"
    _solver(chkp=checkpoint).kernel(*_integrals(), 2, (1, 1))
    solver = _solver(restart=checkpoint, max_bond_dims=(2, 8), max_sweeps=13, noise=(1e-3,))
    solver._latest = (
        str(checkpoint),
        "c1",
    )
    solver._restart = scheduled
    captured = []

    def capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs["opts"])
        raise RuntimeError("captured")

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    with pytest.raises(RuntimeError, match="captured"):
        solver.kernel(*_integrals(), 2, (1, 1), ci0=True)
    opts = captured[-1]
    assert opts.restart == str(checkpoint) and opts.init_method == "random"
    assert opts.max_bond_dims == (2, 8) and opts.max_sweeps == 13 and opts.noise == (1e-3,)


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("short", [False, True])
def test_approximate_sweep_cap_depends_on_the_actual_schedule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, converged: bool, short: bool
) -> None:
    solver = _solver(chkp=tmp_path / "state.h5")
    if short:
        solver.kernel(*_integrals(), 2, (1, 1))
    solver.converged = solver._last_converged = converged
    solver.stdout, solver.verbose = io.StringIO(), 2
    stopped = SimpleNamespace(
        restart=vm.RestartKind.STARTED if short else None,
        status=vm.Status.MAX_SWEEPS,
        input=SimpleNamespace(orbital_order=(0, 1)),
        message="sweep cap reached",
        warnings=[
            vm.RunWarning(vm.WarningKind.MAX_SWEEPS, "translated cap warning"),
            vm.RunWarning(
                vm.WarningKind.ENERGY_INCREASE,
                "max sweeps reached is mentioned in an unrelated warning",
            ),
        ],
        roots=[SimpleNamespace(energy=-1.5, wf=SimpleNamespace(valid=True), extrapolation=None)],
    )

    def stop(*args: object, **kwargs: object) -> object:
        Path(kwargs["opts"].chkp).touch()
        return (stopped, None)

    monkeypatch.setattr(adapter._core, "_run_integrals", stop)
    energy, state = solver.approx_kernel(*_integrals(), 2, (1, 1))
    assert energy == -1.5 and state.wf.valid
    assert solver.converged is (converged if short else False)
    output = solver.stdout.getvalue()
    assert ("WARN: translated cap warning" in output) is (not short)
    assert ("WARN: sweep cap reached" in output) is (not short)
    assert "WARN: max sweeps reached is mentioned in an unrelated warning" in output


@pytest.mark.parametrize("mode", ["approximate", "restart", "fresh"])
def test_ci0_is_ignored_for_explicit_solve_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    checkpoint = tmp_path / "state.h5"
    _solver(chkp=checkpoint).kernel(*_integrals(), 2, (1, 1))
    solver = _solver()
    solver._latest = (str(checkpoint), "c1")
    captured = []

    def capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs["opts"])
        raise RuntimeError("captured")

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    solve = solver.approx_kernel if mode == "approximate" else solver.kernel
    # Even an explicit False is ignored by approx_kernel.
    with pytest.raises(RuntimeError, match="captured"):
        solve(*_integrals(), 2, (1, 1), ci0=object(), fciRestart=(mode == "restart"))
    assert (captured[-1].checkpoint_start is None) == (mode == "fresh")


def test_dmrg_solver_walk_reaches_nested_wrappers_once() -> None:
    first, second = _solver(), _solver()
    wrapper = SimpleNamespace(fcisolvers=[first, SimpleNamespace(fcisolvers=[first, second])])
    wrapper.fcisolvers.append(wrapper)
    assert {id(solver) for solver in adapter._dmrg_solvers(wrapper)} == {id(first), id(second)}


def test_real_approximate_sweep_cap_keeps_exact_solve_convergence() -> None:
    solver = _solver(approx_max_sweeps=1)
    solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.converged
    solver.stdout, solver.verbose = io.StringIO(), 2
    solver.approx_kernel(*_integrals(), 2, (1, 1))
    assert solver.result.status == vm.Status.MAX_SWEEPS and solver.converged
    assert solver.stdout.getvalue() == ""


@pytest.mark.parametrize("keyword", [False, True])
def test_approximate_sequential_multi_root_is_rejected_before_execution(
    monkeypatch: pytest.MonkeyPatch, keyword: bool
) -> None:
    solver = _solver(excited_method="sequential")
    if not keyword:
        solver.nroots = 2
    monkeypatch.setattr(adapter._core, "_run_integrals", lambda *a, **k: pytest.fail("solve ran"))
    with pytest.raises(
        NotImplementedError, match=r"sequential multi-root.*state-averaged.*mc\.mc2step"
    ):
        solver.approx_kernel(*_integrals(), 2, (1, 1), **({"nroots": 2} if keyword else {}))


def test_incomplete_root_set_clears_convergence(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = _solver()
    solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.converged
    monkeypatch.setattr(
        adapter._core,
        "_run_integrals",
        lambda *a, **k: (
            SimpleNamespace(restart=None, status=vm.Status.CONVERGED, warnings=[], roots=[]),
            None,
        ),
    )
    with pytest.raises(RuntimeError, match="incomplete root set"):
        solver.kernel(*_integrals(), 2, (1, 1))
    assert not solver.converged


@pytest.mark.parametrize("approximate", [False, True])
def test_short_schedule_uses_reachable_dimensions_and_disables_extrapolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, approximate: bool
) -> None:
    solver = _solver(
        chkp=tmp_path / "state.h5",
        max_sweeps=2,
        max_bond_dims=(2, 4, 8, 16),
        min_bond_dims=(1, 3, 6, 12),
        extrapolate="auto",
    )
    solver.kernel(*_integrals(), 2, (1, 1))
    solver._restart = True
    (solver.approx_kernel if approximate else solver.kernel)(*_integrals(), 2, (1, 1))
    import h5py

    with h5py.File(solver._latest[0]) as stored:
        identity = stored["identity"]
        assert tuple(identity["max_bond_schedule"]) == (4,)
        assert tuple(identity["min_bond_schedule"]) == (3,)
        assert identity["max_sweeps"][()] == 2
    assert solver.result.restart == vm.RestartKind.STARTED and not solver._restart
    assert all(root.extrapolation is None for root in solver.result.roots)


def test_pre_execution_exception_does_not_consume_restart_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver = _solver()
    solver._restart = True
    calls = []

    def fail(*args: object, **kwargs: object) -> object:
        calls.append(solver._restart)
        raise RuntimeError("failed solve")

    monkeypatch.setattr(adapter._core, "_run_integrals", fail)
    with pytest.raises(RuntimeError, match="failed solve"):
        solver.kernel(*_integrals(), 2, (1, 1))
    assert calls == [True] and solver._restart


@pytest.mark.parametrize("nroots", [1, 2])
def test_sweep_cap_warnings_follow_root_status(nroots: int) -> None:
    solver = _solver(max_sweeps=1)
    solver.kernel(*_integrals(), 2, (1, 1), nroots=nroots)
    result = solver.result
    assert sum(warning.kind == vm.WarningKind.MAX_SWEEPS for warning in result.warnings) == sum(
        root.status == vm.Status.MAX_SWEEPS and bool(root.sweeps) for root in result.roots
    )
    assert all(isinstance(warning.message, str) for warning in result.warnings)


@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("bad", ["ecore", "norb", "integrals", "core_controls", "integer_metadata"])
def test_bad_input_preserves_pending_restart_for_a_valid_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad: str, approximate: bool
) -> None:
    solver = _solver(chkp=tmp_path / "state.h5", max_sweeps=13, approx_max_sweeps=1)
    solver.kernel(*_integrals(), 2, (1, 1))
    solver._restart = True
    latest = solver._latest
    h1, eri = _integrals()
    solve = solver.approx_kernel if approximate else solver.kernel
    cutoff = solver.discarded_weight_cutoff
    if bad == "core_controls":
        solver.discarded_weight_cutoff = 2.0
    with monkeypatch.context() as checks:
        if bad == "integer_metadata":
            checks.setattr(solver, "_symmetry", lambda *args: ("c1", [1 << 31, 1], 1))
        with pytest.raises((TypeError, ValueError, vm.ValidationFailedError)) as caught:
            solve(
                h1[:1] if bad == "integrals" else h1,
                eri,
                0 if bad == "norb" else 2,
                (1, 1),
                ecore=float("nan") if bad == "ecore" else 0.0,
            )
    assert solver._restart and solver._latest == latest and not solver.converged
    solver.discarded_weight_cutoff = cutoff
    captured = []
    run = adapter._core._run_integrals

    def record(*args, **kwargs):
        captured.append(kwargs["opts"])
        assert solver._restart
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    solve(h1, eri, 2, (1, 1))
    assert solver.result.restart == vm.RestartKind.STARTED
    assert captured[-1].checkpoint_start.max_sweeps == (1 if approximate else 8)
    assert solver.converged
    if approximate:
        assert solver.result.status == vm.Status.MAX_SWEEPS


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_progress_failure_after_a_sweep_consumes_request_and_checkpoint(error: type) -> None:
    solver = _solver(max_sweeps=13)
    solver.kernel(*_integrals(), 2, (1, 1))
    generation = solver._solves
    solver._restart = True

    class BrokenStream(io.StringIO):
        completed_sweep = False

        def write(self, text):
            if text.split() and text.split()[0] == "0":
                self.completed_sweep = True
                raise error("progress failed after a sweep")
            return super().write(text)

    solver.stdout, solver.verbose = BrokenStream(), 4
    with pytest.raises(error, match="progress failed after a sweep"):
        solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.stdout.completed_sweep and not solver.converged
    assert not solver._restart and solver._latest is None
    assert solver._solves == generation + 1


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize(
    "initial,changed,method",
    [
        (None, (1, 0), "random"),
        ((1, 0), None, "random"),
        (None, (0, 1), "chkp"),
        ((1, 0), "fiedler", "chkp"),
    ],
)
def test_checkpoint_reuse_matches_effective_orbital_order(
    scheduled: bool, initial, changed, method: str
) -> None:
    solver = _solver(orbital_order=initial, max_sweeps=13)
    solver.kernel(*_integrals(), 2, (1, 1))
    solver.orbital_order, solver._restart = changed, scheduled
    solver.kernel(*_integrals(), 2, (1, 1), ci0=True)
    assert (solver.result.restart == vm.RestartKind.STARTED) == (method == "chkp")
    assert bool(solver.result.checkpoint_fallback_reason) == (method != "chkp")
    expected_order = (1, 0) if changed == "fiedler" else changed or (0, 1)
    assert tuple(solver.result.input.orbital_order) == expected_order


@pytest.mark.parametrize(
    "name,bad,match",
    [
        ("max_sweeps", 1.5, "max_sweeps.*integer"),
        ("max_sweeps", 0, "max_sweeps.*at least"),
        ("max_bond_dims", (), "max_bond_dims.*empty"),
        ("min_bond_dims", (0,), "min_bond_dims.*positive"),
    ],
)
def test_mutated_restart_schedules_validate_before_indexing(
    tmp_path: Path, name: str, bad: object, match: str
) -> None:
    solver = _solver(chkp=tmp_path / "state.h5")
    solver.kernel(*_integrals(), 2, (1, 1))
    solver._restart = True
    setattr(solver, name, bad)
    with pytest.raises((TypeError, ValueError), match=match):
        solver.kernel(*_integrals(), 2, (1, 1))
    assert solver._restart


@pytest.mark.parametrize(
    "kind,spelling",
    [
        (vm.WarningKind.MAX_SWEEPS, "max_sweeps"),
        (vm.WarningKind.BOND_DIMENSION_LIMIT, "bond_dimension_limit"),
        (vm.WarningKind.ENERGY_INCREASE, "energy_increase"),
        (vm.WarningKind.EXTRAPOLATION, "extrapolation"),
        (vm.WarningKind.EXPERIMENTAL_METHOD, "experimental_method"),
        (vm.WarningKind.RESTART, "restart"),
    ],
)
def test_warning_kind_uses_core_spelling(kind, spelling: str) -> None:
    assert str(kind) == spelling


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("mismatch", ["wfnsym", "orbsym"])
def test_checkpoint_sector_uses_stored_orbital_irreps_and_target(
    scheduled: bool, mismatch: str
) -> None:
    h1, _ = _integrals()
    eri = np.diag([0.7, 0.55, 0.6])
    solver = _solver(groupname="c2")
    solver.kernel(h1, eri, 2, (1, 1), orbsym=(0, 1), wfnsym=0)
    solver._restart = scheduled
    solver.kernel(
        h1,
        eri,
        2,
        (1, 1),
        ci0=True,
        orbsym=(0, 0) if mismatch == "orbsym" else (0, 1),
        wfnsym=1 if mismatch == "wfnsym" else 0,
    )
    assert solver.result.restart is None and solver.result.checkpoint_fallback_reason
    assert solver.result.status == vm.Status.CONVERGED


@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("key", ["tol", "max_memory"])
@pytest.mark.parametrize("value", [True, -1.0, float("nan"), object()])
def test_approximate_and_kernel_keywords_validate_identically(approximate, key, value) -> None:
    solver = _solver()
    solve = solver.approx_kernel if approximate else solver.kernel
    with pytest.raises((TypeError, ValueError)):
        solve(*_integrals(), 2, (1, 1), **{key: value})


@pytest.mark.parametrize("scheduled", [False, True])
def test_sequential_multi_root_to_sequential_multi_root_starts_fresh(scheduled):
    solver = _solver(excited_method=vm.MultiRootMethod.SEQUENTIAL, max_sweeps=13)
    solver.kernel(*_integrals(), 2, (1, 1), nroots=2)
    solver._restart = scheduled
    solver.kernel(*_integrals(), 2, (1, 1), ci0=True, nroots=2)
    assert solver.result.restart is None
    assert "sequential multi-root" in solver.result.checkpoint_fallback_reason
    assert solver.result.status == vm.Status.CONVERGED


def test_explicit_checkpoint_init_none_adopts_nonidentity_order(tmp_path):
    checkpoint = tmp_path / "ordered.h5"
    initial = _solver(chkp=checkpoint, orbital_order=(1, 0))
    energy, _ = initial.kernel(*_integrals(), 2, (1, 1))
    solver = _solver(init_method="chkp", init_chkp=checkpoint, orbital_order=None)
    actual, _ = solver.kernel(*_integrals(), 2, (1, 1))
    assert actual == pytest.approx(energy, abs=1e-10)
    assert tuple(solver.result.input.orbital_order) == (1, 0)


def test_warm_start_builds_options_once(monkeypatch):
    solver = _solver()
    solver.kernel(*_integrals(), 2, (1, 1))
    constructor = adapter._core.DMRGOpts
    calls = []

    def options(**kwargs):
        calls.append(kwargs)
        return constructor(**kwargs)

    monkeypatch.setattr(adapter._core, "DMRGOpts", options)
    solver.approx_kernel(*_integrals(), 2, (1, 1))
    assert len(calls) == 1
    assert solver.result.restart == vm.RestartKind.STARTED


@pytest.mark.parametrize("scheduled", [False, True])
def test_groupname_change_with_identical_labels_starts_fresh(scheduled):
    solver = _solver(groupname="c2")
    solver.kernel(*_integrals(), 2, (1, 1), orbsym=(0, 0))
    solver.groupname, solver._restart = "c1", scheduled
    solver.kernel(*_integrals(), 2, (1, 1), ci0=True, orbsym=(0, 0))
    assert solver.result.restart is None and solver.result.checkpoint_fallback_reason
    assert solver.result.status == vm.Status.CONVERGED


@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("value", [0, True, 1.5, float("nan")])
def test_mutated_short_sweep_limit_names_user_attribute(approximate, value):
    solver = _solver()
    solver.kernel(*_integrals(), 2, (1, 1))
    name = "approx_max_sweeps" if approximate else "restart_max_sweeps"
    setattr(solver, name, value)
    solver._restart = True
    solve = solver.approx_kernel if approximate else solver.kernel
    with pytest.raises((TypeError, ValueError), match=name):
        solve(*_integrals(), 2, (1, 1))
    assert solver._restart and solver._latest is not None


@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), True])
def test_short_restart_energy_tol_is_checked_before_consuming_request(approximate, value):
    solver = _solver()
    solver.kernel(*_integrals(), 2, (1, 1))
    latest, generation = solver._latest, solver._solves
    solver._restart, solver.energy_tol = True, value
    solve = solver.approx_kernel if approximate else solver.kernel
    with pytest.raises((TypeError, ValueError), match="energy_tol"):
        solve(*_integrals(), 2, (1, 1))
    assert solver._restart and solver._latest == latest and solver._solves == generation


def test_symmetric_checkpoints_reuse_between_fcidump_and_pyscf(tmp_path):
    # vm.run's FCIDUMP path is the CLI's core entry; FCIDUMP stores labels, not group names.
    source = tmp_path / "FCIDUMP"
    source.write_text(
        "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,2, ISYM=1 &END\n"
        " -1.0 1 1 0 0\n -0.45 2 2 0 0\n"
        " 0.7 1 1 1 1\n 0.55 2 1 2 1\n 0.6 2 2 2 2\n 0.0 0 0 0 0\n"
    )
    controls = dict(
        max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False, energy_tol=1e-8
    )
    fcidump_checkpoint, pyscf_checkpoint = tmp_path / "cli.h5", tmp_path / "pyscf.h5"
    initial = vm.run(source, vm.DMRGOpts(chkp=fcidump_checkpoint, **controls))
    h1, _ = _integrals()
    solver = DMRGCI(groupname="c2", restart=fcidump_checkpoint, chkp=pyscf_checkpoint, **controls)
    energy, _ = solver.kernel(h1, np.diag([0.7, 0.55, 0.6]), 2, (1, 1), orbsym=(0, 1))
    assert solver.result.restart == vm.RestartKind.CONTINUED
    assert energy == pytest.approx(initial.roots[0].energy, abs=1e-12)
    resumed = vm.run(source, vm.DMRGOpts(restart=pyscf_checkpoint, **controls))
    assert resumed.restart == vm.RestartKind.CONTINUED
    assert resumed.roots[0].energy == pytest.approx(energy, abs=1e-12)
    import h5py

    with h5py.File(pyscf_checkpoint) as stored:
        assert "point_group" not in stored["identity"]


def test_checkpoint_start_options_are_typed_and_do_not_mutate_the_fresh_options(tmp_path):
    with pytest.raises(TypeError, match="checkpoint_start"):
        vm.DMRGOpts(checkpoint_start=object())
    path = tmp_path / "state.h5"
    initial = _solver(chkp=path)
    initial.kernel(*_integrals(), 2, (1, 1))
    opts = vm.DMRGOpts(
        checkpoint_start=vm.CheckpointStart(path, max_sweeps=1),
        max_sweeps=4,
        max_bond_dims=(4,),
        noise=(),
        stability_check=False,
    )
    result, error = adapter._core._run_integrals(
        *_integrals(), norb=2, nelec=2, ms2=0, ecore=0.0, orbsym=(1, 1), group_name="c1", opts=opts
    )
    assert error is None and result.restart == vm.RestartKind.STARTED
    assert opts.init_method == "random" and opts.max_sweeps == 4 and opts.init_chkp == ""
    assert opts.checkpoint_start.path == str(path)


@pytest.mark.parametrize("mode", ["warm", "scheduled", "approximate"])
def test_explicit_checkpoint_seeds_once_then_reuses_the_latest(tmp_path, mode):
    seed, latest = tmp_path / "seed.h5", tmp_path / "latest.h5"
    _solver(chkp=seed).kernel(*_integrals(), 2, (1, 1))
    solver = _solver(init_method="chkp", init_chkp=seed, chkp=latest, max_sweeps=13)
    energy, state = solver.kernel(*_integrals(), 2, (1, 1))
    seed.unlink()
    solver._restart = mode == "scheduled"
    actual, _ = (solver.approx_kernel if mode == "approximate" else solver.kernel)(
        *_integrals(), 2, (1, 1), ci0=state
    )
    assert actual == pytest.approx(energy, abs=1e-10)
    assert solver.result.restart == vm.RestartKind.STARTED
    assert not solver.result.checkpoint_fallback_reason
    import h5py

    with h5py.File(latest) as stored:
        assert (
            stored["identity/max_sweeps"][()]
            == {"warm": 13, "scheduled": 8, "approximate": 6}[mode]
        )


@pytest.mark.parametrize("kind", ["missing", "truncated"])
def test_disappearing_adapter_checkpoint_starts_fresh(tmp_path, kind):
    path = tmp_path / "state.h5"
    solver = _solver(chkp=path)
    solver.kernel(*_integrals(), 2, (1, 1))
    if kind == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:64])
    solver._restart = True
    solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.result.restart is None
    assert "checkpoint schema is invalid" in solver.result.checkpoint_fallback_reason
    assert solver._restart


@pytest.mark.parametrize("bad", ["weights", "warmup", "cuda", "cutoff"])
def test_core_validation_result_preserves_pending_restart_and_timing(bad):
    solver = _solver()
    solver.kernel(*_integrals(), 2, (1, 1))
    latest, generation = solver._latest, solver._solves
    solver._restart = True
    if bad == "weights":
        solver.nroots, solver.weights = 2, (1.0, -1.0)  # the core rejects nonpositive weights
    elif bad == "warmup":
        solver.nroots, solver.warmup_roots = 2, 2
    elif bad == "cuda":
        solver.execution = vm.Execution(backend=vm.Backend.CUDA)
    else:
        solver.discarded_weight_cutoff = 2.0
    with pytest.raises(vm.ValidationFailedError) as caught:
        solver.kernel(*_integrals(), 2, (1, 1))
    assert caught.value.result is solver.result
    assert solver.result.status == vm.Status.VALIDATION_FAILED
    assert solver.result.operation.wall_seconds > 0.0
    assert solver._restart and solver._latest == latest and solver._solves == generation


def test_direct_verbosity_is_validated_before_integral_conversion():
    # Invalid buffers must not be accessed before an invalid verbosity is rejected.
    with pytest.raises(TypeError, match="verbosity"):
        adapter._core._run_integrals(
            object(),
            object(),
            norb=2,
            nelec=2,
            ms2=0,
            ecore=0.0,
            orbsym=(1, 1),
            group_name="c1",
            opts=vm.DMRGOpts(),
            verbosity=None,
        )


@pytest.mark.parametrize("first_succeeds,copied", [(False, False), (False, True), (True, True)])
def test_checkpoint_seed_survives_failed_attempts_and_solver_copies(
    tmp_path, monkeypatch, first_succeeds, copied
):
    import copy

    seed = tmp_path / "seed.h5"
    _solver(chkp=seed).kernel(*_integrals(), 2, (1, 1))
    solver = _solver(init_method="chkp", init_chkp=seed)
    run = adapter._core._run_integrals
    if first_succeeds:
        solver.kernel(*_integrals(), 2, (1, 1))
    else:
        failure = SimpleNamespace(
            restart=None,
            status=vm.Status.LOCAL_NONCONVERGENCE,
            warnings=[],
            message="first solve failed",
        )
        with monkeypatch.context() as failed:
            failed.setattr(adapter._core, "_run_integrals", lambda *a, **kw: (failure, None))
            with pytest.raises(vm.LocalNonconvergenceError):
                solver.kernel(*_integrals(), 2, (1, 1))
        assert solver._solves == 1 and solver._latest is None
    if copied:
        solver = copy.copy(solver)
    captured = []

    def record(*args, **kwargs):
        captured.append(kwargs["opts"])
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    solver.kernel(*_integrals(), 2, (1, 1), ci0=True)
    assert captured[-1].init_method == "chkp" and captured[-1].init_chkp == str(seed)
    assert solver.result.restart == vm.RestartKind.STARTED


def test_cross_field_control_failure_precedes_integral_conversion():
    opts = vm.DMRGOpts(nroots=2, weights=(1.0,))
    result, error = adapter._core._run_integrals(
        object(),
        object(),
        norb=2,
        nelec=2,
        ms2=0,
        ecore=0.0,
        orbsym=(1, 1),
        group_name="c1",
        opts=opts,
    )
    assert error is None and result.status == vm.Status.VALIDATION_FAILED
    assert "weights" in result.message
    assert result.operation.wall_seconds > 0.0


def test_assigned_spin_survives_reset_and_none_restores_mol_spin() -> None:
    mol = SimpleNamespace(stdout=io.StringIO(), verbose=0, max_memory=256.0, spin=0, groupname="C1")
    solver = DMRGCI(mol, max_bond_dims=(8,))
    solver.spin = 2
    assert solver.reset().spin == 2
    solver.spin = None
    assert solver.reset().spin == 0


def test_quiet_solver_warns_through_python_warnings() -> None:
    solver = DMRGCI(max_bond_dims=(4,), max_sweeps=1, execution=vm.Execution(cpu_threads=1))
    with pytest.warns(RuntimeWarning, match="last sweep's energy"):
        solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.converged is False


def test_explicit_execution_memory_replaced_by_pyscf_warns_once() -> None:
    solver = DMRGCI(max_bond_dims=(4,), execution=vm.Execution(cpu_threads=1, max_memory=1000))
    with pytest.warns(RuntimeWarning, match=r"max_memory \(1000 MB\) is replaced"):
        solver.kernel(*_integrals(), 2, (1, 1))
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        solver.kernel(*_integrals(), 2, (1, 1))


def test_numpy_orbital_order_and_extrapolation_schedule() -> None:
    solver = DMRGCI(orbital_order=np.array([1, 0]), extrapolate=np.array([8, 4]))
    assert tuple(solver.orbital_order) == (1, 0) and tuple(solver.extrapolate) == (8, 4)


def test_fiedler_bond_dim_reaches_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[vm.DMRGOpts] = []
    run = adapter._core._run_integrals

    def capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs["opts"])
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    solver = DMRGCI(
        max_bond_dims=(4,),
        orbital_order="fiedler",
        fiedler_bond_dim=2,
        execution=vm.Execution(cpu_threads=1),
    )
    solver.kernel(*_integrals(), 2, (1, 1))
    assert solver.fiedler_bond_dim == 2 and captured[-1].fiedler_bond_dim == 2

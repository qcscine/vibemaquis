# ruff: noqa: E401, E501, I001, E702
from __future__ import annotations
import copy, gc, json, os, weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf", reason="PySCF molecular extra is not installed")
version = tuple(int(part) for part in pyscf.__version__.split(".")[:3])
if not ((2, 13, 1) <= version < (3, 0, 0)):
    pytest.skip("molecular gates require supported PySCF 2.x", allow_module_level=True)
from pyscf import ao2mo, fci, gto, mcscf, scf  # noqa: E402
import vibemaquis as vm  # noqa: E402
import vibemaquis.pyscf as adapter  # noqa: E402
from vibemaquis.pyscf import DMRGCI, DMRGSCF  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.pyscf]
TARGET_H2 = -1.1372838344885023


class Recorder(DMRGCI):
    def __init__(self, mol: Any) -> None:
        super().__init__(
            mol, max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False, energy_tol=1e-10
        )
        self.attempts: list[dict[str, Any]] = []
        self.records: list[tuple[float, Any]] = []

    def kernel(self, *args: Any, **kwargs: Any) -> tuple[float, Any]:
        self.attempts.append(dict(kwargs))
        energy, state = super().kernel(*args, **kwargs)
        self.records.append((energy, state))
        return energy, state


def _rhf(atom: str, symmetry: bool | str = False) -> Any:
    mol = gto.M(
        atom=atom, basis="sto-3g", unit="Angstrom", symmetry=symmetry, spin=0, charge=0, verbose=0
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return mf


def _rdm_identities(dm1: Any, dm2: Any, electrons: int = 2) -> None:
    assert abs(np.trace(dm1) - electrons) < 1e-10
    assert np.max(np.abs(np.einsum("pqqs->ps", dm2) / (electrons - 1) - dm1)) < 1e-10
    assert np.max(np.abs(dm1 - dm1.T)) < 1e-10
    assert np.max(np.abs(dm2 - dm2.transpose(2, 3, 0, 1))) < 1e-10


def _reconstruct(mc: Any, dm1: Any, dm2: Any) -> float:
    h1, ecore = mc.get_h1eff(mc.mo_coeff)
    eri = ao2mo.restore(1, mc.get_h2eff(mc.mo_coeff), mc.ncas)
    return float(ecore + np.einsum("pq,qp", h1, dm1) + 0.5 * np.einsum("pqrs,pqrs", eri, dm2))


def _align_reference_rdms(mc: Any, reference: Any, dm1: Any, dm2: Any) -> tuple[Any, Any, Any]:
    active = mc.mo_coeff[:, mc.ncore : mc.ncore + 2]
    other = reference.mo_coeff[:, reference.ncore : reference.ncore + 2]
    overlap = active.T @ mc.mol.intor_symmetric("int1e_ovlp") @ other
    perm = np.array(
        (0, 1)
        if abs(overlap[0, 0]) + abs(overlap[1, 1]) >= abs(overlap[0, 1]) + abs(overlap[1, 0])
        else (1, 0)
    )
    signs = np.sign(overlap[np.arange(2), perm])
    assert np.all(signs)
    quality = active.T @ mc.mol.intor_symmetric("int1e_ovlp") @ (other[:, perm] * signs)
    return (
        quality,
        dm1[np.ix_(perm, perm)] * np.outer(signs, signs),
        dm2[np.ix_(perm, perm, perm, perm)]
        * np.einsum("i,j,k,l->ijkl", signs, signs, signs, signs),
    )


def _record(record: tuple[float, Any]) -> dict[str, Any]:
    energy, state = record
    return {
        "energy": energy,
        "wavefunction": id(state.wf),
    }


def _assert_calls(solver: Recorder) -> None:
    assert solver.records and all(state.wf.valid for _, state in solver.records)
    loggers = [call.get("verbose") for call in solver.attempts if "max_cycle" not in call]
    assert all(type(x.verbose) is int and callable(x.stdout.write) for x in loggers)
    assert all(type(x).__module__.startswith("pyscf") for x in loggers)


def _evidence(name: str, value: dict[str, Any]) -> None:
    target = os.environ.get("VIBEMAQUIS_PYSCF_EVIDENCE")
    if not target:
        return
    path = Path(target)
    data = (
        json.loads(path.read_text())
        if path.exists()
        else {"python": os.sys.version, "pyscf": pyscf.__version__, "numpy": np.__version__}
    )
    data[name] = value
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def test_h2_c1_casci_energy_and_full_rdms() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = mcscf.CASCI(mf, 2, 2)
    solver = Recorder(mf.mol)
    mc.fcisolver = solver
    energy = mc.kernel()[0]
    state = mc.ci
    h1, ecore = mc.get_h1eff()
    eri = mc.get_h2eff()
    ref_energy, ref_ci = fci.direct_spin1.kernel(h1, eri, 2, (1, 1), ecore=ecore)
    dm1, dm2 = solver.make_rdm12(state, 2, (1, 1))
    ref1, ref2 = fci.direct_spin1.make_rdm12(ref_ci, 2, (1, 1))
    assert energy == pytest.approx(TARGET_H2, abs=1e-9) and energy == pytest.approx(
        ref_energy, abs=1e-9
    )
    assert ecore == pytest.approx(0.7151043390810812, abs=1e-12)
    for actual, reference in ((dm1, ref1), (dm2, ref2)):
        delta = actual - reference
        assert np.max(np.abs(delta)) <= 1e-10 and np.linalg.norm(delta) <= 1e-10
    _rdm_identities(dm1, dm2)
    assert _reconstruct(mc, dm1, dm2) == pytest.approx(energy, abs=1e-10)
    before = len(solver.records)
    cached_dm1 = solver.make_rdm12(state, 2, (1, 1))[0]
    assert np.shares_memory(cached_dm1, dm1)
    assert len(solver.records) == before and solver.records[0][1].wf.valid
    first_wavefunction = id(state.wf)
    mc.ci = None
    repeated = mc.kernel(mc.mo_coeff)[0]
    assert repeated == pytest.approx(energy, abs=1e-12)
    assert id(mc.ci.wf) != first_wavefunction
    _assert_calls(solver)
    _evidence(
        "h2_c1",
        {
            "ecore": ecore,
            "reference_energy": ref_energy,
            "records": [_record(x) for x in solver.records],
        },
    )


def test_h4_c1_casci_rdm123_matches_fci() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7")
    mc = mcscf.CASCI(mf, 4, 4)
    solver = DMRGCI(
        mf.mol,
        max_bond_dims=(64,),
        discarded_weight_cutoff=0.0,
        max_sweeps=12,
        noise=(),
        stability_check=False,
        energy_tol=1e-12,
        # The density comparison needs a tighter local residual than the production default.
        davidson_tol=1e-7,
    )
    mc.fcisolver = solver
    energy = mc.kernel()[0]
    h1, ecore = mc.get_h1eff()
    _, ref_ci = fci.direct_spin1.kernel(h1, mc.get_h2eff(), 4, (2, 2), ecore=ecore)
    dm1, dm2, dm3 = solver.make_rdm123(mc.ci, 4, (2, 2))
    ref1, ref2, ref3 = fci.direct_spin1.make_rdm123(ref_ci, 4, (2, 2))
    # DMRG converges to the Davidson tolerance, not to machine precision.
    for actual, reference in ((dm1, ref1), (dm2, ref2), (dm3, ref3)):
        assert actual.shape == reference.shape
        assert np.max(np.abs(actual - reference)) <= 1e-6
    assert np.max(np.abs(np.einsum("pqrsuu->pqrs", dm3) - 2 * dm2)) <= 1e-10
    assert _reconstruct(mc, dm1, dm2) == pytest.approx(energy, abs=1e-10)
    assert np.shares_memory(solver.make_rdm123(mc.ci, 4, (2, 2))[1], dm2)


def test_h4_c1_state_average_transition_rdms_match_fci() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7")
    mc = mcscf.CASCI(mf, 4, 4)
    solver = DMRGCI(
        mf.mol,
        max_bond_dims=(64,),
        noise=(),
        stability_check=False,
        max_sweeps=16,
        energy_tol=1e-12,
        excited_method=vm.MultiRootMethod.STATE_AVG,
    )
    solver.nroots = 2
    mc.fcisolver = solver
    mc.kernel()
    states = mc.ci
    h1, ecore = mc.get_h1eff()
    _, refs = fci.direct_spin0.kernel(h1, mc.get_h2eff(), 4, (2, 2), ecore=ecore, nroots=2)
    for bra, ket in ((0, 1), (1, 0)):
        dm1, dm2, dm3 = solver.trans_rdm123(states[bra], states[ket], 4, (2, 2))
        ref1, ref2 = fci.direct_spin1.trans_rdm12(refs[bra], refs[ket], 4, (2, 2))
        r1, r2, r3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", refs[bra], refs[ket], 4, (2, 2))
        _, _, ref3 = fci.rdm.reorder_dm123(r1, r2, r3)
        # Each solver fixes its root signs independently.
        sign = np.sign(np.sum(dm1 * ref1))
        assert sign != 0 and np.max(np.abs(ref1)) > 1e-3
        for actual, reference in ((dm1, ref1), (dm2, ref2), (dm3, ref3)):
            assert actual.shape == reference.shape
            assert np.max(np.abs(sign * actual - reference)) <= 1e-6
        np.testing.assert_allclose(solver.trans_rdm1(states[bra], states[ket], 4, (2, 2)), dm1)
        one, two = solver.trans_rdm12(states[bra], states[ket], 4, (2, 2))
        np.testing.assert_allclose(one, dm1)
        np.testing.assert_allclose(two, dm2)


def test_h2_c1_casci_multi_root_energies_and_rdms() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = mcscf.CASCI(mf, 2, 2)
    solver = DMRGCI(
        mf.mol, max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False, energy_tol=1e-10
    )
    solver.nroots = 2
    mc.fcisolver = solver
    energies = np.asarray(mc.kernel()[0])
    tokens = mc.ci
    h1, ecore = mc.get_h1eff()
    eri = mc.get_h2eff()
    reference_energies, reference_states = fci.direct_spin0.kernel(
        h1, eri, 2, (1, 1), ecore=ecore, nroots=2
    )
    assert energies.dtype == np.float64 and len(tokens) == 2
    assert np.max(np.abs(energies - reference_energies)) < 1e-9
    for root, token in enumerate(tokens):
        dm1, dm2 = solver.make_rdm12(token, 2, (1, 1))
        ref1, ref2 = fci.direct_spin0.make_rdm12(reference_states[root], 2, (1, 1))
        assert np.max(np.abs(dm1 - ref1)) < 1e-10
        assert np.max(np.abs(dm2 - ref2)) < 1e-10
        _rdm_identities(dm1, dm2)
    assert tokens[0].wf is not tokens[1].wf
    assert tokens[0]._cache is not tokens[1]._cache
    _evidence(
        "h2_c1_multi_root",
        {"energies": energies.tolist(), "reference_energies": list(reference_energies)},
    )


def test_h2_c1_state_average_maps_to_the_core_state_averaged_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []
    run = adapter._core._run_integrals

    def capture(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["opts"])
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = mcscf.CASCI(mf, 2, 2)
    mc.fcisolver = DMRGCI(
        mf.mol,
        max_bond_dims=(4,),
        noise=(),
        stability_check=False,
        max_sweeps=6,
        energy_tol=1e-10,
        excited_method=adapter._core.MultiRootMethod.STATE_AVG,
    )
    mc = mc.state_average_([0.25, 0.75])
    e_tot = mc.kernel()[0]
    h1, ecore = mc.get_h1eff()
    reference, _ = fci.direct_spin0.kernel(h1, mc.get_h2eff(), 2, (1, 1), ecore=ecore, nroots=2)
    # PySCF's weights reach the core's state-averaged solve, which publishes them.
    assert calls and calls[-1].nroots == 2
    assert calls[-1].excited_method == adapter._core.MultiRootMethod.STATE_AVG
    assert calls[-1].weights == (0.25, 0.75)
    assert mc.fcisolver.result.weights == pytest.approx((0.25, 0.75))
    assert np.max(np.abs(np.asarray(mc.e_states) - reference)) < 1e-9
    assert e_tot == pytest.approx(0.25 * reference[0] + 0.75 * reference[1], abs=1e-9)


def test_lih_c1_mc2step_casscf_orbital_optimization() -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    start = mcscf.CASCI(mf, 2, 2).kernel()[0]
    mc = mcscf.CASSCF(mf, 2, 2)
    solver = Recorder(mf.mol)
    mc.fcisolver = solver
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-10, 1e-6, 40
    mc.natorb = mc.canonicalization = False
    history: list[dict[str, float]] = []

    def callback(env: dict[str, Any]) -> None:
        history.append(
            {key: float(env[key]) for key in ("e_tot", "norm_gorb", "norm_ddm") if key in env}
        )

    mc.mc2step(callback=callback)
    dm1, dm2 = solver.make_rdm12(mc.ci, 2, mc.nelecas)
    before_gradient = len(solver.records)
    gradient = float(
        np.linalg.norm(mc.get_grad(casdm1_casdm2=(dm1, dm2), eris=mc.ao2mo(mc.mo_coeff)))
    )
    assert len(solver.records) == before_gradient
    reference = mcscf.CASSCF(mf, 2, 2)
    reference.conv_tol, reference.conv_tol_grad = 1e-10, 1e-6
    reference.max_cycle_macro, reference.natorb, reference.canonicalization = 40, False, False
    reference.mc2step()
    ref1, ref2 = reference.fcisolver.make_rdm12(reference.ci, 2, reference.nelecas)
    overlap, aligned1, aligned2 = _align_reference_rdms(mc, reference, ref1, ref2)
    errors = [
        (float(np.max(np.abs(x - y))), float(np.linalg.norm(x - y)))
        for x, y in ((dm1, aligned1), (dm2, aligned2))
    ]
    assert np.max(np.abs(overlap - np.eye(2))) < 1e-8
    # RDM errors are first order in the wavefunction residual, which the solver drives below
    # davidson_tol; energy convergence alone does not bound the RDM error.
    rdm_tolerance = 5 * max(mc.conv_tol_grad, solver.davidson_tol)
    assert all(
        maximum <= rdm_tolerance and frobenius <= rdm_tolerance for maximum, frobenius in errors
    )
    assert start == pytest.approx(-7.862128833408402, abs=5e-8)
    assert mc.e_tot == pytest.approx(-7.881045251315177, abs=5e-8)
    assert mc.e_tot == pytest.approx(reference.e_tot, abs=5e-8)
    assert mc.converged and reference.converged and gradient < 1e-6
    assert start - mc.e_tot > 1e-2
    gradients = [item["norm_gorb"] for item in history if "norm_gorb" in item]
    assert gradients and gradients[0] / gradient > 100
    assert all(any(key in item for item in history) for key in ("e_tot", "norm_gorb", "norm_ddm"))
    _rdm_identities(dm1, dm2)
    assert _reconstruct(mc, dm1, dm2) == pytest.approx(mc.e_tot, abs=1e-10)
    wavefunctions = [id(state.wf) for _, state in solver.records]
    assert len(set(wavefunctions)) == len(wavefunctions)
    _assert_calls(solver)
    _evidence(
        "lih_c1",
        {
            "start": start,
            "final": mc.e_tot,
            "reference": reference.e_tot,
            "gradient": gradient,
            "rdm_errors": errors,
            "active_overlap": overlap.tolist(),
            "history": history,
            "records": [_record(x) for x in solver.records],
        },
    )


def test_h2_d2h_casci_symmetry_translation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    run = adapter._core._run_integrals

    def capture(*args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", capture)
    symmetric = _rhf("H 0 0 -0.37; H 0 0 0.37", "D2h")
    mc = mcscf.CASCI(symmetric, 2, 2)
    solver = Recorder(symmetric.mol)
    solver.wfnsym = "Ag"
    mc.fcisolver = solver
    d2h_energy = mc.kernel()[0]
    labels = np.asarray(mc.mo_coeff.orbsym[mc.ncore : mc.ncore + mc.ncas])
    dm1, dm2 = solver.make_rdm12(mc.ci, 2, mc.nelecas)
    c1 = mcscf.CASCI(_rhf("H 0 0 -0.37; H 0 0 0.37"), 2, 2)
    c1_solver = Recorder(c1.mol)
    c1.fcisolver = c1_solver
    c1_energy = c1.kernel()[0]
    c1_dm1, c1_dm2 = c1_solver.make_rdm12(c1.ci, 2, c1.nelecas)
    assert labels.tolist() == [0, 5]
    used = [call for call in calls if call["group_name"] == "d2h"]
    assert len(used) == 1 and used[0]["orbsym"] == [1, 5]
    assert used[0]["opts"].sector.irrep == 1
    assert "target_pg" not in used[0] and "point_group_convention" not in used[0]
    assert tuple(solver.result.input.orbital_irreps) == (1, 5)
    assert d2h_energy == pytest.approx(TARGET_H2, abs=1e-9)
    assert c1_energy == pytest.approx(d2h_energy, abs=1e-9)
    mask1 = np.fromfunction(lambda p, q: labels[p.astype(int)] ^ labels[q.astype(int)], (2, 2)) != 0
    mask2 = (
        np.fromfunction(
            lambda p, q, r, s: (
                labels[p.astype(int)]
                ^ labels[q.astype(int)]
                ^ labels[r.astype(int)]
                ^ labels[s.astype(int)]
            ),
            (2, 2, 2, 2),
        )
        != 0
    )
    assert np.count_nonzero(mask1) and np.count_nonzero(mask2)
    assert np.all(dm1[mask1].view(np.uint64) == 0) and np.all(dm2[mask2].view(np.uint64) == 0)
    assert np.max(np.abs(dm1 - c1_dm1)) < 1e-10
    assert np.max(np.abs(dm2 - c1_dm2)) < 1e-10
    _assert_calls(solver)
    _evidence(
        "h2_d2h",
        {
            "energy": d2h_energy,
            "c1_energy": c1_energy,
            "pyscf_orbsym": labels.tolist(),
            "internal_orbsym": used[0]["orbsym"],
            "derived_target_pg": used[0]["opts"].sector.irrep - 1,
            "records": [_record(x) for x in solver.records],
        },
    )


@pytest.mark.parametrize("scheduled", [False, True])
def test_one_step_casscf_matches_two_step(monkeypatch: pytest.MonkeyPatch, scheduled: bool) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    mc = DMRGSCF(mf, 2, 2, maxM=8, tol=1e-10)
    # This comparison targets 1e-7 Eh agreement and a 1e-6 orbital gradient.
    mc.fcisolver.davidson_tol = 1e-10
    mc.fcisolver.execution = vm.Execution(cpu_threads=1)
    assert callable(mc.callback)
    if not scheduled:
        mc.callback = None
    mc.conv_tol, mc.conv_tol_grad = 1e-10, 1e-6
    mc.canonicalization = False
    calls = []
    run = adapter._core._run_integrals

    def recording(*args: Any, **kwargs: Any) -> Any:
        opts = kwargs["opts"]
        result, error = run(*args, **kwargs)
        start = opts.checkpoint_start
        warm = result.restart == vm.RestartKind.STARTED
        calls.append(
            (
                "chkp" if warm else opts.init_method,
                start.max_sweeps if warm and start.max_sweeps else opts.max_sweeps,
            )
        )
        return result, error

    monkeypatch.setattr(adapter._core, "_run_integrals", recording)
    mc.kernel()
    assert mc.converged
    assert any(method == "chkp" and sweeps == 6 for method, sweeps in calls)
    if scheduled:
        assert any(method == "chkp" and sweeps == 8 for method, sweeps in calls)
    else:
        assert not any(sweeps == 8 for _, sweeps in calls)
    reference = mcscf.CASSCF(mf, 2, 2)
    # Match the tighter residual used by the one-step energy/gradient comparison.
    reference.fcisolver = DMRGCI(
        mf.mol,
        max_bond_dims=(8,),
        energy_tol=1e-10,
        davidson_tol=1e-10,
        execution=vm.Execution(cpu_threads=1),
    )
    reference.conv_tol, reference.conv_tol_grad = 1e-10, 1e-6
    reference.canonicalization = False
    reference.mc2step()
    assert reference.converged
    assert abs(mc.e_tot - reference.e_tot) < 1e-7


def test_dmrgscf_density_fitting() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74").density_fit()
    mc = DMRGSCF(mf, 2, 2, maxM=8, tol=1e-10)
    mc.fcisolver.execution = vm.Execution(cpu_threads=1)
    assert mc.with_df is mf.with_df
    assert mc.fcisolver.max_bond_dims == (8,) and mc.fcisolver.energy_tol == 1e-10
    assert abs(mc.kernel()[0] - mcscf.DFCASSCF(mf, 2, 2).kernel()[0]) < 1e-8


def test_pyscf_exports_solver_state_and_factory() -> None:
    assert adapter.__all__ == ["DMRGCI", "DMRGState", "DMRGSCF"]


def test_attached_two_step_casscf_matches_fci_and_measures_wavefunction() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver = DMRGCI(mol, max_bond_dims=(8,), execution=vm.Execution(cpu_threads=1))
    energy = mc.mc2step()[0]
    exact = mcscf.CASSCF(mf, 2, 2)
    assert abs(energy - exact.mc2step()[0]) < 1e-8
    assert mc.converged and mc.fcisolver.converged
    wf = mc.ci.wf
    info = vm.orb_q_info(wf)
    assert wf.valid and info.valid and info.norbitals == mc.ncas
    assert info.s1.shape == (2,) and info.mutual_info.shape == (2, 2)
    assert np.all(np.isfinite(info.s1)) and np.all(info.s1 >= -1e-12)
    assert sorted(info.fiedler_order) == [0, 1]
    assert np.allclose(vm.rdm1(wf), mc.fcisolver.make_rdm1(mc.ci, 2, mc.nelecas), atol=1e-12)


@pytest.mark.parametrize(
    ("verbose", "expected"),
    [(2, None), (3, "DMRG solve  kind"), (4, "Sweeps"), (5, "Sweep 0 ·")],
)
def test_solver_progress_follows_pyscf_verbosity(verbose: int, expected: str | None) -> None:
    import io

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    casci = mcscf.CASCI(scf.RHF(mol).run(), 2, 2)
    casci.fcisolver = DMRGCI(mol, max_bond_dims=(4,))
    stream = io.StringIO()
    casci.stdout, casci.verbose = stream, verbose  # PySCF hands the solver this logger
    casci.kernel()
    output = stream.getvalue()
    if expected is None:
        assert "DMRG solve" not in output and "Sweep" not in output
    else:
        assert expected in output
    if verbose == 3:  # one summary line per solve, no sweep table
        assert "Sweeps" not in output


def _restart_kinds(solver: Any) -> list[Any]:
    kinds: list[Any] = []
    solve = solver.kernel

    def recording(*args: Any, **kwargs: Any) -> Any:
        result = solve(*args, **kwargs)
        kinds.append(solver.result.restart)
        return result

    solver.kernel = recording
    return kinds


def test_attached_two_step_casscf_warm_starts_without_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    casscf = mcscf.CASSCF(mf, 2, 2)
    casscf.fcisolver = DMRGCI(
        mol, max_bond_dims=(4, 8), max_sweeps=13, execution=vm.Execution(cpu_threads=1)
    )
    kinds = _restart_kinds(casscf.fcisolver)
    records = []
    run = adapter._core._run_integrals

    def record(*args: Any, **kwargs: Any) -> Any:
        records.append(kwargs["opts"])
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    first = casscf.mc2step()[0]
    assert any(opts.checkpoint_start is not None for opts in records)
    assert all(
        opts.max_bond_dims == (4, 8) and opts.min_bond_dims == (1,) and opts.max_sweeps == 13
        for opts in records
    )
    kinds.clear()
    second = casscf.mc2step()[0]  # PySCF passes the previous states back as ci0
    assert kinds and all(kind is vm.RestartKind.STARTED for kind in kinds)
    assert abs(second - first) < 1e-8
    exact = mcscf.CASSCF(mf, 2, 2)
    assert abs(second - exact.mc2step()[0]) < 1e-8


def test_attached_casci_scanner_warm_starts_without_scheduler() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    casci = mcscf.CASCI(mf, 2, 2)
    casci.fcisolver = DMRGCI(mol, max_bond_dims=(4,), execution=vm.Execution(cpu_threads=1))
    scanner = casci.as_scanner()
    kinds = _restart_kinds(scanner.fcisolver)
    scanner("H 0 0 0; H 0 0 0.74")
    kinds.clear()
    energy = scanner("H 0 0 0; H 0 0 0.8")
    assert kinds[0] is vm.RestartKind.STARTED
    stretched = gto.M(atom="H 0 0 0; H 0 0 0.8", basis="sto-3g", verbose=0)
    stretched_mf = scf.RHF(stretched).run()
    assert abs(energy - mcscf.CASCI(stretched_mf, 2, 2).kernel()[0]) < 1e-9


def test_sequential_roots_start_fresh_from_their_own_states() -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74; H 0 0 1.48; H 0 0 2.22", basis="sto-3g", verbose=0)
    casci = mcscf.CASCI(scf.RHF(mol).run(), 4, 4)
    casci.fcisolver = DMRGCI(mol, max_bond_dims=(16,), excited_method=vm.MultiRootMethod.SEQUENTIAL)
    casci.fcisolver.nroots = 2
    kinds = _restart_kinds(casci.fcisolver)
    casci.kernel()
    casci.kernel()
    assert kinds == [None, None]


@pytest.mark.parametrize(
    "nelec,spin", [((2, 2), 0), ((2, 1), 1), ((3, 1), 2), ((2, 2), 2), ((1, 3), 2)]
)
def test_make_rdm1s_against_fci(nelec: tuple[int, int], spin: int) -> None:
    mol = gto.M(atom="H 0 0 0; H 0 0 1.1; H 0 0 2.3; H 0 0 3.6", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run()
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mol, mf.mo_coeff)
    exact = fci.direct_spin1.FCI(mol)
    exact.conv_tol = 1e-13
    exact.conv_tol_residual = 1e-11
    exact.max_space = 100
    exact.lindep = 1e-24
    exact = fci.addons.fix_spin_(exact, ss=(spin / 2) * (spin / 2 + 1), shift=1.0)
    energy, ci = exact.kernel(h1, eri, 4, nelec)
    assert exact.converged
    # Spin densities and reordered 2-RDMs are compared against FCI to 1e-8.
    solver = DMRGCI(
        mol,
        spin=spin,
        max_bond_dims=(32,),
        energy_tol=1e-12,
        discarded_weight_cutoff=0.0,
        davidson_tol=1e-12,
        execution=vm.Execution(cpu_threads=1),
    )
    dmrg_energy, state = solver.kernel(h1, eri, 4, nelec)
    assert solver.converged and abs(dmrg_energy - energy) < 1e-10
    # Confirm the actual dm2 order independently before using its exchange contraction.
    expected1, expected2 = fci.direct_spin1.make_rdm12(ci, 4, nelec)
    actual1, actual2 = solver.make_rdm12(state, 4, nelec)
    assert np.max(np.abs(actual1 - expected1)) < 1e-8
    assert np.max(np.abs(actual2 - expected2)) < 1e-8
    for actual, expected in zip(
        solver.make_rdm1s(state, 4, nelec), fci.direct_spin1.make_rdm1s(ci, 4, nelec)
    ):
        assert np.max(np.abs(actual - expected)) < 1e-8
    if spin == 2 and nelec == (3, 1):
        projected = solver.make_rdm1s(state, 4, (2, 2))
        assert all(np.max(np.abs(dm - actual1 / 2)) < 1e-12 for dm in projected)
        positive = solver.make_rdm1s(state, 4, nelec)
        negative = solver.make_rdm1s(state, 4, (1, 3))
        assert all(np.max(np.abs(a - b)) < 1e-12 for a, b in zip(positive, reversed(negative)))
        assert all(
            np.max(np.abs(a - b)) < 1e-12 for a, b in zip(positive, solver.make_rdm1s(state, 4, 4))
        )
    if spin == 0:
        with pytest.raises(ValueError, match="projection"):
            solver.make_rdm1s(state, 4, (3, 1))


def test_state_average_make_rdm1s() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = mcscf.CASCI(mf, 2, 2)
    mc.fcisolver = DMRGCI(
        mf.mol,
        max_bond_dims=(8,),
        energy_tol=1e-12,
        discarded_weight_cutoff=0.0,
        execution=vm.Execution(cpu_threads=1),
    )
    mc.state_average_([0.25, 0.75])
    mc.kernel()
    states = mc.fcisolver.states_make_rdm1s(mc.ci, 2, mc.nelecas)
    averaged = mc.fcisolver.make_rdm1s(mc.ci, 2, mc.nelecas)
    for component, actual in zip(states, averaged):
        assert (
            np.max(np.abs(actual - sum(w * dm for w, dm in zip((0.25, 0.75), component)))) < 1e-12
        )
    assert np.max(np.abs(sum(averaged) - mc.fcisolver.make_rdm1(mc.ci, 2, mc.nelecas))) < 1e-12


@pytest.mark.parametrize("density_fitted", [False, True])
def test_dmrgscf_forwards_casscf_keywords(density_fitted: bool) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    if density_fitted:
        mf = mf.density_fit()
    mc = DMRGSCF(mf, 2, 2, maxM=8, tol=1e-10, ncore=1, frozen=[0])
    assert mc.ncore == 1 and mc.frozen == [0]
    assert mc.fcisolver.max_bond_dims == (8,) and mc.fcisolver.energy_tol == 1e-10
    if density_fitted:
        assert mc.with_df is mf.with_df


@pytest.mark.parametrize("density_fitted", [False, True])
def test_dmrgscf_forwards_positional_ncore_and_frozen(density_fitted: bool) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    if density_fitted:
        mf = mf.density_fit()
    kwargs = {"auxbasis": "weigend"} if density_fitted else {}
    mc = DMRGSCF(mf, 2, 2, 8, 1e-8, 1, [0], **kwargs)
    assert mc.ncore == 1 and mc.frozen == [0]
    if density_fitted:
        assert mc.with_df.auxbasis == "weigend"


@pytest.mark.parametrize("average", ["state_average_", "state_average_mix_"])
def test_dmrgscf_state_average_schedules_the_active_solver(
    monkeypatch: pytest.MonkeyPatch, average: str
) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    mc = DMRGSCF(mf, 2, 2, maxM=8)
    mc.fcisolver.max_sweeps = 13
    original = mc.fcisolver
    if average == "state_average_":
        mc.state_average_([0.5, 0.5])
        solvers = [mc.fcisolver]
    else:
        other = DMRGCI(mf.mol, spin=2, max_bond_dims=(8,), max_sweeps=13)
        mc.state_average_mix_([original, other], [0.5, 0.5])
        solvers = [original, other]
    assert mc.fcisolver is not original
    mc.canonicalization = False
    records = []
    run = adapter._core._run_integrals

    def record(*args: Any, **kwargs: Any) -> Any:
        opts = kwargs["opts"]
        result, error = run(*args, **kwargs)
        start = opts.checkpoint_start
        warm = result.restart == vm.RestartKind.STARTED
        records.append(
            (
                opts.nroots,
                opts.sector.spin_twice,
                "chkp" if warm else opts.init_method,
                start.max_sweeps if warm and start.max_sweeps else opts.max_sweeps,
            )
        )
        return result, error

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    mc.kernel()
    assert mc.converged and all(not solver._restart for solver in solvers)
    for solver in solvers:
        assert any(
            roots == solver.nroots
            and spin == (solver.spin or 0)
            and method == "chkp"
            and sweeps == 8
            for roots, spin, method, sweeps in records
        )

    mc.callback({"casscf": mc, "norm_gorb": 0.0})
    assert all(solver._restart for solver in solvers)
    mc.fcisolver.reset()
    assert all(not solver._restart for solver in solvers)


def test_state_average_callback_releases_the_original_solver_checkpoint() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = DMRGSCF(mf, 2, 2, maxM=8)
    original = mc.fcisolver
    h1, ecore = mc.get_h1eff()
    original.kernel(h1, mc.get_h2eff(), 2, (1, 1), ecore=ecore)
    directory = Path(original._warm_directory)
    reference = weakref.ref(original)
    mc.state_average_([0.5, 0.5])
    mc.fcisolver._checkpoint()  # Detach the wrapper's inherited private checkpoint.
    del original
    gc.collect()
    assert reference() is None and not directory.exists()
    mc.callback({"casscf": mc, "norm_gorb": 0.0})
    assert mc.fcisolver._restart


@pytest.mark.parametrize("method", ["kernel", "mc2step"])
@pytest.mark.parametrize("limit", [1, 2])
def test_casscf_macro_limit_leaves_no_pending_restart(
    monkeypatch: pytest.MonkeyPatch, method: str, limit: int
) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    mc = DMRGSCF(mf, 2, 2, maxM=8)
    mc.fcisolver.max_sweeps = 13
    mc.fcisolver.dmrg_switch_tol = 1.0
    mc.max_cycle_macro, mc.canonicalization = limit, False
    run_mc = getattr(mc, method)
    run_mc()
    assert not mc.converged and not mc.fcisolver._restart
    records = []
    run = adapter._core._run_integrals

    def record(*args: Any, **kwargs: Any) -> Any:
        opts = kwargs["opts"]
        records.append((opts.init_method, opts.max_sweeps))
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    mc.max_cycle_macro = 40
    run_mc(ci0=False)
    assert records[0] == ("random", 13)
    assert mc.converged and not mc.fcisolver._restart
    h1, ecore = mc.get_h1eff()
    mc.fcisolver.kernel(h1, mc.get_h2eff(), 2, mc.nelecas, ci0=False, ecore=ecore)
    assert records[-1] == ("random", 13)


@pytest.mark.parametrize("explicit_path", [False, True])
@pytest.mark.parametrize("copy_kind", ["state_average", "shallow"])
def test_solver_copy_cannot_reuse_an_overwritten_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit_path: bool, copy_kind: str
) -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver = DMRGCI(
        mf.mol,
        max_bond_dims=(8,),
        chkp=tmp_path / "shared.h5" if explicit_path else None,
        execution=vm.Execution(cpu_threads=1),
    )
    mc.canonicalization = False
    energy = mc.mc2step()[0]
    if copy_kind == "state_average":
        other = mcscf.state_average(mc, [0.5, 0.5])
        other.mc2step()
    else:
        other = copy.copy(mc.fcisolver)
        other.nroots = 2
        h1, ecore = mc.get_h1eff()
        other.kernel(h1, mc.get_h2eff(), 2, mc.nelecas, ecore=ecore)
    captured = []
    run = adapter._core._run_integrals

    def record(*args: Any, **kwargs: Any) -> Any:
        result, error = run(*args, **kwargs)
        captured.append("chkp" if result.restart == vm.RestartKind.STARTED else "random")
        return result, error

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    assert abs(mc.mc2step()[0] - energy) < 1e-8
    assert captured[0] == ("random" if explicit_path else "chkp")


@pytest.mark.parametrize("method", ["kernel", "mc2step"])
def test_fci_first_mixed_average_macro_limit_leaves_no_pending_request(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    mc = DMRGSCF(mf, 2, 2, maxM=8)
    dmrg = mc.fcisolver
    dmrg.spin, dmrg.dmrg_switch_tol, dmrg.max_sweeps = 2, 1.0, 13
    exact = fci.direct_spin1.FCI(mf.mol)
    exact.spin = 0
    mc.state_average_mix_([exact, dmrg], [0.5, 0.5])
    assert not isinstance(mc.fcisolver, DMRGCI)
    mc.canonicalization, mc.max_cycle_macro = False, 1
    run_mc = getattr(mc, method)
    run_mc()
    assert not mc.converged and not dmrg._restart
    records = []
    run = adapter._core._run_integrals

    def record(*args: Any, **kwargs: Any) -> Any:
        opts = kwargs["opts"]
        records.append((opts.init_method, opts.max_sweeps))
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    run_mc(ci0=[mc.ci[0], False])
    assert records[0] == ("random", 13)


def test_two_copied_mixed_children_keep_private_warm_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    base = DMRGCI(mf.mol, max_bond_dims=(8,), execution=vm.Execution(cpu_threads=1))
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver, mc.canonicalization = base, False
    mc.mc2step()
    first, second = copy.copy(base), copy.copy(base)
    second.spin, second._explicit_spin = 2, True
    mc.state_average_mix_([first, second], [0.5, 0.5])
    mc.ci, mc.callback = None, None
    mc.mc2step()
    assert len({first._latest[0], second._latest[0], base._latest[0]}) == 3
    captured = []
    run = adapter._core._run_integrals

    def record(*args, **kwargs):
        opts = kwargs["opts"]
        result, error = run(*args, **kwargs)
        captured.append(
            (
                "chkp" if result.restart == vm.RestartKind.STARTED else opts.init_method,
                opts.checkpoint_start.path if opts.checkpoint_start else opts.init_chkp,
            )
        )
        return result, error

    monkeypatch.setattr(adapter._core, "_run_integrals", record)
    mc.mc2step()
    assert captured == [("chkp", first._latest[0]), ("chkp", second._latest[0])]


@pytest.mark.parametrize("method", ["kernel", "mc2step"])
def test_failed_casscf_solve_does_not_leave_a_restart_request(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    mc = DMRGSCF(mf, 2, 2, maxM=8)
    mc.fcisolver.dmrg_switch_tol = 1.0
    mc.canonicalization = False
    run = adapter._core._run_integrals
    records = []

    def fail_on_restart(*args, **kwargs):
        opts = kwargs["opts"]
        limit = opts.checkpoint_start.max_sweeps if opts.checkpoint_start else opts.max_sweeps
        records.append(limit)
        if limit == 8:
            failure = SimpleNamespace(
                status=vm.Status.RUNTIME_FAILED,
                restart=None,
                warnings=[],
                message="interrupted restart",
            )
            return failure, None
        return run(*args, **kwargs)

    monkeypatch.setattr(adapter._core, "_run_integrals", fail_on_restart)
    with pytest.raises(vm.RuntimeFailedError, match="interrupted restart"):
        getattr(mc, method)()
    assert 8 in records and not mc.fcisolver._restart
    monkeypatch.setattr(adapter._core, "_run_integrals", run)
    mc.max_cycle_macro = 1
    getattr(mc, method)(ci0=False)
    assert not mc.fcisolver._restart


def test_dmrgscf_spin_keyword_and_assigned_spin_give_the_triplet() -> None:
    mf = _rhf("Li 0 0 0; H 0 0 1.6")
    exact = mcscf.CASSCF(mf, 2, (2, 0))  # (2, 0): the triplet's M = 1 component
    exact.verbose = 0
    reference = exact.kernel()[0]
    keyword = DMRGSCF(mf, 2, 2, maxM=8, tol=1e-10, spin=2)
    assigned = DMRGSCF(mf, 2, 2, maxM=8, tol=1e-10)
    assigned.fcisolver.spin = 2  # survives PySCF's reset of the solver
    for mc in (keyword, assigned):
        mc.fcisolver.execution = vm.Execution(cpu_threads=1)
        assert mc.kernel()[0] == pytest.approx(reference, abs=1e-7)
        assert mc.fcisolver.spin == 2
    with pytest.raises(ValueError, match="incompatible with the electron projection"):
        DMRGSCF(mf, 2, 2, maxM=8, spin=1).kernel()


def test_dmrgscf_passes_execution_to_its_solver() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = DMRGSCF(mf, 2, 2, maxM=8, execution=vm.Execution(cpu_threads=1))
    assert mc.fcisolver.execution.cpu_threads == 1
    assert DMRGSCF(mf, 2, 2, maxM=8).fcisolver.execution.cpu_threads == 0


def test_dmrgscf_forwards_solver_keywords() -> None:
    mf = _rhf("H 0 0 0; H 0 0 0.74")
    mc = DMRGSCF(
        mf, 2, 2, maxM=8, max_sweeps=3, noise=(1e-3,), orbital_order=(1, 0), extrapolate="auto"
    )
    solver = mc.fcisolver
    assert solver.max_sweeps == 3 and tuple(solver.noise) == (1e-3,)
    assert tuple(solver.orbital_order) == (1, 0) and solver.extrapolate == "auto"
    assert DMRGSCF(mf, 2, 2, maxM=8).fcisolver.max_sweeps == DMRGCI().max_sweeps

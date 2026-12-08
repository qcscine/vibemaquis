#!/usr/bin/env python3
"""Writes the benchmark FCIDUMPs and their PySCF FCI reference energies.

For every system of systems.py: build the active-space Hamiltonian (or take the tracked
FCIDUMP), write it in C1 with MS2 = NELEC mod 2, read it back, and solve FCI from the
file for every target 2S. The references are what DMRG must reproduce, so each is
checked before it is recorded:

- <S^2> = S(S+1) and a small FCI residual;
- independently of the spin penalty: dense diagonalization of the whole determinant
  space (small sectors) or unpenalized Davidson roots filtered by <S^2>;
- the solution's energy with PySCF's in-memory active-space integrals equals its energy
  with the integrals read back from the FCIDUMP (integral and core-energy round trip), and
  the reference does not exceed the SCF energy (variational);
- closed forms: one electron (lowest eigenvalue of h) and the single configuration of
  maximal spin when every orbital is singly occupied;
- the known ground-state spin, and SCF orbital degeneracies cut by the active-space
  boundary (warnings: they make the Hamiltonian depend on an arbitrary rotation).

Usage: build_references.py [--systems REGEX] [--tier exact|truncated] [--output DIR]
Requires PySCF 2.13.1 (the version of the repository's other PySCF oracles).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from systems import SYSTEMS, System  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
PINNED_PYSCF = "2.13.1"

SPIN_TOLERANCE = 1e-6
RESIDUAL_TOLERANCE = 1e-5
ENERGY_TOLERANCE = 1e-8
DENSE_LIMIT = 4000  # determinants: diagonalize the whole sector
ROOTS_LIMIT = 2_000_000  # determinants: cross-check with unpenalized Davidson roots
DEGENERACY = 1e-5  # Hartree


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    """Repository-relative when inside the repository, else absolute."""
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def scf(system: System):
    from pyscf import gto, scf

    mol = gto.M(
        atom=[(symbol, xyz) for symbol, xyz in system.atom],
        basis=system.basis,
        charge=system.charge,
        spin=system.scf_spin,
        unit="angstrom",
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(mol) if system.scf_spin == 0 else scf.ROHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 300
    mf.level_shift = 0.2
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{system.name}: SCF did not converge")
    return mol, mf


def active_space(system: System, mf, warnings: list[str]):
    """Returns (ncas, nelecas, mo_coeff, ncore)."""
    from pyscf.mcscf import avas

    if system.avas:
        ncas, nelecas, mo = avas.avas(mf, list(system.avas), canonicalize=True, verbose=0)
        nelecas = int(round(float(np.sum(nelecas)) if np.ndim(nelecas) else nelecas))
        ncore = (mf.mol.nelectron - nelecas) // 2
        return int(ncas), nelecas, mo, ncore
    ncore = (mf.mol.nelectron - system.nelecas) // 2
    energies = np.asarray(mf.mo_energy)
    for below, above in ((ncore - 1, ncore), (ncore + system.ncas - 1, ncore + system.ncas)):
        if 0 <= below and above < len(energies):
            gap = abs(energies[above] - energies[below])
            if gap < DEGENERACY:
                warnings.append(
                    f"active-space boundary between orbitals {below} and {above} cuts a "
                    f"degenerate set (gap {gap:.1e} Eh)"
                )
    return system.ncas, system.nelecas, mf.mo_coeff, ncore


def write_fcidump(system: System, path: Path, warnings: list[str]) -> tuple[dict, tuple]:
    """Builds the system's active space and writes it.

    Returns the SCF metadata and PySCF's in-memory active-space integrals (h1, h2, ecore),
    against which the file is checked.
    """
    from pyscf import ao2mo, mcscf
    from pyscf.tools import fcidump

    mol, mf = scf(system)
    ncas, nelecas, mo, ncore = active_space(system, mf, warnings)
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.mo_coeff = mo
    h1, ecore = mc.get_h1eff(mo)
    # Each unique element once (a 4-fold export writes mirrored elements that can differ in
    # the last bit).
    h2 = ao2mo.restore(8, mc.get_h2eff(mo), ncas)
    fcidump.from_integrals(
        str(path), h1, h2, ncas, nelecas, nuc=ecore, ms=nelecas % 2, orbsym=[1] * ncas
    )
    meta = {
        "method": type(mf).__name__,
        "energy": float(mf.e_tot),
        "spin_twice": system.scf_spin,
        "basis": system.basis,
        "ncore": ncore,
        "active_space": "avas " + ",".join(system.avas) if system.avas else "canonical",
    }
    return meta, (h1, h2, float(ecore))


def sector(nelec: int, spin_twice: int) -> tuple[int, int]:
    return (nelec + spin_twice) // 2, (nelec - spin_twice) // 2


def spin_square(c, norb: int, electrons: tuple[int, int]) -> float:
    from pyscf import fci

    return float(fci.spin_op.spin_square0(c, norb, electrons)[0])


def solve(h1, h2, ecore, norb, nelec, spin_twice, seed):
    """Penalized lowest state of total spin S; energies exclude the penalty.

    A single-root Davidson starts from the lowest-energy determinants and keeps their
    spatial symmetry, so it can converge to an excited state when the ground state has
    another symmetry (stretched H2O: the triplet 5.6e-5 Eh too high). A block of roots
    spans several symmetries; it grows while degenerate multiplets (atoms) keep the lowest
    root of the right spin from converging.
    """
    from pyscf import fci

    electrons = sector(nelec, spin_twice)
    na, nb = (math.comb(norb, n) for n in electrons)
    s = spin_twice / 2.0
    target = s * (s + 1.0)
    started = time.perf_counter()
    for nroots in (4, 16, 32):
        nroots = min(nroots, na * nb)
        base = fci.direct_spin1.FCI()
        base.conv_tol = 1e-11
        base.max_cycle = 1000
        base.max_space = 8 if na * nb > 50_000_000 else 16
        solver = fci.addons.fix_spin_(base, shift=1.0, ss=target)
        # A random component reaches every spatial symmetry the Hamiltonian conserves.
        hdiag = base.make_hdiag(h1, h2, norb, electrons)
        guesses = [
            np.asarray(g).ravel() for g in base.get_init_guess(norb, electrons, nroots, hdiag)
        ]
        rng = np.random.default_rng(seed)
        ci0 = []
        for guess in guesses:
            noise = rng.standard_normal(guess.size)
            vector = guess + 1e-3 * noise / np.linalg.norm(noise)
            ci0.append((vector / np.linalg.norm(vector)).reshape(na, nb))
        _, vectors = solver.kernel(
            h1, h2, norb, electrons, ci0=ci0 if nroots > 1 else ci0[0], nroots=nroots, ecore=ecore
        )
        if nroots == 1:
            vectors, converged = [vectors], [solver.converged]
        else:
            converged = list(solver.converged)
        candidates = []
        for vector, ok in zip(vectors, converged):
            c = np.asarray(vector).reshape(na, nb)
            if abs(spin_square(c, norb, electrons) - target) < 1e-4:
                energy = float(base.energy(h1, h2, c, norb, electrons)) + ecore
                candidates.append((energy, bool(ok), c))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            energy, ok, c = candidates[0]
            next_energy = candidates[1][0] if len(candidates) > 1 else None
            if ok or nroots == min(32, na * nb):
                break
    seconds = time.perf_counter() - started
    h2eff = base.absorb_h1e(h1, h2, norb, electrons, 0.5)
    hc = base.contract_2e(h2eff, c, norb, electrons)
    residual = float(np.linalg.norm(hc - (energy - ecore) * c))
    return c, {
        "energy": energy,
        "s2": spin_square(c, norb, electrons),
        "residual": residual,
        "converged": ok,
        "next_energy": next_energy,  # the next state of this spin in the block, if any
        "nroots": nroots,
        "ndet": na * nb,
        "seconds": seconds,
    }


def lowest_of_spin(energies, vectors, norb, electrons, target):
    for energy, vector in sorted(zip(energies, vectors), key=lambda item: item[0]):
        if abs(spin_square(vector, norb, electrons) - target) < 1e-4:
            return float(energy)
    return None


def independent(h1, h2, ecore, norb, nelec, spin_twice) -> dict | None:
    """The lowest state of spin S without the penalty: dense or several Davidson roots."""
    from pyscf import fci

    electrons = sector(nelec, spin_twice)
    na, nb = (math.comb(norb, n) for n in electrons)
    ndet = na * nb
    s = spin_twice / 2.0
    target = s * (s + 1.0)
    if ndet <= DENSE_LIMIT:
        addresses, h = fci.direct_spin1.pspace(h1, h2, norb, electrons, np=ndet)
        values, vecs = np.linalg.eigh(h)
        vectors = []
        for k in range(len(values)):
            c = np.zeros(ndet)
            c[addresses] = vecs[:, k]
            vectors.append(c.reshape(na, nb))
        energy = lowest_of_spin(values, vectors, norb, electrons, target)
        return {
            "method": "dense",
            "energy": None if energy is None else energy + ecore,
            "sector_lowest": float(values[0]) + ecore,
        }
    if ndet <= ROOTS_LIMIT:
        solver = fci.direct_spin1.FCI()
        solver.conv_tol = 1e-11
        solver.max_cycle = 500
        nroots = min(8, ndet)
        values, vectors = solver.kernel(h1, h2, norb, electrons, nroots=nroots)
        energy = lowest_of_spin(values, vectors, norb, electrons, target)
        return {
            "method": f"davidson_{nroots}_roots",
            "energy": None if energy is None else float(energy) + ecore,
            "sector_lowest": float(np.min(values)) + ecore,
        }
    return None


def closed_form(h1, h2, ecore, norb, nelec, spin_twice) -> float | None:
    from pyscf import ao2mo

    if nelec == 1:
        return float(np.linalg.eigvalsh(h1)[0]) + ecore
    if nelec == norb and spin_twice == norb:
        eri = ao2mo.restore(1, h2, norb)
        energy = float(np.trace(h1))
        for i in range(norb):
            for j in range(norb):
                if i != j:
                    energy += 0.5 * (eri[i, i, j, j] - eri[i, j, j, i])
        return energy + ecore
    return None


def check(checks: dict, name: str, ok: bool, **values) -> None:
    checks[name] = {"pass": bool(ok), **values}


def build(system: System, output: Path) -> dict:
    from pyscf.tools import fcidump

    warnings: list[str] = []
    meta: dict = {}
    memory = None
    if system.fcidump:
        path = ROOT / system.fcidump
    else:
        path = output / f"{system.name}.fcidump"
        meta, memory = write_fcidump(system, path, warnings)
    data = fcidump.read(str(path), verbose=False)
    norb, nelec, ecore = int(data["NORB"]), int(data["NELEC"]), float(data["ECORE"])
    h1, h2 = np.asarray(data["H1"]), np.asarray(data["H2"])
    entry = {
        "description": system.description,
        "tier": system.tier,
        "fcidump": relative(path),
        "sha256": sha256(path),
        "norb": norb,
        "nelec": nelec,
        "ms2": int(data["MS2"]),
        "scf": meta or None,
        "expect_ground_spin": system.expect_ground_spin,
        "warnings": warnings,
        "spins": {},
    }
    for spin_twice in system.spins:
        vector, result = solve(h1, h2, ecore, norb, nelec, spin_twice, seed=1000 + spin_twice)
        s = spin_twice / 2.0
        checks: dict = {}
        check(checks, "converged", result["converged"])
        check(checks, "spin", abs(result["s2"] - s * (s + 1.0)) < SPIN_TOLERANCE, s2=result["s2"])
        check(checks, "residual", result["residual"] < RESIDUAL_TOLERANCE, value=result["residual"])
        other = independent(h1, h2, ecore, norb, nelec, spin_twice)
        if other is not None:
            found = other["energy"]
            check(
                checks,
                "independent",
                found is not None and abs(found - result["energy"]) < ENERGY_TOLERANCE,
                method=other["method"],
                energy=found,
            )
            # The M = S sector's lowest state has spin >= S, so it cannot lie above E(S).
            check(
                checks,
                "sector_bound",
                other["sector_lowest"] <= result["energy"] + ENERGY_TOLERANCE,
                sector_lowest=other["sector_lowest"],
            )
        exact = closed_form(h1, h2, ecore, norb, nelec, spin_twice)
        if exact is not None:
            check(checks, "closed_form", abs(exact - result["energy"]) < 1e-9, energy=exact)
        if memory is not None:
            # The same vector's energy with PySCF's in-memory active-space integrals: the
            # file must carry them and the core energy exactly. (A second CASCI solve is no
            # check: PySCF's default single root misses N2 at 1.8 A by 0.84 Eh.)
            from pyscf import fci

            h1m, h2m, ecorem = memory
            electrons = sector(nelec, spin_twice)
            in_memory = float(fci.direct_spin1.energy(h1m, h2m, vector, norb, electrons)) + ecorem
            check(
                checks,
                "fcidump_round_trip",
                abs(in_memory - result["energy"]) < 1e-10,
                energy=in_memory,
            )
        if meta and spin_twice == system.scf_spin:
            check(
                checks,
                "below_scf",
                result["energy"] <= meta["energy"] + ENERGY_TOLERANCE,
                scf_energy=meta["energy"],
            )
        result["checks"] = checks
        entry["spins"][str(spin_twice)] = result
        failed = [name for name, value in checks.items() if not value["pass"]]
        print(
            f"  2S={spin_twice}: E={result['energy']:.12f} <S^2>={result['s2']:.8f} "
            f"ndet={result['ndet']} {result['seconds']:.1f}s"
            + (f"  FAILED {failed}" if failed else ""),
            flush=True,
        )
    if system.expect_ground_spin is not None:
        lowest = min(entry["spins"], key=lambda k: entry["spins"][k]["energy"])
        if int(lowest) != system.expect_ground_spin:
            warnings.append(
                f"lowest computed spin is 2S={lowest}, expected 2S={system.expect_ground_spin}"
            )
    for warning in warnings:
        print(f"  warning: {warning}", flush=True)
    return entry


def main() -> int:
    import pyscf

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--systems", default=".*", help="regular expression on system names")
    parser.add_argument("--tier", choices=("exact", "truncated"), help="only this tier")
    parser.add_argument("--output", type=Path, default=DATA)
    arguments = parser.parse_args()
    if pyscf.__version__ != PINNED_PYSCF:
        print(f"warning: PySCF {pyscf.__version__}, references are pinned to {PINNED_PYSCF}")
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    references_path = output / "references.json"
    references = (
        json.loads(references_path.read_text()) if references_path.exists() else {"systems": {}}
    )
    references["pyscf_version"] = pyscf.__version__
    selected = [
        s
        for s in SYSTEMS
        if re.search(arguments.systems, s.name) and arguments.tier in (None, s.tier)
    ]
    failures = 0
    for system in selected:
        print(f"{system.name}: {system.description}", flush=True)
        entry = build(system, output)
        entry["generated"] = datetime.date.today().isoformat()
        references["systems"][system.name] = entry
        failures += sum(
            not check["pass"]
            for spin in entry["spins"].values()
            for check in spin["checks"].values()
        )
        references["systems"] = dict(sorted(references["systems"].items()))
        references_path.write_text(json.dumps(references, indent=1) + "\n")
    print(f"{len(selected)} systems, {failures} failed checks; wrote {relative(references_path)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

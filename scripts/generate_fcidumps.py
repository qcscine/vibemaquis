#!/usr/bin/env python3
"""Writes the tracked test and benchmark FCIDUMPs from their PySCF recipes.

- tests/data/c2-ccpvdz-cas{44,66,88}.fcidump: C2 at 1.2425 Angstrom, cc-pVDZ, RHF with
  D2h-adapted orbitals; CASCI integrals of the canonical active space (frozen doubly occupied
  core below it).
- tests/data/h16-sto3g-lowdin-1.8bohr.fcidump: linear H16, 1.8 bohr spacing, STO-3G, every
  Loewdin-orthogonalized atomic orbital active.
- benchmarks/perf/n2/n2-cas1428-ccpvdz-r2.118.fcidump: N2 at 2.118 bohr, cc-pVDZ, RHF with
  D2h-adapted orbitals (fixing the rotation inside degenerate pi pairs), every orbital
  active, in orbital-energy order.

All are written in C1 (every ORBSYM 1) with MS2 = 0, each unique integral once. With D2h
orbitals, integrals below 1e-10 (symmetry-forbidden, numerically zero) are left out.
Usage: generate_fcidumps.py (from the repository root; needs PySCF 2.13 or later)
"""

from __future__ import annotations

import os
from pathlib import Path

# One BLAS thread: threaded reductions change the last bits, and the files are bit-reproducible.
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pyscf import ao2mo, gto, lo, mcscf, scf  # noqa: E402
from pyscf.tools import fcidump  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    return mf


def write(path: Path, h1, h2, norb: int, nelec: int, ecore: float, tol: float = 1e-15) -> None:
    h2 = ao2mo.restore(8, h2, norb)
    fcidump.from_integrals(
        str(path), h1, h2, norb, nelec, nuc=ecore, ms=0, orbsym=[1] * norb, tol=tol
    )
    print(path.relative_to(ROOT))


def c2() -> None:
    mol = gto.M(atom="C 0 0 0; C 0 0 1.2425", basis="cc-pvdz", symmetry=True, verbose=0)
    mf = rhf(mol)
    for n in (4, 6, 8):
        mc = mcscf.CASCI(mf, n, n)
        h1, ecore = mc.get_h1eff()
        path = ROOT / f"tests/data/c2-ccpvdz-cas{n}{n}.fcidump"
        write(path, h1, mc.get_h2eff(), n, n, ecore, tol=1e-10)


def h16() -> None:
    mol = gto.M(
        atom=[("H", (0, 0, 1.8 * i)) for i in range(16)], unit="bohr", basis="sto-3g", verbose=0
    )
    c = lo.orth_ao(mol, "lowdin")
    h1 = c.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ c
    write(
        ROOT / "tests/data/h16-sto3g-lowdin-1.8bohr.fcidump",
        h1,
        ao2mo.kernel(mol, c),
        16,
        16,
        mol.energy_nuc(),
    )


def n2() -> None:
    mol = gto.M(atom="N 0 0 0; N 0 0 2.118", unit="bohr", basis="cc-pvdz", symmetry=True, verbose=0)
    c = rhf(mol).mo_coeff
    h1 = c.T @ (mol.intor("int1e_kin") + mol.intor("int1e_nuc")) @ c
    write(
        ROOT / "benchmarks/perf/n2/n2-cas1428-ccpvdz-r2.118.fcidump",
        h1,
        ao2mo.kernel(mol, c),
        c.shape[1],
        14,
        mol.energy_nuc(),
        tol=1e-10,
    )


if __name__ == "__main__":
    c2()
    h16()
    n2()

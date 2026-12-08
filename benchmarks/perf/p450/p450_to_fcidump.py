#!/usr/bin/env python3
"""Writes the P450 CAS(63,58) FCIDUMP from Goings et al.'s active-space Hamiltonian X_spin5.h5."""

import sys

import h5py
from pyscf import ao2mo
from pyscf.tools import fcidump

source = sys.argv[1] if len(sys.argv) > 1 else "X_spin5.h5"
target = sys.argv[2] if len(sys.argv) > 2 else "p450-cas63-58.fcidump"
with h5py.File(source) as f:
    h1 = f["h1"][()]
    eri = f["eri"][()]
    ecore = float(f["ecore"][()])
    nalpha, nbeta = int(f["active_nalpha"][()]), int(f["active_nbeta"][()])
norb = h1.shape[0]
fcidump.from_integrals(
    target,
    h1,
    ao2mo.restore(8, eri, norb),
    norb,
    nalpha + nbeta,
    nuc=ecore,
    ms=nalpha - nbeta,
    tol=1e-12,
)
print(f"{target}: norb={norb} nelec={nalpha + nbeta} ms2={nalpha - nbeta}")

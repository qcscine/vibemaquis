"""Writes an 8-fold FCIDUMP (C1) from an OpenFermion resource-estimates HDF5 file
(eri: chemist (ij|kl), h0: one-body, optional ecore)."""

import sys

import h5py
import numpy as np

source, target, nelec, ms2 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
with h5py.File(source) as f:
    eri = f["eri"][()]
    h0 = f["h0"][()]
    ecore = float(f["ecore"][()]) if "ecore" in f else 0.0
n = h0.shape[0]
assert eri.shape == (n, n, n, n)
assert np.abs(eri - eri.transpose(1, 0, 2, 3)).max() == 0.0
assert np.abs(eri - eri.transpose(2, 3, 0, 1)).max() == 0.0
assert np.abs(h0 - h0.T).max() == 0.0
lines = []
pairs = [(i, j) for i in range(n) for j in range(i + 1)]
for a, (i, j) in enumerate(pairs):
    for k, m in pairs[: a + 1]:
        v = eri[i, j, k, m]
        if v != 0.0:
            lines.append(f" {float(v)!r} {i + 1:4d} {j + 1:4d} {k + 1:4d} {m + 1:4d}\n")
for i in range(n):
    for j in range(i + 1):
        v = h0[i, j]
        if v != 0.0:
            lines.append(f" {float(v)!r} {i + 1:4d} {j + 1:4d}    0    0\n")
lines.append(f" {ecore!r}    0    0    0    0\n")
with open(target, "w") as out:
    out.write(f" &FCI NORB={n:4d},NELEC={nelec},MS2={ms2},\n")
    out.write("  ORBSYM=" + "1," * n + "\n")
    out.write("  ISYM=1,\n &END\n")
    out.writelines(lines)
print(f"{target}: norb={n} nelec={nelec} ms2={ms2} entries={len(lines)} ecore={ecore}")

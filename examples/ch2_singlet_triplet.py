"""Singlet-triplet gap of CH2 (CAS(6,6)): one run per spin state."""

from pathlib import Path

import vibemaquis as vm

fcidump = Path(__file__).resolve().parents[1] / "benchmarks/accuracy/data/ch2_cas66.fcidump"
HARTREE_TO_KCAL = 627.5095

energy = {}
for name, spin_twice in (("singlet", 0), ("triplet", 2)):
    opts = vm.DMRGOpts(sector=vm.SU2Sector(spin_twice=spin_twice), max_bond_dims=(64,))
    energy[name] = vm.run(fcidump, opts).roots[0].energy
    print(f"{name}: {energy[name]:.6f} Eh")

gap = energy["singlet"] - energy["triplet"]
print(f"gap: {gap * HARTREE_TO_KCAL:.1f} kcal/mol")

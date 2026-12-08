"""Orbital entanglement of naphthalene (pi space, CAS(10,10)) and the automatic orbital order.

The Fiedler order, computed from the mutual information, places strongly entangled orbitals next
to each other, so a small bond dimension reaches a lower energy.
"""

from pathlib import Path

import numpy as np
import vibemaquis as vm

fcidump = Path(__file__).resolve().parents[1] / "benchmarks/accuracy/data/naphthalene_pi.fcidump"
noise = (1e-2, 1e-3, 1e-4, 1e-5)  # keeps small bond dimensions out of local minima

state = vm.run(fcidump, vm.DMRGOpts(max_bond_dims=(64,), noise=noise)).roots[0].wf
info = vm.orb_q_info(state)
print("one-orbital entropies:", np.round(info.s1, 3))
print("Fiedler order:", list(info.fiedler_order))

for name, order in (("input order", None), ("Fiedler order", list(info.fiedler_order))):
    opts = vm.DMRGOpts(max_bond_dims=(12,), orbital_order=order, noise=noise)
    print(f"{name}: {vm.run(fcidump, opts).roots[0].energy:.6f} Eh at D = 12")

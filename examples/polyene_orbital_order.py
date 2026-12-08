"""Automatic orbital order for localized pi orbitals of decapentaene (CAS(10,10)).

The cost C2 = sum_ij I_ij (p_i - p_j)^2 is small when entangled orbitals sit close together on
the chain (I_ij is their mutual information, p_i their position).
"""

from pathlib import Path

import numpy as np
import vibemaquis as vm

figures = Path(__file__).resolve().parents[1] / "docs/_static/figures"
fcidump = figures / "polyene-orbital-entanglement.fcidump"

state = vm.run(fcidump, vm.DMRGOpts(max_bond_dims=(256,))).roots[0].wf
info = vm.orb_q_info(state)


def c2(order):
    position = np.argsort(order)
    distance = position[:, None] - position[None, :]
    return np.sum(np.triu(info.mutual_info * distance**2, 1))


for name, order in (("input order", list(range(10))), ("Fiedler order", list(info.fiedler_order))):
    print(f"{name}: {order}  C2 = {c2(order):.2f}")

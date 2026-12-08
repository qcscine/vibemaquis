"""Choosing an active space from orbital entropies (decapentaene, 12-orbital candidate space).

Orbitals with a large entropy are strongly correlated and belong in the active space. Here the ten
pi orbitals are kept and the two sigma orbitals dropped.
"""

from pathlib import Path

import numpy as np
import vibemaquis as vm

fcidump = Path(__file__).resolve().parents[1] / "docs/_static/figures/polyene-active-space.fcidump"

state = vm.run(fcidump, vm.DMRGOpts(max_bond_dims=(256,))).roots[0].wf
entropies = vm.orb_q_info(state).s1
print("one-orbital entropies:", np.round(entropies, 3))

selected = np.flatnonzero(entropies > 0.1 * entropies.max())  # above 10% of the largest
print("active orbitals:", selected.tolist())

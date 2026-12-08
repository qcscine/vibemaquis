"""The three lowest singlet states of benzene (pi space, CAS(6,6)).

Excited states can be computed together (state-averaged) or one after another (sequential).
"""

from pathlib import Path

import vibemaquis as vm

fcidump = Path(__file__).resolve().parents[1] / "benchmarks/accuracy/data/benzene_pi.fcidump"
HARTREE_TO_EV = 27.211386

for method in (vm.MultiRootMethod.STATE_AVG, vm.MultiRootMethod.SEQUENTIAL):
    opts = vm.DMRGOpts(max_bond_dims=(64,), nroots=3, excited_method=method)
    energies = [root.energy for root in vm.run(fcidump, opts).roots]

    print(method.name)
    for k, energy in enumerate(energies):
        excitation = (energy - energies[0]) * HARTREE_TO_EV
        print(f"  S{k}: {energy:.6f} Eh  ({excitation:.3f} eV)")

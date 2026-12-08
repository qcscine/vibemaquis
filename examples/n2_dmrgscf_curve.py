"""N2 dissociation curve with DMRG-SCF: CASSCF(10,8)/cc-pVDZ with VibeMaquis as the solver."""

from pyscf import gto, mcscf, scf
from vibemaquis.pyscf import DMRGSCF

orbitals = None
for distance in (1.0, 1.1, 1.3, 1.6, 2.0, 2.5):
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {distance}", basis="cc-pvdz", verbose=0)
    mf = scf.RHF(mol).run()
    mc = DMRGSCF(mf, 8, 10, maxM=128)
    if orbitals is not None:  # start from the previous geometry's orbitals
        orbitals = mcscf.project_init_guess(mc, orbitals)
    energy = mc.kernel(orbitals)[0]
    orbitals = mc.mo_coeff
    print(f"{distance:.1f} Å  {energy:.6f} Eh")

# Examples

Small examples that each show one feature. Each runs in a few minutes on a laptop.

Run them from the repository root. The Python examples need PySCF (`pip install ".[pyscf]"`). The
TOML inputs run with the command-line tool, for example `vibemaquis examples/ch2-triplet.toml`.

| Example | What it shows |
|---|---|
| [`n2_dmrgscf_curve.py`](n2_dmrgscf_curve.py) | DMRG as the CASSCF solver in PySCF: the N₂ dissociation curve |
| [`ch2_singlet_triplet.py`](ch2_singlet_triplet.py), [`ch2-singlet.toml`](ch2-singlet.toml), [`ch2-triplet.toml`](ch2-triplet.toml) | Choosing the spin state directly: singlet and triplet CH₂ |
| [`h14-extrapolation.toml`](h14-extrapolation.toml) | Extrapolating the energy to zero discarded weight |
| [`naphthalene_entanglement.py`](naphthalene_entanglement.py) | Orbital entropies and automatic orbital ordering |
| [`benzene_excited_states.py`](benzene_excited_states.py) | The three lowest singlet states of benzene |
| [`polyene_orbital_order.py`](polyene_orbital_order.py) | Orbital ordering for a polyene (the figure in the docs) |
| [`polyene_active_space.py`](polyene_active_space.py) | Automatic active-space selection from orbital entropies |

Most integral files come from [`benchmarks/accuracy`](../benchmarks/README.md#accuracy). The polyene ones
come from the docs figures.

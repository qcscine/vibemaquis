<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/qcscine/vibemaquis/main/docs/_static/vibemaquis-logo-dark.png">
    <img alt="VibeMaquis" src="https://raw.githubusercontent.com/qcscine/vibemaquis/main/docs/_static/vibemaquis-logo-light.png" width="480">
  </picture>
</h1>

<p align="center">
  <b>Spin-adapted GPU-accelerated DMRG for quantum chemistry.</b>
</p>

VibeMaquis is a GPU-accelerated spin-adapted SU(2) DMRG solver for quantum-chemistry Hamiltonians, driven by a TOML file, from Python, or as a PySCF CASCI/CASSCF solver.

> [!WARNING]
> VibeMaquis is in active development. Input options, interfaces, and output formats may still
> change between versions.

## Features

- **Spin-adapted DMRG** with SU(2) symmetry and Abelian point groups
- **Ground and excited states**, state-averaged or sequential roots
- **Properties:** one-, two- and three-particle RDMs, transition RDMs, orbital entropies
  and mutual information
- **Convenience features:** orbital ordering (Fiedler) and energy extrapolation to
  zero discarded weight
- **NVIDIA GPUs:** one or several GPUs, on one node or across nodes, with support for AMD GPUs in progress
- **Three ways to run it:** a command-line program, a Python package, and a CASCI/CASSCF solver for [PySCF](https://pyscf.org)

## Installation

You need a C++20 compiler, CMake 3.25+, BLAS/LAPACK, and HDF5.
GPU builds also need CUDA 13 and NCCL.
The [quickstart](https://scine.ethz.ch/vibemaquis/docs/latest#installation) lists the exact versions.

**Python package** (includes the command-line program):

```sh
git clone https://github.com/qcscine/vibemaquis.git
cd vibemaquis
# Add `CMAKE_ARGS="-DVM_ENABLE_CUDA=ON"` to the pip command below to enable GPU support,
# without it, VibeMaquis only builds the CPU backend, useful for development and testing
python -m pip install ".[pyscf]"
```

**Command-line program only:**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # -DVM_ENABLE_CUDA=ON for GPU support
cmake --build build                                 # the executable is build/vibemaquis
```

## Quick start

Write an input TOML file next to your FCIDUMP (e.g., n2.fcidump):

```toml
[input]
fcidump = "n2.fcidump"

[dmrg.bond_dims]
max = [128, 256]   # bond dimension per sweep, the last one repeats

[dmrg.sweeps]
max = 10           # sweep limit; the run stops earlier once the energy converges

# [dmrg.execution]
# backend = "cuda"   # with a CUDA build: run on the GPUs
```

With the command-line-only build above, run:

```sh
build/vibemaquis n2.toml
```

The Python installation puts `vibemaquis` on PATH, so run `vibemaquis n2.toml` instead.
The results are written to a YAML file next to the input.

**From Python:**

```python
import vibemaquis as vm

result = vm.run(
  "n2.fcidump",
  vm.DMRGOpts(
    max_sweeps=10,
    max_bond_dims=(128, 256),
    # execution=vm.Execution(backend="cuda"),  # with a CUDA build: run on the GPUs
  ),
)
print(result.roots[0].energy)
```

**As a PySCF active-space solver:**

```python
from pyscf import gto, scf, mcscf
from vibemaquis.pyscf import DMRGCI
import vibemaquis as vm

mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="cc-pvdz")
mf = scf.RHF(mol).run()
mc = mcscf.CASSCF(mf, 6, 6).set(
    fcisolver=DMRGCI(
        mol,
        max_sweeps=10,
        max_bond_dims=(128,),
        # execution=vm.Execution(backend="cuda"),  # with a CUDA build: run on the GPUs
    )
).run()
dm1, dm2 = vm.rdm12(mc.ci.wf)
info = vm.orb_q_info(mc.ci.wf)  # contains orbital entropies, mutual information and more
```

## Learn more

- **[Documentation](https://scine.ethz.ch/vibemaquis/docs/latest)**: installation, every input setting, the Python and PySCF interfaces, and the theory behind them
- **[Examples](https://github.com/qcscine/vibemaquis/blob/main/examples/README.md)**: small, ready-to-run calculations

## How to cite

If you have found VibeMaquis helpful in your research, please cite:

> K. Szenes and M. Reiher, *When the Code Writes Itself: AI Agents Are Reshaping the
> Development of Complex Software in Quantum Chemistry*, arXiv:2612.15591 (2026).
> [doi:10.48550/arXiv.2612.15591](https://doi.org/10.48550/arXiv.2612.15591)

## Support and contact

For questions, bug reports, and support, feel free to open an issue on GitHub or contact the SCINE team at [scine@ethz.ch](mailto:scine@ethz.ch).

## License

© 2026 ETH Zurich, Department of Chemistry and Applied Biosciences, Reiher Group.
Created by: Kalman Szenes.

VibeMaquis is released under the [BSD 3-Clause License](https://github.com/qcscine/vibemaquis/blob/main/LICENSE).
Bundled third-party components keep their own licenses (see [`THIRD_PARTY_NOTICES.md`](https://github.com/qcscine/vibemaquis/blob/main/THIRD_PARTY_NOTICES.md)).

# Quickstart

VibeMaquis is a spin-adapted SU(2) DMRG solver for quantum-chemistry Hamiltonians, on NVIDIA
GPUs, driven by a TOML file, from Python, or as a PySCF CASCI/CASSCF solver.

```{note}
VibeMaquis is in active development. Input options, interfaces and output formats may still
change between versions.
```

## Installation

:::{dropdown} Build requirements

Build from the repository root with these *dependencies*:

- Toolchain:
  - **C++20 compiler**:
    - GCC 11+
    - Clang 16+ with libstdc++ 11+ or libc++ 20+
    - On macOS: Xcode 16.3+ or Homebrew LLVM
  - **CMake 3.25+**
  - **Git**
- Libraries and development headers:
  - **BLAS/LAPACK** (OpenBLAS, MKL, or Accelerate on macOS 15+)
  - **HDF5**
- NVIDIA GPU builds:
  - **CUDA 13+** (cuBLAS, cuSOLVER)
  - **NCCL 2.23+** with headers
  - GPU **compute capability 8.0+**
  - **MPI** for multi-node runs
- Fetched automatically by CMake:
  - **Wigner symbols**: [libwignernj](https://github.com/susilehtola/libwignernj)
  - **Input**: [toml++](https://github.com/marzer/tomlplusplus)
  - **Output**: [yaml-cpp](https://github.com/jbeder/yaml-cpp)
  - **Parallel algorithms**: [CCCL](https://github.com/NVIDIA/cccl) for CPU builds (CUDA builds use the toolkit's CCCL)
  - **Testing**: [Catch2](https://github.com/catchorg/Catch2) when tests are enabled

:::

::::{tab-set}
:::{tab-item} NVIDIA GPU
:sync: cuda
Add `-DVM_ENABLE_MPI=ON` to run on several nodes.
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVM_ENABLE_CUDA=ON
cmake --build build
```
Without a GPU on the build machine, set `-DCMAKE_CUDA_ARCHITECTURES` (`80` A100, `90` H100/GH200).
NCCL is found through pkg-config or `NCCL_ROOT`.
:::
:::{tab-item} CPU
:sync: cpu
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```
:::
:::{tab-item} Python
:sync: python
Requires Python 3.11+ and the native compiler, BLAS/LAPACKE and HDF5 dependencies above.
pip installs NumPy and the isolated build requirements automatically.
```sh
python -m pip install .
# Optional PySCF support for the DMRGCI solver: python -m pip install ".[pyscf]"
CMAKE_ARGS="-DVM_ENABLE_CUDA=ON" python -m pip install .   # with CUDA
```
:::
::::

:::{tip}
Add `-G Ninja` to the configure step to speed up compilation (requires installing the `ninja` build generator).
:::

## Example: N₂ ground state, CAS(10,8), cc-pVDZ

::::{tab-set}
:::{tab-item} TOML
:sync: toml
```toml
[input]
fcidump = "benchmarks/accuracy/data/n2_eq_cas10_8.fcidump"
[system]
spin_twice = 0
[dmrg.bond_dims]
max = [128]
[output]
chkp = "n2.h5"
```
:::
:::{tab-item} Python
:sync: python
```python
import vibemaquis as vm

result = vm.run("benchmarks/accuracy/data/n2_eq_cas10_8.fcidump",
                vm.DMRGOpts(max_bond_dims=(128,), chkp="n2.h5"))
print(result.roots[0].energy)        # -109.03438035
```
:::
:::{tab-item} PySCF
:sync: pyscf
The same active space built by PySCF, with DMRG as the CASCI solver:
```python
from pyscf import gto, mcscf, scf
from vibemaquis.pyscf import DMRGCI

mol = gto.M(atom="N 0 0 0; N 0 0 1.0977", basis="cc-pvdz")
mf = scf.RHF(mol).run()
mc = mcscf.CASCI(mf, ncas=8, nelecas=10)
mc.fcisolver = DMRGCI(mol, max_bond_dims=(128,), chkp="n2.h5")
mc.kernel()                          # E = -109.03438036
```
To optimize the orbitals too, use `mcscf.CASSCF` with the same attached `DMRGCI` solver
and call `mc.mc2step()`.
:::
::::

## Running

The same input runs on CPUs, on the GPUs of one node, or on several nodes; only `[dmrg.execution]` and the
launch change.

::::{tab-set}
:::{tab-item} GPU
:sync: cuda
:selected:

```toml
[dmrg.execution]
backend = "cuda"
gpu_devices = []     # every visible GPU; one host thread each, NCCL between them
```
```sh
vibemaquis n2.toml
```
A GPU failure ends the run; there is no CPU fallback.

````{dropdown} Several nodes (experimental)
Build with `-DVM_ENABLE_CUDA=ON -DVM_ENABLE_MPI=ON` and bind each process to one or more
exclusive GPUs, with the same GPU count per process. Two-site SVD blocks share every rank's
GPUs and host lanes; see [assignment rules](user/input.md#distributed-split-factorizations).
Only rank 0 writes output.
```sh
mpirun -n 2 vibemaquis n2.toml
```
```{admonition} NCCL settings
:class: tip
Use your site's recommended NCCL settings. Some HPE Slingshot sites recommend `NCCL_PROTO=^LL128`
(CSCS Alps, for example). Requirements differ between systems, so check your site's documentation.
```
From Python, pass an mpi4py communicator: [several nodes](user/python.md#several-nodes).
````
:::
:::{tab-item} CPU
:sync: cpu

```{warning}
The CPU backend is intended for development and correctness checks and is not fully optimized.
```

```toml
[dmrg.execution]
backend = "cpu"
cpu_threads = 0      # one worker per physical core; each calls single-threaded BLAS
```
```sh
vibemaquis n2.toml
```
:::
::::

## Output

`output.verbosity` (or `-q`, `-v`, `-vv`) chooses how much it prints:

::::{tab-set}
:::{tab-item} quiet
```{literalinclude} outputs/n2-quiet.txt
:language: text
```
:::
:::{tab-item} sweep (default)
:selected:

```{literalinclude} outputs/n2-sweep.txt
:language: text
```
:::
:::{tab-item} site
```{literalinclude} outputs/n2-site.txt
:language: text
```
:::
:::{tab-item} timing
```{literalinclude} outputs/n2-timing.txt
:language: text
```
:::
::::

Results are saved to `n2.result.yaml` and the wavefunction checkpoint to `n2.h5`.

## All parameters

`--params` prints every TOML key with its type, default and a short description.
`--params dmrg.sweeps` narrows it to one table and `--params dmrg.sweeps.noise` explains one key;
the [input reference](user/input.md) has the full rules.

```sh
vibemaquis --params
```
:::{container} vm-scroll
```{literalinclude} outputs/params.txt
:language: text
```
:::

```{toctree}
:hidden:
:maxdepth: 2

self
user/features
user/input
user/output
user/python
api/index
developer/theory
developer/development
```

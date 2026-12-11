# Development

Build options, the C++ library, tests and implementation notes for people building or
changing VibeMaquis. Users start with the [quickstart](../index.md).

## Requirements

Linux or macOS with CMake 3.25+, Make or Ninja, a C++20 compiler (GCC 11+, or Clang 16+ with libstdc++ 11+
or libc++ 19+; on macOS Xcode 16.3+ or Homebrew LLVM), Git, a CBLAS/LAPACKE implementation (OpenBLAS,
MKL, or Accelerate on macOS 15+) and HDF5 development files. Python installs need Python 3.11+.
NVIDIA GPU builds additionally need CUDA 13+ (with cuBLAS and cuSOLVER), NCCL 2.23+ development
files and GPUs of compute capability 8.0 or newer, plus MPI to run on several nodes.

CMake fetches pinned libwignernj, toml++, yaml-cpp and, for CPU builds, CCCL sources during
configuration; test builds also fetch Catch2 (see [`cmake/deps.cmake`](https://github.com/qcscine/vibemaquis/blob/main/cmake/deps.cmake)).
CPU builds use an installed CCCL 3 instead when CMake finds one (`CMAKE_PREFIX_PATH` or
`CCCL_DIR`, e.g. a CUDA toolkit's or conda-forge's). Offline, provide local copies with `FETCHCONTENT_SOURCE_DIR_<NAME>` (`LIBWIGNERNJ`,
`TOMLPLUSPLUS`, `YAMLCPP`, `CCCL`, `CATCH2`). Python installs use the build requirements in
[`pyproject.toml`](https://github.com/qcscine/vibemaquis/blob/main/pyproject.toml), scikit-build-core and nanobind, and install NumPy
automatically; PySCF is included only with the `pyscf` extra.

On macOS: `brew install cmake openblas hdf5` and
`export CMAKE_PREFIX_PATH="$(brew --prefix openblas):$(brew --prefix hdf5)"`.
Make is provided by the Xcode command-line tools; Ninja is optional.

## CPU build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVM_BLAS=openblas \
  -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build
cmake --install build
vibemaquis --help
```

`VM_BLAS` is one of `auto`, `openblas`, `mkl`, `accelerate` or `generic` (any LP64
CBLAS/LAPACKE). `-DBUILD_SHARED_LIBS=ON` builds a shared library. Installed consumers
use `find_package(vibemaquis CONFIG REQUIRED)` and link `vibemaquis::vibemaquis`.
CMake probes the required LP64 BLAS/LAPACK entry points, including Cholesky (`dpotrf`).

## C++ library

C++ (headers `vibemaquis/dmrg.hpp` and `vibemaquis/progress.hpp`):

```cpp
#include <vibemaquis/dmrg.hpp>

vibemaquis::DMRGOpts opts{vibemaquis::FcidumpPath{"FCIDUMP"},
                          vibemaquis::Su2Sector{.spin_twice = 0}};
opts.max_bond_dims = {64, 128, 256};
opts.nroots = 2;
opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
opts.weights = {1.0, 1.0};
auto result = vibemaquis::run(opts);
```

## Python package

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install .
# With PySCF for the DMRGCI adapter: python -m pip install ".[pyscf]"
```

This uses the system's shared HDF5. A self-contained wheel links a static HDF5 built as
position-independent code (HDF5 1.14 with `-DBUILD_SHARED_LIBS=OFF
-DCMAKE_POSITION_INDEPENDENT_CODE=ON`), selected with
`CMAKE_ARGS="-DVM_PYTHON_STATIC_HDF5=ON -DHDF5_ROOT=<prefix>" python -m build --wheel`.

`ket.bond_dims` reports stored multiplet counts; `vm.schmidt_spectrum(ket)` returns
per-cut spin-resolved weights, dimensions and entropy. See the
[bond analysis conventions](../user/python.md#bond-dimensions-and-spectra).

`vm.compress(ket, bond_dim=64)` compresses a retained wavefunction with one SVD sweep before
measurement. `vm.overlap(bra, ket)` returns the normalized overlap of compatible retained states.
Runs and measurements take one `vm.Execution` (backend, GPU devices, CPU threads,
memory: the settings of `[dmrg.execution]`); the default is the CPU with automatic threads.
TOML selects `rdm1`, `rdm2`, `rdm12`, `rdm3`, `rdm3_fock` and `orb_q_info` explicitly,
with independent root pairs for `trdm12`, `trdm3` and `trdm3_fock`. Only Fock selectors
require orbital energies. `measure.bond_dim` uses the same SVD routine on copies for high-rank
measurements, without a checkpoint or additional DMRG sweeps. Results share `output.measure`;
`output.chkp` writes a checkpoint; `input.restart` resumes the same Hamiltonian and weights.
`dmrg.init.method = "chkp"` with `dmrg.init.chkp` starts a new run from its MPS.
Direct Python/C++ options also accept `checkpoint_start=CheckpointStart(path)` to use a
compatible MPS or fall back to the configured fresh initialization; the result records the decision.
See the [measurement controls](../user/input.md#measure) and [HDF5 fields](../user/output.md#hdf5-measurements).

The PySCF adapter supports one- and two-step CASSCF, spin-resolved 1-RDMs, and `DMRGSCF` combining PySCF warm starts with dmrgscf restart scheduling and factory arguments, and fresh starts for incompatible checkpoints; see the [PySCF reference](../api/pyscf.md). Read the [pending restart request warning](../api/pyscf.md#pending-restart-requests) before custom solve loops or solver reuse outside PySCF's drivers.

## NVIDIA GPU build

The GPU backend is written in CUDA (requirements above). HPC systems commonly provide CUDA and
NCCL as modules. Tested with CUDA 13.0 and 13.1,
NCCL 2.29 and 2.32.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVM_ENABLE_CUDA=ON
cmake --build build
```

or, to install a shared library:

```sh
cmake -S . -B build/cuda-shared -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DVM_ENABLE_CUDA=ON -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build/cuda-shared && cmake --install build/cuda-shared
```

CMake finds CUDA through `nvcc` on `PATH` (or `CUDACXX`) and NCCL through its pkg-config file
or `NCCL_ROOT`. It compiles for the GPUs of the configuring machine; on a machine without
one, such as a login node, set `CMAKE_CUDA_ARCHITECTURES` (`80` A100, `86` RTX 30xx, `90`
H100/GH200).

For several nodes, add `-DVM_ENABLE_MPI=ON`, which also needs
MPI. Select the GPUs with `dmrg.execution.backend = "cuda"`; the [quickstart](../index.md#running) covers
devices, several nodes, memory and the timing report. Two-site SVD blocks share all ranks'
GPUs and host lanes by cost; bind one rank per GPU or give each rank several exclusive GPUs.
See [distributed split rules](../user/input.md#distributed-split-factorizations).

Multi-GPU runs store each operator once, on the GPU that reads it; the few blocks
read by two GPUs are copied. They use one GEMM order per coupling, which lowers peak
GPU memory at some extra compute cost. The
[result reference](../user/output.md#per-device-telemetry-gpu_action) explains the
timing and traffic fields.

Exchange staging uses eight fixed 2²⁴-double slots per exchange (four send and four
receive), cycling peers through them independently of GPU count. Canonical boundary copies stream
whole blocks through one 2²⁴-double chunk; oversized blocks are tiled.
Each such copy agrees all chunk counts together and reuses one device descriptor arena
until its final synchronization.

RDM sweeps size contiguous first-site passes with the library’s shape-only planning traversal
against each device’s free memory after engine construction, then release free pool memory
between passes.

The static test build also provides [dryrun](https://github.com/qcscine/vibemaquis/blob/main/tools/dryrun/README.md), which replays solve
ledgers or RDM measurements from real checkpoints. GPU QR shapes need a CUDA build and
cuSOLVER workspace queries; the tool’s offline capacity excludes only lane workspaces.

For Python with CUDA, pass `-DVM_ENABLE_CUDA=ON` in `CMAKE_ARGS` to `pip install .`.

## Runs and results

Each run writes a YAML result with its resolved configuration, updated after every sweep.
[Operation timing](../user/output.md#operation-timing-operation) is always collected across
input, solving, compression, measurements and output; nested GPU clocks remain diagnostic detail.
[Run telemetry](../user/output.md#runtime-transfers-and-rank-host-work) includes globally ordered
GPU tables, runtime intra/inter-node transfer payloads and counts, and per-rank host/split timings.

The default bond-dimension schedule is `{64, 128, 256, 512}` with a discarded-weight
cutoff of `1e-10`, alike in C++, TOML and Python. Setting equal minimum and maximum
bond schedules requests fixed D, capped by reachable sector capacity. Update traces
report weight removed by this cap as `capacity_discarded_weight`.

`dmrg.sweeps.noise` schedules finite nonnegative relative random-wavefunction noise
prefactors for leading directional sweeps. Each root is perturbed, normalized and split by
ordinary SVD; reported truncation weights measure the perturbed split input's projection loss.
See the [noise and restart rules](../user/input.md#noise-and-stability).

See the [numerical accuracy notes](../user/output.md#numerical-accuracy)
when interpreting energies and small observables.

## Tests and validation

```sh
cmake --preset default
cmake --build --preset default
ctest --preset default
```

Presets use CMake's default generator (normally Unix Makefiles on Linux/macOS). To use
Ninja, add `-G Ninja` when configuring a new build directory. Set
`CMAKE_BUILD_PARALLEL_LEVEL` to control build parallelism. Presets use separate
`build/<preset>` directories; `default` and `shared` are optimized CPU builds,
`cuda` enables GPUs, and `sanitize`, `coverage`, `cuda-coverage` and
`clang-tidy` support development. Test presets retain the ordinary-test selection.

`make check`, `make check-shared` and `make lint` wrap the static, shared and lint
gates. The `frontend_cli_contract` test needs PyYAML (`uv sync --extra test`).
CMake must use that environment too: pass
`-DPython3_EXECUTABLE="$PWD/.venv/bin/python"` when configuring the build.
`make coverage` reports CPU-build coverage with Clang and llvm-cov; `make coverage-cuda` reports
the CUDA build's with GCC's gcov and gcovr (host code, including the CUDA sources' host side;
kernels are not instrumented).

The generated SU(2) tables are derived with SymPy by the generators in `tools/`.
`python3 -I scripts/verify_su2_rdm_artifacts.py --source .` checks their digests
without SymPy. `make check-tables` regenerates every table and requires identical output,
and `make check-oracles` runs the full symbolic oracle suite.

## Documentation

Regenerate the checked CPU examples with `python3 scripts/regenerate_doc_outputs.py --executable build/default/vibemaquis`;
`vibemaquis_doc_outputs` checks them in CTest (normalization rules are in the script).

Run `make docs-watch` to preview the docs at <http://127.0.0.1:8000>, with automatic rebuilds
and browser refreshes as you edit. It installs the docs tools and opens the browser; stop
with Ctrl+C. Use `make docs` for a single build.

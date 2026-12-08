# Third-party notices

VibeMaquis is licensed under the BSD 3-Clause License (`LICENSE`). The components below are
compiled into its binaries or Python extension; their license texts are in `LICENSES/` and are
installed with the package. Libraries linked at run time (BLAS/LAPACK, HDF5, CUDA, NCCL, MPI)
and optional Python dependencies (NumPy, PySCF) are obtained separately under their own
licenses.

| Component | Version | Used for | License |
|---|---|---|---|
| [libwignernj](https://github.com/susilehtola/libwignernj) | 0.8.0 (`8976d3a8`) | Wigner 3j/6j/9j symbols | BSD-3-Clause, `LICENSES/libwignernj-BSD-3-Clause.txt` |
| [toml++](https://github.com/marzer/tomlplusplus) | 3.4.0 (`30172438`) | TOML input | MIT, `LICENSES/tomlplusplus-MIT.txt` |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | 0.9.0 (`56e3bb55`) | YAML results | MIT, `LICENSES/yaml-cpp-MIT.txt` |
| [CCCL](https://github.com/NVIDIA/cccl) (Thrust, CUB, libcu++) | 3.0.3 | Thrust algorithms in CPU builds (CUDA builds use the toolkit's copy) | Apache-2.0 / Apache-2.0 WITH LLVM-exception, `LICENSES/cccl-Apache-2.0-with-LLVM-exceptions.txt` |
| [nanobind](https://github.com/wjakob/nanobind) | 3.1.0 | Python extension | BSD-3-Clause, `LICENSES/nanobind-BSD-3-Clause.txt` |

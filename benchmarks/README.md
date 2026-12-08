# Benchmarks

## Performance

Large active spaces for timing the GPU backend. Each input runs one sweep at a fixed bond
dimension and prints per-phase timings.

| System | Active space | 2S | Input | Integrals |
|---|---|---|---|---|
| N₂, cc-pVDZ, R = 2.118 bohr | (14e, 28o) | 0 | [`n2-d7000.toml`](perf/n2/n2-d7000.toml) | included |
| Coronene π space, STO-3G | (24e, 24o) | 0 | [`coronene-d6000.toml`](perf/coronene/coronene-d6000.toml) | included (in `tests/data`) |
| FeMoco, Reiher et al. | (54e, 54o) | 0 | [`femoco-cas54-d3072.toml`](perf/femoco-cas54/femoco-cas54-d3072.toml) | download |
| FeMoco, Li et al. | (113e, 76o) | 3 | [`femoco-cas76-d3072.toml`](perf/femoco-cas76/femoco-cas76-d3072.toml) | download |
| Cytochrome P450, Goings et al. | (63e, 58o) | 5 | [`p450-d4096.toml`](perf/p450/p450-d4096.toml) | download |

Run an input with the CUDA build (see the [README](../README.md)):

```sh
build/vibemaquis benchmarks/perf/n2/n2-d7000.toml
```

The inputs set `max_memory = 320000` (MB, one GH200 node). On a smaller node, lower it and set
`dmrg.execution.scratch_dir` so that stored boundaries go to disk.

### Downloading the large integrals

Run each block in the system's directory. The comment is the file's expected SHA-256.

FeMoco CAS(54,54), from M. Reiher et al., *PNAS* **114**, 7555 (2017), as distributed with
J. Lee et al., *PRX Quantum* **2**, 030305 (2021). This streams the 9.2 GB archive and keeps only
the integral file. Needs NumPy and h5py.

```sh
curl -L https://zenodo.org/api/records/4248322/files/qc_thc.tar/content \
  | tar -x --strip-components=2 femoco/integrals/eri_reiher.h5
python h5_to_fcidump.py eri_reiher.h5 femoco-reiher-cas54-54.fcidump 54 0
sha256sum femoco-reiher-cas54-54.fcidump  # fc6b1c45dad1450909d2c1fc64b23b2d86fee15313805e3d2251fd377d26b048
```

FeMoco CAS(113,76), from Z. Li et al., *J. Chem. Phys.* **150**, 024302 (2019).

```sh
curl -LO https://github.com/zhendongli2008/Active-space-model-for-FeMoco/raw/master/FCIDUMP.zip
unzip -p FCIDUMP.zip FCIDUMP > femoco-lldu-cas113-76.fcidump
sha256sum femoco-lldu-cas113-76.fcidump  # e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd
```

Cytochrome P450 CAS(63,58), the oxo model's active space X from J. J. Goings et al., *PNAS*
**119**, e2203533119 (2022). Needs h5py and PySCF.

```sh
curl -L https://zenodo.org/api/records/5941130/files/p450_for_zenodo.tar.gz/content \
  | tar -xz --strip-components=5 p450_for_zenodo/molecules/oxo/active_spaces/hamiltonians/X_spin5.h5
python p450_to_fcidump.py X_spin5.h5 p450-cas63-58.fcidump
sha256sum p450-cas63-58.fcidump  # 85e337ddd50fd6c9756e13317c9c6991f69d9c99bf91ff3f0944e6e3c180fa78
```

The included N₂ file is written by `scripts/generate_fcidumps.py`.

## Accuracy

[`accuracy/`](accuracy/) holds 42 small active spaces at several total spins, with their full-CI
energies in `accuracy/data/references.json`. Running it needs no PySCF:

```sh
python benchmarks/accuracy/run_dmrg.py --cli build/vibemaquis --gpus 0 --output fci
python benchmarks/accuracy/compare.py fci/results.jsonl --report fci/report.md
```

Each script's docstring explains its options. `build_references.py` regenerates the integrals and
references with PySCF.

# TOML input and CLI

## Command line

```text
vibemaquis INPUT.toml [-q | -v | -vv | --verbosity LEVEL] [-j THREADS] [--backend cpu|cuda]
           [--results-file PATH] [--log-file PATH]
vibemaquis --params [SECTION|PARAMETER]
```

`--params` lists parameters, types and defaults; a table (including `dmrg` or `dmrg.sweeps`)
or parameter adds descriptions and constraints.

Only these options override TOML; each may appear once. `--` ends option parsing.

| Option | Overrides |
|---|---|
| `-j THREADS` | `dmrg.execution.cpu_threads` |
| `--backend cpu\|cuda` | `dmrg.execution.backend` |
| `-q`, `-v`, `-vv`, `--verbosity LEVEL` | `output.verbosity` |
| `--results-file PATH` | `output.result_yaml` |
| `--log-file PATH` | `output.progress_jsonl` |

`-f`, `--force` lets a run replace an existing checkpoint file (`output.chkp`). Without it, the CLI
stops before any work if that file exists and the run does not resume from it (`input.restart`).

All paths, including CLI output paths, are relative to the TOML file.

## Parameters

Sections: `input` (required, with `input.fcidump`), `system`, `dmrg`, `measure`, `output`.
DMRG controls live in the shallow subtables `dmrg.bond_dims`, `dmrg.sweeps`,
`dmrg.davidson`, `dmrg.init`, `dmrg.init.warmup`, `dmrg.roots`, `dmrg.execution` and `dmrg.extrapolation`.
Unknown tables/keys, old flat DMRG keys and wrong types are errors. Float keys need float spelling
(`1.0e-8`, not `0`). Float arrays also accept integers (`[2, 1.0]`); other arrays hold one kind.

Defaults are resolved values for absent keys. Constraints include native solver validation.

<!-- BEGIN GENERATED TOML KEYS -->
### `[input]`

| Key | Type and default | Meaning |
|---|---|---|
| `input.fcidump` | string; **required**, nonempty | FCIDUMP integral file; nonempty NUL-free path. |
| `input.restart` | string; absent | Restart checkpoint; see compatibility below. |

#### Restart compatibility

`input.restart` resumes only: orbitals, irreps, electron count, spin, orbital order,
root count, method, integrals (including core energy) and weights must match.
Sweep counts and schedules continue under the run's controls; `[dmrg.init]` must
keep its defaults. Changed integrals or weights require `dmrg.init.method = "chkp"`.

`dmrg.init.method = "chkp"` starts a new run from `dmrg.init.chkp`, at sweep 0 with
schedules from the beginning. Integrals and bond dimensions may differ: smaller D
truncates in the first sweep; larger D grows. Orbital count, irreps, electron count
and spin must match. The checkpoint's orbital order is used, including with
`system.orbital_order = "fiedler"` (no pre-run); an explicit different order is an error.
Without `dmrg.init.chkp_root`, root count and method must match; state averaging
starts from all roots. With it, a single-root run starts from that zero-based root.
Sequential multi-root starts and `dmrg.init.warmup.roots > 1` are unsupported.

### `[system]`

#### Spin and symmetry

| Key | Type and default | Meaning |
|---|---|---|
| `system.spin_twice` | integer; `abs(FCIDUMP MS2)` | Twice the target total spin, $2S$; nonnegative, FCIDUMP-compatible. |
| `system.irrep` | integer; `1` | Target irrep, 1–8 in FCIDUMP `ORBSYM` numbering; 1 without `ORBSYM`. |

(fcidump)=
#### FCIDUMP

The `&FCI … &END` (or `/`) namelist gives electron count `NELEC`.
`system.spin_twice` must be at least the absolute value of `MS2`, with an even difference. Without `ORBSYM`,
the point group is $C_1$; otherwise orbital irreps use labels 1–8. `ISYM` is ignored:
writers disagree on its numbering.

Orbitals, roots, sweeps and bonds count from 0 in input and output (orbital 0 is
FCIDUMP's orbital 1). Irreps keep FCIDUMP's labels 1–8.

#### Orbital order

| Key | Type and default | Meaning |
|---|---|---|
| `system.orbital_order` | `"fiedler"` or integer array; identity `[0,...,NORB-1]` | 0-based permutation of all spatial orbitals, or `"fiedler"` below. |
| `system.fiedler_bond_dim` | integer; `512` | Requested pre-run bond dimension, positive `size_t`, with Fiedler ordering or CI-DEAS. Capped at the largest `dmrg.bond_dims.max` entry. |

`"fiedler"` keeps the checkpoint's order on resume or checkpoint initialization. Otherwise, a pre-run uses input
order, the same target, the capped pre-run bond dimension and the first two `dmrg.sweeps.noise`
weights, with no stability check. It stops at its first legal round-trip check, in four or six
directional sweeps depending on the last positive retained noise entry. The Fiedler vector
of the roots' weighted-average mutual information orders the chain; the resolved
order is reported.

### `[dmrg]`

(initialization)=
#### `[dmrg.init]` — initialization

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.init.method` | string; `"random"` | `"random"`, `"occ"`, `"ci_deas"` (fresh single-root ground states; no state-averaged warm-up) or `"chkp"` (new run from checkpoint). Restarts require `"random"` and no occupations. |
| `dmrg.init.chkp` | string; absent | Checkpoint MPS path; required with `method = "chkp"`, rejected otherwise and with `input.restart`. |
| `dmrg.init.chkp_root` | integer; absent | Zero-based checkpoint root for a single-root start; only with `method = "chkp"`. |
| `dmrg.init.occ` | float array; absent | Required with `method = "occ"`, rejected otherwise. Spin-summed values in FCIDUMP order: length NORB, finite in [0,2], sum N within 1e-8 * max(1,N), positive target weight. Follow orbital reordering. |
| `dmrg.init.ci_deas_excitation_level` | integer; `2` | Nonnegative CI environment excitation limit; only with `method = "ci_deas"`. Raised when rank needs it. See [CI-DEAS](../developer/theory.md#610-ci-deas). |

(warm-up)=
#### `[dmrg.init.warmup]` — warm-up

Fresh runs with `dmrg.init.warmup.roots > 1` optimize equal-weight roots before the
single-root schedule, helping random starts reach the ground state. The lowest-energy
endpoint root continues without another truncation. Restarts and Fiedler pre-runs skip warm-up.

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.init.warmup.roots` | integer; `1` | Positive root count; 1 disables. Values of 2 or more require `dmrg.roots.count = 1`. |
| `dmrg.init.warmup.sweeps` | integer; `4` | Positive, exact directional sweep count, independent of `dmrg.sweeps.max` and convergence; uses leading `dmrg.sweeps.noise` entries as StateAvg does. |
| `dmrg.init.warmup.bond_dim` | integer; first `dmrg.bond_dims.max` entry | Positive fixed bond dimension, used as both cap and floor. |

YAML records all warm-up energies, selection and timing.

#### `[dmrg.bond_dims]` — bond dimensions

Bond dimensions count SU(2) multiplets. Schedules need nonempty positive `size_t`
arrays: entry $s$ applies to directional sweep $s$; the tail repeats. Floor must not exceed cap at each sweep.

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.bond_dims.max` | integer array; `[64,128,256,512]` | Bond-dimension cap schedule. |
| `dmrg.bond_dims.min` | integer array; `[1]` | Bond-dimension floor schedule. |
| `dmrg.bond_dims.discarded_weight_cutoff` | float; `1.0e-10` | Maximum cumulative discarded Schmidt-weight fraction; finite, in $[0,1]$. Cap remains authoritative. |

(truncation)=
##### Truncation

Each split ranks multiplets' Schmidt weights $\sigma^2$ across symmetry sectors,
keeping the fewest with $\sum_{\rm discarded}\sigma^2/\sum\sigma^2$ at most
`dmrg.bond_dims.discarded_weight_cutoff`, subject to cap and floor. Hitting the cap flags
`maximum_limited`; the floor fills with available zero-weight multiplets to protect
cold starts from a loose cutoff. StateAvg uses the weighted ensemble. With noise,
these are the Schmidt weights of the perturbed, normalized split inputs.
See [dynamic block state selection](../developer/theory.md#6-mps-initialization-and-truncation).

#### `[dmrg.sweeps]` — convergence, noise and stability

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.sweeps.max` | integer; `1000` | Maximum complete sweeps; positive `size_t`. Normally `dmrg.sweeps.energy_tol` stops the run first. |
| `dmrg.sweeps.energy_tol` | float; `1.0e-8` | Energy-change tolerance between consecutive same-direction sweeps (a round trip); finite, strictly positive. |

Continuing restarts keep the sweep count, which indexes noise and bond-dimension schedules.

##### Noise and stability

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.sweeps.noise` | float array; `[]` | Relative random-wavefunction noise prefactor, one entry per leading directional sweep; finite and nonnegative. Empty disables; zero leaves the solved tensor unchanged. |
| `dmrg.sweeps.stability_check` | boolean; `false` | Probe every bond for a lower state after convergence; costs at least one extra sweep of probe solves. |

Random noise is added within every allowed block of each root's reduced two-site
tensor immediately before the ordinary SVD. Draw $R_i$ uniformly from $[-1,1)$,
including zero/near-zero legal tiles. For prefactor $\gamma_s$ and that root's
preceding sweep maximum discarded weight $w_{s-1}$, set

$$\eta=\tfrac12\gamma_s w_{s-1},\qquad
\psi' = \psi + \eta\|\psi\|_2\frac{R}{\|R\|_2},\qquad
\widetilde\psi=\frac{\psi'}{\|\psi'\|_2}.$$

The added vector has norm exactly $\eta\|\psi\|_2$ before renormalization,
independent of tensor dimension or the original norm. The prefactor is a
**relative perturbation size**, not a per-entry amplitude or density weight.
Random two-site noise and discarded-weight scaling are inspired by
[Wouters et al., CPC 185, 1501 (2014), §§2.6, 4.2](https://arxiv.org/abs/1312.2415)
and the [CheMPS2 manual §6.2](https://sebwouters.github.io/CheMPS2/inoutput.html#chemps2-convergencescheme).
Normalizing the random direction is our convention; those sources describe a
per-entry bound.

Before any completed sweep, use $w_{-1}=1$, the unit-norm upper bound on discarded
weight; this is our explicit initialization convention. The first kick therefore
has relative norm $\gamma_s/2$, independent of D, and does not require a size-dependent
bootstrap. Thereafter a zero preceding weight adds no noise, with no artificial
floor. Continuing restarts recover each root's last maximum discarded weight from
the checkpoint's result record; a new calculation from a checkpoint initializes the preceding weight to one. StateAvg
perturbs each root independently before its shared weighted SVD. Sequential excited
roots use the same path; their next constrained solve restores the root constraints.

The last bond of each directional sweep is left unperturbed so endpoint energies
and excited-root overlap checks describe a solved state. No noise is added during
energy extrapolation. Noise preserves the declared particle/spin/point-group sector;
it can populate near-zero legal tiles, but cannot create absent outer-bond sectors.

The existing run seed and global sweep, bond, root and element indices determine
each increment. Host generation perturbs the already-returned vector in place,
with parallel scheduling and normalization independent of thread count; CPU and
any device partition use the same increments. No noise buffer is allocated on a
GPU. This does not guarantee identical optimized states across differing solver
or factorization reduction orders.

A typical schedule is `[0.05, 0.05, 0.01, 0.0]`; `[]` disables noise. Convergence
needs three noise-free sweeps after the last positive entry; a smaller
`dmrg.sweeps.max` stops the run unconverged. Noise is not guaranteed to find the
ground state. `stability_check` independently probes for a lower state; a successful
probe replaces the solution and resumes sweeps. StateAvg probes below and replaces
its highest root.

#### `[dmrg.davidson]` — local solver

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.davidson.max_iterations` | integer; `1000` | Maximum cumulative iterations per local solve; positive and representable as `int`. Davidson restarts do not reset the count. |
| `dmrg.davidson.tol` | float; `1.0e-5` | Absolute normalized residual tolerance; finite, strictly positive. |

#### `[dmrg.roots]` — multiple roots

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.roots.count` | integer; `1` | Positive root count; multiple roots require SU(2). |
| `dmrg.roots.method` | string; `"state_avg"` | Exactly `"state_avg"` or `"sequential"`; one root resolves to sequential. |
| `dmrg.roots.weights` | float array; `[]` | StateAvg multi-root only: empty means equal; otherwise one finite positive weight per root. |

Sequential optimization projects roots, each with full bond dimension. With multiple
roots it warns: experimental results may be out of order or not eigenstates.

(energy-extrapolation)=
#### `[dmrg.extrapolation]` — energy extrapolation

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.extrapolation.bond_dims` | `"auto"` or integer array; absent | One root only. `"auto"`, or at least two strictly decreasing positive bond dimensions below the final `dmrg.bond_dims.max` entry. |

After ground-state convergence, each smaller bond dimension converges without noise
or stability checks, largest first. `"auto"` multiplies the retained dimension by 0.8, 0.64,
0.512 and 0.4096. Fits $E = E_0 + m\delta$ with slope $m$ against discarded fraction $\delta$; error is the larger of
$\lvert E_0 - E_{\mathrm{converged}}\rvert / 5$, the change in $E_0$ omitting the largest-discarded-fraction point,
and the propagated sweep-energy tolerance for both fits. Both fits must be resolved;
if either propagated uncertainty exceeds its points' energy range, the fit is omitted.
Poor fits warn. Only YAML's `extrapolation` is added; the converged state, energy,
densities and checkpoint stay unchanged. See [formulas](../developer/theory.md#8-energy-extrapolation).

#### `[dmrg.execution]` — execution and memory

| Key | Type and default | Meaning |
|---|---|---|
| `dmrg.execution.cpu_threads` | integer; `0` | CPU workers: 0 selects platform-detected automatic lanes; positive values are exact. |
| `dmrg.execution.backend` | string; `"cpu"` | Exactly `"cpu"` or `"cuda"`. CUDA needs at least two orbitals; availability and mode are validated without CPU fallback. |
| `dmrg.execution.gpu_devices` | integer array; `[]` | Distinct nonnegative device indices; empty selects every visible CUDA device. Retained for CPU. |
| `dmrg.execution.max_memory` | integer; `4000` | Per-process host-memory budget, not counting the CUDA driver's own memory: nonnegative integer MB ($10^6$ bytes), or a size string below. |
| `dmrg.execution.scratch_dir` | string; absent | Existing directory, relative to the TOML file, for stored boundaries beyond `max_memory`. Unset: nothing is written to disk. |

(memory-units)=
Size strings such as `"32GB"` and `"512M"` use binary K, M, G, T units:
$2^{10}$, $2^{20}$, $2^{30}$ and $2^{40}$ bytes, respectively.
Stored boundaries use the budget less memory held at run start. Beyond it they are written to
`scratch_dir`, as anonymous files that are removed when the run ends, even if it is killed.
Without `scratch_dir`, a run that needs more memory stops with an error naming
`dmrg.execution.max_memory` and `dmrg.execution.scratch_dir`. A full `scratch_dir` also stops
the run with an error.

```{warning}
On clusters, point `scratch_dir` at a scratch filesystem with enough free space, not at `/tmp`,
which is often held in memory.
```

GPU homes keep canonical pair operators on their assigned GPUs. Pre-sums form in bounded
frames, with sparse remote contributions added directly into reader sums. Packing and packet
buffers reuse idle action scratch where possible and retire before Davidson. Boundary steps
and RDMs stream nonpair inputs through bounded buffers. The dry run counts these explicit
allocation lifetimes.

##### Distributed split factorizations

Build with CUDA and MPI:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVM_ENABLE_CUDA=ON -DVM_ENABLE_MPI=ON
cmake --build build
```

Launch one process per GPU on a single node and across nodes, with one visible GPU per process:

```sh
srun --nodes=2 --ntasks-per-node=4 --gpus-per-task=1 vibemaquis run.toml
```

Select `backend = "cuda"` and leave `gpu_devices = []` to use each process's visible GPU.
Every process must drive the same number of exclusive GPUs; NCCL communicates between GPU
ranks. Set `max_memory` per process, about the node's host memory divided by processes per
node; each process subtracts its own resident memory at engine start and divides the remaining
budget equally among its local GPUs. Only an explicit `scratch_dir` permits spilling to disk.

Blocks of the two-site SVD are shared by cost over all ranks' selected GPUs and host lanes.
Each block is factorized once; ranks agree one global truncation cut and exchange retained
factors. Pre-sum and boundary contributions aggregate within nodes before exchange.

### `[measure]`

Explicit options require `output.measure`, with at least one enabled selector. All diagonal
selectors default to `false`; nothing is measured implicitly. Names match the
[Python measurement functions](../api/measurements.md). Densities are spin-summed and
normalized, with orbital axes in original FCIDUMP order. Particle RDM sweeps use the
run's configured backend, devices, CPU threads and memory budget; orbital information
uses its existing host implementation.

#### Diagonal selectors

| Key | Type and default | Meaning |
|---|---|---|
| `measure.rdm1` | boolean; `false` | Dense 1-RDM only. |
| `measure.rdm2` | boolean; `false` | Dense 2-RDM only. |
| `measure.rdm12` | boolean; `false` | Dense 1- and 2-RDMs; shares work and output with `rdm1`/`rdm2`. |
| `measure.rdm3` | boolean; `false` | Packed 3-RDM only; no Fock energies required. |
| `measure.rdm3_fock` | boolean; `false` | Packed 3-RDM and Fock-contracted 4-RDM, as the Python tuple. Requires `fock_diagonal`; shares its 3-RDM with `rdm3`. |
| `measure.orb_q_info` | boolean; `false` | Orbital entropies, mutual information and Fiedler ordering using the spin-multiplet average. |
| `measure.roots` | integer array; every root | Roots for enabled diagonal selectors: distinct, nonempty 0-based indices below `dmrg.roots.count`. Preserves request order. |

#### Transition selectors

| Key | Type and default | Meaning |
|---|---|---|
| `measure.trdm12` | array of integer pairs; absent | Dense transition 1- and 2-RDMs for its `[bra, ket]` pairs. |
| `measure.trdm3` | array of integer pairs; absent | Packed transition 3-RDMs for its pairs; no Fock energies required. |
| `measure.trdm3_fock` | array of integer pairs; absent | Packed transition 3-RDMs and Fock-contracted transition 4-RDMs for its pairs. Requires `fock_diagonal`. |

Each transition selector takes its own nonempty list of 0-based `[bra, ket]` pairs below
`dmrg.roots.count`. Bra and ket must differ; the same unordered pair may occur only once
within each selector. Different selectors can request different pairs, orders or orientations.
Pairs are independent of `measure.roots`; transition-only requests are supported. Identical
ordered 3-RDM pairs shared by `trdm3` and `trdm3_fock` are measured and stored once.

```toml
[measure]
rdm1 = true
rdm3 = true
roots = [0]
trdm12 = [[0, 1]]
trdm3 = [[1, 0], [1, 2]]
[output]
measure = "measurements.h5"
```

#### Fock energies and optional SVD compression

| Key | Type and default | Meaning |
|---|---|---|
| `measure.fock_diagonal` | float array; `[]` | One finite quasi-canonical orbital energy per orbital, in original FCIDUMP order. Required by `rdm3_fock` or `trdm3_fock`, and rejected without either. The Fock operator must be diagonal in these orbitals. |
| `measure.bond_dim` | integer; absent | Positive SVD compression cap below the final `dmrg.bond_dims.max`. Requires at least one high-rank selector (`rdm3`, `rdm3_fock`, `trdm3` or `trdm3_fock`). |

At `measure.bond_dim`, the same SVD routine as Python's `vm.compress` truncates normalized
in-memory copies of the roots needed by high-rank selectors, using `dmrg.execution.cpu_threads`.
Each root is compressed independently, without further DMRG sweeps or reorthogonalization;
no checkpoint is required. All selected high-rank measurements use these copies and record
their cap and source run energies. Compression does not compute new energies.
Low-rank measurements, `orb_q_info`, the run result and the checkpoint keep the original states.
Measurement sweeps retain the configured backend, devices and memory budget.
For downstream methods requiring every particle rank of one state, omit `measure.bond_dim`
or solve directly at the desired smaller cap; the original low-rank and compressed high-rank
tensors describe different states.
See the [Output reference](output.md#hdf5-measurements) for exact datasets and tuple row mappings.

### `[output]`

#### Console and progress

| Key | Type and default | Meaning |
|---|---|---|
| `output.verbosity` | string; `"sweep"` | Exactly `"quiet"` (final summary), `"sweep"` (row per sweep), `"site"` (row per bond update), or `"timing"` (also per-update phase times). |
| `output.result_yaml` | string; absent | Resolved configuration, roots, sweeps, timing; committed after each complete sweep (`status: running`) and at run end. CLI override wins. |
| `output.progress_jsonl` | string; absent | Exclusive JSONL progress destination: one JSON object per event, with `stage`. CLI override wins. |

The default result path is `<INPUT>.result.yaml` beside the TOML.

#### Checkpoints and measurements

| Key | Type and default | Meaning |
|---|---|---|
| `output.chkp` | string; absent | HDF5 checkpoint after each sweep, replacing the previous one; `input.restart` continues from it. CLI default: `<INPUT>.chkp.h5` beside the TOML; an existing file is replaced only by a run that resumes from it or with `-f`. The C++ and Python APIs write none unless set. |
| `output.measure` | string; absent | Unified HDF5 with explicitly selected measurement groups; written on convergence or `dmrg.sweeps.max`. Checkpoints stay in `output.chkp`. |

<!-- END GENERATED TOML KEYS -->

## Outputs

See the [Output reference](output.md) for every result YAML field, measurement datasets
and file-publication rules.

## Exit codes

| Code | Meaning |
|---:|---|
| `0` | Help, or the run converged or stopped at `max_sweeps` (with a warning). Pipelines that need a converged energy should check `status` in the result YAML. |
| `1` | The run did not converge locally or failed at runtime (`<status>: <reason>`). |
| `2` | Usage, TOML, FCIDUMP or configuration error (`configuration error:`), or input the run rejected (`validation_failed: <reason>`). |
| `3` | I/O or internal failure (`frontend I/O error:`, `frontend internal error:`). |
| $128 + N$ | Killed by signal $N$ (130 for Ctrl-C): the result YAML stays `running`; the last checkpoint is complete. |

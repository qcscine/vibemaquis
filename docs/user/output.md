# Output reference

The CLI writes a canonical result YAML, optional progress JSONL, checkpoints and measurement
files. Destinations and verbosity are [TOML output controls](input.md#output); CLI overrides
are described in the [CLI reference](input.md).

## Numerical accuracy

A hard bond cap through tied Schmidt weights can give different retained states across
providers or GPU counts.
Near-zero spin densities, mutual information and contracted RDMs have limited relative
accuracy through subtraction; use absolute tolerances and check convergence.
The supported energy scale is up to about $10^5$ hartree at the default $10^{-8}$ hartree
sweep tolerance; huge constant offsets reduce energy-change resolution.

Constraint rank and verification tolerances grow with ambient dimension; no rank loss
was measured through 49,502 scalars, but larger nearly parallel constraints remain a limit.
Per-root projection-loss errors reached about $1.4\times10^{-13}$ in measurements;
losses below about $3\times10^{-14}$ can read as zero. These are empirical scales.
All tested checkpoint-derived factorization shapes, including D≈10,000 estimates, fit
LP64 workspace counts; substantially larger single blocks may exceed them. See the
[finite-precision limits](../developer/theory.md#12-finite-precision-limits).

## HDF5 measurements

`output.measure` is written atomically after `converged` or `max_sweeps` results. Only selected
outputs are present. `rdm12` selects the canonical `rdm1` and `rdm2` groups; overlapping
selectors share computation and storage. Fock selectors return a tuple: the 3-RDM is stored
once in `rdm3`/`trdm3`, and the contracted 4-RDM group refers to those rows.

Let `L = norb`, `R` be the number of selected diagonal roots, `T` the number of rows in a
transition group, and `P = L²(L²+1)(L²+2)/6`. All numerical tensor datasets are float64;
root, pair, row, permutation and spin datasets are integers. Shapes below include the
leading root/pair axis. Scalar text datasets are UTF-8 strings.

| Path | Shape | Contents |
|---|---|---|
| `/rdm1/values` | `(R,L,L)` | Spin-summed 1-RDM, selected by `rdm1` or `rdm12`. |
| `/rdm2/values` | `(R,L,L,L,L)` | Spin-summed 2-RDM, selected by `rdm2` or `rdm12`. |
| `/rdm3/values` | `(R,P)` | Packed 3-RDM, selected by `rdm3` or returned by `rdm3_fock`. |
| `/rdm3_fock/values` | `(R,P)` | Packed Fock-contracted 4-RDM, selected only by `rdm3_fock`. |
| `/trdm12/rdm1` | `(T,L,L)` | Transition 1-RDMs for exactly the `trdm12` pairs. |
| `/trdm12/rdm2` | `(T,L,L,L,L)` | Transition 2-RDMs for those same pairs. |
| `/trdm3/values` | `(T,P)` | Packed transition 3-RDMs: `trdm3` pairs first, then any missing ordered `trdm3_fock` pairs in their request order. |
| `/trdm3_fock/values` | `(T,P)` | Packed Fock-contracted transition 4-RDMs for exactly the `trdm3_fock` pairs, in their request order. Its `T` can differ from the other groups. |
| `/orb_q_info/s1` | `(R,L)` | One-orbital entropy. |
| `/orb_q_info/s2` | `(R,L,L)` | Two-orbital entropy. |
| `/orb_q_info/mutual_info` | `(R,L,L)` | Half mutual information, `(s1[i]+s1[j]-s2[i,j])/2`. |
| `/orb_q_info/fiedler_order` | `(R,L)` | Zero-based original-orbital permutation. |
| `/orb_q_info/total_spin_twice` | `(R,)` | Twice the total spin. |
| `/orb_q_info/convention` | scalar text | `su2_multiplet_average`. |

### Row identity and state provenance

Every diagonal group has `roots` `(R,)`, in `measure.roots` order (all roots when omitted).
Each transition group instead has `pair_bra` and `pair_ket`, each `(T,)`; these identify
that group's rows independently. All groups have scalar text `state`: `run`, or `compressed`
for high-rank measurements made from SVD-compressed copies.

Run-state diagonal groups have `energies` `(R,)`; run-state transition groups have
`bra_energies` and `ket_energies`, each `(T,)`. Compressed groups instead have
`source_energies`, or `source_bra_energies` and `source_ket_energies`, with the same shapes:
these are energies of the original run states, not energies of the compressed copies.
Compressed groups additionally have scalar integer `bond_dim` (the SVD cap in multiplets)
and scalar text `compression = "svd"`. Compression uses the same public routine as
`vm.compress`, independently per root, and computes no new energy. Low-rank and
orbital-information groups and the checkpoint retain the run states. See
[compression controls](input.md#measure).

The file root contains scalar integer `norb`, scalar integer `index_base = 0`,
`orbital_order` `(L,)` (original orbital at each solver site), and scalar text:
`orbital_axes = "original_fcidump"`, `spin_convention = "spin_summed"`,
`normalization = "sqrt(bra_norm_squared*ket_norm_squared)"`, and `configuration_json`
(the complete resolved configuration, including the exact selectors and pair lists).
Orbital tensor axes always refer to original FCIDUMP order, regardless of `orbital_order`.
The spin-summed convention is
`G1[p,q] = sum_s <bra|a†(p,s) a(q,s)|ket>` and
`G2[p,q,r,s] = sum_ab <bra|a†(p,a) a†(r,b) a(s,b) a(q,a)|ket>`, divided by the
recorded normalization. Diagonal traces are `N` and `N(N-1)`.

### Packing and Fock tuple access

Every packed group has scalar text `packing = "symmetric_three_pairs"`,
`tensor_axes = "t,u,v,x,y,z"`, scalar text `packed_offset`, and integer `dense_shape`
`(6,)`, equal to `[L,L,L,L,L,L]`. For the three pair numbers `t*L+u`, `v*L+x`, `y*L+z`,
sort them as `i1 >= i2 >= i3`; the zero-based packed offset is
`C(i1+2,3) + C(i2+1,2) + i3`. Only pair permutations are identified; bra/ket transposition
is not an additional packing symmetry. This matches C++ `PackedRDM3::packed_offset` and the storage in Python `PackedRDM3.values`.
The 3-RDM is `sum_abc <bra|a†(t,a) a†(v,b) a†(y,c) a(z,c) a(x,b) a(u,a)|ket>`,
normalized as above, with diagonal trace `N(N-1)(N-2)`.

Both Fock groups additionally contain `fock_diagonal` `(L,)`, integer `rdm3_rows` (one
entry per group row), and scalar text `rdm3_dataset` (`/rdm3/values` or `/trdm3/values`).
Tuple row `j` is `(file[rdm3_dataset][rdm3_rows[j]], file[group/values][j])`; no duplicate
3-RDM dataset is written. The second tensor is
`sum_w fock_diagonal[w] * G4[t,u,v,x,y,z,w,w]` in the same packing, with a diagonal Fock
operator in the original orbitals. For example, using h5py:

```python
import h5py

with h5py.File("measurements.h5", "r") as f:
    group = f["trdm3_fock"]
    source = f[group["rdm3_dataset"][()].decode()]
    for j, (bra, ket) in enumerate(zip(group["pair_bra"], group["pair_ket"])):
        three = source[group["rdm3_rows"][j]]
        fock4 = group["values"][j]
```

## Files and publication

| Output | Contents and publication |
|---|---|
| Console | `quiet`: final summary; `sweep` (default): one row per sweep; `site`: one row per bond update; `timing`: also per-update phase times. |
| `output.result_yaml` | Resolved configuration, results and histories below. Atomically replaced after each complete sweep (`status: running`) and at run end. CLI default: `<INPUT>.result.yaml` beside the TOML. |
| `output.progress_jsonl` | One progress event per line, with a `stage` field; flushed after each line. Exclusively created: an existing file, including a symbolic link, is rejected. |
| `output.chkp` | Atomic HDF5 checkpoint after each complete sweep, replacing the previous one; `input.restart` continues from it. CLI default: `<INPUT>.chkp.h5` beside the TOML. The CLI replaces an existing file only when the run resumes from it or with `-f`/`--force`. |
| `output.measure` | Atomic HDF5 file with enabled measurement groups, written after `converged` or `max_sweeps`. |

Output paths must not coincide with inputs or one another, except that `input.restart` may
equal `output.chkp`. Only rank 0 of an MPI run writes files. A signal can leave the YAML
`running`; its history and the checkpoint cover the last committed sweep. A failure before
publication may leave no new result. SVD compression, measurement or measurement-file failure can occur after
the final YAML has been saved; check the [CLI exit status](input.md#exit-codes) too.

## YAML conventions

`roots[]` below means each entry of the `roots` sequence. Root, sweep, bond, site and orbital
indices are zero-based; FCIDUMP irreps remain **one-based** (1–8). A sweep is one directional
pass. Bond dimensions count SU(2) multiplets unless a field explicitly says `full` (the
symmetry-expanded dimension). Energies, objectives, energy differences, fit errors and
normalized Hamiltonian residuals use the FCIDUMP energy unit, normally hartree. Times are
wall-clock seconds; counts, norms, overlaps and discarded fractions are dimensionless.

An emitted `null` means unavailable or inapplicable, not zero. Empty sequences mean no
recorded entries. Optional sections (`warmup`, `timing`, `measurement_compression`, `timing.batched_gpu`)
are absent when not recorded; optional scalar diagnostics within records are usually `null`.
Failed or running results can have incomplete histories, no roots, or default input-summary
values if validation stopped early. Numerical zero in a timing field can mean no work or no
measurement on that route.

```text
status, message, warnings, excited_method, symmetry, restart, checkpoint_fallback_reason, weights, wall_seconds
operation: { snapshot_boundary, seconds: { ... } }
input: { ... }
configuration: { paths, source_header, system, dmrg, measure, output }
roots: [ { ... , sweeps: [ ... ], updates: [ ... ], extrapolation: ... } ]
warmup: { ... }                  # when available
timing: { ... , segments: [ ... ] }
measurement_compression: { ... }         # after successful SVD compression
measurement_timing: [ { ... } ]          # one entry per measured RDM sweep
```

### Status and diagnostics

These status names apply to top-level `status` and `roots[].status`.

| Status | Meaning |
|---|---|
| `running` | Sweep snapshot; overall run or unfinished root is still in progress. |
| `converged` | Required convergence and validation gates passed. |
| `max_sweeps` | Stopped at the sweep limit; energies and wavefunctions are published, with a warning. |
| `validation_failed` | Input, target-sector or consistency validation failed. |
| `local_nonconvergence` | A local eigensolve failed its convergence contract. |
| `runtime_failed` | Allocation, numerical, callback or other runtime/internal failure. |
| `busy` | Conflicting use or synchronous reentry was rejected. |

| Top-level field | Meaning |
|---|---|
| `message` | Human-readable outcome/failure detail; running snapshots say they are complete through the last committed sweep. |
| `warnings` | Entries with `kind` (`max_sweeps`, `bond_dimension_limit`, `energy_increase`, `extrapolation`, `experimental_method`, `restart`) and human-readable `message`. |
| `excited_method` | Resolved method: `sequential` or `state_avg`; one root uses `sequential`. |
| `symmetry` | Wavefunction representation, currently `su2`. |
| `checkpoint_fallback_reason` | Why optional checkpoint initialization selected a fresh start; empty otherwise. |
| `restart` | `null` without checkpoint input; `continued` for resumed sweeps; `started` for accepted checkpoint initialization from its MPS. |
| `weights` | Normalized state-average weights, in root order; empty for sequential runs. |
| `wall_seconds` | Wall time of the complete operation (input through output, see `operation`); continued histories include prior segments. |
| `operation` | `wall_seconds` split into exclusive intervals; continued YAML histories sum the recorded segment snapshots. |

Convergence describes the solver's local/sweep checks. It does not imply that a global
many-body eigen-residual or variance was evaluated. Read `message` and `warnings` with the
status.

### Input summary: `input`

| Field | Meaning |
|---|---|
| `nsites` | Number of spatial orbitals/DMRG lattice sites. |
| `header_nelec`, `header_ms2` | FCIDUMP electron count and twice the spin projection, respectively. |
| `orbital_irreps` | Orbital irreps in calculation/site order. |
| `one_body_nrecords`, `two_body_nrecords` | Numbers of parsed one- and two-body integral records. |
| `orbital_order` | Actual permutation used: original FCIDUMP orbital at each calculation site, including a computed Fiedler order or checkpoint order. |

### Resolved configuration: `configuration`

This is the effective frontend request after defaults, inference, path resolution and CLI
overrides. It can be `null` when no frontend configuration was supplied to the serializer.
The YAML keeps flat result-field names; the tables below map them to the TOML controls
that supply their meanings and units.

| Object/field | Meaning |
|---|---|
| `paths.toml` | Resolved TOML input path. |
| `paths.fcidump`, `paths.restart` | Resolved [input paths](input.md#input); restart is `null` when unused. Relative file paths are resolved against the TOML directory. |
| `source_header.norb`, `source_header.nelec`, `source_header.ms2`, `source_header.orbsym` | Original FCIDUMP header: orbital count, electron count, twice spin projection and original-order orbital irreps. |
| `system.electrons` | Electron count from the source header. |
| `system.spin_twice`, `system.irrep` | Resolved target [system controls](input.md#system): twice total spin $2S$ and target irrep. |
| `system.spin_twice_source` | `explicit` if supplied, otherwise `inferred` from the absolute value of `MS2`. |
| `system.point_group_encoding` | `c1` if every source orbital irrep is 1; otherwise `xor_irreps_1_to_8` (combine irrep labels by XOR after subtracting 1, then add 1). |
| `system.orbital_order` | Explicit/identity permutation, or the request string `"fiedler"`; the actual order is `input.orbital_order`. |
| `system.orbital_order_source` | `explicit`, `inferred` (identity), or `fiedler`. |
| `system.fiedler_bond_dim` | Requested Fiedler or CI-DEAS pre-run setting, or `null` when unset. The actual cap cannot exceed the largest `dmrg.bond_dims.max` entry. |

Fields inside `configuration.dmrg` map to the [DMRG input controls](input.md#dmrg)
below. Initialization is nested under `init`, including `init.warmup`; other controls remain flat.

| YAML fields | TOML controls | Resolution notes |
|---|---|---|
| `max_bond_dims`, `min_bond_dims`, `discarded_weight_cutoff` | `dmrg.bond_dims.max`, `dmrg.bond_dims.min`, `dmrg.bond_dims.discarded_weight_cutoff` | Effective cap/floor schedules and truncation fraction. |
| `max_sweeps`, `energy_tol`, `noise`, `stability_check` | `dmrg.sweeps.max`, `dmrg.sweeps.energy_tol`, `dmrg.sweeps.noise`, `dmrg.sweeps.stability_check` | Effective sweep limit, energy tolerance, noise and stability controls. |
| `davidson_max_iterations`, `davidson_tol` | `dmrg.davidson.max_iterations`, `dmrg.davidson.tol` | Effective local-solver limits. |
| `init.method`, `init.occ` | `dmrg.init.method`, `dmrg.init.occ` | Explicit allocation method and occupations (`null` with random). |
| `init.warmup.roots`, `init.warmup.sweeps`, `init.warmup.bond_dim` | `dmrg.init.warmup.roots`, `dmrg.init.warmup.sweeps`, `dmrg.init.warmup.bond_dim` | Warm-up request, even when disabled/skipped; omitted cap uses the first maximum bond dimension. |
| `nroots`, `excited_method`, `weights` | `dmrg.roots.count`, `dmrg.roots.method`, `dmrg.roots.weights` | Root count, resolved method and requested weights. Empty `weights` requests equal StateAvg weights; top-level `weights` contains the normalized weights used. |
| `backend`, `cpu_threads`, `gpu_devices`, `max_memory`, `scratch_dir` | `dmrg.execution.backend`, `dmrg.execution.cpu_threads`, `dmrg.execution.gpu_devices`, `dmrg.execution.max_memory`, `dmrg.execution.scratch_dir` | Backend, resolved host lanes, requested GPU selection, host budget in decimal MB ($10^6$ bytes) and the absolute scratch directory (`null` when unset). Empty `gpu_devices` means all visible CUDA devices. |
| `extrapolate` | `dmrg.extrapolation.bond_dims` | `"auto"`, explicit descending bond caps, or `null` when disabled. |

| Object/fields | Meaning and resolution notes |
|---|---|
| `measure.rdm1`, `measure.rdm2`, `measure.rdm12`, `measure.rdm3`, `measure.rdm3_fock`, `measure.orb_q_info` | Explicit diagonal selector booleans; all default false. |
| `measure.roots` | Selected root IDs; defaults to all roots when a measurement file is requested, otherwise empty. |
| `measure.trdm12`, `measure.trdm3`, `measure.trdm3_fock` | Independent transition pair arrays; empty when unused. |
| `measure.fock_diagonal`, `measure.bond_dim` | Same-named [measurement controls](input.md#measure); energies `[]` when unused, SVD compression cap `null` when absent. |
| `output.verbosity` | Effective [verbosity](input.md#output). |
| `output.chkp`, `output.result_yaml`, `output.progress_jsonl` | Resolved same-named [output destinations](input.md#output), `null` when unused. |
| `output.measure` | Resolved same-named measurement destination, `null` when unused. |

## Root results: `roots[]`

Roots appear in ascending `root_index`; histories are in execution order. An energy can
survive a later failure even when no wavefunction is published.

### Outcome and scientific values

| Field | Meaning |
|---|---|
| `root_index`, `status`, `message` | Root ID, outcome and detail; [status meanings](#status-and-diagnostics) also apply here. |
| `energy` | Physical energy of the last complete sweep, `null` before one completes. Extrapolation preserves the converged reference energy here. |
| `wf_available` | Whether the result owns a valid retained wavefunction; the YAML contains no wavefunction tensors. Published at accepted sweep-end outcomes (`converged`, `max_sweeps`). |
| `norm` | Norm of the final candidate wavefunction when available. |
| `objective`, `objective_kind` | Final optimization value and its kind, defined below; `objective` may be `null`. |
| `maximum_independent_residual_norm` | Largest independently checked **local** residual norm across this root solve, not a global residual. `null` if unavailable. |
| `absolute_normalized_overlaps` | Final absolute normalized overlaps with earlier roots in root order; empty when none are reported. |
| `physical_h_napplies`, `independent_residual_napplies` | Physical-H application count and applications used for independent residual checks. The latter is diagnostic work included in physical-H work, not an extra count to add. |
| `local_niterations` | Total reported local eigensolver iterations, or `null`. State-average shared iteration/apply work is charged to root 0; per-root residual checks are still recorded. |
| `instabilities` | Total bonds where stability probes found a lower state; `null` without that check. |
| `wall_seconds` | Time solving this root; shared state-average root times overlap, so do not sum them as run time. |
| `sweeps`, `updates`, `extrapolation` | Sweep history, bond-update history and optional fit record, described below. |

`objective_kind` has the same meaning in roots, sweeps and updates:

| Kind | Meaning |
|---|---|
| `physical` | A single root's physical energy. |
| `constrained` | Sequential-root objective with orthogonality constraints. Its convergence/residual checks are for the constrained local problem. |
| `state_avg` | Shared weighted mean of root energies; each root still has its own physical `energy`. |

Independent local residuals are $\lVert Hx - Ex\rVert / \lVert x\rVert$ for the solved local
eigenproblem (projected for constrained roots), before subsequent truncation. They differ from discarded Schmidt weight and from
the energy residual of an extrapolation fit.

### Initial-state dimensions

These root fields are `null` when not reported. Retained dimensions summarize the largest
initial bonds, including symmetry-required structure.

| Field | Meaning |
|---|---|
| `initial_requested_bond_dimension` | Requested cap at initial wavefunction construction. |
| `initial_retained_bond_dimension` | Largest retained multiplet dimension of the initial MPS. |
| `initial_retained_full_bond_dimension` | Largest symmetry-expanded initial bond dimension. |
| `initial_structural_minimum_exceeded_cap` | Whether required initial symmetry structure exceeded the requested cap. |

### Sweep records: `roots[].sweeps[]`

| Field | Meaning |
|---|---|
| `root_index`, `sweep_index` | Root and directional sweep IDs. |
| `requested_bond_dimension` | Sweep cap in multiplets. |
| `energy`, `objective`, `objective_kind` | End-of-sweep physical energy, optimization value and kind. |
| `energy_delta`, `objective_delta` | Absolute change from the sweep two passes earlier (same direction). `null` until that comparison exists. |
| `maximum_independent_residual_norm` | Largest independent local residual norm in this sweep. |
| `absolute_normalized_overlaps`, `maximum_absolute_normalized_overlap` | Overlaps with earlier roots and their maximum (zero for an empty list). |
| `maximum_discarded_weight` | Largest absolute solved-state weight removed in an update, or `null` when unreported; this is not the discarded fraction. |
| `nupdates` | Completed local bond-update count, or `null` when unreported. |
| `stability_instabilities` | Number of bonds finding a lower state in a stability sweep; `null` otherwise. |
| `objective_converged` | Objective-change gate passed. |
| `residual_accepted`, `overlap_accepted`, `order_accepted` | Residual, orthogonality and root-energy-order gates passed, respectively; a non-applicable gate passes. |
| `converged` | All required sweep convergence gates passed, including any pending stability verification. |
| `wall_seconds` | Sweep duration. |
| `extrapolation` | This sweep belongs to the phase after reference-state convergence. |

### Update records: `roots[].updates[]`

| Field | Meaning |
|---|---|
| `root_index`, `sweep_index`, `bond_index` | Root, directional sweep and bond IDs. |
| `direction` | `left_to_right` or `right_to_left`. |
| `requested_bond_dimension`, `retained_bond_dimension` | Requested cap and retained multiplets after truncation. |
| `retained_full_bond_dimension` | Retained symmetry-expanded dimension. |
| `energy`, `objective`, `objective_kind` | Local solved physical energy, minimized value and kind; sweep-end energies come from the completed state. |
| `independent_residual_norm` | Independently evaluated local residual after the solve. |
| `nconstraints`, `numerical_constraint_rank`, `maximum_constraint_leakage` | Orthogonality-constraint count, numerical constraint-space rank and largest post-solve constraint overlap; `null` when inapplicable. |
| `discarded_weight`, `discarded_fraction` | Absolute weight removed and its fraction; see the single-root and StateAvg convention below. |
| `capacity_discarded_weight` | Weight excluded by exact sector capacities: squared singular values for ordinary or shared SVD splits (including without noise after a shared-root checkpoint start). Shared by averaged roots; noise-free single-root sweeps with orthonormal environments report at most roundoff. |
| `maximum_limited` | Cap determined truncation rather than the discarded-fraction cutoff. |
| `local_niterations`, `nsolves` | Local eigensolver iteration and invocation counts, respectively; `null` when unreported. |
| `physical_h_napplies`, `independent_residual_napplies` | Physical-H work and its independent-residual-check work, as for root totals. |
| `stability_gap` | Probe energy minus solved energy (for StateAvg, probe orthogonal to all roots minus highest root energy); negative indicates a lower state. `null` outside a probe. |
| `wall_seconds` | Update duration. |

Truncation records report the normalized split input's squared norm lost to
projection into the kept basis, and that loss divided by its squared norm. The
split input includes any scheduled random-wavefunction perturbation. For StateAvg,
selection uses ensemble Schmidt weights, while each root reports its own
projection loss. `maximum_limited` describes the scheduled bond cap.

A failed ground-state local solve can leave a diagnostic update before truncation; its
retained/truncation fields can still be zero defaults. Other routes may reject a failed
solve before recording an update.

## Warm-up and extrapolation

### `warmup`

Present when warm-up history is available, including history recovered on continuation;
see {ref}`warm-up controls <warm-up>`. This history is separate from `roots[].sweeps`.

| Field | Meaning |
|---|---|
| `bond_dim` | Fixed warm-up cap and floor in multiplets. |
| `selected_root` | Lowest-energy root ID in the final warm-up sweep, used to start the single-root run. |
| `wall_seconds` | Warm-up duration. |
| `sweeps[].sweep_index` | Warm-up directional sweep ID. |
| `sweeps[].energies` | Physical energies in warm-up root order. |
| `sweeps[].wall_seconds` | Duration of that warm-up sweep. |

### `roots[].extrapolation`

Unresolved full or leave-largest-out fits, excessive energy-tolerance amplification,
and nonfinite fits leave fitted fields
`null`; PySCF's `extrapolated_energy` stays `None`. The reference energy remains available.

`null` without an available extrapolation record. The fit is
$E = E_0 + m\delta$, with slope $m$ and discarded fraction $\delta$; the returned state, root energy, checkpoint and
ordinary measurements retain the converged reference state. See
{ref}`extrapolation controls <energy-extrapolation>`.

| Field | Meaning |
|---|---|
| `source` | `auto` or `explicit` point selection. |
| `skipped` | Reference discarded nothing above the cutoff: use its energy exactly, with zero estimated error. |
| `complete` | All requested points converged within their sweep limits; false while incomplete. |
| `energy` | Fitted intercept $E_0$, or reference energy when skipped; `null` without either. |
| `error` | Maximum of $\lvert E_0 - E_{\mathrm{reference}}\rvert / 5$, the leave-largest-out intercept change, and propagated sweep-energy uncertainty for both fits; zero when skipped, `null` without an estimate. |
| `slope`, `r_squared` | Fitted energy per unit discarded fraction and dimensionless coefficient of determination; `null` without a fit. |
| `points` | Reference point first, followed by converged smaller-cap points in execution order. |

| `points[]` field | Meaning |
|---|---|
| `bond_dim`, `retained_bond_dim` | Point's cap and largest retained multiplet dimension in its final sweep. |
| `energy`, `discarded_fraction` | Final-sweep physical energy and largest discarded fraction. |
| `sweeps` | Directional sweep count at this point; reference point counts the original run's sweeps. |
| `residual` | Point energy minus fitted line, in energy units; `null` until fitted. This is not a Hamiltonian residual. |

A fit needs at least three points with varying discarded fractions. Partial point histories
can therefore have `null` fit values even when a reference energy is available.

### `measurement_compression`

Present after successful SVD compression for [measure.bond_dim](input.md#measure), even if
a subsequent measurement fails. It describes copies used for high-rank measurements,
separately from the original run result. The original run YAML is published before
compression; a compression failure leaves that result available without this section.

| Field | Meaning |
|---|---|
| `method` | `svd`: the shared public `compress` routine, also exposed as Python `vm.compress`. |
| `bond_dim` | Requested SVD cap in multiplets. |
| `roots` | Sorted, distinct zero-based IDs of roots actually compressed: the union needed by high-rank diagonal and transition selectors. |
| `wall_seconds` | Compression call aggregate; its exclusive work appears under `operation.seconds.compression` and `cleanup`. |

Compression performs no energy optimization; this record has no energies, convergence
status, restart kind or DMRG sweep/update histories.

## Operation timing: `operation`

Coarse timing is always collected, including runs without result files. The C++/Python
`DMRGResult.operation` describes the current API operation. After standalone `load_wf`,
`compress`, or RDM calls, use `vibemaquis::last_operation_timing()` / `vm.last_operation_timing()`
on the calling thread. Python adapters, PySCF `DMRGCI.kernel`, result conversion and warning output are inside the solve operation. Constructing
`DMRGOpts.from_toml(...)` is a separate timed input operation; time between constructing options
and calling `run` is not run time.

The top-level `wall_seconds` encloses the operation through `operation.snapshot_boundary`. Every
entry of `operation.seconds` is exclusive, and their sum equals that wall time. All entries are emitted,
including zero-valued intervals and the nonnegative `unaccounted` residual. Nested diagnostics
below are never added to this sum. Clocks are rank-local `steady_clock` observations and do not
force GPU synchronization.

| `seconds` key | Work enclosed |
|---|---|
| `input` | CLI configuration/FCIDUMP parsing, API source copying, or Python integral adaptation. |
| `preparation` | Option resolution, integral permutation/validation, lowering and coefficient planning. |
| `restart_identity` | Integral identity construction. |
| `checkpoint_load_validate`, `checkpoint_copy` | Restart loading/validation and copying to another checkpoint path. |
| `detail_seconds.checkpoint_metadata` | Checkpoint identity/sector metadata reads for run initialization and restart-order resolution; excludes tensor and norm reads. |
| `detail_seconds.checkpoint_read`, `detail_seconds.checkpoint_validation`, `detail_seconds.checkpoint_unattributed` | Nested checkpoint detail: HDF5 tensor read/decode with schema/structure checks; identity/sector checks before tensor reads, retained-state norm and post-read restart validation; remainder. |
| `detail_seconds.checkpoint_norm_algebra`, `detail_seconds.checkpoint_norm_engine`, `detail_seconds.checkpoint_norm_overlap` | Children included in `checkpoint_validation`: local operator construction; host engine construction/destruction (including worker startup/joins); full MPS overlap, including planning and contraction. |
| `detail_seconds.checkpoint_norm_planning`, `detail_seconds.checkpoint_norm_execution` | Children included in `checkpoint_norm_overlap`: symbolic/skeleton and planner-word construction; backend step (including its numeric plan, packing and execution). Overlap also includes layout validation, final inner product and other overhead. |
| `warmup` | State-average warm-up, selected-state materialization and normalization; excludes progress output. |
| `solve_setup` | MPS, route, preflight wait and solve-engine construction. |
| `solve_sweeps` | Solve driver and updates, excluding the following separately timed work. |
| `solve_finalize` | End-of-sweep contractions, convergence checks and finalization. |
| `publication`, `final_validation` | Final state publication and final norms/Gram checks. |
| `checkpoint_write` | Checkpoint materialization, serialization, commit and reservation renewal. |
| `compression` | Measurement SVD compression, including standalone calls. |
| `measurements`, `measurement_write` | Public measurement calls and frontend assembly; the measurement HDF5 write/commit. |
| `result_output`, `progress_output` | Result serialization/writes and synchronous progress callbacks/output. |
| `cleanup` | Frontend setup/teardown, solver and engine destruction, and resource release. |
| `detail_seconds.cleanup_route`, `detail_seconds.cleanup_engine` | Nested cleanup: sweep/boundary destruction; remaining backend destruction after its named children. |
| `detail_seconds.cleanup_gpu_work`, `detail_seconds.cleanup_factorizations`, `detail_seconds.cleanup_gpu_workers`, `detail_seconds.cleanup_gpu_pool`, `detail_seconds.cleanup_communicators` | Pending GPU work/scratch release; factorization handles; worker-owned streams/lanes/handles; device pool trim; NCCL destruction. |
| `detail_seconds.cleanup_host`, `detail_seconds.cleanup_threads`, `detail_seconds.cleanup_unattributed` | Measured Hamiltonian/term/integral and pinned-host frees; thread joins; all other cleanup, including unmeasured CLI result/configuration buffer release. |
| `mpi_initialize`, `synchronization`, `mpi_finalize` | Measured process initialization, explicit solver synchronization and finalization. |
| `unaccounted` | Time outside a named interval; normally zero. |

Except for the `checkpoint_norm_*` children already included in `checkpoint_validation`,
`detail_seconds` entries partition their checkpoint/cleanup parents, including nonnegative
remainders; nested children exclude one another. They are also available as
`OperationTiming.detail_seconds` in Python and in the CLI trailing record. MPI finalization
remains its separate exclusive phase.

An API return record has boundary `api_return`. A result/checkpoint snapshot has boundary
`before_result_serialization`: it includes prior output work but cannot include its own completed
write or subsequent teardown/MPI finalization. The human Run summary is a snapshot before writing
that summary. The CLI emits a rank-local trailing timing record to stderr after teardown and MPI
finalization, marked `before trailing report`. Its own printing is outside that record. Use the
largest rank wall as the observed critical wall; rank times are not additive.

## Nested solver timing: `timing`

Collected on every solve. `kind` is `host_observed_no_device_synchronization`. This is detail:
preparation/setup children, asynchronous preflight and GPU clocks can overlap, and must not be
summed as operation wall time. The human Run summary shows the exclusive table first and retains
these nested solver rows below it.

### Run totals and preparation

| Field | Meaning |
|---|---|
| `preparation.input_wall_seconds` | Solver input preparation. |
| `preparation.input_transform_validate_wall_seconds` | Integral permutation and validation, sector checks, and host execution/algebra setup. |
| `preparation.orbital_order_wall_seconds` | Orbital-order resolution, including the single metadata read on Fiedler continuations. That checkpoint time is also attributed to `checkpoint_load_validate` and excluded from the preparation total. |
| `preparation.lowering_wall_seconds` | Lowering integrals into tagged Hamiltonian terms. |
| `preparation.coefficient_plan_wall_seconds` | Building the MPS-independent coefficient plan. |
| `preparation.lowering_segment_seconds` | `integral_records`: dense integral scan; `source_rows`: canonical row aggregation; `lower_rows`: parallel lowering; `aggregate_terms`: concatenate/merge and temporary frees; `unattributed`: remainder. |
| `preparation.coefficient_plan_segment_seconds` | `coefficient_index`: term/site index and task scheduling; `coefficient_compile`: one parallel batch of site closures, scalar/pair coefficients, crossover sets and centre expansions; `coefficient_finalize`: retained tables/adjoint checks and temporary frees; `unattributed`: remainder. |
| `preparation.unattributed_wall_seconds` | Preparation total less input, transform/validate, lowering, coefficient plan and orbital ordering. |
| `preparation.total_wall_seconds` | Entire preparation interval excluding checkpoint I/O/validation, even when the orbital-order metric includes it. |
| `setup` | Initial-state/route setup; fields below. |
| `sweep_finalize_wall_seconds` | Sweep finalization work outside updates, including final common-centre work for StateAvg. |
| `phase_totals` | Sum of recorded update phase times, using the shared phase schema below. |
| `update_phases` | Detailed timing records, one per shared/local update. |
| `batched_gpu` | Optional planned/batched backend statistics; can also appear for CPU execution, with empty device tables and zero device timings. |
| `segments` | Execution/continuation segments, described below. |

### Setup: `timing.setup`

| Field | Meaning |
|---|---|
| `mps_wall_seconds` | Initial MPS construction/restoration. |
| `initial_boundary_wall_seconds` | Initial boundary construction/reporting after engine creation, on either backend. |
| `device_wall_seconds` | Host-observed engine creation/access, separately from initial boundaries (also the host engine on CPU). |
| `segment_seconds.device_communicators`, `device_workers`, `device_handles`, `device_factorizations`, `device_capacity` | Device/NCCL discovery/context/communicators; worker context/streams/pools/handles/connections; vector handles/storage tiers; factorization providers; capacity query/collective. Zero new segments are omitted. Existing boundary segments include uploads and storage; no new synchronization is added. |
| `unattributed_wall_seconds` | Setup total less MPS, engine, initial boundaries, preflight preparation and wait; preflight's overlapping duration is excluded from the subtraction. |
| `preflight_prepare_wall_seconds` | Synchronous coefficient-table filling, worker-pool construction and asynchronous preflight launch. |
| `preflight_wall_seconds`, `preflight_wait_seconds` | Boundary-operator dimension preflight's own duration and time setup waited for it; can overlap other work. |
| `total_wall_seconds` | Entire setup interval. |
| `segment_seconds`, `gpu_action` | Driver segments and backend work, using the shared schemas below. |

### Updates and shared phase schema

Each `timing.update_phases[]` has `root_index` (`null` for a shared state-average update),
`sweep_index`, `bond_index`, `direction`, `phase_wall_seconds`, `segment_seconds`,
`gpu_action` and `svd_qr_retries` (SVDs whose divide-and-conquer LAPACK routine, dgesdd, did not
converge and were refactorized by QR iteration, dgesvd). IDs and directions match the scientific
trace conventions above. The shared
phase map appears in `phase_wall_seconds` and `timing.phase_totals`:

| Field | Work timed |
|---|---|
| `update_wall_seconds` | Entire update. |
| `merge_wall_seconds` | Joining adjacent sites into a two-site tensor. |
| `descriptor_wall_seconds` | Preparing the effective-H action/descriptors. |
| `diagonal_wall_seconds` | Preparing the local diagonal/preconditioner. |
| `local_solve_wall_seconds` | Local eigensolve. |
| `noise_wall_seconds` | In-place random-wavefunction perturbation and normalization; zero without an enabled prefactor. |
| `split_wall_seconds` | Ordinary or shared SVD, truncation and reconstruction of the site tensors. |
| `gauge_wall_seconds` | Gauge propagation/commit. |
| `boundary_wall_seconds` | Updating boundary operators for the next step. |
| `unattributed_wall_seconds` | Nonnegative remainder of update time after subtracting the named phase times. |

### Driver segments: `segment_seconds`

These exclusive main-thread times occur in setup and update records. An update's segments
cover the interval since the previous timing take, including between-update work. Nested
segments exclude one another; this is a finer breakdown than the phase map.

| Keys | Work timed (seconds) |
|---|---|
| `between` | Driver records/progress between updates. |
| `merge` | Two-site tensor construction. |
| `descriptor`, `action_words` | Action preparation outside templates/words, and templates/planner words, respectively. |
| `solve`, `solve_sum` | Local solve outside nested segments; cross-rank sums of eigensolver inner products/eigenvectors. |
| `split`, `svd`, `truncate`, `assemble` | Split overhead, factorizations, retained-vector selection and site-tensor assembly. |
| `gauge`, `gauge_wait` | Gauge work and waiting for overlapped gauge work. |
| `boundary` | Boundary work outside its nested segments. |
| `expand`, `admit`, `store` | Expanding a stored state/adjoints to full layout, making device memory available, trimming/keeping a step's state. |
| `step`, `symbolic`, `tables` | Planning/launching a step, symbolic plan/words, and lazy coefficient-table filling. |
| `device`, `untimed` | GPU backend construction (streams/connections/NCCL), and update time outside a named segment. |

### Planned backend totals: `timing.batched_gpu`

The name is retained for the planned route's statistics on either backend.

| Field | Meaning |
|---|---|
| `sessions`, `devices` | Number of backend sessions and maximum route-reported device count per session; sequential roots combine sessions. CPU routes can report `devices: 1`; this does not imply GPU use. |
| `steps`, `solves`, `applies` | Planned boundary steps, local solves and effective-H applications. |
| `action_flops`, `step_flops` | Floating-point operations in applications and boundary steps. |
| `spilled_bytes` | Stored values moved to the host tier, in bytes. |
| `disk_spilled_bytes`, `disk_read_bytes` | Stored-state bytes written to and read from disk. |
| `adjoint_stored_bytes`, `adjoint_full_equivalent_bytes` | Cumulative bytes of adjoint states kept and their full reader-layout equivalents; these are storage/work totals, not peak resident memory. |
| `apply_gather_seconds`, `apply_graph_seconds`, `apply_reduce_seconds` | Accumulated busiest-device time for input gathers, action graphs and output reductions. |

### Per-device telemetry: `gpu_action`

`timing.setup.gpu_action` and `timing.update_phases[].gpu_action` are `null` without a
backend report. When present, setup reports construction work; an update reports the
solve's applications and preceding boundary step since the previous report.

| Field | Meaning |
|---|---|
| `applies`, `action_flops`, `step_flops` | Application count, application FLOPs and boundary-step FLOPs. |
| `stream_seconds` | Phase name → per-device stream-event seconds, including idle/wait intervals. Events are read without synchronization; unfinished intervals can appear in a later report. |
| `host_seconds` | Phase name → per-device worker-thread seconds; excludes `idle`, `wait`, `davidson`. |
| `flops` | Phase name → per-device floating-point operation counts. |
| `bytes` | Memory category → per-device bytes, as defined below. |
| `devices` | Per-GPU MPI rank, physical-node root rank and process-local CUDA ordinal. The array index is the global GPU index. |
| `transfer_bytes`, `transfer_counts` | Planned logical peer payload and invocation counts, below. |
| `exchange_stream_seconds` | Narrower stream-event intervals around staged exchanges and step reductions, below. |
| `spill_seconds` | Host steady-clock service and waits: `<operation>.sum` / `<operation>.max`, below. |
| `spill_bytes`, `spill_counts` | Payload bytes and operation/placement counts for the same spill categories. |

Array entries cover **all GPUs** in MPI-rank order, then local device order: index
`rank * local_gpu_count + local_gpu`. `devices.mpi_rank`, `devices.node_root` and
`devices.cuda_ordinal` identify each entry. `node_root` is the first MPI rank on the
physical node, from MPI shared-memory membership; it does not assume contiguous
node ranks. Only rank 0 writes, after gathering all ranks' records. On restart,
historical rows keep their original layout: select the new sweep or the current
`timing.segments[]` when comparing layouts. Phase rows that are all zero are
omitted; device-less reports can have empty maps. Memory rows, when device reporting is
available, are `peak` (peak pool bytes in use since the previous report), `pool_reserved` (peak pool
reservation, including fragmentation), `action`, `step`
and `solve` (largest allocations for those operations since the previous report).
`action` includes action tables, mixes, diagonal and transient scratch; operator
blocks stored on their readers are separate live allocations included in `peak`.
These high-water categories can occur at different instants and must not be added
to reconstruct a peak. Relocating operands can briefly retain the incoming column
slices beside their destination homes.

Spill rows are present even when zero. They use the same device ordering as the
other tables; existing `fetch`/`store` phase timers retain their definitions.

| Spill category | Meaning |
|---|---|
| `store_wait` | Join of the previous background keep before reusing store staging; bytes describe that earlier boundary. |
| `fetch_wait` | Prefetch joins, fetch-side keep joins, or synchronous tier reads; excludes staging growth and H2D completion. Bytes describe each joined/read boundary and can count a payload more than once. |
| `pinned_growth` | Combined staging `cudaFreeHost` + `cudaMallocHost` time; bytes are the new padded allocation size, not incremental capacity. |
| `file_write`, `file_read` | Completed file-tier service and payload bytes, excluding page padding. Includes creation/unlink for writes and allocation (if needed)/close for reads. |
| `host_store`, `file_store` | Placement decisions observed since the previous report; bytes/counts only, with no seconds rows. |

File service is attributed atomically to the report that observes completion, even
when an earlier update launched it. Placement decisions can precede completion.
Snapshots never drain the I/O queue: unfinished work carries into a later report
if one occurs. Waits/growth belong to the worker call that incurs them. Categories
can overlap (a synchronous read is both fetch wait and file service); do not add
them to obtain update wall time. Use `file_read`/`file_write` bytes and service
seconds for I/O rates, not bytes associated with waits.

Each timed operation uses two host clock reads; placement counters and reporting
use none. An update with one store join and one prefetch join costs four clock
reads per GPU, or eight with one completed file write and read, plus two per
staging growth or additional join/read. Background operations can span reports.
No timing adds GPU events, synchronization, operation logs or files.

The phase keys in `stream_seconds`, `host_seconds` and `flops` share this vocabulary:

| Keys | Meaning |
|---|---|
| `idle`, `wait` | Driver work outside engine calls; GPU finished its part and waits for other GPUs/ranks/host, respectively. |
| `plan` | Device resolution of action geometry and tables. |
| `place`, `tables` | Preparing home storage, reader caches, action calls and buffers. |
| `mix_groups`, `mixes` | Cached nonpairs, distributed home partials, local sums and diagonal. |
| `mix_compute`, `mix_reduce` | Local pre-sum GEMMs and combination; exposed final exchange drain on the main stream. Exchange-stream `mix_reduce` covers packing, NCCL, accumulation and scatter; its clock overlaps the main stream. |
| `capture`, `diagonal`, `solve_setup` | Capturing apply graphs, reducing the diagonal to segments, allocating solve vectors. |
| `gather`, `stage1`, `stage2`, `finals`, `reduce` | Gather apply inputs, first/second/final contraction graphs, reduce output rows to ranks. |
| `davidson` | Eigensolver vector work between applies. |
| `step_plan`, `step_place` | Boundary-step plans, source views and destination homes. |
| `step_gather`, `step_prepare` | Gathering actual-read nonpairs; preparing step site, buffers and calls. |
| `step_phase_a`, `step_rounds`, `step_drain` | Source combinations into temporaries, destination rounds with overlapped reductions, final reduction drain. |
| `step_layout`, `step_cleanup` | Destination identities/views and completed step resource release. |
| `step_action_cleanup`, `step_slot_wait` | Previous action resource release; waiting to reuse a complete-output reduction slot. |
| `fetch`, `store` | Reading a stored state from tiers and moving it to the host tier. |
| `pair_exchange` | Receiving nonpair operands for measurement products. |
| `pair_products`, `pair_sum` | Device member reductions and completed-pair readback, then summing contributions on the host. |

`host_seconds.lookahead_storage_plan` measures canonical stored-boundary layout
planning on the background lookahead thread. The report repeats that one host
duration in every device slot; do not sum it across GPUs. It can overlap the
current action/solve and is attributed when the lookahead is joined, so it is
not an additional exclusive update phase. It has no stream-time or FLOP row.

### Runtime transfers and rank host work

`gpu_action.transfer_bytes` uses keys `<class>.<direction>`, where direction is
`intra_send`, `intra_receive`, `inter_send` or `inter_receive`. Values are bytes per
GPU since the preceding report, excluding self copies. Physical-node identity,
not process identity, distinguishes intra/inter traffic. Counts come from the
executed plans and padded collective segments; no dryrun is needed.

| Class | Payload / corresponding stream interval |
|---|---|
| `action_mix` | Distributed mix outputs; GPU homes uses pruned centre-site partials reduced to their reader once per bond. |
| `action_single_cache` | Actual-read canonical singles cached once per prepared bond. |
| `action_scalar_cache` | Actual-read canonical scalars cached once per prepared bond. |
| `action_diagonal` | Packed scalar diagonal vectors copied once per reader at preparation. |
| `step_source` | Actual-read nonpairs gathered into a reader cache. Timed by `exchange_stream_seconds.step_gather`. |
| `step_reduce` | S/H partials reduced to their fixed owner. |
| `step_switch` | AB-to-PQ partials reduced to PQ owners at the complement switch. |
| `step_complete` | Completed-output linear combinations reduced to their owners. |
| `apply_allgather`, `apply_reduce_scatter` | Each effective-H apply's padded vector segment; `stream_seconds.gather` / `reduce`. Includes independent residual and endpoint applies. |
| `diagonal_reduce_scatter` | One padded diagonal segment per preparation; `stream_seconds.diagonal`. |
| `member_stream` | Bounded nonpair streams for measurement inner products. |

Step reductions share `exchange_stream_seconds.step_reduce` on the communication stream.
Step planning/preparation use `step_plan`/`step_prepare`; all retained programs are
captured before the source gather. Execution uses `step_phase_a` and `step_rounds`,
with the source-cache wait in `step_gather`. Per-stage GEMM work is booked under
`step_phase_a`, `step_rounds` and `step_drain`; execution timers cover the whole packet schedule.

`transfer_counts` has `<class>.<direction>_messages` (nonempty per-peer batch
sends/receives), `<class>.batches` (locally active batches),
`<class>.scheduled_batches` (agreed batches, including locally idle ones), and
`<class>.collectives` (NCCL collective calls). Collective message counts represent
logical non-self source-to-consumer contributions, **not NCCL packets**. All-zero
rows are omitted. For the shared pack interval, combine left and right payloads;
do not assign that whole interval separately to each side.

Payloads for all-gather/reduce-scatter are directed logical contributions of one
padded segment to each peer. Step reductions count each non-root's contribution
to the owner, including zero-valued partials. These are not wire bytes: NCCL
forwarding, protocols, padding and node aggregation are opaque. Divide a GPU's
logical bytes by its corresponding interval for effective pattern bandwidth,
then take the busiest GPU at each bond before summing bonds. Do not add send and
receive bytes for a send-once total, or sum overlapping clocks.

Exchange intervals include packing/unpacking, stream scheduling and peer waits;
they do not isolate network service time. Step reduction intervals start after
the existing compute-ready event wait and end after the reduction; the main
stream's `step_rounds` and `step_drain` include backpressure and final drain.
All clocks reuse CUDA events and query completion without synchronizing. An
unfinished interval can be reported later; counters are recorded when issued.
`stream_seconds.davidson` includes vector work and waiting for host/MPI work
between applies; `gather`/`reduce` include peer waits within NCCL. Neither subtraction
of host from stream seconds nor summing their maxima yields pure transfer/wait time.
`host_seconds.capture` is worker host wall time; its stream interval may include
host submission gaps, not GPU graph execution. Apply graph execution is
`stage1` + `stage2` + `finals` on the same GPU.

`timing.setup.rank_telemetry` and each update's `rank_telemetry` map names to arrays
in **MPI-rank order** (one value per process, including a single-process run).
Existing scalar host fields remain rank 0's observation. Compare array maxima/minima
and retain the index to identify the rank; rank wall times are not additive.

| Rank key | Meaning |
|---|---|
| `phase.<phase>` | Update phase host wall seconds, including `update` and `unattributed`. |
| `segment.<segment>` | Exclusive driver segment host wall seconds. |
| `setup.mps`, `setup.initial_boundary`, `setup.device`, `setup.total` | Setup host wall seconds, accumulated across root sessions. |
| `mpi.<operation>_seconds`, `_calls`, `_bytes` | Host wall including collective wait, calls and local input payload bytes for `sum`, `max`, `gather`, `broadcast`, `barrier`. Present with MPI; not network bytes. Broadcast counts its payload on each rank. Includes control tables and GPU-report gathers, excludes the rank-table reporting gather itself. |
| `split.device_svd_seconds` | Local factorization wall until the last device provider finishes, including dispatch and provider uploads/downloads; zero with no device work. |
| `split.host_svd_seconds` | Local host-lane factorization wall, overlapping device work. |
| `split.input_agreement_seconds` | MPI split input assembly/hashing, agreement and schedule preparation before local factorization; zero without MPI. |
| `split.exchange_seconds` | Factor extent/value broadcasts, receiver allocation and agreement after local factorization; zero without MPI. |
| `split.selection_seconds`, `split.assembly_seconds` | Local truncation selection and reconstruction host wall. |
| `split.largest_block_rows`, `split.largest_block_cols`, `split.largest_block_seconds`, `split.largest_block_device` | Largest locally factorized block by matrix element count, its factorization wall and provider kind (1 device, 0 host); zero shape if this rank owns no block. The array index identifies the owner. |

Ordinary SVD blocks are factorized once across all ranks; explicit density splits
retain rank-0 ownership. Device/host SVD wall fields exclude MPI input agreement
and factor exchange. The enclosing `svd` segment includes these. No separate
network-only MPI time or split GPU kernel time is available.

### Measurement sweeps: `measurement_timing[]`

One entry per public RDM call: `kind` (`rdm12`, `rdm3_fock`, ...), `bra`, `ket`,
`wall_seconds`, `step_flops`, the nested per-device tables above, `sweep_seconds` and `counts`.
The wall encloses element generation, sweeping, result assembly/validation and local teardown.
The exclusive `sweep_seconds` fields sum to it:

- `elements`: representative enumeration and slot/partner generation.
- `symbolic_plan`: snapshots, leases, validation, allocations, executor and symbolic planning.
- `engine_create`, `engine_destroy`: the measurement engine’s full host lifetime boundaries.
- `pass_plan`: shape-only execution of the measurement traversal to size passes against each
  device’s free bytes after engine construction. Failing ranges bisect by first-site group count;
  an oversized single group fails before measurement.
- `boundary_storage`: boundary load, retention and expansion.
- `gauge`, `steps`, `pair_lists`, `inner_products`: canonicalization, engine steps, member-pair
  construction/result accumulation and engine inner products.
- `normalization`: normalization of the measured values.
- `assembly_validate`: density construction, symmetry completion and density checks.
- `driver`: remaining driver work and host plan/tensor/lease destruction.

`orb_q_info` records its public wall. The shared batched HDF5 write/commit is recorded once in
`operation.seconds.measurement_write`, outside the public RDM call wall; it is not charged to one
arbitrary RDM pair. GPU tables remain nested
and are not part of the host sum.

`counts` contains `passes` (total over pairs), `steps`, `inner_products` (calls), `pairs`, `pair_received_bytes` and
`pair_pieces` (over this process’s GPUs).

### Continuation history: `timing.segments[]`

Each execution segment uses the timing schema above: `kind`, `setup`, `preparation`,
`sweep_finalize_wall_seconds`, `phase_totals`, optional `batched_gpu`, plus that segment’s
`operation` snapshot and `configuration`. It omits `update_phases` and does not contain another `segments` list.

On continuation, root `sweeps`/`updates` and timing `update_phases` retain earlier entries;
root work counters/times, scalar timing totals and `operation` include earlier segments. Operation totals sum segment snapshots, keeping each segment’s wall and phases at the same
boundary: a checkpoint inherits the
previous segment through its embedded snapshot, not the wall of the previous process after that
checkpoint was written. Initial-state
fields retain the original segment's values. Per-device tables, nested setup segment times
and `batched_gpu` are not summed across restarts: use each `segments[]` record for its own
configuration and device sessions. Within one execution, setup segment times accumulate
across roots, while setup `gpu_action` reflects the latest session.

CUDA byte telemetry includes device-used, pool-used and pool-reserved snapshots at
`baseline` (before NCCL), `nccl`, `handles`, `connections`, engine `open`, action
`prepare` and `report`. Differences of device-used minus pool-reserved separate
resident memory outside the pool from pooled payload and unused reserved pages;
these are device-wide observations, including other processes on a shared GPU.
The dry-run action census emits `pool_peak_per_device` with retained frontend
operator-view tables and ordered preparation/solve overlap. Random wavefunction
noise uses bounded host scratch and adds no device allocation or communication.

`device_total` and `action_chunk_bytes` record the exact capacity and runtime chunk
inputs; use these byte values when matching a dry run to measured allocations.
The coherent `step_live_device_used`, `step_live_pool_used` and
`step_live_pool_reserved` triplet is sampled before step graphs, caches and slots
are released. It selects the largest sampled device-used value across switch
subprograms; it is not an exhaustive device-memory high-water mark.
The `capture_before`, `capture_live` and `capture_released` device-used/pool-reserved
pairs sample before capture, after capture, and the final retained capture resources.
Capture uses the existing primary streams and handles. These samples include graph residency
and preparation work queued so far; they do not measure the maximum device usage throughout capture.

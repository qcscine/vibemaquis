# Python

Use `vibemaquis` directly or as a PySCF solver. Full signatures and result fields are in the
[API Reference](../api/index.md).

## Runs

```python
import vibemaquis as vm

opts = vm.DMRGOpts(max_bond_dims=(128,), chkp="n2.h5")
result = vm.run("benchmarks/accuracy/data/n2_eq_cas10_8.fcidump", opts)
print(result.roots[0].energy)
```

`DMRGOpts` accepts solver controls as keyword arguments, with the names below. Use
`DMRGOpts.from_toml` for a complete [TOML request](input.md), including measurements and output paths.
A few names differ between the three interfaces:

| TOML | `DMRGOpts` | `DMRGCI` | `DMRGSCF` |
|---|---|---|---|
| `dmrg.bond_dims.max` | `max_bond_dims` | `max_bond_dims` | `maxM` (one value) |
| `dmrg.sweeps.energy_tol` | `energy_tol` | `energy_tol` | `tol` |
| `dmrg.roots.count` | `nroots` | `nroots` | `state_average_` |
| `dmrg.roots.method` | `excited_method` | `excited_method` | (set on `mc.fcisolver`) |
| `system.spin_twice` | `sector.spin_twice` | `spin` | `spin` |
| `system.irrep` | `sector.irrep` | `wfnsym` (PySCF irrep) | (set on `mc.fcisolver`) |

To use a TOML file:

```python
opts = vm.DMRGOpts.from_toml("n2.toml")
result = vm.run(opts)
```

Each `result.roots[k]` provides its `energy`, `wf` and `status`.
See [runs and results](../api/runs.md) for all fields.

## Measurements

```python
ket = result.roots[0].wf
one, two = vm.rdm12(ket)  # 1- and 2-RDMs
three = vm.rdm3(ket)      # packed 3-RDM
info = vm.orb_q_info(ket)
s1 = info.s1              # one-orbital entropies
mutual = info.mutual_info
order = info.fiedler_order
```

Measurements run where their `execution` says, like runs; the default is the CPU. A
`DMRGResult` from `vm.run` is measured with that run's `execution`. A single state (`WF`) needs it
passed again:

```python
opts = vm.DMRGOpts(max_bond_dims=(128,), execution=vm.Execution(backend="cuda"))
result = vm.run("n2.fcidump", opts)
one, two = vm.rdm12(result)                                   # on the run's GPUs
one, two = vm.rdm12(result.roots[0].wf, execution=opts.execution)
```

Indices follow zero-based original FCIDUMP orbital order. See
[measurement conventions](features.md#measurements) for formulas and the
[measurement API](../api/measurements.md) for transition and CASPT2 densities.

`vm.overlap(bra, ket, execution=None)` returns the real normalized overlap
`<bra|ket> / sqrt(<bra|bra><ket|ket>)` as a float; `vm.overlap(ket, ket)` is one
for every valid retained state, regardless of its stored norm. Both states must share
orbitals, symmetry, orbital order, irreps and target sector, as for `vm.trdm12`; their
bond dimensions may differ. Pass `execution=vm.Execution(...)` to choose where the contraction runs.

Wavefunctions can be compressed to a smaller bond dimension in order to speed up measurements.

```python
ket = result.roots[0].wf
small_ket = vm.compress(ket, bond_dim=64)
one, two = vm.rdm12(small_ket)
```

To measure a saved single-root checkpoint:

```python
ket = vm.load_wf("n2.h5")
one, two = vm.rdm12(ket)
```

## Bond dimensions and spectra

```python
print(ket.bond_dims)  # stored reduced dimensions, with no tensor computation
cuts = vm.schmidt_spectrum(ket, execution=vm.Execution(cpu_threads=1))
print(cuts[0].reduced_dim, cuts[0].full_dim, cuts[0].entropy)
for sector in cuts[0].sectors:
    print(sector.particle_number, sector.spin_twice, sector.irrep, sector.weights)
```

For `L = ket.norbitals`, both results have `L-1` entries in MPS site order.
Cut `i` separates sites `[0..i]` from `[i+1..L-1]`; site `j` holds input orbital
`ket.orbital_order[j]`. A sector labels the prefix electron count, twice its spin,
and its point-group irrep in FCIDUMP ORBSYM (Molpro) numbering (1-8), matching
`SU2Sector.irrep` and `InputSummary.orbital_irreps`.

`reduced_dim` counts stored SU(2) multiplets, including zero-weight directions: the
sum of sector block dimensions, exactly the quantity capped by `max_bond_dims`.
`full_dim` counts magnetic substates: the sum of `(spin_twice+1)` times each sector
dimension. `ket.bond_dims` reports the reduced dimensions directly from stored indices.

`sector.weights` is a read-only NumPy array in descending order within that sector.
Each multiplet contributes one value `p`, the weight of **one** magnetic substate;
its degeneracy is `g = 2S+1 = sector.spin_twice+1`. In this tensor normalization,
truncation counts the squared reduced singular value `sigma**2` per multiplet, so

```text
p = sigma**2 / (g * sum_over_all_multiplets(sigma**2))
sum_over_all_multiplets(g * p) = 1
entropy = -sum_over_all_multiplets(g * p * ln(p))
```

Entropy uses natural logarithms and omits zero weights. The calculation clones the
tensors, canonicalizes them and makes one gauge sweep with dense SVDs, without
truncation or changes to the retained state. Redundant stored directions have zero
weights and still count toward both dimensions.

For a singlet target this is the full Hilbert-space Schmidt spectrum and entanglement
entropy. For a non-singlet target it is the **left-block** reduced-density spectrum
of the spin-averaged mixed state, using the same multiplet-average convention as
`orb_q_info`; left and right block entropies can differ. Cut 0 therefore matches
`orb_q_info(ket).s1[ket.orbital_order[0]]` for every target spin. The final cut also
matches the final site's single-orbital entropy for a singlet target.
A reduced dimension of one need not imply zero entropy: one spin-S multiplet has
entropy `ln(2S+1)`. Empty/doubly-occupied product states have zero entropy.

## PySCF

`DMRGCI` takes most `DMRGOpts` keywords (names as in the table above) and attaches to PySCF
through `mc.fcisolver`.
Use `mcscf.CASCI` for fixed orbitals or `mcscf.CASSCF` with `mc.mc2step()` to optimize them.

```python
from pyscf import gto, mcscf, scf
import vibemaquis as vm
from vibemaquis.pyscf import DMRGCI

mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="cc-pvdz", verbose=4)
mf = scf.RHF(mol).run()
mc = mcscf.CASSCF(mf, 8, 10)
mc.fcisolver = DMRGCI(mol, max_bond_dims=(256,))  # execution=vm.Execution(backend="cuda") for GPUs
mc.mc2step()  # two-step CASSCF

wf = mc.ci.wf
info = vm.orb_q_info(wf)
```

**Output.** The solver follows the CASCI/CASSCF object's `verbose` and writes to its output,
next to PySCF's own log:

| `verbose` | Printed |
|---|---|
| below 3 | nothing |
| 3 (NOTE) | a table with one row per solve: kind (`full` or `micro`), energy, sweeps run, final bond dimension (retained/requested) and wall time |
| 4 (INFO) | the solver's settings and the sweep table of every solve as well |
| 5 (DEBUG) | every bond update as well |
| 6 and above | the per-update phase timings as well |

`micro` rows are one-step CASSCF micro iterations: their energy is that of PySCF's
orbital-response model Hamiltonian, not a total energy.

Both `mc.kernel()` (one-step) and `mc.mc2step()` CASSCF are supported. For the
dmrgscf restart scheduler, use the factory:

```python
from vibemaquis.pyscf import DMRGSCF
mc = DMRGSCF(mf, 8, 10, maxM=256)
mc.kernel()
dm1a, dm1b = mc.fcisolver.make_rdm1s(mc.ci, mc.ncas, mc.nelecas)
```

One-step micro iterations use `approx_kernel` and its short restart schedule. Normal
solves use the hybrid policy: before the scheduler switches, PySCF's small-rotation
sentinel or the solver's latest states warm-start the full user schedule. `fciRestart=True`
requests the short schedule; `False` forces a fresh full solve. The constructor's
`restart=` path instead resumes an identical run. See the [schedule mapping](../api/pyscf.md#checkpoints-and-restart-schedules)
for limits, tolerances, fallback behavior and checkpoint compatibility.

`DMRGSCF` forwards positional `ncore, frozen` consistently for ordinary and density-fitted
CASSCF; supply DF `auxbasis` by keyword. The common solver settings are keywords, the rest are
set on `mc.fcisolver` after construction:

```python
mc = DMRGSCF(mf, 8, 10, maxM=256, max_sweeps=20, execution=vm.Execution(cpu_threads=4))
mc.fcisolver.approx_max_sweeps = 4
```

Read the [pending restart request warning](../api/pyscf.md#pending-restart-requests)
before writing custom solve loops or reusing a solver outside PySCF's drivers.
Give each solver its own explicit `chkp` path; sharing one is unsupported.

## Several nodes

A direct run or a PySCF calculation with `DMRGCI` spreads over nodes once you pass an
[mpi4py](https://mpi4py.readthedocs.io) communicator. Build both against the cluster's MPI,
mpi4py first:

```sh
MPICC=$(which mpicc) pip install --no-binary mpi4py mpi4py
CMAKE_ARGS="-DVM_ENABLE_CUDA=ON -DVM_ENABLE_MPI=ON" pip install .
```

Configure your MPI launcher to place one
process per GPU on one node and across nodes, with one visible GPU per process. Every rank runs the whole script and gets the same results:

```python
from mpi4py import MPI
import vibemaquis as vm

vm.set_communicator(MPI.COMM_WORLD)
```
```sh
srun --nodes=2 --ntasks-per-node=4 --gpus-per-task=1 python casscf.py
```

The runs need `vm.Execution(backend="cuda")`. Without a communicator every process runs alone.

Set `vm.Execution(max_memory=...)` per process, about node memory divided by processes
per node. Stored boundaries use this budget less the process's resident memory at engine
start, apart from the CUDA driver's own memory; set `scratch_dir` explicitly to permit disk storage beyond the budget.

## Errors

By default, a status other than converged raises `vm.RunError`; its `result` attribute holds
available energies, wavefunctions and diagnostics. To inspect an unconverged result directly:

```python
result = vm.run(opts, raise_on_failure=False)
print(result.status, result.message)
```

A run stopped at `max_sweeps` retains its last energies and wavefunctions.
The PySCF adapters return these with a warning. See [errors](../api/runs.md#errors) for the exception.

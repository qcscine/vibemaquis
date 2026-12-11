# Features

## Optimization

### Ground state

```toml
[dmrg.sweeps]
max = 10
[dmrg.bond_dims]
max = [128, 256]  # one entry per sweep, the last repeats
```
```python
result = vm.run("n2.fcidump", vm.DMRGOpts(max_sweeps=10, max_bond_dims=(128, 256)))
print(result.roots[0].energy)
```

For a fixed bond dimension, set `dmrg.bond_dims.min` equal to `max`.

### Excited states

**State averaging** (default): all roots are optimized together in one shared basis.

```toml
[dmrg.roots]
count = 3
weights = [2.0, 1.0, 1.0]  # state averaging; default equal
```
```python
result = vm.run("n2.fcidump", vm.DMRGOpts(nroots=3))
print([root.energy for root in result.roots])
```

**Sequential:** optimizes one root after another.

```toml
[dmrg.roots]
count = 3
method = "sequential"
```
```python
vm.DMRGOpts(nroots=3, excited_method=vm.MultiRootMethod.SEQUENTIAL)
```

```{warning}
Sequential excited states are experimental.
```

### Spin and point group

Choose the wavefunction's total spin and point-group symmetry.
Orbital symmetries come from FCIDUMP's `ORBSYM`.

```toml
[system]
spin_twice = 2  # 2S: 0 = singlet, 1 = doublet, 2 = triplet
irrep = 3       # target symmetry label, Molpro numbering (1-8)
```
```python
vm.DMRGOpts(sector=vm.SU2Sector(spin_twice=2, irrep=3))
```

See [system controls](input.md#system) for defaults and FCIDUMP conventions.

### Orbital order

```toml
[system]
orbital_order = "fiedler"  # or a 0-based permutation, e.g. [3, 0, 1, 2]
fiedler_bond_dim = 128
```
```python
result = vm.run("n2.fcidump", vm.DMRGOpts(orbital_order="fiedler"))
print(result.input.orbital_order)    # the order used
```

(polyene-orbital-entanglement)=
```{figure} ../_static/figures/polyene-orbital-entanglement.svg
:figclass: only-light
:alt: Linear arc diagrams of idealized all-trans decapentaene CAS(10,10) cc-pVDZ in initial and measured Fiedler order, using the same split Pipek-Mezey localized pi orbitals and measured state, original zero-based orbital IDs, and shared entropy and half-mutual-information scales; the entanglement-weighted squared-distance cost decreases by 90.1 percent.

Circle area: one-orbital entropy $s_i$, how entangled an orbital is with all others. Arcs: mutual information $I_{ij}$, how entangled two orbitals are with each other. $C_2$ is small when entangled orbitals sit close together on the chain.

Run it: [`examples/polyene_orbital_order.py`](https://github.com/qcscine/vibemaquis/blob/main/examples/polyene_orbital_order.py).
```

```{figure} ../_static/figures/polyene-orbital-entanglement-dark.svg
:figclass: only-dark
:alt: Linear arc diagrams of idealized all-trans decapentaene CAS(10,10) cc-pVDZ in initial and measured Fiedler order, using the same split Pipek-Mezey localized pi orbitals and measured state, original zero-based orbital IDs, and shared entropy and half-mutual-information scales; the entanglement-weighted squared-distance cost decreases by 90.1 percent.

Circle area: one-orbital entropy $s_i$, how entangled an orbital is with all others. Arcs: mutual information $I_{ij}$, how entangled two orbitals are with each other. $C_2$ is small when entangled orbitals sit close together on the chain.

Run it: [`examples/polyene_orbital_order.py`](https://github.com/qcscine/vibemaquis/blob/main/examples/polyene_orbital_order.py).
```

### Initialization

Random MPS by default. Choose one initialization method; see the
{ref}`initialization controls <initialization>` for details.

**Occupations:** use supplied orbital occupations.

```toml
[dmrg.init]
method = "occ"
occ = [2.0, 1.97, 1.96, 0.04, 0.03, 0.0]  # spin-summed, FCIDUMP order
```
```python
vm.DMRGOpts(init_method="occ", init_occ=occ)
```

**Checkpoint:** reuse an existing MPS.

```toml
[dmrg.init]
method = "chkp"
chkp = "state.h5"
```
```python
vm.DMRGOpts(init_method="chkp", init_chkp="state.h5")
```

**Warm-up:** optimize several roots first, then keep the lowest.

```toml
[dmrg.init]
method = "random"
[dmrg.init.warmup]
roots = 3
sweeps = 4
```
```python
vm.DMRGOpts(init_method="random", warmup_roots=3, warmup_sweeps=4)
```

```{note}
Implemented for random or occupation-based initialization, not CI-DEAS or checkpoints.
```

**CI-DEAS:** entropy-guided start; fresh single-root runs only.

```toml
[dmrg.init]
method = "ci_deas"
```
```python
vm.DMRGOpts(init_method="ci_deas")
```

```{warning}
CI-DEAS initialization is experimental.
```

### Truncation

Each bond keeps the fewest states whose discarded weight stays below the cutoff, between the
floor and the cap. See the [truncation rules](input.md#truncation).

```toml
[dmrg.bond_dims]
max = [256]
min = [16]
discarded_weight_cutoff = 1.0e-10
```

### Convergence controls

- **Random-wavefunction noise:** set `dmrg.sweeps.noise` to early-sweep relative-size
  prefactors, e.g. `[0.05, 0.05]`; see the [noise rules](input.md#noise-and-stability).
- **Stability check:** after convergence, an extra sweep probes for lower-energy states
  orthogonal to the current roots; if found, optimization resumes.

```toml
[dmrg.sweeps]
noise = [0.05, 0.05, 0.01, 0.0]
stability_check = true
```

### Energy extrapolation

For one root, fit energies at smaller bond dimensions to zero discarded fraction.
See {ref}`extrapolation controls <energy-extrapolation>` for schedules and error estimates.

```toml
[dmrg.extrapolation]
bond_dims = "auto"
```

(energy-extrapolation-h14)=
```{figure} ../_static/figures/h14-extrapolation.svg
:figclass: only-light
:alt: H14 main optimization and decreasing-D extrapolation, with a discarded-fraction fit intercept close to the full CI reference.

```

```{figure} ../_static/figures/h14-extrapolation-dark.svg
:figclass: only-dark
:alt: H14 main optimization and decreasing-D extrapolation, with a discarded-fraction fit intercept close to the full CI reference.

```

:::{container} vm-output
```{literalinclude} ../outputs/h14-extrapolation.txt
:language: text
:caption: VibeMaquis extrapolation output
```
:::

Run it: `vibemaquis examples/h14-extrapolation.toml` ([input](https://github.com/qcscine/vibemaquis/blob/main/examples/h14-extrapolation.toml)).

## Measurements

Selected measurements are written to one HDF5 file, `output.measure`. The TOML selectors have the
names of the Python functions.

### Reduced Density Matrices

Each transition selector takes a list of zero-based `[bra, ket]` root pairs.

```toml
[dmrg.roots]
count = 3
[measure]
rdm12 = true
rdm3 = true
trdm12 = [[0, 1], [0, 2]]  # transition 1- and 2-RDMs for both pairs
trdm3 = [[1, 0], [1, 2]]   # independently selected transition 3-RDMs
[output]
measure = "measurements.h5"
```
```python
ket = result.roots[0].wf
bra = result.roots[1].wf
one, two = vm.rdm12(ket)   # or vm.rdm12(result): weighted root average
three = vm.rdm3(ket)       # packed 3-RDM
t1, t2 = vm.trdm12(bra, ket)
```

The densities are spin-summed spatial RDMs. Indices start at 0 and follow the original
FCIDUMP orbital order, including when the solver reorders orbitals internally.

$$
\begin{aligned}
\texttt{one}[p,q]
&= \sum_{\sigma}^{\{\alpha,\beta\}}\langle a^\dagger_{p\sigma}a_{q\sigma}\rangle, \\
\texttt{two}[p,q,r,s]
&= \sum_{\sigma,\tau}^{\{\alpha,\beta\}}\langle
a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}\rangle, \\
\texttt{three}[p,q,r,s,t,u]
&= \sum_{\sigma,\tau,\nu}^{\{\alpha,\beta\}}\langle
a^\dagger_{p\sigma}a^\dagger_{r\tau}a^\dagger_{t\nu}
a_{u\nu}a_{s\tau}a_{q\sigma}\rangle.
\end{aligned}
$$

`three` uses packed storage: permutations of the three index pairs share one value to save memory.
For $L$ orbitals: $\binom{L^2+2}{3}$ stored elements instead of $L^6$.
`three[p,q,r,s,t,u]` accesses any element; `three.to_dense()` expands the full array.

### Orbital Quantum Information

For one- and two-orbital reduced density matrices $\rho_i$ and $\rho_{ij}$:

$$
\begin{aligned}
S_i &= -\operatorname{Tr}(\rho_i\ln\rho_i), \qquad
S_{ij} = -\operatorname{Tr}(\rho_{ij}\ln\rho_{ij}), \\
I_{ij} &= \tfrac12(S_i+S_j-S_{ij})(1-\delta_{ij}).
\end{aligned}
$$

```toml
[measure]
orb_q_info = true
[output]
measure = "measurements.h5"
```
```python
ket = result.roots[0].wf
info = vm.orb_q_info(ket)
s_i = info.s1[0]               # one-orbital entropy
s_ij = info.s2[0, 1]           # two-orbital entropy
i_ij = info.mutual_info[0, 1]  # half mutual information
order = info.fiedler_order     # suggested orbital ordering
```

Indices use zero-based FCIDUMP order; density matrices use the spin-multiplet average.

(polyene-active-space)=
```{figure} ../_static/figures/polyene-active-space.svg
:figclass: only-light
:alt: Left, AutoCAS-style entropy-threshold plateau selects ten of twelve decapentaene candidate orbitals; right, the ten retained orbitals in Fiedler order derived from the same candidate-state mutual-information submatrix.

(a) Number of orbitals with entropy $s_i$ above a threshold. The long flat step selects the ten π orbitals. (b) These orbitals in Fiedler order. Circle area: $s_i$. Lines: mutual information $I_{ij}$.

Run it: [`examples/polyene_active_space.py`](https://github.com/qcscine/vibemaquis/blob/main/examples/polyene_active_space.py).
```

```{figure} ../_static/figures/polyene-active-space-dark.svg
:figclass: only-dark
:alt: Left, AutoCAS-style entropy-threshold plateau selects ten of twelve decapentaene candidate orbitals; right, the ten retained orbitals in Fiedler order derived from the same candidate-state mutual-information submatrix.

(a) Number of orbitals with entropy $s_i$ above a threshold. The long flat step selects the ten π orbitals. (b) These orbitals in Fiedler order. Circle area: $s_i$. Lines: mutual information $I_{ij}$.

Run it: [`examples/polyene_active_space.py`](https://github.com/qcscine/vibemaquis/blob/main/examples/polyene_active_space.py).
```

[Details](../developer/theory.md#104-orbital-entropies-and-mutual-information).

### Wavefunction Analysis

Overlaps and per-bond entanglement of retained states, from Python or C++:

```python
ket = result.roots[0].wf
s = vm.overlap(result.roots[1].wf, ket)  # normalized <bra|ket>
dims = ket.bond_dims                     # kept multiplets per bond
cuts = vm.schmidt_spectrum(ket)          # one record per bond
entropies = [cut.entropy for cut in cuts]
```

Bond $i$ separates sites $0..i$ from the rest, in site order (`ket.orbital_order`).
See the [definitions](python.md#bond-dimensions-and-spectra) and the
[measurement API](../api/measurements.md#overlap).

### CASPT2 Densities

Measure the 3-RDM and the 4-RDM contracted with a diagonal Fock matrix:

$$
\texttt{fock4}[p,q,r,s,t,u]
= \sum_w \epsilon_w\,\Gamma^{(4)}[p,q,r,s,t,u,w,w],
$$

where $\epsilon_w=\texttt{fock\_diagonal}[w]$ are the quasi-canonical orbital energies.
The Fock selectors also return the 3-RDM. `measure.bond_dim` compresses the state before these
high-rank measurements, the others use the original state. See the
[measurement controls](input.md#measure) and [HDF5 datasets](output.md#hdf5-measurements).

```toml
[measure]
rdm3_fock = true
fock_diagonal = [-15.7, -1.5, -0.7, -0.6, -0.6, 0.2, 0.2, 0.8]   # one per orbital
bond_dim = 64  # SVD-compress copies before high-rank measurements
[output]
measure = "measurements.h5"
```
```python
ket = result.roots[0].wf
ket = vm.compress(ket, bond_dim=64)  # one SVD sweep, no energy optimization
fock_diagonal = [-15.7, -1.5, -0.7, -0.6, -0.6, 0.2, 0.2, 0.8]
three, fock4 = vm.rdm3_fock(ket, fock_diagonal)
```

## Running

### Checkpoints and restarts

Checkpoints are saved after each sweep. `input.restart` resumes the same run, continuing its
sweep counts and schedules.

```toml
[input]
fcidump = "n2.fcidump"
restart = "run.h5"
[output]
chkp = "run.h5"  # overwrites previous checkpoint
```

To start a new run from a saved MPS, use `dmrg.init.method = "chkp"`.
See [compatibility rules](input.md#restart-compatibility) for allowed changes.

```toml
[dmrg.init]
method = "chkp"
chkp = "run.h5"
chkp_root = 1  # optional: a single-root run from this root
```
```python
vm.DMRGOpts(init_method="chkp", init_chkp="run.h5")
wf = vm.load_wf("run.h5")  # root=1 picks a multi-root run's root
print(wf.energy, wf.converged, wf.root)  # the checkpoint's; unconverged roots warn on load
```

Python can also try an optional checkpoint and fall back to a fresh start, see
[`checkpoint_start`](../api/pyscf.md#checkpoints-and-restart-schedules).

### GPUs and several nodes

Select CUDA in `[dmrg.execution]`. Build with `-DVM_ENABLE_CUDA=ON -DVM_ENABLE_MPI=ON` and launch one process
per GPU on one node or across nodes; see the [launch rules](input.md#distributed-split-factorizations).
Canonical operators stay at fixed GPU homes; readers receive complete pre-sums.
See the [planner reference](https://github.com/qcscine/vibemaquis/blob/main/tools/dryrun/README.md#gpu-homes-and-complete-pre-sums).

```toml
[dmrg.execution]
backend = "cuda"
gpu_devices = []  # every visible GPU
```
```python
from mpi4py import MPI
vm.set_communicator(MPI.COMM_WORLD)
opts = vm.DMRGOpts(execution=vm.Execution(backend="cuda"))  # measurements take it too
```

Launch with one visible GPU per process:

```sh
srun --ntasks-per-node=4 --gpus-per-task=1 vibemaquis run.toml
```

```{warning}
Running with several MPI processes is experimental.
```

### Memory

`max_memory` is the host-memory budget per process (about node memory divided by processes
per node). Set `scratch_dir` to let larger runs write
the excess to disk. Without it, such a run stops with an error. Sizes are MB or strings such as
`"400GB"`, see the {ref}`units <memory-units>`.

```toml
[dmrg.execution]
max_memory = "400GB"
scratch_dir = "/scratch/me/vibemaquis"  # optional: boundaries beyond max_memory go here
cpu_threads = 0  # available physical cores (Linux: respects affinity)
```
```python
vm.Execution(max_memory="400GB", scratch_dir="/scratch/me/vibemaquis")
```

### Output

```sh
vibemaquis run.toml -q  # summary only; -v per bond, -vv with phase timings
vibemaquis run.toml --results-file r.yaml --log-file events.jsonl
vibemaquis --params  # every TOML key, type and default; --params dmrg.sweeps.noise for details
vibemaquis --version
```

**Result YAML:** rewritten after each sweep. It holds:

- the resolved input
- every sweep and update
- warnings and timings
- per-GPU timings

See the [result reference](output.md).

**Python:** `vm.run` returns scientific results and operation timing in a `DMRGResult`.
The YAML also contains the resolved configuration and detailed solver and measurement telemetry.

- Any status other than converged raises `RunError`; `raise_on_failure=False` returns the
  result instead.
- Run warnings are issued as `RuntimeWarning`s.

## PySCF

VibeMaquis runs as the active-space solver of PySCF's CASSCF and CASCI.

**Recommended: `DMRGSCF`.** It builds a one-step CASSCF with VibeMaquis attached. Each orbital
step restarts from the previous wave function, and the solves get shorter as the orbitals
converge. It uses density fitting when `mf` does.

```python
from pyscf import gto, scf
import vibemaquis as vm
from vibemaquis.pyscf import DMRGSCF

mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="cc-pvdz")
mf = scf.RHF(mol).run()

mc = DMRGSCF(
    mf, 8, 10,                               # CAS(10e, 8o)
    maxM=1000,                               # bond dimension
    execution=vm.Execution(backend="cuda"),  # run on the GPUs
).run()

dm1, dm2 = vm.rdm12(mc.ci.wf)   # measurements on the final wave function
info = vm.orb_q_info(mc.ci.wf)
```

**Bond dimension:** repeat with a larger `maxM`. The result is converged when the energy changes
by less than the accuracy you need.

**Spin:** `spin` is 2S. Without it, the spin comes from an (α, β) electron pair, then from
`mol.spin`.

```python
mc = DMRGSCF(mf, 8, 10, spin=2)   # triplet
mc = DMRGSCF(mf, 8, (6, 4))       # the same triplet, from the electron pair
```

**Excited states:** state-average as usual. All roots share the selected or inferred total spin.
PySCF's default FCI solver can also return roots of other spins.

```python
mc = DMRGSCF(mf, 8, 10, maxM=1000).state_average_([0.5, 0.5])
```

**CASCI and CASSCF objects:** VibeMaquis can also be used directly as the `fcisolver` of PySCF's
`CASCI` and `CASSCF` objects:

```python
from pyscf import mcscf
from vibemaquis.pyscf import DMRGCI

mc = mcscf.CASCI(mf, 8, 10).set(
    fcisolver=DMRGCI(mol, max_bond_dims=(1000,))
)
```

**Two-step CASSCF:** `mc.mc2step()` alternates full DMRG solves with orbital steps. The
sequential excited-state solver only supports this mode.

See the [PySCF reference](../api/pyscf.md) for restart settings, checkpoints and warnings.

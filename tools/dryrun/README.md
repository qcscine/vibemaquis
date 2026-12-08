# Offline allocation replay

Build the static developer tool with the configured preset:

```sh
cmake --build --preset default --target dryrun
```

## Checkpoint and ledger replay

Measure root 0 of an existing checkpoint, with its actual tensor shapes and orbital order:

```sh
build/default/tests/unit/dryrun/dryrun \
  --fcidump molecule.fcidump --restart molecule.h5 --measure rdm12 \
  --devices 4 --gpu-gb 102.005
```

`--measure rdm3` selects the packed 3-RDM. `--measure rdm3_fock` additionally requires
`--fock-diagonal e1,e2,...`, one finite energy per orbital in **original orbital order**.
`--threads N` controls host planning (default 32). The checkpoint and FCIDUMP
must agree on orbitals, irreps, and electron count. GPU counts must be positive; GPU GB
are decimal, per device, and default to 102.005 GB. `--host-gb` is the simulated process's host budget, shared across its GPUs. The solve census and measurement shapes
without GPU QR blocks need no GPU.

The tool and library use one planning backend and the production measurement traversal.
Gauging derives the exact thin-QR bond shapes from `min(rows, cols)` without numerical QRs.
Passes cover contiguous first-site groups. The library plans all groups, bisects failing ranges
by group count, and measures fitting ranges in first-site order. An unsplittable group reports
its first site, device, required bytes and capacity before measurement. Production capacity is
the free memory queried after the engine, handles, lanes and eight QR providers per local GPU
are fully constructed and synchronized; MPI gathers it in global device order. The host engine
has unlimited capacity. No memory fraction or margin is applied.
It returns zero inner products; these are allocation predictions, not measured RDMs.
Each `LIVE operation K kind phase P device D bytes B capacity C` line counts the
states and temporary allocations live on that device. `PEAK device D bytes B` gives the
maximum stream-ordered allocation sum; `PEAK_AT` identifies its operation and phase. The tool
exits 1 if the replay exceeds capacity, and 2 on an invalid request,
an unsplittable group, or an unsupported QR shape.

Bytes count explicit allocations, including the one-element floor of an empty arena request.
The ctest action probes compare planning-arena fields against the device executor. Step probes compare the pure census's booked work and transient arena peak against
the production step. These checks exclude Thrust temporary storage and CUDA library/driver
allocations; a hardware pool high-water mark can exceed the explicit payload.

Gauge QRs the GPU takes (rank at least 256) are counted as the GPU allocates them: matrix,
tau, status and cuSOLVER's workspace, which the CUDA build queries from cuSOLVER (a test checks
it against the GPU QR's pool high-water mark).
The CPU-only build stops with an error when a GPU QR shape appears; use the CUDA build's
`dryrun`. A provider runs its QRs one after another, so a device's gauge peak is the sum of
its providers' largest QRs.
Providers are interleaved across local devices, matching production's cost assignment.

**Not modelled by offline dryrun:** pages the pool reserves beyond bytes in use (fragmentation), and device
memory outside the pool other than the lane workspaces (CUDA context, NCCL, cuBLAS and cuSOLVER
handles): the tool’s offline capacity remains the requested GPU memory less the 33 lane workspaces of
32 MiB, an upper bound. Production uses measured free bytes instead. Result device tables
include both `bytes.peak` (in use) and `bytes.pool_reserved` (reserved high-water mark). Explicit
arena counters are independent of vendor copy-scratch constants. Thrust temporary allocations
are not included in the shape-only census.

The existing solve replay remains available:

```sh
dryrun --fcidump molecule.fcidump --ledger sweep.jsonl --devices 4 --gpu-gb 102.005
dryrun --fcidump molecule.fcidump --bond-dim 256 --devices 1
```

A ledger records the real solve's bond dimensions. `--bond-dim` uses initial legal
sector dimensions throughout one rightward sweep and can underestimate a solved state's
needs. `--dump DIR` writes `census.jsonl` and the planner words;
`--census-bonds a,b,...` limits the dumped/sized bonds. The solve census uses supplied
post-split shapes: it does not model split SVD provider assignment, factor buffers or
cuSOLVER SVD workspaces, including the distributed split. Operator states use the fixed GPU-home map and canonical views; every device's stored payload is
counted directly. Pair operators remain at their homes.

`--dump DIR` records per-device booked action and step work, complete pre-sums, planner scratch and
explicit payload needs. It does not export call lists or work graphs.

Random-wavefunction noise is applied in place to the solved host vectors before ordinary SVD.
It adds no GPU allocation or contraction plan, so noisy and plain replays at identical bond
shapes have identical GPU peaks. The `step_pool_peak_per_device` field counts the step lifetime
peak including live boundaries and metadata, while `step.need_per_device` is isolated payload.

## GPU homes and complete pre-sums

Canonical operators have fixed GPU homes. Pair operators stay at home. Homes form local
pre-sums along GEMM K in bounded scratch, writing local outputs directly into final matrices
and remote outputs into sparse send packets. NCCL transports the packets to their readers.
A prefix-indexed receive kernel adds each packet into the final matrices while the next
receive runs on the communication stream. Missing local contributions are zeroed before
addition. The traffic guard bounds payload by the sparse reduction schedule.
Single-index sums form at their consumer after actual-read canonical operators are cached.
Boundary steps share source transforms and reduce completed outputs to their homes.

The host compiles a label skeleton ahead of the sweep. Current sector keys bind dimensions,
and exact native action, diagonal, cache and mix lists resolve on device. Call-building
scratch retires before mix construction, whose temporary storage retires before Davidson.
The shape-only census counts the same explicit arena lifetimes as execution.

Measurement products use one strided dot kernel per member block. Column reductions accumulate
into device pair results. One download per GPU carries results and a finite-value flag after
the existing completion. Nonfinite columns are rejected before scaling. Canonical adjoint
strides and bounded nonpair streams are retained. The planner counts one device double per
requested pair plus one flag. Parallel reduction order can vary.

For four GPUs and 54 orbitals the fixed pair assignment uses the recorded FeMoco ordering.
Other orbital/device counts distribute pair ordinals cyclically. CUDA execution supports GPU ranks across processes and nodes; launch one process per GPU
with the MPI build. CPU execution retains its host contraction engine.

`dryrun` emits `pool_peak_bytes_per_gpu` across the traversal. Counts exclude library and
driver allocations. With `--dump DIR`, create DIR first. `peak_snapshots` identifies each GPU's peak bond and phase with its live components.
Their sum equals that GPU's counted pool peak.

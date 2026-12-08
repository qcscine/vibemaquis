# Offline allocation replay

Build the static developer tool with the configured preset:

```sh
cmake --build --preset default --target dryrun
```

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
are decimal, per device, and default to 102.005 GB. The solve census and measurement shapes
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

Bytes are counted as the stream-ordered pool counts them in use: each request exactly. The
pre-pass coronene calibration matched the measured `measurement_timing[].bytes.peak` within 1 kB
(D256 rdm12: 521,806,975 vs 521,807,593 B; D64 rdm3_fock: 6,530,888,073 vs 6,530,888,711 B).

Gauge QRs the GPU takes (rank at least 256) are counted as the GPU allocates them: matrix,
tau, status and cuSOLVER's workspace, which the CUDA build queries from cuSOLVER (a test checks
it against the GPU QR's pool high-water mark).
The CPU-only build stops with an error when a GPU QR shape appears; use the CUDA build's
`dryrun`. A provider runs its QRs one after another, so a device's gauge peak is the sum of
its providers' largest QRs.
Providers are interleaved across local devices, matching production's cost assignment; density
eigensolves retain the eight providers on local device 0.

**Not modelled by offline dryrun:** pages the pool reserves beyond bytes in use (fragmentation), and device
memory outside the pool other than the lane workspaces (CUDA context, NCCL, cuBLAS and cuSOLVER
handles): the tool’s offline capacity remains the requested GPU memory less the 33 lane workspaces of
32 MiB, an upper bound. Production uses measured free bytes instead. Result device tables
include both `bytes.peak` (in use) and `bytes.pool_reserved` (reserved high-water mark). The host formula
for CUB batched-copy scratch follows CUDA 13.0's bundled CCCL (`DispatchBatchMemcpy`); a
CUDA/CCCL upgrade must check it.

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
cuSOLVER SVD workspaces, including the distributed split. It also omits the action's
exchange piece lists and approximates action-state bytes by equal rank shares.

`--dump DIR` also appends `calls<BOND>-<DEVICE>.jsonl`: every pointer-batched step
stage (0–2), action phase, diagonal and distributed mix call, and each dense
strided-batched call after row/column blocking. Use a fresh directory per replay.
Each record has `source`, `key` and `batch`; dense records also have the A/B/C
`strides`. Keys are `[round,batch,stage,wave,m,n,k,lda,ldb,ldc]` for steps and
`[chunk,phase,transpose_a,beta,m,n,k,lda,ldb,ldc]` for actions, diagonals and mixes.
Dense records use the same shape slots and put their beta in slot 3.

Solve replay also sizes a positive White step at each nonterminal selected bond, using the
shared step planner. The census records `white.need_per_device`, `white.flops_per_device`, `white.density_bytes` and
`white.eigen_bytes`; the last queries cuSOLVER when a density block reaches the GPU threshold.
`white.gram_calls_per_device` counts base-density and White GEMMs, including all roots.

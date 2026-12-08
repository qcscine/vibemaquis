# PySCF

[CASCI and CASSCF examples](../user/python.md#pyscf)

## Active-space solver

Attach `DMRGCI` through `mc.fcisolver` to `mcscf.CASCI` or `mcscf.CASSCF`.
Use `mc.kernel()` for one-step CASSCF or `mc.mc2step()` for two-step.
Sequential multi-root one-step solves are unsupported: `approx_kernel` raises
`NotImplementedError`. Use state-averaged roots or two-step `mc.mc2step()`.
`DMRGSCF(mf, norb, nelec, maxM=1000, tol=1e-8, *args, spin=None, execution=None,
max_sweeps=None, noise=None, orbital_order=None, chkp=None, extrapolate=None, **kwargs)`
builds CASSCF with the dmrgscf restart scheduler attached. The named solver keywords mean the
same as for `DMRGCI`; omitted ones keep its defaults. Assigning
`mc.fcisolver.spin` later has the same effect and survives PySCF's solver resets. It uses `DFCASSCF` when `mf.with_df`
is set. Extra positional arguments mean `ncore, frozen` in either branch; pass a DF
`auxbasis` by keyword. Other keywords go to PySCF's factory, for example `ncore=4`.
Upstream dmrgscf currently forwards positional extras unchanged, which exposes
PySCF's extra DF `auxbasis` slot; this adapter reserves that slot explicitly so
`ncore, frozen` keep their meaning. `maxM` sets the DMRG bond cap and `tol` sets
`energy_tol`; adjust other DMRG settings on `mc.fcisolver` after construction.

```{eval-rst}
.. autoapiclass:: vibemaquis.pyscf.DMRGCI
   :members: kernel, approx_kernel, restart_scheduler_, make_rdm1, make_rdm1s, make_rdm12, make_rdm123

.. autoapifunction:: vibemaquis.pyscf.DMRGSCF
```

## Checkpoints and restart schedules

Every solve writes a checkpoint, to `chkp` if set and otherwise to a private file
under `TMPDIR` deleted with the solver. `kernel` deliberately combines PySCF warm
starts with dmrgscf's scheduled restart switch:

| Request | Initialization and schedule |
|---|---|
| Scheduler sets `_restart`, or `fciRestart=True` | Latest matching MPS, short restart schedule |
| Otherwise, `ci0=True` (including one bool per root), or this solver's latest state tokens | Latest matching MPS, full user schedule starting at sweep zero |
| `ci0=False`/`None`, older tokens, no earlier checkpoint, or incompatible checkpoint | Configured fresh initialization, full user schedule |
| `fciRestart=False` | Force configured fresh initialization and the full schedule, overriding both other paths |

Only tokens from this solver's latest solve qualify for a token-driven warm start.
Only the full-schedule warm-start path validates `ci0` and refuses foreign CI vectors;
explicit `fciRestart` paths and `approx_kernel` ignore it. Sequential multi-root
checkpoint initialization remains unsupported; `kernel` falls back to a fresh full
schedule, while `approx_kernel` rejects that root method. The adapter sends one run with
`DMRGOpts(checkpoint_start=CheckpointStart(path, ...))`; `init_method` and its controls
remain the configured fresh fallback. Inside that run, metadata is read once and compared
with the current sector, orbital irreps, root method/count, and effective orbital order.
Identity permutations keep the integral storage; default ordering does not copy the ERIs.
Compatibility mismatches and checkpoint read/validation failures select the fresh path,
including missing, unreadable, or partially written files and allocation errors while
reading them. Optional reads are bounded by the run's orbital count. Invalid run controls
and other runtime failures remain errors. Explicit checkpoint initialization and identical-run continuation
still fail on unreadable or invalid files. Tensor reads
and norms occur only after metadata has been accepted. An accepted checkpoint starts at
sweep zero and applies the requested short schedule, if any; fresh fallback keeps the full
schedule. `result.restart == RestartKind.STARTED` records the warm path;
`result.checkpoint_fallback_reason` records a fresh fallback's reason.

For direct Python/C++ callers, `CheckpointStart(path, max_sweeps=None, energy_tol=None,
fallback_reason="")` is an optional attempt alongside the configured fresh method.
Without `max_sweeps`, accepted checkpoints use the full schedule. With it, they use the
short schedule in the table below; omitted `energy_tol` keeps the run's tolerance.
A nonempty `fallback_reason` records a caller-known incompatibility and skips that file.
This setting is available in direct options; TOML's explicit checkpoint initialization
and identical-run restart remain strict.

The adapter also matches the point-group name recorded with its latest solve, so a
changed group starts fresh even if internal labels coincide. This is the only adapter-side
compatibility condition; the run records that reason without reading the rejected file.
The checkpoint format and its `c1`/`fcidump_orbsym` identity encoding stay unchanged,
allowing symmetric FCIDUMP/CLI and PySCF checkpoints to be reused across frontends.
Checkpoint I/O and identity/sector checks are excluded from scalar preparation totals
and attributed once to `checkpoint_load_validate`. A continuation closes its reader
during session initialization, before the solve proceeds.
For automatic warm starts, `orbital_order=None` means input order;
`"fiedler"` adopts a compatible checkpoint's order. Each copied solver detaches inherited
metadata and gets its own private checkpoint on its first solve, including PySCF's
`__dict__.update` wrappers. For explicit `init_method="chkp", init_chkp=...`,
`orbital_order=None` adopts the stored order and incompatibility remains an error.
On `DMRGCI`, `init_chkp` keeps seeding attempts until a solve succeeds and a latest
checkpoint is available. Failed attempts do not discard it, and copied solvers retain
their configured seed. Later warm and scheduled starts use the latest checkpoint.
Explicit `chkp` paths remain user-controlled; sharing one path between solvers is
unsupported. Both automatic checkpoint paths allow changed integrals.

This hybrid deliberately differs from dmrgscf: dmrgscf ignores PySCF's `ci0` sentinel
and starts cold until its restart scheduler switches. Plain `mc.mc2step()`, repeated
CASCI solves and scanners retain full-schedule warm starts here. A large orbital rotation
(`ci0=False`) starts fresh unless a scheduled restart takes precedence. A truncated MPS
guess can converge to a different local minimum; the full warm-start schedule retains
the user's noise and stability settings.

The dmrgscf-style `restart_scheduler_()` callback requests a short restart when
`norm_gorb < dmrg_switch_tol` (default `1e-3`), or when `norm_ddm` is present and
`norm_ddm < 10 * dmrg_switch_tol`; otherwise it clears the flag. Attach it with
`mc.callback = mc.fcisolver.restart_scheduler_()`, or use `DMRGSCF`.
The callback requires PySCF's `envs['casscf']` and walks its active solver and nested
mixed-average children without retaining the original solver. Each solve reads `_restart`
once and consumes it when the requested checkpoint restart executes.
Input errors and successful fresh fallbacks retain a pending request for a valid retry. PySCF's
one-step micro callback follows `update_casdm` and precedes the next micro solve or
macro CASCI; the two-step micro callback precedes CASCI. Both also call back after
CASCI, so the scheduler suppresses all requests in the final macro iteration to
avoid an unconsumed terminal request. That iteration's normal CASCI uses the full
schedule (possibly warm); its approximate solves still request the short schedule.
Converged callbacks and `reset()` drop requests. There are no run-boundary hooks or
flag-clearing side effects in `dump_flags()`.

### Pending restart requests

```{warning}
The restart scheduler's flag lives on the solver as a pending, one-use request.
An accepted checkpoint restart consumes it once. A successful fresh fallback leaves
it pending; the next solve can retry from the new checkpoint. Ordinary adapter/binding
input validation errors also preserve it. A returned `VALIDATION_FAILED` result raises
`ValidationFailedError` with `solver.result` and operation timing available, preserving
the pending request, latest checkpoint, and solve generation for retry. Cross-field
controls are validated once, before the binding converts or copies the ERIs. Other failed
results or a progress callback failure consume the request and invalidate reuse. The callback can
request another restart for the next solve; it suppresses requests on convergence
and throughout the last macro iteration.
`dump_flags()` only prints settings and does not clear a pending request.

Code that calls `solver.kernel(...)` directly in its own loop, or reuses the solver
for a new geometry or problem outside PySCF's drivers, must call `solver.reset()`
first to drop any pending request. Otherwise, the next solve can take the short
restart schedule from the previous problem's MPS.

Checkpoints are reused only when the sector matches: orbital count, electron
counts, total spin, root count, point group, orbital symmetries, target irrep,
multi-root method and effective orbital order.
```

`approx_kernel` always requests the short restart schedule for one-step CASSCF micro
iterations, regardless of a passed `fciRestart`, as in dmrgscf. Its `ci0` is ignored;
`kernel` also ignores `ci0` for explicit `fciRestart=True`/`False` requests. Only the
full-schedule warm-start path validates CI input. A missing or incompatible checkpoint
falls back to the full user solve. Only a capped **short** approximate restart suppresses
cap warnings and preserves the last successful solve's `converged` flag, even after
an intervening failed call; `result.status` still reports
`MAX_SWEEPS`. A capped fresh fallback warns and sets `converged=False`. Filtering uses
`warning.kind == WarningKind.MAX_SWEEPS`, not warning text. Each entry also exposes
`warning.message`. Other warnings and failures remain visible. Normal `kernel` solves
still warn and set `converged=False` at their sweep cap.
Every solve clears public `converged` on entry; it stays false if the call raises.
Only the capped short approximate path restores the saved successful value.
The short schedule maps [dmrgscf's restart configuration](https://github.com/pyscf/dmrgscf/blob/master/pyscf/dmrgscf/dmrgci.py)
as follows:

| Setting | Short restart value |
|---|---|
| Bond cap and floor | Each user schedule's entry at `min(max_sweeps, len(schedule)) - 1`, the last entry the full solve can reach; the discarded-weight cutoff can truncate below the cap |
| Noise, stability probe and extrapolation | Disabled |
| Sweep energy tolerance | `energy_tol` (dmrgscf's sweep `tol`) |
| Davidson residual tolerance | User's `davidson_tol`, unchanged (default `1e-5`); Block's local `tol/10` has no new mapping to this absolute residual norm |
| Kernel sweep limit | `min(restart_max_sweeps, max_sweeps)`; `restart_max_sweeps=8` by default |
| Approximate sweep limit | `min(approx_max_sweeps, max_sweeps)`; `approx_max_sweeps=6` by default |
| Sweep algorithm | Two-site; dmrgscf/Block uses one-site here |

PySCF's call-time `tol` is validated but does not change short-restart tolerances.

Our constructor's **`restart=` remains a checkpoint path resuming an identical run**
(same Hamiltonian and weights), with precedence over both MPS initialization paths.
It is **not** dmrgscf's `fcisolver.restart = True` (always use the restart schedule).
Use `kernel(..., fciRestart=True)` to request that schedule explicitly, or attach the
scheduler to switch automatically. Use `init_method="chkp", init_chkp=...` for your
own starting MPS with the full user schedule.

## Spin-resolved density

`make_rdm1s(state, norb, nelec)` returns `(dm1a, dm1b)` in PySCF's convention,
`dm1[p,q] = <q† p>`. It uses the token's total spin `S`, not the electron projection
`M = (nalpha - nbeta)/2`, in IJQC 109, 3552 Eq. (3):

```text
dm1n_S = ((2 - N/2) * dm1 - einsum('pkkq->pq', dm2)) / (S + 1)
dm1n = (M / S) * dm1n_S  # zero for S = 0
dm1a, dm1b = (dm1 + dm1n)/2, (dm1 - dm1n)/2
```

`make_rdm12` already returns the reordered spatial convention
`dm2[p,q,r,s] = <p† r† s q>`, so the exchange contraction uses that order directly.
The total electron count must match the state token; any projection with `|M| <= S`
is allowed. An integer `nelec` selects `M = S`. PySCF's
state-average wrapper measures each root separately and returns the weighted alpha/beta
densities; no additional wrapper is needed. For `S=0` or `M=0`, only the 1-RDM
is measured and each component is half of it.

NEVPT2 (`nevpt_intermediate`, `_make_dm123`), `make_rdm4`, `trans_rdm1s`, and one-site
sweeps are not provided by this adapter.

#!/usr/bin/env python3
"""Compares DMRG results with the FCI references and writes a Markdown report.

Per (system, 2S), over its bond-dimension ladder:

FAIL (a defect, not a convergence question):
- a run produced no result, crashed, or timed out;
- variational violation: any energy below E_FCI by more than 1e-8 Eh;
- exactness: a run that discarded nothing in its final sweep misses E_FCI by more than
  1e-8 Eh. Discarding nothing keeps every state of positive weight, not the complete
  space: a first sweep that settles into one spatial symmetry can converge to an excited
  state of the target spin and drop the ground state's sector (for example stretched H2O
  triplet and quintet, Fe2+ singlet).
WARN (examine; may be convergence rather than a defect):
- the run at the largest cap did not converge;
- the energy rises with the cap by more than 1e-8 Eh;
- an exact-tier cap still discarded weight;
- the largest cap misses E_FCI by more than 1e-5 Eh.
NOTE: a smaller cap did not converge. With truncation, consecutive sweeps (opposite
directions) can alternate between two energies, so a tight energy_tol may never be met.

Usage: compare.py RESULTS.jsonl [--references PATH] [--report PATH]
Exit status 1 when any case fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXACT = 1e-8
ACCURATE = 1e-5
NOTHING = 1e-12  # a discarded weight at roundoff level (2.9e-14 was seen)


def energy_of(run: dict) -> float | None:
    value = run.get("energy")
    return value if value is not None else run.get("attempted_energy")


def extrapolate(runs: list[dict], reference: float) -> float | None:
    """Linear fit of energy against final discarded weight over the three largest caps."""
    points = [
        (run["final_discarded_weight"], energy_of(run))
        for run in runs[-3:]
        if energy_of(run) is not None and run.get("final_discarded_weight")
    ]
    if len(points) < 3:
        return None
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx == 0.0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in points) / sxx
    return my - slope * mx - reference


def judge(reference: dict, tier: str, runs: list[dict]) -> tuple[str, list[str]]:
    exact_energy = reference["energy"]
    next_energy = reference.get("next_energy")
    gap = None if next_energy is None else next_energy - exact_energy
    fails, warns, notes = [], [], []
    previous = None
    for run in runs:
        tag = f"D={run['cap']}"
        energy = energy_of(run)
        if run.get("status") == "no_result" or energy is None:
            fails.append(f"{tag}: no result ({run.get('exit')}): {run.get('error', '')[:120]}")
            continue
        error = energy - exact_energy
        if error < -EXACT:
            fails.append(f"{tag}: {error:.2e} Eh below FCI (variational violation)")
        exact_run = (run.get("final_discarded_weight") or 0.0) < NOTHING
        if exact_run and abs(error) > EXACT:
            context = "" if gap is None else f"; the next state of this spin is {gap:.1e} Eh up"
            fails.append(
                f"{tag}: {error:.2e} Eh from FCI with nothing discarded (trapped in an "
                f"excited state{context})"
            )
        if run["status"] != "converged":
            (warns if run is runs[-1] else notes).append(f"{tag}: {run['status']}")
        if previous is not None and energy > previous + EXACT:
            warns.append(f"{tag}: energy {energy - previous:.1e} Eh above the smaller cap")
        previous = energy
    if runs and not fails:
        last = runs[-1]
        error = energy_of(last) - exact_energy
        if tier == "exact" and (last.get("final_discarded_weight") or 0.0) >= NOTHING:
            warns.append(f"D={last['cap']}: still discards {last['final_discarded_weight']:.1e}")
        if abs(error) > ACCURATE:
            warns.append(f"D={last['cap']}: {error:.2e} Eh from FCI")
    verdict = "FAIL" if fails else "WARN" if warns else "PASS"
    return verdict, fails + warns + [f"note: {note}" for note in notes]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--references", type=Path, default=HERE / "data" / "references.json")
    parser.add_argument("--report", type=Path, help="also write the report here")
    arguments = parser.parse_args()

    references = json.loads(arguments.references.read_text())["systems"]
    latest: dict[tuple[str, int, int], dict] = {}
    for line in arguments.results.read_text().splitlines():
        run = json.loads(line)
        latest[(run["system"], run["spin_twice"], run["cap"])] = run
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for (system, spin, _), run in latest.items():
        grouped[(system, spin)].append(run)

    caps = sorted({cap for _, _, cap in latest})
    lines = [
        "# FCI benchmark",
        "",
        "Error = E(DMRG) - E(FCI) in Eh at each bond-dimension cap (SU(2) multiplets);",
        "dw = discarded weight of the final sweep at the largest cap; extrap = error of a",
        "linear extrapolation in discarded weight.",
        "",
        "| System | 2S | dets | E(FCI) | "
        + " | ".join(f"D={cap}" for cap in caps)
        + " | dw | extrap | Verdict |",
        "|---|---:|---:|---:|" + "---:|" * len(caps) + "---:|---:|---|",
    ]
    notes: list[str] = []
    counts = defaultdict(int)
    for (system, spin), runs in sorted(grouped.items()):
        entry = references[system]
        reference = entry["spins"][str(spin)]
        runs.sort(key=lambda run: run["cap"])
        verdict, messages = judge(reference, entry["tier"], runs)
        counts[verdict] += 1
        by_cap = {run["cap"]: run for run in runs}
        cells = []
        for cap in caps:
            run = by_cap.get(cap)
            energy = energy_of(run) if run else None
            cells.append("" if energy is None else f"{energy - reference['energy']:.1e}")
        last = runs[-1]
        dw = last.get("final_discarded_weight")
        extrapolated = extrapolate(runs, reference["energy"])
        lines.append(
            f"| {system} | {spin} | {reference['ndet']} | {reference['energy']:.10f} | "
            + " | ".join(cells)
            + f" | {'' if dw is None else f'{dw:.1e}'}"
            + f" | {'' if extrapolated is None else f'{extrapolated:.1e}'} | {verdict} |"
        )
        notes.extend(f"- {system} 2S={spin}: {message}" for message in messages)
    missing = [
        f"{system} 2S={spin}"
        for system, entry in references.items()
        for spin in entry["spins"]
        if (system, int(spin)) not in grouped
    ]
    lines += ["", f"PASS {counts['PASS']}, WARN {counts['WARN']}, FAIL {counts['FAIL']}."]
    if missing:
        lines.append(f"Not run: {', '.join(missing)}.")
    if notes:
        lines += ["", "## Findings", "", *notes]
    report = "\n".join(lines) + "\n"
    print(report)
    if arguments.report:
        arguments.report.write_text(report)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())

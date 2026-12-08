#!/usr/bin/env python3
"""Runs the VibeMaquis CLI on every benchmark case and records one JSON line per run.

A case is (system, 2S, bond-dimension cap). Each run is a fresh CLI invocation whose
schedule ramps up to its cap (a run may stop on energy convergence before the end of a
schedule, so every cap gets its own run). Runs execute concurrently, one per listed GPU.
Results are appended to RESULTS (default: <output>/results.jsonl); cases already recorded
there are skipped, so an interrupted campaign resumes.

Usage: run_dmrg.py --cli PATH [--gpus 0,1,...] [--systems REGEX] [--output DIR]
Requires PyYAML.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# Bond-dimension caps (SU(2) multiplets). An exact-tier cap exceeds every full bond
# dimension of its system, so the last run truncates nothing.
LADDERS = {"exact": (16, 64, 4096), "truncated": (250, 500, 1000, 2000)}


def schedule(cap: int) -> list[int]:
    ramp = sorted({max(16, cap // 8), max(16, cap // 4), max(16, cap // 2), cap})
    return [d for d in ramp if d <= cap]


def toml(fcidump: Path, spin_twice: int, cap: int, arguments, gpu: int | None) -> str:
    devices = f"[{gpu}]" if gpu is not None else "[]"
    return f"""[input]
fcidump = "{fcidump}"

[system]
spin_twice = {spin_twice}

[dmrg.execution]
backend = "{arguments.backend}"
gpu_devices = {devices}
cpu_threads = {arguments.cpu_threads}

[dmrg.bond_dims]
max = {schedule(cap)}
discarded_weight_cutoff = 0.0

[dmrg.sweeps]
max = {arguments.max_sweeps}
energy_tol = {arguments.energy_tol:.1e}

[dmrg.davidson]
tol = 1.0e-5
max_iterations = 1000

[output]
verbosity = "sweep"
result_yaml = "result.yaml"
"""


def summarize(result: dict) -> dict:
    root = result["roots"][0]
    sweeps = root.get("sweeps") or []
    last = sweeps[-1] if sweeps else {}
    final_updates = [
        u for u in root.get("updates") or [] if u["sweep_index"] == last.get("sweep_index")
    ]
    return {
        "status": result["status"],
        "energy": root.get("energy"),
        "attempted_energy": root.get("attempted_energy"),
        "nsweeps": len(sweeps),
        "final_discarded_weight": last.get("maximum_discarded_weight"),
        "final_retained": max((u["retained_bond_dimension"] for u in final_updates), default=None),
        "final_retained_full": max(
            (u["retained_full_bond_dimension"] for u in final_updates), default=None
        ),
        "final_energy_delta": last.get("energy_delta"),
        "residual": root.get("maximum_independent_residual_norm"),
        "h_applies": root.get("physical_h_napplies"),
        "sweep_energies": [s.get("energy") for s in sweeps],
        "dmrg_seconds": result.get("wall_seconds"),
    }


def run_case(case: dict, gpu: int | None, arguments, work: Path) -> dict:
    name = f"{case['system']}_s{case['spin_twice']}_d{case['cap']}"
    directory = work / name
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    (directory / "input.toml").write_text(
        toml(case["fcidump"], case["spin_twice"], case["cap"], arguments, gpu)
    )
    started = time.perf_counter()
    try:
        process = subprocess.run(
            [str(arguments.cli), "input.toml"],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=arguments.timeout,
        )
        exit_code, stdout, stderr = process.returncode, process.stdout, process.stderr
    except subprocess.TimeoutExpired as error:
        exit_code, stdout, stderr = "timeout", error.stdout or "", error.stderr or ""
    (directory / "stdout.txt").write_text(stdout if isinstance(stdout, str) else stdout.decode())
    record = {
        "system": case["system"],
        "spin_twice": case["spin_twice"],
        "cap": case["cap"],
        "schedule": schedule(case["cap"]),
        "backend": arguments.backend,
        "gpu": gpu,
        "exit": exit_code,
        "wall_seconds": time.perf_counter() - started,
    }
    result_path = directory / "result.yaml"
    if result_path.exists():
        record.update(summarize(yaml.safe_load(result_path.read_text())))
        if not arguments.keep_results:
            result_path.unlink()
    else:
        tail = (stderr if isinstance(stderr, str) else stderr.decode()).strip().splitlines()
        record["status"] = "no_result"
        record["error"] = "\n".join(tail[-5:])
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cli", type=Path, required=True, help="vibemaquis executable")
    parser.add_argument("--references", type=Path, default=HERE / "data" / "references.json")
    parser.add_argument("--output", type=Path, default=Path("fci-benchmark-results"))
    parser.add_argument("--systems", default=".*", help="regular expression on system names")
    parser.add_argument("--tier", choices=("exact", "truncated"), help="only this tier")
    parser.add_argument("--gpus", default="0", help="comma-separated device indices, one run each")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, help="per run (default: cores / runs)")
    parser.add_argument("--max-sweeps", type=int, default=30)
    parser.add_argument("--energy-tol", type=float, default=1e-9)
    parser.add_argument("--timeout", type=float, default=6 * 3600.0, help="seconds per run")
    parser.add_argument("--rerun", action="store_true", help="ignore recorded results")
    parser.add_argument("--keep-results", action="store_true", help="keep each result.yaml")
    arguments = parser.parse_args()

    references = json.loads(arguments.references.read_text())
    gpus: list[int | None] = (
        [int(g) for g in arguments.gpus.split(",")] if arguments.backend == "cuda" else [None]
    )
    if arguments.cpu_threads is None:
        arguments.cpu_threads = max(1, (os.cpu_count() or 1) // len(gpus))
    arguments.cli = arguments.cli.resolve()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "results.jsonl"
    done = set()
    if results_path.exists() and not arguments.rerun:
        for line in results_path.read_text().splitlines():
            record = json.loads(line)
            if record.get("status") != "no_result":
                done.add((record["system"], record["spin_twice"], record["cap"]))

    cases = queue.Queue()
    total = 0
    for name, system in references["systems"].items():
        if not re.search(arguments.systems, name):
            continue
        if arguments.tier and system["tier"] != arguments.tier:
            continue
        fcidump = (ROOT / system["fcidump"]).resolve()
        for spin in system["spins"]:
            for cap in LADDERS[system["tier"]]:
                if (name, int(spin), cap) in done:
                    continue
                cases.put({"system": name, "spin_twice": int(spin), "cap": cap, "fcidump": fcidump})
                total += 1
    print(f"{total} runs on {len(gpus)} worker(s); results in {results_path}", flush=True)

    lock = threading.Lock()
    finished = [0]

    def worker(gpu: int | None) -> None:
        while True:
            try:
                case = cases.get_nowait()
            except queue.Empty:
                return
            record = run_case(case, gpu, arguments, output / "runs")
            with lock:
                with results_path.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                finished[0] += 1
                energy = record.get("energy") or record.get("attempted_energy")
                print(
                    f"[{finished[0]}/{total}] {record['system']} 2S={record['spin_twice']} "
                    f"D={record['cap']}: {record['status']} E={energy} "
                    f"{record['wall_seconds']:.1f}s",
                    flush=True,
                )

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())

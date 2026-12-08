#!/usr/bin/env python3
"""Run one clean private sequential call per accepted backend and root count."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from run_root_rdm_validation import _write_fcidump


def _run_once(
    runner: Path,
    fcidump: Path,
    backend: str,
    nroots: int,
    point_group: str,
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    completed = subprocess.run(
        [
            str(runner),
            str(fcidump),
            backend,
            str(nroots),
        ],
        check=False,
        text=True,
        capture_output=True,
        env=environment,
        timeout=180,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{backend} R={nroots} failed ({completed.returncode}):\n"
            f"stdout={completed.stdout}\nstderr={completed.stderr}"
        )
    return json.loads(completed.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixtures", type=Path, default=Path("tests/data/multi_root/fixtures.json")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tests/reference/multi_root_pyscf_2_13_1.json"),
    )
    args = parser.parse_args()
    backends = ("su2",)
    fixture_bytes = args.fixtures.read_bytes()
    fixture_document = json.loads(fixture_bytes)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["pyscf_version"] != "2.13.1":
        raise RuntimeError("oracle manifest must be pinned to PySCF 2.13.1")
    if manifest["fixture_sha256"] != hashlib.sha256(fixture_bytes).hexdigest():
        raise RuntimeError("PySCF manifest does not match the fixture document")
    fixtures = {item["name"]: item for item in fixture_document["fixtures"]}
    oracles = {item["name"]: item for item in manifest["fixtures"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    scientific_observations: list[dict[str, Any]] = []
    for fixture_name in (
        "c1_three_root",
        "d2h_nontrivial_pg",
        "c1_near_degenerate",
        "c1_exact_degenerate",
    ):
        fixture = fixtures[fixture_name]
        oracle = oracles[fixture_name]
        fcidump = args.output.with_name(f"{args.output.stem}-{fixture_name}.fcidump")
        _write_fcidump(fixture, fcidump)
        try:
            for backend in backends:
                nroots = int(fixture["root_count"])
                observation = _run_once(
                    args.runner.resolve(),
                    fcidump.resolve(),
                    backend,
                    nroots,
                    fixture["group"],
                )
                expected = [
                    float(item["energy"]) for item in oracle[backend]["verified_roots"][:nroots]
                ]
                actual = [float(item["root_energy"]) for item in observation["roots"]]
                tolerance = max(8.0e-7, float(fixture["cluster_tolerance"]))
                # Individual vectors in an exactly degenerate cluster may rotate;
                # only that fixture uses an energy multiset. Isolated and near-
                # degenerate fixtures remain root-ordered so accidental swapping
                # cannot hide behind sorting.
                exact_degenerate = fixture["description"] == "exact-degenerate"
                compared_actual = sorted(actual) if exact_degenerate else actual
                compared_expected = sorted(expected) if exact_degenerate else expected
                for root, (actual_energy, expected_energy) in enumerate(
                    zip(compared_actual, compared_expected, strict=True)
                ):
                    error = abs(actual_energy - expected_energy)
                    if error > tolerance:
                        raise RuntimeError(
                            f"{fixture_name} {backend} root/subspace {root}: "
                            f"PySCF={expected_energy:.17g}, VibeMaquis={actual_energy:.17g}, "
                            f"abs_error={error:.3g}, tolerance={tolerance:.3g}"
                        )
                maximum_overlap = max(
                    (value for root in observation["roots"] for value in root["overlaps"]),
                    default=0.0,
                )
                if maximum_overlap > 3.0e-7:
                    raise RuntimeError(
                        f"{fixture_name} {backend}: normalized Gram off-diagonal "
                        f"{maximum_overlap:.3g} exceeds 3e-7"
                    )
                observation["fixture"] = fixture_name
                observation["oracle_mode"] = (
                    "degenerate_energy_multiset_plus_normalized_gram"
                    if fixture["description"] == "exact-degenerate"
                    else "root_energy_plus_normalized_gram"
                )
                scientific_observations.append(observation)
        finally:
            fcidump.unlink(missing_ok=True)

    fixture = fixtures["c1_three_root"]
    oracle = oracles["c1_three_root"]
    fcidump = args.output.with_suffix(".fcidump")
    _write_fcidump(fixture, fcidump)
    observations: list[dict[str, Any]] = []
    try:
        for backend in backends:
            expected = [float(item["energy"]) for item in oracle[backend]["verified_roots"]]
            for nroots in (1, 2, 3, 4):
                observation = _run_once(
                    args.runner.resolve(),
                    fcidump.resolve(),
                    backend,
                    nroots,
                    fixture["group"],
                )
                for root in range(nroots):
                    actual = float(observation["roots"][root]["root_energy"])
                    error = abs(actual - expected[root])
                    if error > 8.0e-7:
                        raise RuntimeError(
                            f"c1_three_root {backend} root {root}: "
                            f"PySCF={expected[root]:.17g}, VibeMaquis={actual:.17g}, "
                            f"abs_error={error:.3g}, tolerance=8e-7"
                        )
                observation["time_per_root"] = observation["wall_seconds"] / nroots
                if observations and observations[-1]["backend"] == backend:
                    observation["incremental_wall_seconds"] = (
                        observation["wall_seconds"] - observations[-1]["wall_seconds"]
                    )
                    observation["incremental_peak_rss_kib"] = (
                        observation["peak_rss_kib"] - observations[-1]["peak_rss_kib"]
                    )
                else:
                    observation["incremental_wall_seconds"] = None
                    observation["incremental_peak_rss_kib"] = None
                observations.append(observation)
    finally:
        fcidump.unlink(missing_ok=True)

    larger_shape_scaling: list[dict[str, Any]] = []
    larger_fixture = fixtures["d2h_nontrivial_pg"]
    larger_oracle = oracles["d2h_nontrivial_pg"]
    larger_fcidump = args.output.with_name(f"{args.output.stem}-d2h-scaling.fcidump")
    _write_fcidump(larger_fixture, larger_fcidump)
    try:
        for backend in backends:
            expected = [float(item["energy"]) for item in larger_oracle[backend]["verified_roots"]]
            for nroots in (1, 2, 3):
                observation = _run_once(
                    args.runner.resolve(),
                    larger_fcidump.resolve(),
                    backend,
                    nroots,
                    larger_fixture["group"],
                )
                for root in range(nroots):
                    if (
                        abs(float(observation["roots"][root]["root_energy"]) - expected[root])
                        > 8.0e-7
                    ):
                        raise RuntimeError(
                            f"d2h scaling {backend} root {root} failed independent energy check"
                        )
                observation["fixture"] = "d2h_nontrivial_pg"
                larger_shape_scaling.append(observation)
    finally:
        larger_fcidump.unlink(missing_ok=True)

    payload = {
        "method": "sequential_orthogonal",
        "fixture": "c1_three_root",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "pyscf_version": manifest["pyscf_version"],
        "protocol": "one clean process, exactly one root-set call, one raw observation",
        "scientific_fixture_matrix": scientific_observations,
        "larger_shape_scaling": larger_shape_scaling,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "ncpus": os.cpu_count(),
            "compiler": subprocess.run(
                [os.environ.get("CXX", "c++"), "--version"],
                check=False,
                text=True,
                capture_output=True,
            ).stdout.splitlines()[0],
            "thread_environment": {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        },
        "observations": observations,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

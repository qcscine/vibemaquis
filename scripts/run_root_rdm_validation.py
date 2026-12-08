#!/usr/bin/env python3
"""Compare public multi-root energies/RDMs against the pinned PySCF oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _canonical_pair(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i <= j else (j, i)


def _canonical_eri(i: int, j: int, k: int, orbital_l: int) -> tuple[int, int, int, int]:
    first = _canonical_pair(i, j)
    second = _canonical_pair(k, orbital_l)
    if second < first:
        first, second = second, first
    return (*first, *second)


def _write_fcidump(fixture: dict[str, Any], path: Path) -> None:
    norb = int(fixture["norb"])
    lines = [
        f"&FCI NORB={norb}, NELEC={fixture['nelec']}, MS2={fixture['ms2']}, "
        + "ORBSYM="
        + ",".join(str(int(value) + 1) for value in fixture["orbsym"])
        + " &END"
    ]
    owned: dict[tuple[int, int, int, int], float] = {}
    for i in range(norb):
        for j in range(norb):
            for k in range(norb):
                for orbital_l in range(norb):
                    value = float(fixture["eri"][i][j][k][orbital_l])
                    key = _canonical_eri(i, j, k, orbital_l)
                    previous = owned.setdefault(key, value)
                    if previous != value:
                        raise RuntimeError(f"fixture ERI symmetry conflict at {i, j, k, orbital_l}")
    for (i, j, k, orbital_l), value in sorted(owned.items()):
        if value != 0.0:
            lines.append(f" {value:.17g} {i + 1} {j + 1} {k + 1} {orbital_l + 1}")
    for i in range(norb):
        for j in range(i, norb):
            value = float(fixture["h1e"][i][j])
            if value != 0.0:
                lines.append(f" {value:.17g} {i + 1} {j + 1} 0 0")
    lines.append(f" {float(fixture['ecore']):.17g} 0 0 0 0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _flatten(value: Any) -> list[float]:
    if isinstance(value, list):
        result: list[float] = []
        for item in value:
            result.extend(_flatten(item))
        return result
    return [float(value)]


def _maximum_error(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        raise RuntimeError(f"tensor cardinality mismatch: {len(lhs)} != {len(rhs)}")
    return max((abs(left - right) for left, right in zip(lhs, rhs, strict=True)), default=0.0)


def _sum_tensors(tensors: list[list[float]]) -> list[float]:
    if not tensors:
        raise RuntimeError("cannot sum an empty tensor cluster")
    size = len(tensors[0])
    if any(len(tensor) != size for tensor in tensors):
        raise RuntimeError("cluster tensor cardinalities differ")
    return [sum(tensor[value] for tensor in tensors) for value in range(size)]


def _weighted_sum(tensors: list[list[float]], weights: list[float]) -> list[float]:
    if len(tensors) != len(weights) or not tensors:
        raise RuntimeError("weighted tensor cardinality mismatch")
    total = sum(weights)
    normalized = [weight / total for weight in weights]
    return [
        sum(normalized[root] * tensors[root][value] for root in range(len(tensors)))
        for value in range(len(tensors[0]))
    ]


def _reconstruct_energy(fixture: dict[str, Any], one: list[float], two: list[float]) -> float:
    norb = int(fixture["norb"])
    energy = float(fixture["ecore"])
    for p in range(norb):
        for q in range(norb):
            energy += float(fixture["h1e"][p][q]) * one[p * norb + q]
            for r in range(norb):
                for s in range(norb):
                    offset = ((p * norb + q) * norb + r) * norb + s
                    energy += 0.5 * float(fixture["eri"][p][q][r][s]) * two[offset]
    return energy


def _run(runner: Path, fixture: dict[str, Any], method: str, fcidump: Path) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.update(
        {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    )
    completed = subprocess.run(
        [
            str(runner),
            str(fcidump),
            str(int(fixture["root_count"])),
            method,
            str(int(fixture["twoS"])),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
        env=environment,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{fixture['name']}/{method} failed ({completed.returncode}):\n"
            f"stdout={completed.stdout}\nstderr={completed.stderr}"
        )
    return json.loads(completed.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fixture_bytes = args.fixtures.read_bytes()
    fixture_document = json.loads(fixture_bytes)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("pyscf_version") != "2.13.1":
        raise RuntimeError("public RDM validation requires the pinned PySCF 2.13.1 manifest")
    if manifest.get("fixture_sha256") != hashlib.sha256(fixture_bytes).hexdigest():
        raise RuntimeError("PySCF manifest fixture hash is stale")
    oracles = {fixture["name"]: fixture for fixture in manifest["fixtures"]}
    results: list[dict[str, Any]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vm-root-rdm-") as temporary:
        temporary_path = Path(temporary)
        for fixture in fixture_document["fixtures"]:
            fcidump = temporary_path / f"{fixture['name']}.fcidump"
            _write_fcidump(fixture, fcidump)
            oracle = oracles[fixture["name"]]["su2"]
            for method in ("sequential", "state_avg"):
                run_output = _run(args.runner.resolve(), fixture, method, fcidump)
                roots = run_output["roots"]
                nroots = int(fixture["root_count"])
                if len(roots) != nroots:
                    raise RuntimeError(f"{fixture['name']}/{method}: wrong root count")
                energy_error = 0.0
                reconstruction_error = 0.0
                one_error = 0.0
                two_error = 0.0
                measured_one: list[list[float]] = []
                measured_two: list[list[float]] = []
                for root, measured in enumerate(roots):
                    expected = oracle["verified_roots"][root]
                    energy = float(measured["energy"])
                    one = [float(value) for value in measured["one"]]
                    two = [float(value) for value in measured["two"]]
                    measured_one.append(one)
                    measured_two.append(two)
                    energy_error = max(energy_error, abs(energy - float(expected["energy"])))
                    reconstruction_error = max(
                        reconstruction_error, abs(_reconstruct_energy(fixture, one, two) - energy)
                    )
                for cluster in oracle["clusters"]:
                    members = [int(root) for root in cluster["roots"]]
                    actual_one = _sum_tensors([measured_one[root] for root in members])
                    actual_two = _sum_tensors([measured_two[root] for root in members])
                    expected_one = _flatten(cluster["one_rdm_sum"])
                    expected_two = _flatten(cluster["two_rdm_sum"])
                    one_error = max(one_error, _maximum_error(actual_one, expected_one))
                    two_error = max(two_error, _maximum_error(actual_two, expected_two))

                equal_weights = [1.0] * nroots
                unequal_weights = [float(root + 1) for root in range(nroots)]
                equal_one = [float(value) for value in run_output["equal"]["one"]]
                equal_two = [float(value) for value in run_output["equal"]["two"]]
                unequal_one = [float(value) for value in run_output["unequal"]["one"]]
                unequal_two = [float(value) for value in run_output["unequal"]["two"]]
                equal_direct_error = max(
                    _maximum_error(equal_one, _weighted_sum(measured_one, equal_weights)),
                    _maximum_error(equal_two, _weighted_sum(measured_two, equal_weights)),
                )
                unequal_direct_error = max(
                    _maximum_error(unequal_one, _weighted_sum(measured_one, unequal_weights)),
                    _maximum_error(unequal_two, _weighted_sum(measured_two, unequal_weights)),
                )
                oracle_one = [
                    _flatten(oracle["verified_roots"][root]["one_rdm"]) for root in range(nroots)
                ]
                oracle_two = [
                    _flatten(oracle["verified_roots"][root]["two_rdm"]) for root in range(nroots)
                ]
                equal_oracle_error = max(
                    _maximum_error(equal_one, _weighted_sum(oracle_one, equal_weights)),
                    _maximum_error(equal_two, _weighted_sum(oracle_two, equal_weights)),
                )
                probe_one = [float(value) for value in run_output["incoherent_probe"]["one"]]
                probe_two = [float(value) for value in run_output["incoherent_probe"]["two"]]
                coherent_probe = oracle["incoherent_coherent_probe"]
                coherent_difference = max(
                    float(coherent_probe["maximum_one_rdm_difference"]),
                    float(coherent_probe["maximum_two_rdm_difference"]),
                )
                incoherent_probe_error: float | None = None
                unequal_oracle_error: float | None = None
                if all(len(cluster["roots"]) == 1 for cluster in oracle["clusters"]):
                    incoherent_probe_error = max(
                        _maximum_error(probe_one, _weighted_sum(oracle_one[:2], [1.0, 1.0])),
                        _maximum_error(probe_two, _weighted_sum(oracle_two[:2], [1.0, 1.0])),
                    )
                    unequal_oracle_error = max(
                        _maximum_error(unequal_one, _weighted_sum(oracle_one, unequal_weights)),
                        _maximum_error(unequal_two, _weighted_sum(oracle_two, unequal_weights)),
                    )
                equal_energy = sum(float(root["energy"]) for root in roots) / nroots
                unequal_energy = sum(
                    unequal_weights[root] * float(roots[root]["energy"]) for root in range(nroots)
                ) / sum(unequal_weights)
                ensemble_reconstruction_error = max(
                    abs(_reconstruct_energy(fixture, equal_one, equal_two) - equal_energy),
                    abs(_reconstruct_energy(fixture, unequal_one, unequal_two) - unequal_energy),
                )
                if energy_error > 2.0e-8 or reconstruction_error > 2.0e-8:
                    raise RuntimeError(
                        f"{fixture['name']}/{method}: energy={energy_error:.3e}, "
                        f"reconstruction={reconstruction_error:.3e}"
                    )
                if one_error > 2.0e-8 or two_error > 3.0e-8:
                    raise RuntimeError(
                        f"{fixture['name']}/{method}: 1-RDM={one_error:.3e}, 2-RDM={two_error:.3e}"
                    )
                if equal_direct_error > 3.0e-12 or unequal_direct_error > 3.0e-12:
                    raise RuntimeError(
                        f"{fixture['name']}/{method}: direct equal={equal_direct_error:.3e}, "
                        f"unequal={unequal_direct_error:.3e}"
                    )
                if (
                    equal_oracle_error > 3.0e-8
                    or (incoherent_probe_error is not None and incoherent_probe_error > 3.0e-8)
                    or (unequal_oracle_error is not None and unequal_oracle_error > 3.0e-8)
                ):
                    raise RuntimeError(
                        f"{fixture['name']}/{method}: oracle equal={equal_oracle_error:.3e}, "
                        f"unequal={unequal_oracle_error}, "
                        f"incoherent={incoherent_probe_error}"
                    )
                if incoherent_probe_error is not None and coherent_difference < 1.0e-6:
                    raise RuntimeError(
                        f"{fixture['name']}: coherent oracle does not distinguish the mixture"
                    )
                if ensemble_reconstruction_error > 3.0e-8:
                    raise RuntimeError(
                        f"{fixture['name']}/{method}: ensemble reconstruction="
                        f"{ensemble_reconstruction_error:.3e}"
                    )
                results.append(
                    {
                        "fixture": fixture["name"],
                        "method": method,
                        "nroots": nroots,
                        "maximum_energy_error": energy_error,
                        "maximum_reconstruction_error": reconstruction_error,
                        "maximum_cluster_one_rdm_sum_error": one_error,
                        "maximum_cluster_two_rdm_sum_error": two_error,
                        "equal_ensemble_direct_sum_error": equal_direct_error,
                        "unequal_ensemble_direct_sum_error": unequal_direct_error,
                        "equal_ensemble_pyscf_error": equal_oracle_error,
                        "incoherent_probe_pyscf_error": incoherent_probe_error,
                        "coherent_vs_incoherent_oracle_difference": coherent_difference,
                        "unequal_ensemble_pyscf_error": unequal_oracle_error,
                        "unequal_pyscf_skipped_for_degenerate_rotation": (
                            unequal_oracle_error is None
                        ),
                        "maximum_ensemble_reconstruction_error": (ensemble_reconstruction_error),
                    }
                )

    args.output.write_text(
        json.dumps({"cases": results}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"validated {len(results)} public multi-root RDM cases: {args.output}")


if __name__ == "__main__":
    main()

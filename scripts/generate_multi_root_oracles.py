#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

PINNED_PYSCF_VERSION = "2.13.1"


def _clusters(energies: list[float], tolerance: float) -> list[list[int]]:
    result: list[list[int]] = []
    for root, energy in enumerate(energies):
        if result and abs(energy - energies[result[-1][0]]) <= tolerance:
            result[-1].append(root)
        else:
            result.append([root])
    return result


def _phase_fix(vector: np.ndarray) -> np.ndarray:
    flat = np.asarray(vector, dtype=float).reshape(-1).copy()
    largest = int(np.argmax(np.abs(flat)))
    if flat[largest] < 0.0:
        flat *= -1.0
    return flat


def _projector(vectors: list[np.ndarray]) -> list[list[float]]:
    rows = np.asarray([np.asarray(vector, dtype=float).reshape(-1) for vector in vectors])
    q, _ = np.linalg.qr(rows.T)
    return (q @ q.T).tolist()


def _solver(symmetry: str):
    from pyscf import fci

    if symmetry == "C1":
        return fci.direct_spin1.FCI()
    return fci.direct_spin1_symm.FCISolver()


def _root_payload(fixture: dict[str, Any], *, singlet: bool) -> dict[str, Any]:
    from pyscf import fci

    norb = int(fixture["norb"])
    nelec = int(fixture["nelec"])
    ms2 = int(fixture["ms2"])
    nalpha = (nelec + ms2) // 2
    nbeta = (nelec - ms2) // 2
    electron_tuple = (nalpha, nbeta)
    determinant_dimension = math.comb(norb, nalpha) * math.comb(norb, nbeta)
    solver = _solver(str(fixture["group"]))
    solver.conv_tol = 1.0e-13
    solver.max_cycle = 200
    solver.spin = int(fixture["twoS"])
    if fixture["group"] != "C1":
        solver.orbsym = np.asarray(fixture["orbsym"], dtype=np.int32)
        solver.wfnsym = int(fixture["isym"])
    expected_spin = 0.5 * int(fixture["twoS"])
    expected_spin_square = expected_spin * (expected_spin + 1.0)
    if singlet:
        # direct_spin0 can omit open-shell singlets when many roots are
        # requested. The general solver plus PySCF's independent S^2 penalty
        # returns the complete requested-spin sequence; non-target roots are
        # explicitly filtered below.
        solver = fci.addons.fix_spin_(solver, shift=1.0, ss=expected_spin_square)
    h1e = np.asarray(fixture["h1e"], dtype=float)
    eri = np.asarray(fixture["eri"], dtype=float)
    energies, vectors = solver.kernel(
        h1e,
        eri,
        norb,
        electron_tuple,
        ecore=float(fixture["ecore"]),
        nroots=determinant_dimension,
    )
    energy_list = np.atleast_1d(energies).astype(float).tolist()
    if isinstance(vectors, np.ndarray) and vectors.ndim == 2:
        vector_list = [vectors]
    else:
        vector_list = list(vectors)
    if len(energy_list) != len(vector_list):
        raise RuntimeError(f"{fixture['name']}: PySCF root/vector count mismatch")

    nroots = int(fixture["root_count"])
    verified: list[dict[str, Any]] = []
    accepted_energies: list[float] = []
    accepted_vectors: list[np.ndarray] = []
    for raw_root, (energy, vector) in enumerate(zip(energy_list, vector_list, strict=True)):
        norm = float(np.linalg.norm(np.asarray(vector).reshape(-1)))
        if not math.isfinite(energy) or abs(norm - 1.0) > 2.0e-10:
            raise RuntimeError(f"{fixture['name']}: invalid PySCF root {raw_root}")
        spin_square, multiplicity = solver.spin_square(vector, norb, electron_tuple)
        if fixture["group"] == "C1":
            wfnsym = 0
        else:
            wfnsym = int(
                fci.addons.guess_wfnsym(
                    vector,
                    norb,
                    electron_tuple,
                    np.asarray(fixture["orbsym"], dtype=np.int32),
                )
            )
        if wfnsym != int(fixture["isym"]):
            raise RuntimeError(
                f"{fixture['name']}: root {raw_root} has wfnsym={wfnsym}, "
                f"expected {fixture['isym']}"
            )
        if singlet and abs(float(spin_square) - expected_spin_square) > 2.0e-8:
            continue
        root = len(accepted_energies)
        accepted_energies.append(float(energy))
        accepted_vectors.append(np.asarray(vector))
        root_payload = {
            "root": root,
            "energy": float(energy),
            "particle_number": nelec,
            "nalpha": nalpha,
            "nbeta": nbeta,
            "ms2": ms2,
            "wfnsym": wfnsym,
            "spin_square": float(spin_square),
            "multiplicity": float(multiplicity),
        }
        if root < nroots:
            one_rdm, two_rdm = solver.make_rdm12(vector, norb, electron_tuple)
            reconstructed = (
                float(fixture["ecore"])
                + float(np.einsum("pq,pq", h1e, one_rdm, optimize=True))
                + 0.5 * float(np.einsum("pqrs,pqrs", eri, two_rdm, optimize=True))
            )
            root_payload["one_rdm"] = np.asarray(one_rdm, dtype=float).tolist()
            root_payload["two_rdm"] = np.asarray(two_rdm, dtype=float).tolist()
            root_payload["rdm_energy_reconstruction"] = reconstructed
        verified.append(root_payload)

    energy_list = accepted_energies
    vector_list = accepted_vectors
    if len(energy_list) < nroots:
        raise RuntimeError(
            f"{fixture['name']}: PySCF produced only {len(energy_list)} target-spin roots"
        )
    selected_energies = energy_list[:nroots]
    # If the requested root ceiling cuts through a degenerate/near-degenerate
    # cluster, retain the complete cluster projector rather than a basis-
    # dependent truncated subspace.
    clusters = [
        members
        for members in _clusters(energy_list, float(fixture["cluster_tolerance"]))
        if members[0] < nroots
    ]
    cluster_payload: list[dict[str, Any]] = []
    for members in clusters:
        payload: dict[str, Any] = {
            "roots": members,
            "energies": [energy_list[root] for root in members],
        }
        if len(members) == 1:
            payload["phase_fixed_ci"] = _phase_fix(np.asarray(vector_list[members[0]])).tolist()
        else:
            payload["determinant_projector"] = _projector(
                [np.asarray(vector_list[root]) for root in members]
            )
        cluster_rdms = [
            solver.make_rdm12(vector_list[root], norb, electron_tuple) for root in members
        ]
        payload["one_rdm_sum"] = np.sum(
            [np.asarray(pair[0], dtype=float) for pair in cluster_rdms], axis=0
        ).tolist()
        payload["two_rdm_sum"] = np.sum(
            [np.asarray(pair[1], dtype=float) for pair in cluster_rdms], axis=0
        ).tolist()
        cluster_payload.append(payload)

    if singlet:
        for root in verified[:nroots]:
            if abs(root["spin_square"] - expected_spin_square) > 2.0e-8:
                raise RuntimeError(f"{fixture['name']}: SU2 root {root['root']} has wrong spin")

    first_one, first_two = solver.make_rdm12(vector_list[0], norb, electron_tuple)
    second_one, second_two = solver.make_rdm12(vector_list[1], norb, electron_tuple)
    coherent = (np.asarray(vector_list[0]) + np.asarray(vector_list[1])) / math.sqrt(2.0)
    coherent_one, coherent_two = solver.make_rdm12(coherent, norb, electron_tuple)
    incoherent_one = 0.5 * (np.asarray(first_one) + np.asarray(second_one))
    incoherent_two = 0.5 * (np.asarray(first_two) + np.asarray(second_two))
    incoherent_coherent_probe = {
        "roots": [0, 1],
        "maximum_one_rdm_difference": float(
            np.max(np.abs(np.asarray(coherent_one) - incoherent_one))
        ),
        "maximum_two_rdm_difference": float(
            np.max(np.abs(np.asarray(coherent_two) - incoherent_two))
        ),
    }

    return {
        "basis": "alpha_strings_x_beta_strings",
        "determinant_dimension": determinant_dimension,
        "energies": selected_energies,
        "clusters": cluster_payload,
        "incoherent_coherent_probe": incoherent_coherent_probe,
        "verified_roots": verified,
    }


def generate_manifest(fixtures_path: Path) -> dict[str, Any]:
    import pyscf

    if pyscf.__version__ != PINNED_PYSCF_VERSION:
        raise RuntimeError(f"PySCF {PINNED_PYSCF_VERSION} is required, found {pyscf.__version__}")
    raw = fixtures_path.read_bytes()
    document = json.loads(raw)
    fixtures = document.get("fixtures", [])
    if not fixtures:
        raise RuntimeError("multi-root fixture document is malformed")
    result: list[dict[str, Any]] = []
    for fixture in fixtures:
        entry = {
            "name": fixture["name"],
            "sector": {
                "norb": fixture["norb"],
                "nelec": fixture["nelec"],
                "ms2": fixture["ms2"],
                "twoS": fixture["twoS"],
                "group": fixture["group"],
                "orbsym": fixture["orbsym"],
                "isym": fixture["isym"],
                "target_pg": fixture["target_pg"],
            },
            "cluster_tolerance": fixture["cluster_tolerance"],
            "su2": _root_payload(fixture, singlet=True),
        }
        result.append(entry)
    return {
        "generator": "scripts/generate_multi_root_oracles.py",
        "pyscf_version": PINNED_PYSCF_VERSION,
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "fixtures": result,
    }


def _render(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


def assert_oracle_equal(actual: Any, expected: Any, path: str = "$") -> None:
    if type(actual) is not type(expected):
        raise AssertionError(
            f"{path}: type differs: {type(actual).__name__} != {type(expected).__name__}"
        )
    if isinstance(expected, Mapping):
        if actual.keys() != expected.keys():
            raise AssertionError(f"{path}: mapping keys differ")
        for key in expected:
            assert_oracle_equal(actual[key], expected[key], f"{path}[{key!r}]")
        return
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes, bytearray)):
        if len(actual) != len(expected):
            raise AssertionError(
                f"{path}: sequence lengths differ: {len(actual)} != {len(expected)}"
            )
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected, strict=True)):
            assert_oracle_equal(actual_item, expected_item, f"{path}[{index}]")
        return
    if isinstance(expected, float):
        if not math.isfinite(actual) or not math.isfinite(expected):
            raise AssertionError(f"{path}: nonfinite float: {actual!r} != {expected!r}")
        tolerance = 16.0 * sys.float_info.epsilon * max(1.0, abs(actual), abs(expected))
        if abs(actual - expected) > tolerance:
            raise AssertionError(
                f"{path}: floats differ: {actual!r} != {expected!r} (tolerance {tolerance!r})"
            )
        return
    if actual != expected:
        raise AssertionError(f"{path}: values differ: {actual!r} != {expected!r}")


def _machine_degenerate(energies: Sequence[float]) -> bool:
    spread = max(energies) - min(energies)
    tolerance = 16.0 * sys.float_info.epsilon * max(1.0, *(abs(value) for value in energies))
    return spread <= tolerance


def _assert_finite_shape(actual: Any, expected: Any, path: str) -> None:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: array shape differs")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_finite_shape(actual_item, expected_item, f"{path}[{index}]")
        return
    if type(actual) is not float or type(expected) is not float:
        raise AssertionError(f"{path}: array leaf type differs")
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise AssertionError(f"{path}: nonfinite float")


def assert_manifest_equal(actual: Any, expected: Any) -> None:
    actual_copy = copy.deepcopy(actual)
    expected_copy = copy.deepcopy(expected)
    try:
        actual_fixtures = actual_copy["fixtures"]
        expected_fixtures = expected_copy["fixtures"]
        if len(actual_fixtures) != len(expected_fixtures):
            raise AssertionError("$['fixtures']: sequence lengths differ")
        for fixture_index, (actual_fixture, expected_fixture) in enumerate(
            zip(actual_fixtures, expected_fixtures, strict=True)
        ):
            for backend in ("su2",):
                actual_oracle = actual_fixture[backend]
                expected_oracle = expected_fixture[backend]
                prefix = f"$['fixtures'][{fixture_index}][{backend!r}]"
                assert_oracle_equal(
                    actual_oracle["energies"], expected_oracle["energies"], f"{prefix}['energies']"
                )
                assert_oracle_equal(
                    actual_oracle["clusters"], expected_oracle["clusters"], f"{prefix}['clusters']"
                )
                actual_roots = {root["root"]: root for root in actual_oracle["verified_roots"]}
                expected_roots = {root["root"]: root for root in expected_oracle["verified_roots"]}
                assert_oracle_equal(
                    list(actual_roots), list(expected_roots), f"{prefix}['verified_roots']"
                )
                for cluster in expected_oracle["clusters"]:
                    members = cluster["roots"]
                    if len(members) < 2 or not _machine_degenerate(cluster["energies"]):
                        continue
                    actual_spin_sum = math.fsum(
                        actual_roots[root]["spin_square"] for root in members
                    )
                    expected_spin_sum = math.fsum(
                        expected_roots[root]["spin_square"] for root in members
                    )
                    assert_oracle_equal(
                        actual_spin_sum,
                        expected_spin_sum,
                        f"{prefix}['clusters'][{members!r}]['spin_square_sum']",
                    )
                    for root_index in members:
                        actual_root = actual_roots[root_index]
                        expected_root = expected_roots[root_index]
                        root_path = f"{prefix}['verified_roots'][{root_index}]"
                        for payload in (actual_root, expected_root):
                            spin_square = payload["spin_square"]
                            multiplicity = payload["multiplicity"]
                            if type(spin_square) is not float or type(multiplicity) is not float:
                                raise AssertionError(f"{root_path}: spin diagnostic type differs")
                            if not math.isfinite(spin_square) or not math.isfinite(multiplicity):
                                raise AssertionError(f"{root_path}: nonfinite spin diagnostic")
                            assert_oracle_equal(
                                multiplicity * multiplicity,
                                4.0 * spin_square + 1.0,
                                f"{root_path}['multiplicity_relation']",
                            )
                        for key in ("spin_square", "multiplicity", "one_rdm", "two_rdm"):
                            if (key in actual_root) != (key in expected_root):
                                raise AssertionError(f"{root_path}: mapping keys differ")
                            if key not in expected_root:
                                continue
                            if key in ("one_rdm", "two_rdm"):
                                _assert_finite_shape(
                                    actual_root[key], expected_root[key], f"{root_path}[{key!r}]"
                                )
                            actual_root[key] = copy.deepcopy(expected_root[key])
    except (KeyError, TypeError) as error:
        raise AssertionError(f"malformed multi-root manifest: {error}") from error
    assert_oracle_equal(actual_copy, expected_copy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path("tests/data/multi_root/fixtures.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tests/reference/multi_root_pyscf_2_13_1.json"),
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = generate_manifest(args.fixtures)
    rendered = _render(generated)
    if args.check:
        if not args.manifest.exists():
            raise SystemExit(f"stale multi-root PySCF manifest: {args.manifest}")
        manifest_text = args.manifest.read_text()
        checked = json.loads(manifest_text)
        if manifest_text != _render(checked):
            raise SystemExit(f"noncanonical multi-root PySCF manifest: {args.manifest}")
        try:
            assert_manifest_equal(generated, checked)
        except AssertionError as error:
            raise SystemExit(f"stale multi-root PySCF manifest: {error}") from error
        print(f"verified {args.manifest}")
        return
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(rendered)
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()

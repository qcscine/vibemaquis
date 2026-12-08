"""Exact generic-Wick and independent finite-CAR checks for the T1 terminal map."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sympy import Matrix, simplify, sqrt

from tools.su2_local_oracle.local import (
    component_matrices,
    creation,
    dual_annihilation,
    pair_create,
    pair_destroy,
)
from tools.su2_local_oracle.terminal_map import (
    _DELTA_PR,
    _candidate_columns,
    _formal_spinor,
    _source_tensor,
    _terminal_tensors,
    derive_terminal_map,
    expected_terminal_coefficients,
    generate_terminal_artifact,
    generate_terminal_maps,
    serialize_terminal_artifact,
    specialized_span_ranks,
    validate_terminal_flux,
    verify_fock_terminal_map,
)

EQUALITY_CLASSES = {
    "distinct": (0, 1, 2),
    "p=q!=r": (0, 0, 1),
    "p=r!=q": (0, 1, 0),
    "q=r!=p": (0, 1, 1),
    "all_equal": (0, 0, 0),
}
ROOT = Path(__file__).resolve().parents[2]

EXPECTED_RANKS = {
    "distinct": (2, 2),
    "p=q!=r": (1, 1),
    "p=r!=q": (3, 2),
    "q=r!=p": (3, 2),
    "all_equal": (2, 1),
}


def test_generic_wick_generation_matches_the_approved_exact_table_and_closes() -> None:
    maps = generate_terminal_maps()
    assert maps == generate_terminal_maps()
    for (direction, two_j), terminal_map in maps.items():
        assert terminal_map.coefficients == expected_terminal_coefficients(direction, two_j)
        assert terminal_map.candidate_rank == 4
        assert terminal_map.residual == Matrix.zeros(terminal_map.residual.rows, 1)

    for direction in ("three_create", "three_destroy"):
        singlet = maps[direction, 0].coefficients
        triplet = maps[direction, 2].coefficients
        assert simplify(singlet[2] + singlet[3]) == sqrt(2)
        assert simplify(triplet[2] + triplet[3]) == 0


def test_generated_artifact_is_semantic_complete_and_hash_seed_stable() -> None:
    artifact = generate_terminal_artifact()
    assert artifact == generate_terminal_artifact()
    assert len(artifact) == 20
    lower_counts = {
        "distinct": 0,
        "p=q!=r": 0,
        "p=r!=q": 1,
        "q=r!=p": 1,
        "all_equal": 2,
    }
    for record in artifact:
        p, q, r = EQUALITY_CLASSES[record.equality_class]
        assert record.delta_predicates == (
            f"δpq={int(p == q)}",
            f"δpr={int(p == r)}",
            f"δqr={int(q == r)}",
        )
        assert record.input_family == record.direction
        assert record.input_two_j in (0, 2)
        reflected = [target for target in record.targets if target.lower_label is None]
        assert [(target.family, target.intermediate_two_j) for target in reflected] == (
            [("reflected_three_create", 0), ("reflected_three_create", 2)]
            if record.direction == "three_create"
            else [("reflected_three_destroy", record.input_two_j)]
        )
        lower = [target for target in record.targets if target.lower_label is not None]
        assert len(lower) == lower_counts[record.equality_class]
        lower_family = "creation" if record.direction == "three_create" else "dual_annihilation"
        assert all(target.family == lower_family for target in lower)
        assert all(
            (target.lower_label, target.delta_predicate) in (("q", "p=r"), ("p", "q=r"))
            for target in lower
        )
        assert all(len(digest) == 64 for digest in (record.convention_digest, record.source_digest))
        assert all(target.coefficient != 0 for target in record.targets)

    assert len({record.convention_digest for record in artifact}) == 1
    assert len({record.source_digest for record in artifact}) == 1
    outputs = []
    for seed in ("1", "2"):
        environment = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)}
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from tools.su2_local_oracle.terminal_map import serialize_terminal_artifact; "
                "print(serialize_terminal_artifact())",
            ],
            check=True,
            capture_output=True,
            cwd=ROOT,
            env=environment,
            text=True,
        )
        outputs.append(result.stdout)
    assert outputs == [serialize_terminal_artifact() + "\n"] * 2


def test_all_forty_specialized_components_match_independent_bitstring_car() -> None:
    checked = 0
    for labels in EQUALITY_CLASSES.values():
        for direction in ("three_create", "three_destroy"):
            for two_j in (0, 2):
                residuals = verify_fock_terminal_map(direction, labels, two_j)
                for two_m in (-1, 1):
                    assert residuals[two_m] == {}
                    checked += 1
    assert checked == 40


def test_specialized_candidate_and_input_spans_have_the_exact_expected_ranks() -> None:
    for direction in ("three_create", "three_destroy"):
        for equality_class, labels in EQUALITY_CLASSES.items():
            assert specialized_span_ranks(direction, labels) == EXPECTED_RANKS[equality_class]


def test_equal_same_kind_pairs_are_exact_structural_zeros() -> None:
    for constructor in (pair_create, pair_destroy):
        components = component_matrices(constructor(0, 0, 2), 1)
        assert all(matrix == {} for matrix in components.values())
    for direction in ("three_create", "three_destroy"):
        source = (0, 0, 1)
        matrices = component_matrices(_source_tensor(direction, source, 2), 2)
        assert all(matrix == {} for matrix in matrices.values())
        assert verify_fock_terminal_map(direction, source, 2) == {-1: {}, 1: {}}


def test_mutations_are_rejected_or_detected_by_the_exact_oracles() -> None:
    for direction in ("three_create", "three_destroy"):
        candidates = _candidate_columns(direction)
        for removed in (2, 3):
            with pytest.raises(ValueError, match="does not close uniquely"):
                derive_terminal_map(direction, 0, candidates[:removed] + candidates[removed + 1 :])

        merged = ({m: candidates[0][m] + candidates[1][m] for m in (-1, 1)}, *candidates[2:])
        with pytest.raises(ValueError, match="does not close uniquely"):
            derive_terminal_map(direction, 0, merged)

        wrong_lower = _formal_spinor("p", direction == "three_destroy")
        swapped = (
            *candidates[:2],
            {m: _DELTA_PR * wrong_lower[m] for m in (-1, 1)},
            candidates[3],
        )
        with pytest.raises(ValueError, match="does not close uniquely"):
            derive_terminal_map(direction, 0, swapped)

    flipped_reflection = expected_terminal_coefficients("three_create", 2).copy()
    flipped_reflection[1] = -flipped_reflection[1]
    residuals = verify_fock_terminal_map(
        "three_create", EQUALITY_CLASSES["distinct"], 2, coefficients=flipped_reflection
    )
    assert residuals[-1] != {}
    assert residuals[1] != {}

    for direction in ("three_create", "three_destroy"):
        for labels in (EQUALITY_CLASSES["p=r!=q"], EQUALITY_CLASSES["q=r!=p"]):
            for two_j in (0, 2):
                residuals = verify_fock_terminal_map(
                    direction, labels, two_j, include_contractions=False
                )
                assert any(residuals.values())


def test_terminal_map_preserves_particle_and_xor_flux_and_rejects_violations() -> None:
    irreps = (0, 1, 2)
    for direction in ("three_create", "three_destroy"):
        for labels in EQUALITY_CLASSES.values():
            validate_terminal_flux(direction, labels, irreps)

    labels = EQUALITY_CLASSES["p=r!=q"]
    with pytest.raises(ValueError, match="particle-number"):
        validate_terminal_flux("three_create", labels, irreps, (dual_annihilation(1),))
    with pytest.raises(ValueError, match="point-group"):
        validate_terminal_flux("three_create", labels, irreps, (creation(2),))

    targets = _terminal_tensors("three_create", labels)
    assert targets[0].particle_delta == targets[2].particle_delta

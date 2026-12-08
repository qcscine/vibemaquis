"""Deterministic derivation ledger for the literature SU(2) families."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sympy import Integer, Matrix, Rational, eye, simplify

from .local import reflection_matrix
from .translation import (
    coefficient_coverage,
    spin_averaged_left_density,
    translation_records,
)

ROOT = Path(__file__).resolve().parents[2]


def _exact(value: object) -> str:
    return str(simplify(value))


def _matrix_entries(values: dict[tuple[int, int], object]):
    return [
        {"row_two_rank": row, "column_two_rank": column, "value": _exact(value)}
        for (row, column), value in sorted(values.items())
    ]


def _coverage(irreps: tuple[int, ...]):
    result = coefficient_coverage(irreps)
    return {
        "orbitals": result.orbitals,
        "multiplets": result.multiplets,
        "coefficient_keys": result.coefficients,
        "by_family": dict(result.by_family),
        "orbital_irreps": list(irreps),
        "directions": ["left", "right"],
    }


def build_manifest():
    density_proofs = []
    for two_left, two_right, two_total in (
        (0, 0, 0),
        (1, 1, 0),
        (1, 1, 2),
        (2, 2, 0),
        (2, 2, 2),
        (2, 2, 4),
        (3, 3, 0),
    ):
        density = spin_averaged_left_density(two_left, two_right, two_total)
        expected = eye(two_left + 1) / Integer(two_left + 1)
        if simplify(density - expected) != Matrix.zeros(*density.shape):
            raise AssertionError("magnetic trace does not give the multiplet rule")
        density_proofs.append(
            {
                "two_left": two_left,
                "two_right": two_right,
                "two_total": two_total,
                "magnetic_eigenvalue": _exact(Rational(1, two_left + 1)),
                "multiplicity": two_left + 1,
                "multiplet_weight": "1",
            }
        )

    source_files = (
        ROOT / "tools/su2_rdm_codegen/conventions.py",
        ROOT / "tools/su2_local_oracle/car.py",
        ROOT / "tools/su2_local_oracle/local.py",
        ROOT / "tools/su2_local_oracle/translation.py",
        ROOT / "tools/su2_local_oracle/manifest.py",
    )
    manifest = {
        "schema": 1,
        "provenance": {
            "classification": "literature-equation translation",
            "sources": [
                {
                    "work": "Wouters PhD thesis",
                    "arxiv": "1405.1225",
                    "equations": ["2.31", "2.35", "3.43-3.55"],
                },
                {
                    "work": "Sharma and Chan spin-adapted DMRG",
                    "arxiv": "1408.5039",
                    "equations": ["Table II", "30-33", "37-38", "A4-A8"],
                },
                {
                    "work": "McCulloch and Gulacsi non-Abelian DMRG",
                    "arxiv": "cond-mat/0012319",
                    "equations": ["3", "7", "8"],
                },
            ],
            "restricted_implementation_source_used": False,
            "fermion_oracle": "project-owned exact integer bitstring Jordan-Wigner action",
            "generator_sources": {
                path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in source_files
            },
        },
        "frozen_convention": {
            "creation": "C_m=a^dagger_m",
            "annihilation": "Dtilde_m=(-1)^(1/2-m) a_-m",
            "component_rule": "<target,m'|T^k_q|source,m>=CG(source,m;k,q|target,m')*RME",
            "integral_order": "chemist order retained; permutations are explicit",
            "ranks": "doubled integers",
        },
        "family_translations": [record.__dict__ for record in translation_records()],
        "project_coefficients": {
            "R_to_three_body_pair_channels": [
                {"two_intermediate_rank": 0, "value": "1/2"},
                {"two_intermediate_rank": 2, "value": "-sqrt(3)/2"},
            ],
            "P1_component_phases": {"-2": "1", "0": "-1", "2": "1"},
            "Q0_integral_projection": "nu_iklj-2*nu_ikjl",
            "Q1_integral_projection": "nu_iklj",
            "right_reflection_three_create": _matrix_entries(reflection_matrix("three_create")),
            "right_reflection_three_destroy": _matrix_entries(reflection_matrix("three_destroy")),
        },
        "multiplet_density_rule": {
            "ranking": "descending multiplet weight sigma",
            "normalization": "sum sigma over multiplets equals one",
            "discarded_weight": "sum sigma of discarded multiplets",
            "reported_bond_dimension": "number of retained multiplets",
            "magnetic_eigenvalue": "sigma/(2*j+1), repeated 2*j+1 times",
            "exact_proofs": density_proofs,
        },
        "coverage": {
            "K4_nontrivial_abelian": _coverage((0, 1, 2, 3)),
            "K6_nontrivial_abelian": _coverage((0, 1, 2, 3, 1, 2)),
        },
        "runtime_contract": {
            "lookup_miss": "hard failure",
            "runtime_symbolic_derivation": False,
            "fallback": False,
        },
    }
    semantic = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["semantic_sha256"] = hashlib.sha256(semantic).hexdigest()
    return manifest


def render_manifest() -> bytes:
    return (
        json.dumps(build_manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode()

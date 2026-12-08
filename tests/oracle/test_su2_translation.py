"""Exact checks for the Sharma--Chan complementary-family translation."""

from __future__ import annotations

from itertools import product

import pytest
from sympy import Integer, sqrt, symbols

from tools.su2_local_oracle.generate_manifest import ARTIFACT, check
from tools.su2_local_oracle.generate_recoupling import (
    CPP_ARTIFACT,
    JSON_ARTIFACT,
    check as check_recoupling,
)
from tools.su2_local_oracle.generate_projection import (
    CPP_ARTIFACT as PROJECTION_CPP_ARTIFACT,
    JSON_ARTIFACT as PROJECTION_JSON_ARTIFACT,
    check as check_projection,
)
from tools.su2_local_oracle.generate_transitions import (
    CPP_ARTIFACT as TRANSITION_CPP_ARTIFACT,
    JSON_ARTIFACT as TRANSITION_JSON_ARTIFACT,
    check as check_transitions,
)
from tools.su2_local_oracle.local import (
    creation,
    pair_create,
    pair_destroy,
    particle_hole,
    project_reconstruct_multiplets,
)
from tools.su2_local_oracle.translation import (
    add_tensors,
    assert_same_components,
    require_exact,
    scale_tensor,
    sharma_creation,
    sharma_creation_pair,
    sharma_neutral_complement,
    sharma_neutral_pair,
    sharma_pair_complement,
    sharma_single_complement,
    spin_averaged_left_density,
    translate_pair_complement,
    translate_single_complement,
    translated_neutral_complement,
    translated_single_channels,
)
from tools.su2_local_oracle.manifest import build_manifest, render_manifest
from tools.su2_local_oracle.recoupling import entries, render_cpp, render_json
from tools.su2_local_oracle.projection import (
    projection_entries,
    render_cpp as render_projection_cpp,
    render_json as render_projection_json,
    tree_entries,
)
from tools.su2_local_oracle.transitions import (
    DISTINCT,
    LEFT_CLOSURE,
    RIGHT_CLOSURE,
    render_cpp as render_transition_cpp,
    render_json as render_transition_json,
    scale_entries,
)


def test_literal_bare_families_translate_componentwise() -> None:
    for first, second in product(range(3), repeat=2):
        assert_same_components(sharma_creation(first), creation(first), 3)
        for two_rank in (0, 2):
            assert_same_components(
                sharma_creation_pair(first, second, two_rank),
                pair_create(first, second, two_rank),
                3,
            )
            assert_same_components(
                sharma_neutral_pair(first, second, two_rank),
                scale_tensor(particle_hole(first, second, two_rank), Integer(-1)),
                3,
            )


def test_pair_complement_gauge_translation_is_exact_with_repeated_indices() -> None:
    for first, second in product(range(3), repeat=2):
        for two_rank in (0, 2):
            translated = translate_pair_complement(first, second, two_rank)
            require_exact(translated)
            assert_same_components(translated, pair_destroy(first, second, two_rank), 3)


def test_neutral_complement_integral_permutations_are_explicit() -> None:
    direct, exchange = symbols("nu_iklj nu_ikjl")
    for two_rank in (0, 2):
        literal = sharma_neutral_complement(0, 1, two_rank, direct, exchange)
        translated = translated_neutral_complement(0, 1, two_rank, direct, exchange)
        require_exact(literal)
        require_exact(translated)
        assert_same_components(literal, translated, 2)


def test_three_operator_complement_resolves_into_both_pair_channels() -> None:
    for first, second, annihilator in product(range(3), repeat=3):
        translated = translate_single_complement(first, second, annihilator)
        channels = add_tensors(
            "single_complement", *translated_single_channels(first, second, annihilator)
        )
        require_exact(translated)
        require_exact(channels)
        assert_same_components(translated, channels, 3)


def test_strict_multiplet_projection_rejects_untranslated_components() -> None:
    with pytest.raises(ValueError, match="one reduced multiplet"):
        project_reconstruct_multiplets(sharma_pair_complement(1, 0, 2), 2)
    project_reconstruct_multiplets(translate_pair_complement(1, 0, 2), 2)

    with pytest.raises(ValueError, match="forbidden multiplet CG"):
        project_reconstruct_multiplets(sharma_single_complement(0, 1, 2), 3)
    project_reconstruct_multiplets(translate_single_complement(0, 1, 2), 3)


def test_multiplet_density_weight_matches_explicit_magnetic_trace() -> None:
    for two_spin in range(4):
        density = spin_averaged_left_density(two_spin, two_spin, 0)
        assert density.trace() == 1
        assert all(
            density[row, column] == (Integer(1) / (two_spin + 1) if row == column else 0)
            for row in range(density.rows)
            for column in range(density.cols)
        )


def test_derivation_ledger_is_deterministic_and_closed() -> None:
    first = build_manifest()
    second = build_manifest()
    assert first == second
    assert render_manifest() == render_manifest()
    assert ARTIFACT.read_bytes() == render_manifest()
    check()
    assert first["runtime_contract"] == {
        "lookup_miss": "hard failure",
        "runtime_symbolic_derivation": False,
        "fallback": False,
    }
    assert first["coverage"]["K4_nontrivial_abelian"]["coefficient_keys"] > 0
    assert (
        first["coverage"]["K6_nontrivial_abelian"]["coefficient_keys"]
        > first["coverage"]["K4_nontrivial_abelian"]["coefficient_keys"]
    )


def test_recoupling_table_has_two_exact_independent_derivations() -> None:
    proven = entries(verify_six_cg=True)
    assert len(proven) == 2249
    assert JSON_ARTIFACT.read_bytes() == render_json()
    assert CPP_ARTIFACT.read_bytes() == render_cpp()
    check_recoupling()


def test_cut_projection_and_tree_tables_are_exact_and_frozen() -> None:
    projections = projection_entries()
    trees = tree_entries()
    assert len(projections) == 128
    assert len(trees) == 99
    assert PROJECTION_JSON_ARTIFACT.read_bytes() == render_projection_json()
    assert PROJECTION_CPP_ARTIFACT.read_bytes() == render_projection_cpp()
    check_projection()


def test_transition_and_closure_scales_are_exact_and_frozen() -> None:
    entries = scale_entries()
    assert len(entries) == 34
    assert len({(key, two_rank) for key, two_rank, _ in entries}) == len(entries)
    for key, _, value in entries:
        if key.family in (LEFT_CLOSURE, RIGHT_CLOSURE) and key.outside != DISTINCT:
            assert value in (Integer(1), sqrt(2), 1 / sqrt(2))
        else:
            assert value == 1
    assert TRANSITION_JSON_ARTIFACT.read_bytes() == render_transition_json()
    assert TRANSITION_CPP_ARTIFACT.read_bytes() == render_transition_cpp()
    check_transitions()

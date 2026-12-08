"""Exact derivations of the adopted boundary-operator conventions and their tables."""

from __future__ import annotations

from itertools import product

from sympy import Rational, sqrt

from tools.su2_local_oracle.generate_conventions import artifacts, check
from tools.su2_local_oracle.conventions import (
    adjoint_factor,
    adjoint_factor_entries,
    adjoint_scale_entries,
    left_storage_is_scaled_rme,
    local_kind_adjoints,
    onsite_entries,
    rme_adjoint_factor,
    verify_left_storage_identity,
    verify_right_storage_identity,
)
from tools.su2_local_oracle.surd import Surd, cross_check_cg
from tools.su2_rdm_codegen.conventions import triangle


def test_artifacts_are_frozen() -> None:
    for path, value in artifacts():
        assert path.read_bytes() == value, path
    check()


def test_racah_cg_and_left_storage_follow_the_frozen_convention() -> None:
    assert cross_check_cg() > 0
    assert left_storage_is_scaled_rme() > 0


def test_recoupling_table_transports_both_storage_maps_through_explicit_sites() -> None:
    assert verify_left_storage_identity() > 0
    assert verify_right_storage_identity() > 0


def test_onsite_members_reduce_to_one_local_kind() -> None:
    assert {(row[0], row[1]): (row[2], row[3], row[4]) for row in onsite_entries()} == {
        (2, 0): ("empty_to_double", "empty_to_double", sqrt(2)),
        (-2, 0): ("double_to_empty", "double_to_empty", sqrt(2)),
        (0, 0): ("count", "count", 1 / sqrt(2)),
        (0, 2): ("flip_up", "flip_down", 1),
    }


def test_local_kind_adjoints_carry_the_construction_signs() -> None:
    assert local_kind_adjoints() == (
        ("create_fill", "destroy_fill", 1),
        ("destroy_fill", "create_fill", -1),
        ("create", "destroy", 1),
        ("destroy", "create", -1),
        ("fill", "fill", 1),
        ("identity", "identity", 1),
    )


def test_adjoint_key_scales_ignore_rank_off_site() -> None:
    scales = {row[:3]: row[3] for row in adjoint_scale_entries()}
    assert scales == {
        (1, False, 1): 1,
        (2, False, 0): 1,
        (2, False, 2): 1,
        (2, True, 0): 1,
        (0, False, 0): -1,
        (0, False, 2): -1,
        (0, True, 0): 1,
        (0, True, 2): -1,
    }


def test_stored_adjoint_factors_are_the_rme_adjoint_in_each_storage() -> None:
    entries = adjoint_factor_entries()
    assert len(entries) == sum(
        triangle(s, k, t) for k in (0, 1, 2) for s, t in product(range(33), repeat=2)
    )
    for two_k, source, target, left, right in entries:
        rme = rme_adjoint_factor(two_k, source, target).sympy()
        # (2.6): (-1)^(t-s+k) sqrt(d_t/d_s) on plain RMEs.
        phase = -1 if ((target - source + two_k) // 2) % 2 else 1
        assert rme == phase * sqrt(Rational(target + 1, source + 1))
        assert right.sympy() == rme
        assert left.sympy() == phase * sqrt(Rational(source + 1, target + 1))


def test_double_adjoint_is_the_tensor_rank_square() -> None:
    for two_k, source, target in product((0, 1, 2), range(9), range(9)):
        if not triangle(source, two_k, target):
            continue
        for right in (False, True):
            twice = adjoint_factor(two_k, source, target, right) * adjoint_factor(
                two_k, target, source, right
            )
            assert twice == Surd.rational(-1 if two_k % 2 else 1)

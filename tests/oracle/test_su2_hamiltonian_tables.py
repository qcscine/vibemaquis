"""Exact checks for the derived local operator and Hamiltonian lowering tables."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pytest
from sympy import Integer, sqrt

from tools.su2_local_oracle import lowering_table
from tools.su2_local_oracle.generate_local_operator_table import check as check_local
from tools.su2_local_oracle.generate_lowering_table import check as check_lowering
from tools.su2_local_oracle.local_operator_table import definitions, derive, table


def test_generated_tables_are_byte_identical() -> None:
    check_local()
    check_lowering()


def test_every_local_kind_is_an_irreducible_tensor_with_derived_rmes() -> None:
    specs, entries = table()
    assert [spec.kind for spec in specs] == [definition.kind for definition in definitions()]
    rme = {(entry.kind, entry.source, entry.target): entry.value for entry in entries}
    # Spec §3.1 canonical anchors, through the adopted signs create=−c†, destroy=−c̃.
    assert rme[("create", "vacuum", "single")] == -1
    assert rme[("create", "single", "pair")] == sqrt(2)
    assert rme[("destroy", "single", "vacuum")] == sqrt(2)
    assert rme[("destroy", "pair", "single")] == 1
    assert rme[("flip_flat", "single", "single")] == sqrt(6) / 2
    assert all(entry.value != 0 for entry in entries)


def test_local_projection_rejects_a_non_tensor_definition() -> None:
    create = next(item for item in definitions() if item.kind == "create")
    broken = dict(create.components)
    broken[-1] = {key: 2 * value for key, value in broken[-1].items()}
    with pytest.raises(AssertionError, match="irreducible tensor"):
        derive(replace(create, components=broken))


def test_jordan_wigner_factorization_matches_car() -> None:
    lowering_table.check_jw_factorization(3)


def test_patterns_cover_every_aligned_source_tuple() -> None:
    known = set(lowering_table.patterns())
    for index in product(range(5), repeat=4):
        aligned = lowering_table.align(index)
        distinct = sorted(set(aligned))
        assert tuple(distinct.index(value) for value in aligned) in known
    for i, j in product(range(5), repeat=2):
        assert ((0, 0, -1, -1) if i == j else (1, 0, -1, -1)) in known


def test_signs_and_magnitudes_come_out_of_the_solve() -> None:
    hopping = lowering_table.solve((1, 0, -1, -1))
    assert [row.coefficient for row in hopping] == [sqrt(2), -sqrt(2)]
    exchange = [
        row for row in lowering_table.solve((1, 0, 1, 0)) if row.topology.endswith("exchange")
    ]
    assert [row.coefficient for row in exchange] == [sqrt(3), Integer(-1) / 2]


def test_dependent_templates_are_rejected(monkeypatch) -> None:
    original = lowering_table.templates
    monkeypatch.setattr(
        lowering_table, "templates", lambda pattern: original(pattern) + original(pattern)[:1]
    )
    with pytest.raises(AssertionError, match="linearly dependent"):
        lowering_table.solve((1, 0, -1, -1))


def test_incomplete_templates_cannot_reconstruct_exactly(monkeypatch) -> None:
    original = lowering_table.templates
    monkeypatch.setattr(lowering_table, "templates", lambda pattern: original(pattern)[:-1])
    with pytest.raises(AssertionError, match="cannot reconstruct"):
        lowering_table.solve((3, 1, 2, 0))

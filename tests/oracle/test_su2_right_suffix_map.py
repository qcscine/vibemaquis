"""Exact T2 right-suffix map checks independent of disposable proof artifacts."""

# ruff: noqa: E501
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from sympy import ImmutableMatrix, Matrix, eye, simplify, zeros

from tools.su2_canonical_codegen.project import component_assignments
from tools.su2_local_oracle.local import (
    component_matrices,
    couple,
    covariant_adjoint,
    creation,
    dual_annihilation,
    reflected_three_destroy,
    sparse_adjoint,
    sparse_difference,
    three_destroy,
)
from tools.su2_local_oracle.right_suffix_map import (
    FROZEN_CONVENTIONS,
    PERSISTENT_ASSOCIATION,
    ROOT,
    StateRecord,
    active_to_global,
    derive_state_sector,
    generate_sector_lifts,
    global_to_active,
    load_active_family_spans,
    load_e0b_records,
    make_tree_key,
    serialize_sector_lifts,
    state_record_vector,
    tagged_coordinates,
    three_active_transform,
    three_active_vectors,
    transform_coordinates,
    validate_e0b_records,
)
from tools.su2_local_oracle.terminal_map import validate_terminal_flux, verify_fock_terminal_map

ROOT_PATH = Path(__file__).resolve().parents[2]
FOCK_DIMENSION = 64


def _keys(labels: tuple[int, int, int], flux: int = 7):
    return make_tree_key("natural", labels, flux=flux), make_tree_key(
        "persistent", labels, flux=flux
    )


def _transform_case():
    natural, persistent = _keys((3, 8, 15))
    sector = (3, 7, 1)
    transform = three_active_transform(natural, persistent, sector)
    value = tagged_coordinates(natural, sector, Matrix([1, 0]))
    return natural, persistent, sector, transform, value


def _dense(entries: dict[tuple[int, int], object]) -> Matrix:
    result = zeros(FOCK_DIMENSION, FOCK_DIMENSION)
    for (target, source), value in entries.items():
        result[target, source] = value
    return result


def _bit_state(skeleton: tuple[int, int, int], components: tuple[int, int, int]) -> int:
    bits = 0
    for site, (occupation, two_m) in enumerate(zip(skeleton, components, strict=True)):
        if occupation == 2:
            bits |= 3 << (2 * site)
        elif occupation == 1:
            bits |= 1 << (2 * site + (0 if two_m == 1 else 1))
    return bits


def _basis(states, representation: str) -> Matrix:
    result = zeros(FOCK_DIMENSION, len(states))
    for column, state in enumerate(states):
        ranks = tuple(1 if occupation == 1 else 0 for occupation in state.skeleton)
        vector = state_record_vector(state, representation)
        for row, components in enumerate(component_assignments(ranks)):
            result[_bit_state(state.skeleton, components), column] = vector[row]
    return result


def _e0b_bases():
    records = load_e0b_records()
    natural = {record.sector: _basis(record.natural, "natural") for record in records}
    persistent = {record.sector: _basis(record.persistent, "persistent") for record in records}
    lifts = {lift.sector: lift for lift in generate_sector_lifts(records)}
    return records, natural, persistent, lifts


def _rank_nullity(matrix: Matrix) -> dict[str, int]:
    rank = matrix.rank()
    return {
        "rank": rank,
        "right_nullity": matrix.cols - rank,
        "left_nullity": matrix.rows - rank,
        "rows": matrix.rows,
        "columns": matrix.cols,
    }


def _span_rank(matrices: list[Matrix]) -> int:
    return Matrix.hstack(*(Matrix(list(matrix)) for matrix in matrices)).rank() if matrices else 0


def test_library_recoupling_preserves_natural_tree_f0_guard_and_racah_unitarity() -> None:
    natural, persistent = _keys((0, 1, 2), flux=0)
    natural_vectors, persistent_vectors, paths = three_active_vectors(natural, persistent)
    transform = three_active_transform(natural, persistent, (3, 0, 1))
    assignments = component_assignments((1, 1, 1))
    assert len(paths) == 2
    assert natural_vectors[assignments.index((-1, 1, 1)), 0] == 0
    assert simplify(transform.matrix * transform.matrix.H) == eye(2)
    assert simplify(transform.matrix.H * transform.matrix) == eye(2)
    fixed = [index for index, assignment in enumerate(assignments) if sum(assignment) == ROOT]
    assert (
        persistent_vectors.extract(fixed, range(2)).H * natural_vectors.extract(fixed, range(2))
        == transform.matrix
    )
    assert simplify(persistent_vectors.H * natural_vectors / (ROOT + 1)) == transform.matrix
    assert transform.matrix == transform.matrix.H


def test_active_local_global_bijection_is_embedding_independent_in_coefficients() -> None:
    adjacent = _keys((0, 1, 2), flux=7)
    gapped = _keys((3, 8, 15), flux=7)
    for natural, persistent in (adjacent, gapped):
        assert active_to_global(natural) == active_to_global(persistent)
        assert global_to_active(natural, active_to_global(natural)) == (0, 1, 2)
        assert global_to_active(persistent, active_to_global(persistent)) == (0, 1, 2)
    assert adjacent != gapped
    assert derive_state_sector(
        StateRecord((1, 0, 1), 1, 1, 0),
        (3, 8, 15),
        {3: 1, 8: 2, 15: 4},
    ) == (2, 5, 1)
    assert derive_state_sector(
        StateRecord((2, 1, 0), 1, 1, 0),
        (3, 8, 15),
        {3: 1, 8: 2, 15: 4},
    ) == (3, 2, 1)
    assert (
        three_active_transform(*adjacent, (3, 7, 1)).matrix
        == three_active_transform(*gapped, (3, 7, 1)).matrix
    )
    with pytest.raises(ValueError, match="bijection"):
        make_tree_key("natural", (3, 3, 15), flux=7)
    with pytest.raises(ValueError, match="duplicate, missing, or extraneous"):
        global_to_active(gapped[0], (3, 8, 99))


def test_tagged_transform_validates_immutable_domain_and_mutations() -> None:
    natural, persistent, sector, transform, value = _transform_case()
    payload, matrix = Matrix([1, 0]), Matrix(transform.matrix)
    copied_value = tagged_coordinates(natural, sector, payload)
    copied_transform = replace(transform, matrix=matrix)
    payload[0] = 99
    matrix[0, 0] = 99
    converted = transform_coordinates(
        value, natural, persistent, dimensions=(2, 2), transform=transform
    )
    assert copied_value.values == ImmutableMatrix([1, 0])
    assert copied_transform.matrix == transform.matrix
    assert isinstance(converted.values, ImmutableMatrix)
    with pytest.raises(TypeError):
        value.values[0] = 1
    with pytest.raises(TypeError):
        transform.matrix[0, 0] = 1
    for source, target, coordinate, dimensions, artifact in (
        (natural, persistent, converted, (2, 2), transform),
        (persistent, natural, value, (2, 2), transform),
        (natural, persistent, value, (3, 2), transform),
        (natural, persistent, value, (2, 2), replace(transform, matrix=Matrix([[1]]))),
    ):
        with pytest.raises(ValueError):
            transform_coordinates(
                coordinate, source, target, dimensions=dimensions, transform=artifact
            )
    with pytest.raises(ValueError, match="embedding"):
        transform_coordinates(
            value,
            natural,
            make_tree_key("persistent", (3, 8, 16), flux=7),
            dimensions=(2, 2),
            transform=transform,
        )
    with pytest.raises(ValueError, match="leaf ranks"):
        transform_coordinates(
            value,
            natural,
            make_tree_key("persistent", (3, 8, 15), leaf_ranks=(1, 1, 0), flux=7),
            dimensions=(2, 2),
            transform=transform,
        )
    synchronized_sector = (3, 6, 1)
    with pytest.raises(ValueError, match="sector flux"):
        transform_coordinates(
            tagged_coordinates(natural, synchronized_sector, Matrix([1, 0])),
            natural,
            persistent,
            dimensions=(2, 2),
            transform=replace(transform, sector=synchronized_sector),
        )
    with pytest.raises(ValueError):
        transform_coordinates(
            value,
            replace(natural, association=PERSISTENT_ASSOCIATION),
            persistent,
            dimensions=(2, 2),
            transform=transform,
        )
    with pytest.raises(ValueError):
        transform_coordinates(
            value,
            replace(
                natural,
                leaves=tuple(
                    replace(leaf, semantic_role="p") if leaf.active_local_slot == 2 else leaf
                    for leaf in natural.leaves
                ),
            ),
            persistent,
            dimensions=(2, 2),
            transform=transform,
        )


def test_e0b_partitions_lifts_and_rank_nullity_are_complete() -> None:
    records, natural_bases, persistent_bases, lifts = _e0b_bases()
    spans = load_active_family_spans()
    assert len(records) == len(lifts) == 27
    assert sum(len(record.natural) for record in records) == 64
    assert len(spans) == 14
    for record in records:
        natural, persistent, lift = (
            natural_bases[record.sector],
            persistent_bases[record.sector],
            lifts[record.sector],
        )
        assert natural.H * natural == eye(natural.cols)
        assert persistent.H * persistent == eye(persistent.cols)
        assert lift.generated_overlap == lift.expected_overlap == persistent.H * natural
        assert lift.inverse == lift.generated_overlap.H
        assert simplify(lift.generated_overlap.H * lift.generated_overlap) == eye(
            lift.generated_overlap.cols
        )
        assert simplify(lift.generated_overlap * lift.generated_overlap.H) == eye(
            lift.generated_overlap.rows
        )
        fixed = [index for index, state in enumerate(record.natural) if state.two_m == state.two_j]
        if fixed:
            assert lift.generated_overlap.extract(fixed, fixed) == lift.expected_overlap.extract(
                fixed, fixed
            )
    natural_ops = {
        f"three_destroy{two_j}:q={two_m}": _dense(
            component_matrices(three_destroy(2, 1, 0, two_j), 3)[two_m]
        )
        for two_j in (0, 2)
        for two_m in (-1, 1)
    }
    persistent_ops = {
        f"three_destroy{two_j}:q={two_m}": _dense(
            component_matrices(reflected_three_destroy(2, 1, 0, two_j), 3)[two_m]
        )
        for two_j in (0, 2)
        for two_m in (-1, 1)
    }
    by_sector = {record.sector: record for record in records}
    for span in spans:
        source, target = span.source, span.target
        ncoords = {
            name: simplify(natural_bases[target].H * op * natural_bases[source])
            for name, op in natural_ops.items()
        }
        pcoords = {
            name: simplify(persistent_bases[target].H * op * persistent_bases[source])
            for name, op in persistent_ops.items()
        }
        assert source in by_sector and target in by_sector
        expected_components = {name: dict(values) for name, values in span.components}
        for name in sorted(ncoords):
            assert _rank_nullity(ncoords[name]) == expected_components[name]
            assert _rank_nullity(pcoords[name]) == expected_components[name]
        expected_span = dict(span.family_span)
        assert _span_rank(list(ncoords.values())) == expected_span["natural_rank"]
        assert _span_rank(list(pcoords.values())) == expected_span["persistent_rank"]
        assert (
            _span_rank(list(ncoords.values()) + list(pcoords.values()))
            == expected_span["union_rank"]
        )
        assert (
            _span_rank(
                [value for name, value in ncoords.items() if name.startswith("three_destroy0:")]
            )
            == expected_span["drop_three_destroy2_natural_rank"]
        )
        assert (
            _span_rank([value for name, value in ncoords.items() if name != "three_destroy0:q=-1"])
            == expected_span["zero_three_destroy0_q_minus_one_natural_rank"]
        )
    with pytest.raises(ValueError, match="duplicate or incomplete"):
        validate_e0b_records(records[:-1])
    with pytest.raises(ValueError, match="duplicate or incomplete"):
        validate_e0b_records(records + records[:1])
    with pytest.raises(ValueError, match="state keys"):
        validate_e0b_records(
            (replace(records[0], natural=records[0].natural + records[0].natural), *records[1:])
        )
    with pytest.raises(ValueError, match="state keys"):
        validate_e0b_records(
            (
                replace(records[0], persistent=records[0].persistent + records[0].persistent),
                *records[1:],
            )
        )
    with pytest.raises(ValueError, match="unequal"):
        validate_e0b_records((replace(records[0], natural=records[0].natural[:-1]), *records[1:]))
    assert (
        sum(
            dict(span.family_span)["natural_rank"]
            != dict(span.family_span)["drop_three_destroy2_natural_rank"]
            for span in spans
        )
        == 4
    )
    for sector in ((1, 0, 0), (0, 1, 0), (0, 0, 2)):
        with pytest.raises(ValueError, match="derived"):
            validate_e0b_records((replace(records[0], sector=sector), *records[1:]))


def test_independent_car_reconstructs_all_472_protected_three_destroy_components() -> None:
    records, natural_bases, persistent_bases, lifts = _e0b_bases()
    natural_ops = {
        f"three_destroy{two_j}:q={two_m}": _dense(
            component_matrices(three_destroy(2, 1, 0, two_j), 3)[two_m]
        )
        for two_j in (0, 2)
        for two_m in (-1, 1)
    }
    persistent_ops = {
        f"three_destroy{two_j}:q={two_m}": _dense(
            component_matrices(reflected_three_destroy(2, 1, 0, two_j), 3)[two_m]
        )
        for two_j in (0, 2)
        for two_m in (-1, 1)
    }
    reconstructed = {name: zeros(FOCK_DIMENSION, FOCK_DIMENSION) for name in natural_ops}
    checked = 0
    phase_failed = False
    normalization_failed = False
    for source in records:
        for target in records:
            if target.sector[0] != source.sector[0] - 1:
                continue
            for name, natural_op in natural_ops.items():
                ncoord = simplify(
                    natural_bases[target.sector].H * natural_op * natural_bases[source.sector]
                )
                pcoord = simplify(
                    persistent_bases[target.sector].H
                    * persistent_ops[name]
                    * persistent_bases[source.sector]
                )
                transformed = simplify(
                    lifts[target.sector].forward * ncoord * lifts[source.sector].inverse
                )
                assert transformed == pcoord
                target_phase = (
                    -lifts[target.sector].forward
                    if lifts[target.sector].forward != eye(lifts[target.sector].forward.rows)
                    else lifts[target.sector].forward
                )
                source_phase = (
                    -lifts[source.sector].inverse
                    if lifts[source.sector].forward != eye(lifts[source.sector].forward.rows)
                    else lifts[source.sector].inverse
                )
                phase_failed |= simplify(target_phase * ncoord * source_phase) != pcoord
                normalization_failed |= (
                    simplify(
                        2 * lifts[target.sector].forward * ncoord * 2 * lifts[source.sector].inverse
                    )
                    != pcoord
                )
                reconstructed[name] += simplify(
                    persistent_bases[target.sector]
                    * transformed
                    * persistent_bases[source.sector].H
                )
                checked += 1
    assert checked == 472
    assert phase_failed and normalization_failed
    assert all(
        simplify(reconstructed[name] - persistent_ops[name])
        == zeros(FOCK_DIMENSION, FOCK_DIMENSION)
        for name in reconstructed
    )


def test_independent_car_cases_cover_reflection_adjoint_repeats_and_jw_parity() -> None:
    cases = (
        ((0, 1, 2), (0, 0, 0, 0), 3),
        ((0, 2, 4), (1, 0, 2, 0, 4), 1),
        ((0, 1, 0), (0, 1, 0), 2),
        ((0, 0, 0), (0, 0), 1),
    )
    for labels, irreps, spectator in cases:
        norbitals = max(max(labels), spectator) + 1
        for two_j in (0, 2):
            natural = three_destroy(labels[2], labels[1], labels[0], two_j)
            reflected = reflected_three_destroy(labels[2], labels[1], labels[0], two_j)
            validate_terminal_flux("three_destroy", labels, irreps)
            for two_m in (-1, 1):
                direct = component_matrices(natural, norbitals)[two_m]
                assert verify_fock_terminal_map("three_destroy", labels, two_j)[two_m] == {}
                adjoint = component_matrices(covariant_adjoint(natural), norbitals)[-two_m]
                expected = {
                    key: simplify((-1) ** (two_m // 2) * value)
                    for key, value in sparse_adjoint(direct).items()
                }
                assert sparse_difference(adjoint, expected) == {}
                if not direct:
                    assert two_j == 2 and labels == (0, 0, 0)
                else:
                    assert any(not source & (3 << (2 * spectator)) for _, source in direct)
                    assert any(source & (3 << (2 * spectator)) for _, source in direct)
                if len(set(labels)) == 3:
                    assert (
                        sparse_difference(direct, component_matrices(reflected, norbitals)[two_m])
                        == {}
                    )
    repeated = ((0, 1, 0), (0, 1, 1), (0, 0, 0))
    assert any(
        any(
            verify_fock_terminal_map(
                "three_destroy", labels, two_j, include_contractions=False
            ).values()
        )
        for labels in repeated
        for two_j in (0, 2)
    )
    matrix = component_matrices(three_destroy(2, 1, 0, 0), 4)[1]
    mask = 3 << 6
    moved = {
        (target, source): simplify((-1 if (source & mask).bit_count() & 1 else 1) * value)
        for (target, source), value in matrix.items()
    }
    assert sparse_difference(matrix, moved)
    assert any(not source & mask for _, source in matrix) and any(
        source & mask for _, source in matrix
    )
    original = dual_annihilation(0)
    wrong = replace(
        original,
        components={
            **dict(original.components),
            -1: tuple((-coefficient, word) for coefficient, word in original.components[-1]),
        },
    )
    mutated = couple(
        creation(2),
        couple(dual_annihilation(1), wrong, 0, family="pair", labels=(1, 0), particle_delta=-2),
        1,
        family="three_destroy",
        labels=(2, 1, 0),
        particle_delta=-1,
        intermediate_two_rank=0,
    )
    assert all(
        sparse_difference(
            component_matrices(three_destroy(2, 1, 0, 0), 3)[m], component_matrices(mutated, 3)[m]
        )
        for m in (-1, 1)
    )


def test_frozen_records_are_hash_seed_stable() -> None:
    assert FROZEN_CONVENTIONS.graded_leaf_reversal == -1
    outputs = []
    for seed in ("1", "2"):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from tools.su2_local_oracle.right_suffix_map import serialize_sector_lifts; print(serialize_sector_lifts())",
            ],
            check=True,
            capture_output=True,
            cwd=ROOT_PATH,
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT_PATH)},
            text=True,
        )
        outputs.append(result.stdout)
    assert outputs == [serialize_sector_lifts() + "\n"] * 2

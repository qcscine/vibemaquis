"""Independent CAR checks for the research-only local SU(2) oracle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sympy import Float, Integer, simplify

from tools.su2_canonical_codegen.project import AdjointKey, FamilyKey, adjoint_family_key
from tools.su2_local_oracle import (
    annihilate,
    apply_word,
    create,
    fermion_parity,
    mode_index,
    mode_order,
    sparse_adjoint,
    sparse_matrix,
    sparse_word_matrix,
    word_adjoint,
)
from tools.su2_local_oracle.local import (
    component_matrices,
    couple,
    coupled_fock_basis,
    covariant_adjoint,
    coverage_report,
    dual_annihilation,
    pair_create,
    pair_destroy,
    particle_hole,
    project_reconstruct,
    reflected_three_create,
    reflected_three_destroy,
    reflection_matrix,
    scalar_closure_coefficients,
    sparse_difference,
    three_create,
    three_destroy,
    validate_coupled_basis,
    xor_irrep,
)
from tools.su2_local_oracle.local import (
    creation as local_creation,
)
from tools.su2_local_oracle.local import (
    sparse_adjoint as local_sparse_adjoint,
)
from tools.su2_rdm_codegen.conventions import cg, graded_swap_phase

ROOT = Path(__file__).resolve().parents[2]
Action = tuple[str, int]


# These references deliberately do not call the oracle primitives.
def reference_ladder(bits: int, kind: str, mode: int) -> tuple[int, int] | None:
    occupied = (bits >> mode) & 1
    required = 0 if kind == "create" else 1
    if occupied != required:
        return None
    lower_occupied = sum((bits >> lower) & 1 for lower in range(mode))
    target = bits ^ (1 << mode)
    return target, -1 if lower_occupied % 2 else 1


def reference_word(bits: int, written: tuple[Action, ...]) -> tuple[int, int] | None:
    coefficient = 1
    current = bits
    for kind, mode in reversed(written):
        applied = reference_ladder(current, kind, mode)
        if applied is None:
            return None
        current, sign = applied
        coefficient *= sign
    return current, coefficient


def reference_matrix(nmodes: int, written: tuple[Action, ...]) -> list[list[int]]:
    dense = [[0 for _ in range(1 << nmodes)] for _ in range(1 << nmodes)]
    for source in range(1 << nmodes):
        applied = reference_word(source, written)
        if applied is not None:
            target, coefficient = applied
            dense[target][source] = coefficient
    return dense


def dense_from_sparse(nmodes: int, sparse: dict[tuple[int, int], int]) -> list[list[int]]:
    dense = [[0 for _ in range(1 << nmodes)] for _ in range(1 << nmodes)]
    for (target, source), value in sparse.items():
        dense[target][source] = value
    return dense


def transpose(matrix: list[list[int]]) -> list[list[int]]:
    return [list(column) for column in zip(*matrix, strict=True)]


def matrix_sum(lhs: list[list[int]], rhs: list[list[int]]) -> list[list[int]]:
    return [
        [left + right for left, right in zip(lhs_row, rhs_row, strict=True)]
        for lhs_row, rhs_row in zip(lhs, rhs, strict=True)
    ]


def test_mode_order_and_manifest_are_explicit() -> None:
    manifest = json.loads((ROOT / "tests/oracle/fixtures/su2_local_oracle_q0.json").read_text())

    assert mode_order(3) == (
        (0, "alpha"),
        (0, "beta"),
        (1, "alpha"),
        (1, "beta"),
        (2, "alpha"),
        (2, "beta"),
    )
    assert [mode_index(orbital, spin) for orbital, spin in mode_order(3)] == list(range(6))
    assert manifest["schema_version"] == 1
    assert (
        manifest["mode_ordering"]["mode_formula"]
        == "mode = 2 * orbital + spin_offset; alpha=0, beta=1"
    )
    assert manifest["operator_words"]["ket_application"] == "right-to-left"
    assert manifest["spin_free_hamiltonian"]["two_body"]["prefactor"] == "1/2"
    assert manifest["spin_free_hamiltonian"]["two_body"]["indices"] == ["p", "q", "r", "s"]
    assert manifest["su2"]["cg_convention"] == "Condon-Shortley"
    assert manifest["su2"]["local_multiplets"][1]["magnetic_rows"] == [[1, 1], [-1, 2]]
    assert manifest["point_group"] == {
        "c1_irrep": 0,
        "composition": "total_irrep = XOR of orbital irreps",
        "identity": 0,
    }
    assert manifest["both_paired_ordering"]["row_product"] == ["physical_left", "left"]
    assert manifest["both_paired_ordering"]["column_product"] == [
        "adjoint(physical_right)",
        "right",
    ]
    assert [
        (fixture["name"], fixture["K"], fixture["orbsym"]) for fixture in manifest["fixtures"]
    ] == [
        ("c1_k4", 4, [0, 0, 0, 0]),
        ("c1_k6", 6, [0, 0, 0, 0, 0, 0]),
        ("xor_k4", 4, [0, 1, 2, 3]),
    ]


def test_ladders_nilpotency_and_parity_are_exact() -> None:
    nmodes = 3
    for bits in range(1 << nmodes):
        assert fermion_parity(bits) == (
            -1 if sum((bits >> mode) & 1 for mode in range(nmodes)) % 2 else 1
        )
        for mode in range(nmodes):
            assert create(bits, mode) == reference_ladder(bits, "create", mode)
            assert annihilate(bits, mode) == reference_ladder(bits, "annihilate", mode)

    for mode in range(nmodes):
        assert sparse_word_matrix(nmodes, (("create", mode), ("create", mode))) == {}
        assert sparse_word_matrix(nmodes, (("annihilate", mode), ("annihilate", mode))) == {}


def test_sparse_matrix_rejects_out_of_range_action_modes() -> None:
    assert sparse_matrix(0, ((1, ()),)) == {(0, 0): 1}
    with pytest.raises(ValueError, match="0 <= mode < nmodes"):
        sparse_matrix(2, ((1, (("create", -1),)),))
    with pytest.raises(ValueError, match="0 <= mode < nmodes"):
        sparse_matrix(2, ((1, (("annihilate", 2),)),))
    with pytest.raises(ValueError, match="0 <= mode < nmodes"):
        sparse_matrix(0, ((1, (("create", 0),)),))


def test_canonical_anticommutators_and_structural_zeros() -> None:
    nmodes = 3
    identity = [[int(row == column) for column in range(1 << nmodes)] for row in range(1 << nmodes)]
    zero = [[0 for _ in range(1 << nmodes)] for _ in range(1 << nmodes)]

    for left_mode in range(nmodes):
        for right_mode in range(nmodes):
            creation_annihilation = dense_from_sparse(
                nmodes,
                sparse_word_matrix(nmodes, (("create", left_mode), ("annihilate", right_mode))),
            )
            annihilation_creation = dense_from_sparse(
                nmodes,
                sparse_word_matrix(nmodes, (("annihilate", right_mode), ("create", left_mode))),
            )
            assert matrix_sum(creation_annihilation, annihilation_creation) == (
                identity if left_mode == right_mode else zero
            )

    cancelled = sparse_matrix(
        nmodes,
        (
            (1, (("create", 0), ("annihilate", 1))),
            (1, (("annihilate", 1), ("create", 0))),
        ),
    )
    assert cancelled == {}
    assert all(value == 0 for value in cancelled.values())


def test_written_word_action_and_adjoint_matrix_are_independent() -> None:
    nmodes = 3
    word: tuple[Action, ...] = (("create", 2), ("annihilate", 1), ("create", 0))
    expected = reference_word(0b010, word)
    assert expected == (0b101, 1)
    assert apply_word(0b010, word) == expected

    expected_matrix = reference_matrix(nmodes, word)
    actual_matrix = sparse_word_matrix(nmodes, word)
    assert dense_from_sparse(nmodes, actual_matrix) == expected_matrix

    expected_adjoint = (("annihilate", 0), ("create", 1), ("annihilate", 2))
    assert word_adjoint(word) == expected_adjoint
    assert dense_from_sparse(nmodes, sparse_word_matrix(nmodes, expected_adjoint)) == transpose(
        expected_matrix
    )
    assert dense_from_sparse(nmodes, sparse_adjoint(actual_matrix)) == transpose(expected_matrix)


def reference_components(orbital: int, kind: str):
    if kind == "creation":
        return {
            1: [(Integer(1), (("create", 2 * orbital),))],
            -1: [(Integer(1), (("create", 2 * orbital + 1),))],
        }
    return {
        1: [(Integer(1), (("annihilate", 2 * orbital + 1),))],
        -1: [(Integer(-1), (("annihilate", 2 * orbital),))],
    }


def reference_couple(lhs, lhs_rank: int, rhs, rhs_rank: int, target_rank: int):
    result = {}
    for target_m in range(-target_rank, target_rank + 1, 2):
        terms = []
        for lhs_m, lhs_terms in lhs.items():
            for rhs_m, rhs_terms in rhs.items():
                coefficient = cg(lhs_rank, lhs_m, rhs_rank, rhs_m, target_rank, target_m)
                terms.extend(
                    (simplify(coefficient * left * right), left_word + right_word)
                    for left, left_word in lhs_terms
                    for right, right_word in rhs_terms
                    if coefficient != 0
                )
        result[target_m] = terms
    return result


def reference_tensor_components(tensor):
    """Frozen formulas rebuilt independently of the oracle component constructors."""
    labels = tensor.labels
    if tensor.family == "creation":
        return reference_components(labels[0], "creation")
    if tensor.family == "dual_annihilation":
        return reference_components(labels[0], "dual_annihilation")
    if tensor.family == "creation_pair":
        return reference_couple(
            reference_components(labels[0], "creation"),
            1,
            reference_components(labels[1], "creation"),
            1,
            tensor.two_rank,
        )
    if tensor.family == "annihilation_pair":
        return reference_couple(
            reference_components(labels[0], "dual_annihilation"),
            1,
            reference_components(labels[1], "dual_annihilation"),
            1,
            tensor.two_rank,
        )
    if tensor.family == "neutral_pair":
        return reference_couple(
            reference_components(labels[0], "creation"),
            1,
            reference_components(labels[1], "dual_annihilation"),
            1,
            tensor.two_rank,
        )
    if tensor.family == "three_create" and tensor.orientation == "forward":
        pair = reference_couple(
            reference_components(labels[0], "creation"),
            1,
            reference_components(labels[1], "creation"),
            1,
            tensor.intermediate_two_rank,
        )
        return reference_couple(
            pair,
            tensor.intermediate_two_rank,
            reference_components(labels[2], "dual_annihilation"),
            1,
            1,
        )
    if tensor.family == "three_destroy" and tensor.orientation == "forward":
        pair = reference_couple(
            reference_components(labels[1], "dual_annihilation"),
            1,
            reference_components(labels[2], "dual_annihilation"),
            1,
            tensor.intermediate_two_rank,
        )
        return reference_couple(
            reference_components(labels[0], "creation"), 1, pair, tensor.intermediate_two_rank, 1
        )
    if tensor.family == "three_create":
        pair = reference_couple(
            reference_components(labels[0], "dual_annihilation"),
            1,
            reference_components(labels[1], "creation"),
            1,
            tensor.intermediate_two_rank,
        )
        return reference_couple(
            pair, tensor.intermediate_two_rank, reference_components(labels[2], "creation"), 1, 1
        )
    pair = reference_couple(
        reference_components(labels[0], "dual_annihilation"),
        1,
        reference_components(labels[1], "dual_annihilation"),
        1,
        tensor.intermediate_two_rank,
    )
    return reference_couple(
        pair, tensor.intermediate_two_rank, reference_components(labels[2], "creation"), 1, 1
    )


def reference_terms_matrix(nmodes: int, terms: tuple[tuple[object, tuple[Action, ...]], ...]):
    """Second CAR implementation for Q1 components; it never calls oracle CAR."""
    entries: dict[tuple[int, int], object] = {}
    for coefficient, word in terms:
        for source in range(1 << nmodes):
            result = reference_word(source, word)
            if result is None:
                continue
            target, sign = result
            key = (target, source)
            entries[key] = simplify(entries.get(key, Integer(0)) + coefficient * sign)
    return {key: value for key, value in entries.items() if value != 0}


def assert_sparse_phase(lhs, rhs, phase: int) -> None:
    assert sparse_difference(lhs, {key: phase * value for key, value in rhs.items()}) == {}


def assert_covariant_adjoint_car(tensor) -> None:
    counterpart = covariant_adjoint(tensor)
    expected_family = {
        "creation": "dual_annihilation",
        "dual_annihilation": "creation",
        "creation_pair": "annihilation_pair",
        "annihilation_pair": "creation_pair",
        "neutral_pair": "neutral_pair",
        "three_create": "three_destroy",
        "three_destroy": "three_create",
    }
    expected_labels = (
        tuple(reversed(tensor.labels))
        if tensor.family in {"neutral_pair", "three_create", "three_destroy"}
        else tensor.labels
    )
    factor_adjoint = {"creation": "dual_annihilation", "dual_annihilation": "creation"}
    assert counterpart.family == expected_family[tensor.family]
    assert counterpart.labels == expected_labels
    assert counterpart.particle_delta == -tensor.particle_delta
    assert counterpart.orientation == "adjoint"
    assert counterpart.written_order == tuple(
        factor_adjoint[factor] for factor in reversed(tensor.written_order)
    )
    for two_m, terms in reference_tensor_components(tensor).items():
        if tensor.family in {"creation", "three_create"}:
            phase = (-1) ** ((1 + two_m) // 2)
        elif tensor.family in {"dual_annihilation", "three_destroy"}:
            phase = (-1) ** ((1 - two_m) // 2)
        elif tensor.family in {"creation_pair", "annihilation_pair"}:
            phase = -((-1) ** ((tensor.two_rank - two_m) // 2))
        else:
            phase = (-1) ** (two_m // 2)
        reference = reference_terms_matrix(6, tuple(terms))
        assert_sparse_phase(
            component_matrices(counterpart, 3)[-two_m],
            {(source, target): value for (target, source), value in reference.items()},
            phase,
        )


def test_q1_components_match_independent_car_for_all_ordered_k3_labels() -> None:
    frozen = three_create(2, 0, 1, 2)
    assert frozen.labels == (2, 0, 1)
    assert frozen.written_order == ("creation", "creation", "dual_annihilation")
    assert frozen.coupling_tree == "[[creation(2)×creation(0)]^2/2×dual_annihilation(1)]^1/2"
    assert frozen.orientation == "forward"
    assert frozen.intermediate_two_rank == 2

    tensors = []
    for p in range(3):
        tensors.extend((local_creation(p), dual_annihilation(p)))
        for q in range(3):
            for two_j in (0, 2):
                tensors.extend(
                    (
                        pair_create(p, q, two_j),
                        pair_destroy(p, q, two_j),
                        particle_hole(p, q, two_j),
                    )
                )
                for r in range(3):
                    tensors.extend(
                        (
                            three_create(p, q, r, two_j),
                            three_destroy(r, q, p, two_j),
                            reflected_three_create(p, q, r, two_j),
                            reflected_three_destroy(r, q, p, two_j),
                        )
                    )
    for tensor in tensors:
        actual = component_matrices(tensor, 3)
        for two_m, terms in reference_tensor_components(tensor).items():
            assert actual[two_m] == reference_terms_matrix(6, tuple(terms))
        if tensor.orientation == "forward":
            assert_covariant_adjoint_car(tensor)


def test_q1_exchange_adjoint_reflection_and_structural_identities_are_exact() -> None:
    assert graded_swap_phase(1, 1, 0, 1, 1) == 1
    assert graded_swap_phase(1, 1, 2, 1, 1) == -1
    assert graded_swap_phase(2, 1, 1, 0, 1) == -1

    for constructor in (pair_create, pair_destroy):
        for two_j in (0, 2):
            for two_m in range(-two_j, two_j + 1, 2):
                left = component_matrices(constructor(1, 0, two_j), 3)[two_m]
                right = component_matrices(constructor(0, 1, two_j), 3)[two_m]
                assert_sparse_phase(left, right, 1 if two_j == 0 else -1)
                assert component_matrices(constructor(1, 1, 2), 3)[two_m] == {}

    for p in range(3):
        create = component_matrices(local_creation(p), 3)
        dual = component_matrices(dual_annihilation(p), 3)
        for two_m in (-1, 1):
            assert_sparse_phase(
                local_sparse_adjoint(create[two_m]), dual[-two_m], (-1) ** ((1 + two_m) // 2)
            )

    for two_j in (0, 2):
        create_pair = component_matrices(pair_create(0, 1, two_j), 3)
        destroy_pair = component_matrices(pair_destroy(0, 1, two_j), 3)
        neutral_pq = component_matrices(particle_hole(0, 1, two_j), 3)
        neutral_qp = component_matrices(particle_hole(1, 0, two_j), 3)
        create_three = component_matrices(three_create(0, 1, 2, two_j), 3)
        destroy_three = component_matrices(three_destroy(2, 1, 0, two_j), 3)
        for two_m in range(-two_j, two_j + 1, 2):
            assert_sparse_phase(
                local_sparse_adjoint(create_pair[two_m]),
                destroy_pair[-two_m],
                -((-1) ** ((two_j - two_m) // 2)),
            )
            assert_sparse_phase(
                local_sparse_adjoint(neutral_pq[two_m]), neutral_qp[-two_m], (-1) ** (two_m // 2)
            )
        for two_m in (-1, 1):
            assert_sparse_phase(
                local_sparse_adjoint(create_three[two_m]),
                destroy_three[-two_m],
                (-1) ** ((1 + two_m) // 2),
            )
            assert_sparse_phase(
                local_sparse_adjoint(destroy_three[two_m]),
                create_three[-two_m],
                (-1) ** ((1 - two_m) // 2),
            )

    # Reflection mixes the inequivalent pair channels; it is not a guessed phase.
    overlap = reflection_matrix("three_create")
    assert overlap[(0, 0)] != 0 and overlap[(2, 2)] != 0
    assert overlap[(0, 2)] != 0 and overlap[(2, 0)] != 0
    forward = {two_j: component_matrices(three_create(0, 1, 2, two_j), 3) for two_j in (0, 2)}
    for reflected_j in (0, 2):
        reflected = component_matrices(reflected_three_create(0, 1, 2, reflected_j), 3)
        for two_m in (-1, 1):
            expected = {}
            for forward_j in (0, 2):
                for key, value in forward[forward_j][two_m].items():
                    expected[key] = simplify(
                        expected.get(key, 0) + overlap[(reflected_j, forward_j)] * value
                    )
            assert sparse_difference(reflected[two_m], expected) == {}

    forward_destroy = {
        two_j: component_matrices(three_destroy(2, 1, 0, two_j), 3) for two_j in (0, 2)
    }
    overlap_destroy = reflection_matrix("three_destroy")
    assert overlap_destroy[(0, 0)] != 0 and overlap_destroy[(2, 2)] != 0
    for reflected_j in (0, 2):
        reflected = component_matrices(reflected_three_destroy(2, 1, 0, reflected_j), 3)
        for two_m in (-1, 1):
            expected = {}
            for forward_j in (0, 2):
                for key, value in forward_destroy[forward_j][two_m].items():
                    expected[key] = simplify(
                        expected.get(key, 0) + overlap_destroy[(reflected_j, forward_j)] * value
                    )
            assert sparse_difference(reflected[two_m], expected) == {}

    # Equal labels intentionally use direct CAR instead of the disjoint-support reflection rule.
    equal_reflected = component_matrices(reflected_three_create(0, 0, 0, 0), 3)
    assert all(
        reference_terms_matrix(6, terms) == equal_reflected[m]
        for m, terms in reflected_three_create(0, 0, 0, 0).components.items()
    )
    assert scalar_closure_coefficients() == (0, 0, 0, 0)
    j32 = couple(
        pair_create(0, 1, 2),
        dual_annihilation(2),
        3,
        family="excluded_J32",
        labels=(0, 1, 2),
        particle_delta=1,
        intermediate_two_rank=2,
    )
    assert any(component_matrices(j32, 3).values())


def test_q1_reduced_projection_is_exhaustive_and_reports_required_signatures() -> None:
    basis = coupled_fock_basis(3)
    validate_coupled_basis(basis, 3)
    assert len(basis) == 64

    tensors = []
    for p in range(3):
        tensors.extend((local_creation(p), dual_annihilation(p)))
        tensors.extend(
            (covariant_adjoint(local_creation(p)), covariant_adjoint(dual_annihilation(p)))
        )
        for q in range(3):
            for two_j in (0, 2):
                forward = (
                    pair_create(p, q, two_j),
                    pair_destroy(p, q, two_j),
                    particle_hole(p, q, two_j),
                )
                tensors.extend(forward)
                tensors.extend(covariant_adjoint(tensor) for tensor in forward)
                for r in range(3):
                    forward_three = (three_create(p, q, r, two_j), three_destroy(r, q, p, two_j))
                    tensors.extend(forward_three)
                    tensors.extend(covariant_adjoint(tensor) for tensor in forward_three)
                    tensors.extend(
                        (
                            reflected_three_create(p, q, r, two_j),
                            reflected_three_destroy(r, q, p, two_j),
                        )
                    )
    report = coverage_report([project_reconstruct(tensor, 3, basis) for tensor in tensors])
    expected = {
        *(
            (family, 1, delta, orientation, None)
            for family, delta in (("creation", 1), ("dual_annihilation", -1))
            for orientation in ("forward", "adjoint")
        ),
        *(
            (family, two_rank, delta, orientation, two_rank)
            for family, delta in (
                ("creation_pair", 2),
                ("annihilation_pair", -2),
                ("neutral_pair", 0),
            )
            for two_rank in (0, 2)
            for orientation in ("forward", "adjoint")
        ),
        *(
            (family, 1, delta, orientation, two_rank)
            for family, delta in (("three_create", 1), ("three_destroy", -1))
            for two_rank in (0, 2)
            for orientation in ("forward", "adjoint", "reflected")
        ),
    }
    assert set(report) == expected
    for key in expected:
        row = report[key]
        assert row["maximum_error"] == 0
        assert row["direct_nonzero"] > 0
        assert row["reconstructed_nonzero"] > 0
        assert row["reduced_blocks"] > 0
        assert row["structural_zeros"] > 0

    assert xor_irrep((0, 1, 2), (0, 1, 2)) == 3
    assert xor_irrep((0, 1), (0, 1, 2)) == 1

    pair_key = FamilyKey("creation_pair", 2, 2, (0, 1))
    assert adjoint_family_key(pair_key) == AdjointKey(
        FamilyKey("creation_pair", 2, 2, (0, 1), adjoint=True), 1
    )
    for two_rank, phase in ((0, 1), (2, -1)):
        assert adjoint_family_key(
            FamilyKey("neutral_pair", two_rank, two_rank, (0, 1))
        ) == AdjointKey(FamilyKey("neutral_pair", two_rank, two_rank, (1, 0)), phase)
    assert adjoint_family_key(FamilyKey("single_complement", 1, 0, (0, 1, 2))) == AdjointKey(
        FamilyKey("single_complement_adjoint", 1, 0, (0, 1, 2)), 1
    )
    assert adjoint_family_key(
        FamilyKey("single_complement_adjoint", 1, 2, (2, 1, 0))
    ) == AdjointKey(FamilyKey("single_complement", 1, 2, (2, 1, 0)), -1)


def test_b_rank2_covariant_adjoint_remains_exact_at_k4() -> None:
    tensor = covariant_adjoint(particle_hole(0, 0, 2))

    assert all(
        not coefficient.has(Float)
        for terms in tensor.components.values()
        for coefficient, _ in terms
    )
    result = project_reconstruct(tensor, 4, coupled_fock_basis(4))
    assert result["maximum_error"] == 0
    assert result["reduced_blocks"]

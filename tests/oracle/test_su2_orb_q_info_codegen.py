"""Independent exact checks for the orbital-information catalogue."""

from __future__ import annotations

from sympy import Matrix, Rational, sqrt

from tools.su2_rdm_codegen.generate_orb_q_info import CPP_PATH, render
from tools.su2_rdm_codegen.orb_q_info import (
    coordinate_map,
    invariant_density_basis,
    one_orbital_density_basis,
    one_orbital_map,
    probe_matrix,
    selected_probes,
)


def test_selected_rank_one_through_four_catalogue_is_exact_and_minimal() -> None:
    labels, basis = invariant_density_basis()
    probes = selected_probes()
    assert len(labels) == len(basis) == len(probes) == 15
    assert [probe[0] for probe in probes].count(0) == 1
    assert max(probe[0] for probe in probes) == 4
    rows = [
        Matrix([[((density * probe_matrix(probe)).trace()) for density in basis]])
        for probe in probes
    ]
    transform = Matrix.vstack(*rows)
    assert transform.rank() == 15
    assert coordinate_map() * transform == Matrix.eye(15)


def test_catalogue_matches_frozen_reduced_coordinate_formulas() -> None:
    half, quarter = Rational(1, 2), Rational(1, 4)
    expected = Matrix.zeros(15, 15)
    terms = {
        0: {0: 1, 1: -1, 3: -1, 4: half, 7: 1, 10: half, 11: -half, 13: -half, 14: quarter},
        1: {1: half, 4: -half, 7: -half, 11: half, 13: quarter, 14: -quarter},
        2: {2: half, 5: -half, 9: -half, 12: half},
        3: {3: half, 7: -half, 10: -half, 11: quarter, 13: half, 14: -quarter},
        4: {4: half, 11: -half, 14: quarter},
        5: {5: 1 / sqrt(2), 12: -1 / sqrt(2)},
        6: {6: half},
        7: {7: half, 8: half, 11: -quarter, 13: -quarter, 14: quarter},
        8: {9: 1 / sqrt(2), 12: -1 / sqrt(2)},
        9: {10: half, 13: -half, 14: quarter},
        10: {7: Rational(1, 6), 8: -Rational(1, 6), 11: -quarter, 13: -quarter, 14: quarter},
        11: {11: quarter, 14: -quarter},
        12: {12: -half},
        13: {13: quarter, 14: -quarter},
        14: {14: quarter},
    }
    for row, values in terms.items():
        for column, value in values.items():
            expected[row, column] = value
    assert coordinate_map() == expected


def test_weighted_trace_is_exact() -> None:
    mapping = coordinate_map()
    weights = Matrix([[1, 2, 0, 2, 1, 0, 0, 1, 0, 1, 3, 2, 0, 2, 1]])
    # Every normalized density has trace one, so weighted trace recovers y[0].
    assert weights * mapping == Matrix([[1] + [0] * 14])


def test_one_orbital_map_is_the_textbook_occupation_split() -> None:
    # p0 = 1 - n + D/2, p_sigma = n/2 - D/2, p2 = D/2 with D = Gamma_iiii = 2 n_up n_down.
    half = Rational(1, 2)
    assert one_orbital_map() == Matrix([[1, -1, half], [0, half, -half], [0, 0, half]])
    labels, basis = one_orbital_density_basis()
    assert [degeneracy for _, degeneracy in labels] == [density.trace() for density in basis]
    assert [degeneracy for _, degeneracy in labels] == [1, 2, 1]


def test_cpp_table_is_generated_from_the_catalogue() -> None:
    assert CPP_PATH.read_bytes() == render()

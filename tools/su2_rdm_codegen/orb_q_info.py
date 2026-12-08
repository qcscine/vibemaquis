"""Exact two-orbital invariant catalogue derived from project Fock action."""

from __future__ import annotations

from itertools import product

from sympy import Matrix, SparseMatrix, sqrt

from .fock4 import spin_traced_rdm_matrix


def _vector(bit: int, size: int = 16) -> SparseMatrix:
    return SparseMatrix(size, 1, {(bit, 0): 1})


def one_orbital_density_basis():
    """Return the three SU(2)-invariant one-orbital densities and their degeneracies.

    Each density is the sum over magnetic components of one multiplet projector in the
    Fock basis |0>, |alpha>, |beta>, |alpha beta>, so a density coordinate is the
    probability of one magnetic component.
    """
    sectors = (("n0s0", 1, (0,)), ("n1s12", 2, (1, 2)), ("n2s0", 1, (3,)))
    matrices = []
    for _name, degeneracy, bits in sectors:
        if len(bits) != degeneracy:
            raise AssertionError("one-orbital sector degeneracy differs from its components")
        matrix = SparseMatrix.zeros(4, 4)
        for bit in bits:
            matrix += _vector(bit, 4) * _vector(bit, 4).T
        matrices.append(matrix)
    return tuple((name, degeneracy) for name, degeneracy, _ in sectors), tuple(matrices)


ONE_ORBITAL_PROBES = ((0, (), ()), (1, (0,), (0,)), (2, (0, 0), (0, 0)))


def one_orbital_map() -> Matrix:
    """Return exact p = one_orbital_map() * (1, n_i, Gamma_iiii) for the one-orbital probes."""
    _, basis = one_orbital_density_basis()
    rows = [
        Matrix(
            [
                [
                    (
                        density
                        * (
                            SparseMatrix.eye(4)
                            if rank == 0
                            else spin_traced_rdm_matrix(1, creators, annihilators)
                        )
                    ).trace()
                    for density in basis
                ]
            ]
        )
        for rank, creators, annihilators in ONE_ORBITAL_PROBES
    ]
    matrix = Matrix.vstack(*rows)
    if matrix.rank() != 3:
        raise RuntimeError("one-orbital probes do not determine the multiplet probabilities")
    return matrix.inv()


def invariant_density_basis():
    """Return the 15 real-symmetric SU(2)-invariant density-coordinate matrices."""
    v = _vector
    sectors = [
        ("n0s0", 1, [[v(0)]]),
        ("n1s12", 2, [[v(1), v(2)], [v(4), v(8)]]),
        ("n2s0", 1, [[v(3)], [(v(9) - v(6)) / sqrt(2)], [v(12)]]),
        ("n2s1", 3, [[v(5), (v(9) + v(6)) / sqrt(2), v(10)]]),
        ("n3s12", 2, [[v(7), v(11)], [v(13), v(14)]]),
        ("n4s0", 1, [[v(15)]]),
    ]
    matrices, labels = [], []
    for name, degeneracy, multiplicities in sectors:
        for row in range(len(multiplicities)):
            for column in range(row, len(multiplicities)):
                matrix = SparseMatrix.zeros(16, 16)
                for magnetic in range(degeneracy):
                    lhs, rhs = multiplicities[row][magnetic], multiplicities[column][magnetic]
                    matrix += lhs * rhs.T
                    if row != column:
                        matrix += rhs * lhs.T
                matrices.append(matrix)
                labels.append((name, row, column, degeneracy))
    assert len(matrices) == 15
    return tuple(labels), tuple(matrices)


def selected_probes():
    """Return constant plus the deterministic rank-1..4 role probes."""
    probes = [(0, (), ())]
    for rank in range(1, 5):
        for creators in product(range(2), repeat=rank):
            for annihilators in product(range(2), repeat=rank):
                operator = spin_traced_rdm_matrix(2, creators, annihilators)
                if operator == SparseMatrix.zeros(16, 16):
                    continue
                _labels, basis = invariant_density_basis()
                row = Matrix([[((density * operator).trace()) for density in basis]])
                prior = [probe_matrix(p) for p in probes]
                prior_rows = [
                    Matrix([[((density * item).trace()) for density in basis]]) for item in prior
                ]
                old = Matrix.vstack(*prior_rows).rank()
                new = Matrix.vstack(*prior_rows, row).rank()
                if new > old:
                    probes.append((rank, creators, annihilators))
                    if len(probes) == 15:
                        return tuple(probes)
    raise RuntimeError("rank-0..4 probes do not span the invariant density algebra")


def probe_matrix(probe):
    rank, creators, annihilators = probe
    return SparseMatrix.eye(16) if rank == 0 else spin_traced_rdm_matrix(2, creators, annihilators)


def coordinate_map() -> Matrix:
    """Return exact a = coordinate_map() * y for the selected probes."""
    _, basis = invariant_density_basis()
    rows = [
        Matrix([[((density * probe_matrix(probe)).trace()) for density in basis]])
        for probe in selected_probes()
    ]
    matrix = Matrix.vstack(*rows)
    if matrix.rank() != 15:
        raise RuntimeError("orbital-information catalogue is rank deficient")
    return matrix.inv()

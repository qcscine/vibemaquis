"""Bounded rank-1–4 spin traces and exact fermionic test corpus."""

from __future__ import annotations

from itertools import product

from sympy import Matrix, Integer, simplify

from .fock4 import spin_traced_rdm_matrix
from .trees import (
    basis_matrix,
    canonical_scalar_states,
    component_assignments,
    left_associated,
)


def rdm_variances(rank: int) -> tuple[int, ...]:
    if not 1 <= rank <= 4:
        raise ValueError("rank must be one through four")
    return (1,) * rank + (-1,) * rank


def explicit_spin_trace(rank: int) -> Matrix:
    """Raw α/β coefficient vector for C1…Cn Dn…D1 spin pairing."""
    if not 1 <= rank <= 4:
        raise ValueError("rank must be one through four")
    values = []
    for components in component_assignments(2 * rank):
        valid = all(components[i] == components[2 * rank - 1 - i] for i in range(rank))
        values.append(Integer(1 if valid else 0))
    return Matrix(values)


def channel_coefficients(rank: int) -> Matrix:
    basis = basis_matrix(left_associated(2 * rank), rdm_variances(rank))
    return simplify(basis.T * explicit_spin_trace(rank))


def reconstructed_spin_trace(rank: int) -> Matrix:
    basis = basis_matrix(left_associated(2 * rank), rdm_variances(rank))
    return simplify(basis * channel_coefficients(rank))


def restricted_growth_strings(length: int):
    """Yield set partitions in canonical restricted-growth-string order."""
    if length < 1:
        return
    value = [0] * length

    def visit(position: int, maximum: int):
        if position == length:
            yield tuple(value)
            return
        for item in range(maximum + 2):
            value[position] = item
            yield from visit(position + 1, max(maximum, item))

    yield from visit(1, 0)


def actions_from_partition(partition: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    rank = len(partition) // 2
    if len(partition) != 2 * rank or not 1 <= rank <= 4:
        raise ValueError("partition must describe 2n leaves for n=1..4")
    creators = partition[:rank]
    written_annihilators = partition[rank:]
    # Written leaves are dual_annihilation(qn)…(q1); API endpoint order is q1…qn.
    return creators, tuple(reversed(written_annihilators))


def partition_operator(partition: tuple[int, ...]):
    creators, annihilators = actions_from_partition(partition)
    norbitals = max(partition) + 1
    return spin_traced_rdm_matrix(norbitals, creators, annihilators)


def known_three_site_witness() -> tuple[int, int, int]:
    matrix = spin_traced_rdm_matrix(3, (0, 1), (1, 2))
    return 5, 20, int(matrix[5, 20])


def scalar_dimensions() -> dict[int, int]:
    return {rank: len(canonical_scalar_states(2 * rank)) for rank in range(1, 5)}

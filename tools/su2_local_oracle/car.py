"""Exact integer-bitstring CAR primitives for the research-only SU(2) oracle."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, TypeAlias

Kind: TypeAlias = Literal["create", "annihilate"]
Action: TypeAlias = tuple[Kind, int]
SparseMatrix: TypeAlias = dict[tuple[int, int], int]


_SPINS = ("alpha", "beta")


def mode_order(norbitals: int) -> tuple[tuple[int, str], ...]:
    """Return the frozen orbital-major, alpha-then-beta spin-orbital order."""
    if norbitals < 0:
        raise ValueError("norbitals must be non-negative")
    return tuple((orbital, spin) for orbital in range(norbitals) for spin in _SPINS)


def mode_index(orbital: int, spin: Literal["alpha", "beta"]) -> int:
    """Return the canonical integer bit position for one spin orbital."""
    if orbital < 0:
        raise ValueError("orbital must be non-negative")
    try:
        spin_offset = _SPINS.index(spin)
    except ValueError as error:
        raise ValueError("spin must be alpha or beta") from error
    return 2 * orbital + spin_offset


def fermion_parity(bits: int) -> int:
    """Return the eigenvalue of (−1)^N for an integer occupation bitstring."""
    if bits < 0:
        raise ValueError("bits must be non-negative")
    return -1 if bits.bit_count() & 1 else 1


def apply_ladder(bits: int, mode: int, create: bool) -> tuple[int, int] | None:
    """Apply one CAR ladder operator using lower-mode occupation parity."""
    if bits < 0 or mode < 0:
        raise ValueError("bits and mode must be non-negative")
    occupied = (bits >> mode) & 1
    if occupied == int(create):
        return None
    sign = -1 if (bits & ((1 << mode) - 1)).bit_count() & 1 else 1
    target = bits | (1 << mode) if create else bits & ~(1 << mode)
    return target, sign


def create(bits: int, mode: int) -> tuple[int, int] | None:
    """Apply a creation operator."""
    return apply_ladder(bits, mode, True)


def annihilate(bits: int, mode: int) -> tuple[int, int] | None:
    """Apply an annihilation operator."""
    return apply_ladder(bits, mode, False)


def apply_word(bits: int, written_actions: Iterable[Action]) -> tuple[int, int] | None:
    """Apply a written left-to-right operator word right-to-left to a ket."""
    coefficient = 1
    current = bits
    for kind, mode in reversed(tuple(written_actions)):
        if kind not in ("create", "annihilate"):
            raise ValueError("action kind must be create or annihilate")
        result = apply_ladder(current, mode, kind == "create")
        if result is None:
            return None
        current, sign = result
        coefficient *= sign
    return current, coefficient


def word_adjoint(written_actions: Iterable[Action]) -> tuple[Action, ...]:
    """Return the written word for the dense Hermitian adjoint."""
    actions = tuple(written_actions)
    result: list[Action] = []
    for kind, mode in reversed(actions):
        if kind == "create":
            result.append(("annihilate", mode))
        elif kind == "annihilate":
            result.append(("create", mode))
        else:
            raise ValueError("action kind must be create or annihilate")
    return tuple(result)


def sparse_matrix(nmodes: int, terms: Iterable[tuple[int, Iterable[Action]]]) -> SparseMatrix:
    """Build an exact target-row/source-column sparse matrix from integer words."""
    if not 0 <= nmodes <= 16:
        raise ValueError("nmodes must be between zero and sixteen")
    entries: SparseMatrix = {}
    for coefficient, actions in terms:
        actions = tuple(actions)
        for _, mode in actions:
            if not 0 <= mode < nmodes:
                raise ValueError("action mode must satisfy 0 <= mode < nmodes")
        for source in range(1 << nmodes):
            result = apply_word(source, actions)
            if result is None:
                continue
            target, sign = result
            key = (target, source)
            value = entries.get(key, 0) + coefficient * sign
            if value:
                entries[key] = value
            else:
                entries.pop(key, None)
    return entries


def sparse_word_matrix(nmodes: int, written_actions: Iterable[Action]) -> SparseMatrix:
    """Build the exact sparse matrix for one unit-coefficient written word."""
    return sparse_matrix(nmodes, ((1, tuple(written_actions)),))


def sparse_adjoint(matrix: SparseMatrix) -> SparseMatrix:
    """Return the exact transpose adjoint of a real integer sparse matrix."""
    return {(source, target): value for (target, source), value in matrix.items()}

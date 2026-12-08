"""Exact bounded reduction of same-site fermion words into local SU(2) families."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from sympy import Matrix, SparseMatrix, Integer, linsolve, simplify

from .conventions import cg
from .fock4 import local_ladders, local_tensor_families
from .trees import canonical_scalar_states


@dataclass(frozen=True)
class LocalReductionKey:
    actions: tuple[int, ...]  # +1 create, -1 covariant destroy
    incoming_two_spin: int
    path: tuple[int, ...]  # outgoing prefix spin after each local leaf
    source_parity: bool = False


@dataclass(frozen=True)
class LocalReductionTerm:
    family: str
    two_rank: int
    coefficient: object


def _prefix(path: tuple[int, ...], count: int) -> int:
    if count == 0:
        return 0
    if count == 1:
        return 1
    return path[count - 2]


def required_reduction_keys() -> tuple[LocalReductionKey, ...]:
    """All local paths reachable by canonical ranks one through four.

    Stable site ordering preserves the written C...CD...D order within a site,
    so every nonzero local word has at most two creators followed by at most
    two destroyers.
    """
    keys = set()
    for rank in range(1, 5):
        leaf_count = 2 * rank
        for state in canonical_scalar_states(leaf_count):
            path = state.semantic()
            for begin in range(leaf_count):
                for end in range(begin + 1, min(leaf_count, begin + 4) + 1):
                    incoming = _prefix(path, begin)
                    outputs = tuple(_prefix(path, pos + 1) for pos in range(begin, end))
                    length = end - begin
                    for creators in range(3):
                        destroyers = length - creators
                        if 0 <= destroyers <= 2:
                            actions = (1,) * creators + (-1,) * destroyers
                            keys.add(LocalReductionKey(actions, incoming, outputs, False))
                            keys.add(LocalReductionKey(actions, incoming, outputs, True))
    return tuple(
        sorted(
            keys,
            key=lambda key: (
                len(key.actions),
                key.actions,
                key.incoming_two_spin,
                key.path,
                key.source_parity,
            ),
        )
    )


@lru_cache(maxsize=1)
def _families():
    return local_tensor_families()


@lru_cache(maxsize=1)
def _ladders():
    return local_ladders()


def _leaf_components(action: int):
    name = "create" if action == 1 else "destroy_dual"
    return _families()[name]["components"]


def _kernel(key: LocalReductionKey):
    """Return matrices indexed by (two_m_out,two_m_in)."""
    incoming = key.incoming_two_spin
    outgoing = key.path[-1]
    result = {}
    for m_in in range(-incoming, incoming + 1, 2):
        for qs in product((-1, 1), repeat=len(key.actions)):
            previous_spin = incoming
            previous_m = m_in
            coefficient = Integer(1)
            matrix = SparseMatrix.eye(4)
            for action, q, target_spin in zip(key.actions, qs, key.path, strict=True):
                target_m = previous_m + q
                coefficient *= cg(previous_spin, previous_m, 1, q, target_spin, target_m)
                if coefficient == 0:
                    break
                matrix = matrix * _leaf_components(action)[q]
                previous_spin = target_spin
                previous_m = target_m
            if coefficient == 0 or abs(previous_m) > outgoing:
                continue
            slot = (previous_m, m_in)
            result[slot] = result.get(slot, SparseMatrix.zeros(4, 4)) + coefficient * matrix
    parity = _ladders()["parity"]
    return {
        slot: (matrix * parity if key.source_parity else matrix).applyfunc(simplify)
        for slot, matrix in result.items()
    }


def _particle_delta(name: str, family) -> int | None:
    blocks = family["blocks"]
    values = {block["particle_delta"] for block in blocks}
    return next(iter(values)) if len(values) == 1 else None


def reduce_local_key(key: LocalReductionKey) -> tuple[LocalReductionTerm, ...]:
    """Decompose one exact local kernel into deterministic irreducible families."""
    target = _kernel(key)
    outgoing = key.path[-1]
    particle_delta = sum(key.actions)
    families = _families()
    candidates = []
    columns = []
    rhs = []
    slots = [
        (m_out, m_in, row, col)
        for m_in in range(-key.incoming_two_spin, key.incoming_two_spin + 1, 2)
        for m_out in range(-outgoing, outgoing + 1, 2)
        for row in range(4)
        for col in range(4)
    ]
    for name, family in sorted(families.items()):
        two_rank = family["two_rank"]
        if _particle_delta(name, family) != particle_delta:
            continue
        if (
            not abs(key.incoming_two_spin - two_rank)
            <= outgoing
            <= key.incoming_two_spin + two_rank
        ):
            continue
        column = []
        for m_out, m_in, row, col in slots:
            q = m_out - m_in
            component = family["components"].get(q)
            value = (
                Integer(0)
                if component is None
                else (
                    cg(key.incoming_two_spin, m_in, two_rank, q, outgoing, m_out)
                    * component[row, col]
                )
            )
            column.append(simplify(value))
        if any(value != 0 for value in column):
            candidates.append((name, two_rank))
            columns.append(column)
    for m_out, m_in, row, col in slots:
        rhs.append(target.get((m_out, m_in), SparseMatrix.zeros(4, 4))[row, col])
    if not columns:
        if any(value != 0 for value in rhs):
            raise ValueError(f"no local family spans {key}")
        return ()
    matrix = Matrix.hstack(*(Matrix(column) for column in columns))
    solution_set = linsolve((matrix, Matrix(rhs)))
    solutions = list(solution_set)
    if not solutions:
        raise ValueError(f"local family span is incomplete for {key}")
    solution = list(solutions[0])
    free = sorted(set().union(*(value.free_symbols for value in solution)), key=str)
    solution = [simplify(value.subs({symbol: 0 for symbol in free})) for value in solution]
    if matrix * Matrix(solution) != Matrix(rhs):
        raise ValueError(f"local reduction does not reconstruct {key}")
    return tuple(
        LocalReductionTerm(name, rank, coefficient)
        for (name, rank), coefficient in zip(candidates, solution, strict=True)
        if coefficient != 0
    )


def all_local_reductions():
    return tuple((key, reduce_local_key(key)) for key in required_reduction_keys())

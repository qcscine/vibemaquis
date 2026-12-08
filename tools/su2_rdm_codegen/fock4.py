"""Project-owned exact fermion action; deliberately independent of SymPy CAR."""

from __future__ import annotations

from itertools import product
from typing import Iterable, Literal

from sympy import Matrix, SparseMatrix, Integer

Action = tuple[Literal["create", "annihilate"], int]


def apply_ladder(bits: int, mode: int, create: bool) -> tuple[int, int] | None:
    """Apply one ladder operator using site-major lower-mode parity."""
    if bits < 0 or mode < 0:
        raise ValueError("bits and mode must be non-negative")
    occupied = (bits >> mode) & 1
    if occupied == int(create):
        return None
    sign = -1 if (bits & ((1 << mode) - 1)).bit_count() & 1 else 1
    target = bits | (1 << mode) if create else bits & ~(1 << mode)
    return target, sign


def apply_word(bits: int, written_actions: Iterable[Action]) -> tuple[int, int] | None:
    """Apply a written left-to-right word to a ket, hence actions right-to-left."""
    coefficient = 1
    current = bits
    for kind, mode in reversed(tuple(written_actions)):
        result = apply_ladder(current, mode, kind == "create")
        if result is None:
            return None
        current, sign = result
        coefficient *= sign
    return current, coefficient


def operator_sparse(nmodes: int, words: Iterable[tuple[int, Iterable[Action]]]) -> SparseMatrix:
    """Return target-row/source-column exact matrix for a sum of integer words."""
    if not 0 <= nmodes <= 16:
        raise ValueError("bounded oracle supports zero through sixteen modes")
    dimension = 1 << nmodes
    entries: dict[tuple[int, int], Integer] = {}
    for coefficient, actions in words:
        actions = tuple(actions)
        for source in range(dimension):
            result = apply_word(source, actions)
            if result is None:
                continue
            target, sign = result
            key = (target, source)
            entries[key] = entries.get(key, Integer(0)) + Integer(coefficient * sign)
    return SparseMatrix(dimension, dimension, entries)


def local_ladders() -> dict[str, SparseMatrix]:
    """Exact spatial-orbital matrices in |0>,|alpha>,|beta>,|alpha beta>."""
    result = {
        "create_alpha": operator_sparse(2, [(1, [("create", 0)])]),
        "annihilate_alpha": operator_sparse(2, [(1, [("annihilate", 0)])]),
        "create_beta": operator_sparse(2, [(1, [("create", 1)])]),
        "annihilate_beta": operator_sparse(2, [(1, [("annihilate", 1)])]),
    }
    identity = SparseMatrix.eye(4)
    number_alpha = result["create_alpha"] * result["annihilate_alpha"]
    number_beta = result["create_beta"] * result["annihilate_beta"]
    number = number_alpha + number_beta
    double_occupancy = number_alpha * number_beta
    parity = SparseMatrix.diag(1, -1, -1, 1)
    result.update(
        identity=identity,
        parity=parity,
        number_alpha=number_alpha,
        number_beta=number_beta,
        number=number,
        double_occupancy=double_occupancy,
        empty_to_double=result["create_alpha"] * result["create_beta"],
        double_to_empty=result["annihilate_beta"] * result["annihilate_alpha"],
    )
    return result


def spin_traced_rdm_matrix(
    norbitals: int, creators: tuple[int, ...], annihilators: tuple[int, ...]
) -> SparseMatrix:
    """Exact Γ⁽n⁾ with written creation(p1)…creation(pn)dual_annihilation(qn)…(q1)."""
    rank = len(creators)
    if rank != len(annihilators) or not 1 <= rank <= 4:
        raise ValueError("rank must be one through four with paired endpoints")
    if any(not 0 <= x < norbitals for x in creators + annihilators):
        raise ValueError("orbital out of range")
    words = []
    for spins in product((0, 1), repeat=rank):
        actions: list[Action] = [
            ("create", 2 * orbital + spin) for orbital, spin in zip(creators, spins, strict=True)
        ]
        actions.extend(
            ("annihilate", 2 * annihilators[i] + spins[i]) for i in reversed(range(rank))
        )
        words.append((1, actions))
    return operator_sparse(2 * norbitals, words)


def local_tensor_families():
    """Finite irreducible local algebra derived only from explicit Fock matrices."""
    from sympy import simplify
    from .conventions import cg, project_local_rmes

    local = local_ladders()
    create = {1: local["create_alpha"], -1: local["create_beta"]}
    # Covariant annihilation components: dual_annihilation[m] = phase(m) annihilation[-m].
    destroy = {1: local["annihilate_beta"], -1: -local["annihilate_alpha"]}

    def coupled(lhs, lhs_rank, rhs, rhs_rank, target_rank):
        components = {}
        for target_q in range(-target_rank, target_rank + 1, 2):
            value = SparseMatrix.zeros(4, 4)
            for lhs_q, lhs_matrix in lhs.items():
                for rhs_q, rhs_matrix in rhs.items():
                    value += (
                        cg(lhs_rank, lhs_q, rhs_rank, rhs_q, target_rank, target_q)
                        * lhs_matrix
                        * rhs_matrix
                    )
            components[target_q] = value.applyfunc(simplify)
        return components

    scalar = lambda matrix: {0: matrix}
    families = {
        "identity": (0, scalar(local["identity"])),
        "parity": (0, scalar(local["parity"])),
        "number": (0, scalar(local["number"])),
        "double_occupancy": (0, scalar(local["double_occupancy"])),
        "empty_to_double": (0, scalar(local["empty_to_double"])),
        "double_to_empty": (0, scalar(local["double_to_empty"])),
        "create": (1, create),
        "destroy_dual": (1, destroy),
        "create_source_parity": (1, {q: m * local["parity"] for q, m in create.items()}),
        "destroy_source_parity": (1, {q: m * local["parity"] for q, m in destroy.items()}),
        "particle_hole_scalar": (0, coupled(create, 1, destroy, 1, 0)),
        "particle_hole_vector": (2, coupled(create, 1, destroy, 1, 2)),
        "pair_create_scalar": (0, coupled(create, 1, create, 1, 0)),
        "pair_destroy_scalar": (0, coupled(destroy, 1, destroy, 1, 0)),
    }
    return {
        name: {
            "two_rank": rank,
            "components": components,
            "blocks": project_local_rmes(components, rank),
        }
        for name, (rank, components) in families.items()
    }


def matrix_entries(matrix: Matrix) -> list[list[str]]:
    return [[str(matrix[row, col]) for col in range(matrix.cols)] for row in range(matrix.rows)]

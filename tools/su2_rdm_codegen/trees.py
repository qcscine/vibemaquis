"""Exact bounded SU(2) fusion trees defined by magnetic-component overlap."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import TypeAlias

from sympy import Matrix, Integer, simplify

from .conventions import cg, dual_component, fuse, six_j

Shape: TypeAlias = int | tuple["Shape", "Shape"]
Path: TypeAlias = tuple[int, ...]


@dataclass(frozen=True)
class FusionState:
    root_two_spin: int
    labels: tuple[tuple[Path, int], ...]

    def spin_at(self, path: Path) -> int:
        return dict(self.labels)[path]

    def semantic(self) -> tuple[int, ...]:
        # Canonical left-associated trees become inner-vertex-to-root Dyck paths.
        return tuple(
            value for path, value in sorted(self.labels, key=lambda item: (-len(item[0]), item[0]))
        )


def left_associated(leaves: int) -> Shape:
    if leaves < 1:
        raise ValueError("a tree requires at least one leaf")
    shape: Shape = 0
    for leaf in range(1, leaves):
        shape = (shape, leaf)
    return shape


def balanced(leaves: tuple[int, ...]) -> Shape:
    if len(leaves) == 1:
        return leaves[0]
    split = len(leaves) // 2
    return (balanced(leaves[:split]), balanced(leaves[split:]))


def leaves(shape: Shape) -> tuple[int, ...]:
    if isinstance(shape, int):
        return (shape,)
    return leaves(shape[0]) + leaves(shape[1])


def _states(shape: Shape, path: Path = ()) -> tuple[FusionState, ...]:
    if isinstance(shape, int):
        return (FusionState(1, ()),)
    values = []
    for lhs in _states(shape[0], path + (0,)):
        for rhs in _states(shape[1], path + (1,)):
            for root in fuse(lhs.root_two_spin, rhs.root_two_spin):
                labels = lhs.labels + rhs.labels + ((path, root),)
                values.append(FusionState(root, tuple(sorted(labels))))
    return tuple(values)


@lru_cache(maxsize=None)
def states_with_root(shape: Shape, root_two_spin: int) -> tuple[FusionState, ...]:
    values = [state for state in _states(shape) if state.root_two_spin == root_two_spin]
    return tuple(sorted(values, key=FusionState.semantic))


def scalar_states(shape: Shape) -> tuple[FusionState, ...]:
    return states_with_root(shape, 0)


def canonical_scalar_states(leaf_count: int) -> tuple[FusionState, ...]:
    if leaf_count not in (2, 4, 6, 8):
        raise ValueError("bounded scalar trees require 2,4,6,8 leaves")
    return scalar_states(left_associated(leaf_count))


@lru_cache(maxsize=None)
def component_assignments(count: int):
    return tuple(product((-1, 1), repeat=count))


def _tensor_amplitude(
    shape: Shape, state: FusionState, effective_components: tuple[int, ...], path: Path = ()
):
    if isinstance(shape, int):
        return Integer(1), 1, effective_components[shape]
    left_amp, left_j, left_m = _tensor_amplitude(shape[0], state, effective_components, path + (0,))
    right_amp, right_j, right_m = _tensor_amplitude(
        shape[1], state, effective_components, path + (1,)
    )
    root_j = state.spin_at(path)
    root_m = left_m + right_m
    return (
        simplify(left_amp * right_amp * cg(left_j, left_m, right_j, right_m, root_j, root_m)),
        root_j,
        root_m,
    )


@lru_cache(maxsize=None)
def state_vector(
    shape: Shape, state: FusionState, variances: tuple[int, ...], root_two_m: int = 0
) -> Matrix:
    """Normalized coupled vector in raw α/β component coordinates.

    Variance +1 is a creation spinor. Variance -1 is an annihilator dual.
    """
    count = len(leaves(shape))
    if len(variances) != count or sorted(leaves(shape)) != list(range(count)):
        raise ValueError("shape leaves and variances must cover 0..N-1")
    values = []
    for raw in component_assignments(count):
        effective = list(raw)
        phase = 1
        for index, variance in enumerate(variances):
            if variance == -1:
                effective[index], p = dual_component(raw[index])
                phase *= p
            elif variance != 1:
                raise ValueError("variance must be +1 or -1")
        amplitude, root_j, root_m = _tensor_amplitude(shape, state, tuple(effective))
        values.append(simplify(phase * amplitude if root_m == root_two_m else 0))
    return Matrix(values)


@lru_cache(maxsize=None)
def basis_matrix(shape: Shape, variances: tuple[int, ...], root_two_spin: int = 0) -> Matrix:
    states = states_with_root(shape, root_two_spin)
    return Matrix.hstack(
        *(state_vector(shape, state, variances, root_two_spin) for state in states)
    )


def overlap(
    source_shape: Shape, target_shape: Shape, variances: tuple[int, ...], root_two_spin: int = 0
) -> Matrix:
    source = basis_matrix(source_shape, variances, root_two_spin)
    target = basis_matrix(target_shape, variances, root_two_spin)
    return target.T * source


def permute_vector(
    vector: Matrix, permutation: tuple[int, ...], fermion_grade: int | tuple[int, ...] = 1
) -> Matrix:
    """Reorder leaves as new[i]=old[permutation[i]], including Koszul parity."""
    count = len(permutation)
    if sorted(permutation) != list(range(count)) or vector.rows != 1 << count:
        raise ValueError("invalid component permutation")
    if isinstance(fermion_grade, int):
        grades = (fermion_grade,) * count
    else:
        grades = fermion_grade
    if len(grades) != count or any(grade not in (0, 1) for grade in grades):
        raise ValueError("fermion grades must be zero or one for every leaf")
    odd_crossings = sum(
        permutation[i] > permutation[j] and grades[permutation[i]] and grades[permutation[j]]
        for i in range(count)
        for j in range(i + 1, count)
    )
    sign = -1 if odd_crossings & 1 else 1
    output = [Integer(0)] * vector.rows
    assignments = component_assignments(count)
    index_of = {value: index for index, value in enumerate(assignments)}
    for target_index, target_components in enumerate(assignments):
        source_components = [0] * count
        for new_position, old_position in enumerate(permutation):
            source_components[old_position] = target_components[new_position]
        output[target_index] = sign * vector[index_of[tuple(source_components)]]
    return Matrix(output)


def permutation_transform(
    source_shape: Shape,
    target_shape: Shape,
    source_variances: tuple[int, ...],
    permutation: tuple[int, ...],
    root_two_spin: int = 0,
) -> Matrix:
    target_variances = tuple(source_variances[i] for i in permutation)
    source_basis = basis_matrix(source_shape, source_variances, root_two_spin)
    permuted = Matrix.hstack(
        *(
            permute_vector(source_basis[:, column], permutation)
            for column in range(source_basis.cols)
        )
    )
    return simplify(basis_matrix(target_shape, target_variances, root_two_spin).T * permuted)


def adjacent_swap_transform(
    shape: Shape, variances: tuple[int, ...], position: int, root_two_spin: int = 0
) -> Matrix:
    permutation = list(range(len(variances)))
    permutation[position], permutation[position + 1] = (
        permutation[position + 1],
        permutation[position],
    )
    return permutation_transform(shape, shape, variances, tuple(permutation), root_two_spin)


def f_move_closed_6j(a: int, b: int, c: int, total: int, e: int, f: int):
    """One Condon–Shortley F convention, cross-checked against overlap fixtures."""
    exponent_twice = a + b + c + total
    if exponent_twice % 2:
        raise ValueError("nonintegral F phase")
    phase = -1 if (exponent_twice // 2) & 1 else 1
    from sympy import sqrt

    return simplify(phase * sqrt((e + 1) * (f + 1)) * six_j(a, b, e, c, total, f))


def shape_text(shape: Shape) -> str:
    if isinstance(shape, int):
        return str(shape)
    return f"({shape_text(shape[0])},{shape_text(shape[1])})"

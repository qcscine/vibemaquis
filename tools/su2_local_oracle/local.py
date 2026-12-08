"""Exact Q1 local SU(2) tensor algebra, kept out of production code.

Labels and words are deliberately ordered: components retain the displayed
left-to-right word and kets see its rightmost action first.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

from sympy import Integer, simplify

from tools.su2_canonical_codegen.project import component_assignments, fusion_paths, state_vector
from tools.su2_rdm_codegen.conventions import (
    cg,
    fuse,
    reconstruct_component,
    reduced_matrix_element,
)

from .car import Action, SparseMatrix, apply_word, mode_index, word_adjoint

Orientation = Literal["forward", "adjoint", "reflected"]
ThreeBodyFamily = Literal["three_create", "three_destroy"]
Term = tuple[object, tuple[Action, ...]]
_FACTOR_ADJOINT = {"creation": "dual_annihilation", "dual_annihilation": "creation"}


@dataclass(frozen=True)
class Tensor:
    """Frozen operator metadata and its exact magnetic raw-word expansion."""

    family: str
    two_rank: int
    particle_delta: int
    labels: tuple[int, ...]
    orientation: Orientation
    intermediate_two_rank: int | None
    written_order: tuple[str, ...]
    coupling_tree: str
    components: dict[int, tuple[Term, ...]]


def _compact(terms: list[Term]) -> tuple[Term, ...]:
    combined: dict[tuple[Action, ...], object] = {}
    for coefficient, word in terms:
        combined[word] = simplify(combined.get(word, Integer(0)) + coefficient)
    return tuple((coefficient, word) for word, coefficient in combined.items() if coefficient != 0)


def _tensor(
    family: str,
    two_rank: int,
    particle_delta: int,
    labels: tuple[int, ...],
    orientation: Orientation,
    intermediate_two_rank: int | None,
    written_order: tuple[str, ...],
    coupling_tree: str,
    components: dict[int, tuple[Term, ...]],
) -> Tensor:
    return Tensor(
        family,
        two_rank,
        particle_delta,
        labels,
        orientation,
        intermediate_two_rank,
        written_order,
        coupling_tree,
        {component: _compact(list(terms)) for component, terms in components.items()},
    )


def creation(orbital: int) -> Tensor:
    """Creation spinor a†_p, with +1=alpha and -1=beta in doubled magnetic notation."""
    return _tensor(
        "creation",
        1,
        1,
        (orbital,),
        "forward",
        None,
        ("creation",),
        "leaf(creation)",
        {
            1: ((Integer(1), (("create", mode_index(orbital, "alpha")),)),),
            -1: ((Integer(1), (("create", mode_index(orbital, "beta")),)),),
        },
    )


def dual_annihilation(orbital: int) -> Tensor:
    """Dual annihilation spinor, with +1=a_beta and -1=-a_alpha (the frozen covariant dual)."""
    return _tensor(
        "dual_annihilation",
        1,
        -1,
        (orbital,),
        "forward",
        None,
        ("dual_annihilation",),
        "leaf(dual_annihilation)",
        {
            1: ((Integer(1), (("annihilate", mode_index(orbital, "beta")),)),),
            -1: ((Integer(-1), (("annihilate", mode_index(orbital, "alpha")),)),),
        },
    )


def couple(
    lhs: Tensor,
    rhs: Tensor,
    target_two_rank: int,
    *,
    family: str,
    labels: tuple[int, ...],
    particle_delta: int,
    orientation: Orientation = "forward",
    intermediate_two_rank: int | None = None,
    coupling_tree: str | None = None,
) -> Tensor:
    """Couple ordered component expansions using the project CG convention."""
    if target_two_rank not in fuse(lhs.two_rank, rhs.two_rank):
        raise ValueError("target rank violates the SU(2) triangle")
    components: dict[int, tuple[Term, ...]] = {}
    for target_m in range(-target_two_rank, target_two_rank + 1, 2):
        terms: list[Term] = []
        for lhs_m, lhs_terms in lhs.components.items():
            for rhs_m, rhs_terms in rhs.components.items():
                coefficient = cg(
                    lhs.two_rank, lhs_m, rhs.two_rank, rhs_m, target_two_rank, target_m
                )
                if coefficient == 0:
                    continue
                terms.extend(
                    (simplify(coefficient * left * right), left_word + right_word)
                    for left, left_word in lhs_terms
                    for right, right_word in rhs_terms
                )
        components[target_m] = _compact(terms)
    return _tensor(
        family,
        target_two_rank,
        particle_delta,
        labels,
        orientation,
        intermediate_two_rank,
        lhs.written_order + rhs.written_order,
        coupling_tree or f"[{lhs.coupling_tree}×{rhs.coupling_tree}]^{target_two_rank}/2",
        components,
    )


def pair_create(p: int, q: int, two_j: int) -> Tensor:
    return couple(
        creation(p),
        creation(q),
        two_j,
        family="creation_pair",
        labels=(p, q),
        particle_delta=2,
        orientation="forward",
        intermediate_two_rank=two_j,
        coupling_tree=f"[creation({p})×creation({q})]^{two_j}/2",
    )


def pair_destroy(p: int, q: int, two_j: int) -> Tensor:
    return couple(
        dual_annihilation(p),
        dual_annihilation(q),
        two_j,
        family="annihilation_pair",
        labels=(p, q),
        particle_delta=-2,
        orientation="forward",
        intermediate_two_rank=two_j,
        coupling_tree=f"[dual_annihilation({p})×dual_annihilation({q})]^{two_j}/2",
    )


def particle_hole(p: int, q: int, two_j: int) -> Tensor:
    return couple(
        creation(p),
        dual_annihilation(q),
        two_j,
        family="neutral_pair",
        labels=(p, q),
        particle_delta=0,
        orientation="forward",
        intermediate_two_rank=two_j,
        coupling_tree=f"[creation({p})×dual_annihilation({q})]^{two_j}/2",
    )


def three_create(p: int, q: int, r: int, two_j: int) -> Tensor:
    """three_create(p,q;r)=[[creation_p×creation_q]^J×dual_annihilation_r]^1/2, retaining J."""
    pair = pair_create(p, q, two_j)
    return couple(
        pair,
        dual_annihilation(r),
        1,
        family="three_create",
        labels=(p, q, r),
        particle_delta=1,
        orientation="forward",
        intermediate_two_rank=two_j,
        coupling_tree=f"[[creation({p})×creation({q})]^{two_j}/2×dual_annihilation({r})]^1/2",
    )


def three_destroy(r: int, q: int, p: int, two_j: int) -> Tensor:
    """three_destroy(r;q,p)=[creation_r×[dual_annihilation_q×dual_annihilation_p]^J]^1/2.

    This is the adjoint-compatible order.
    """
    pair = pair_destroy(q, p, two_j)
    return couple(
        creation(r),
        pair,
        1,
        family="three_destroy",
        labels=(r, q, p),
        particle_delta=-1,
        orientation="forward",
        intermediate_two_rank=two_j,
        coupling_tree=(
            f"[creation({r})×[dual_annihilation({q})×dual_annihilation({p})]^{two_j}/2]^1/2"
        ),
    )


def covariant_adjoint(tensor: Tensor) -> Tensor:
    """Build the covariant counterpart from dense word adjoints and frozen phases."""
    counterparts = {
        "creation": ("dual_annihilation", tensor.labels),
        "dual_annihilation": ("creation", tensor.labels),
        "creation_pair": ("annihilation_pair", tensor.labels),
        "annihilation_pair": ("creation_pair", tensor.labels),
        "neutral_pair": ("neutral_pair", tuple(reversed(tensor.labels))),
        "three_create": ("three_destroy", tuple(reversed(tensor.labels))),
        "three_destroy": ("three_create", tuple(reversed(tensor.labels))),
    }
    try:
        family, labels = counterparts[tensor.family]
    except KeyError as error:
        raise ValueError("tensor family has no covariant adjoint") from error
    components: dict[int, tuple[Term, ...]] = {}
    for two_m, terms in tensor.components.items():
        if tensor.family in ("creation", "three_create"):
            phase = (-1) ** ((1 + two_m) // 2)
        elif tensor.family in ("dual_annihilation", "three_destroy"):
            phase = (-1) ** ((1 - two_m) // 2)
        elif tensor.family in ("creation_pair", "annihilation_pair"):
            phase = -((-1) ** ((tensor.two_rank - two_m) // 2))
        elif tensor.family == "neutral_pair":
            phase = (-Integer(1)) ** (two_m // 2)
        components[-two_m] = tuple(
            (simplify(phase * coefficient), word_adjoint(word)) for coefficient, word in terms
        )
    return _tensor(
        family,
        tensor.two_rank,
        -tensor.particle_delta,
        labels,
        "adjoint",
        tensor.intermediate_two_rank,
        tuple(_FACTOR_ADJOINT[factor] for factor in reversed(tensor.written_order)),
        f"covariant_adjoint({tensor.coupling_tree})",
        components,
    )


def reflected_three_create(p: int, q: int, r: int, two_j: int) -> Tensor:
    """Algebraic reflection of three_create: reverse factors and use the reversed tree."""
    pair = couple(
        dual_annihilation(r),
        creation(q),
        two_j,
        family="pair",
        labels=(r, q),
        particle_delta=0,
        intermediate_two_rank=two_j,
    )
    return couple(
        pair,
        creation(p),
        1,
        family="three_create",
        labels=(r, q, p),
        particle_delta=1,
        orientation="reflected",
        intermediate_two_rank=two_j,
        coupling_tree=f"[[dual_annihilation({r})×creation({q})]^{two_j}/2×creation({p})]^1/2",
    )


def reflected_three_destroy(r: int, q: int, p: int, two_j: int) -> Tensor:
    """Reflection of three_destroy: reverse creation×(dual×dual) into (dual×dual)×creation."""
    pair = couple(
        dual_annihilation(p),
        dual_annihilation(q),
        two_j,
        family="pair",
        labels=(p, q),
        particle_delta=-2,
        intermediate_two_rank=two_j,
    )
    return couple(
        pair,
        creation(r),
        1,
        family="three_destroy",
        labels=(p, q, r),
        particle_delta=-1,
        orientation="reflected",
        intermediate_two_rank=two_j,
        coupling_tree=(
            f"[[dual_annihilation({p})×dual_annihilation({q})]^{two_j}/2×creation({r})]^1/2"
        ),
    )


def component_matrices(tensor: Tensor, norbitals: int) -> dict[int, SparseMatrix]:
    """Build exact CAR matrices from the tensor's frozen raw words."""
    nmodes = 2 * norbitals
    if any(not 0 <= label < norbitals for label in tensor.labels):
        raise ValueError("tensor label is outside norbitals")
    result: dict[int, SparseMatrix] = {}
    for magnetic, terms in tensor.components.items():
        entries: dict[tuple[int, int], object] = {}
        for coefficient, word in terms:
            for source in range(1 << nmodes):
                applied = apply_word(source, word)
                if applied is None:
                    continue
                target, sign = applied
                key = (target, source)
                entries[key] = simplify(entries.get(key, Integer(0)) + coefficient * sign)
        result[magnetic] = {key: value for key, value in entries.items() if value != 0}
    return result


def sparse_adjoint(matrix: SparseMatrix) -> SparseMatrix:
    return {(source, target): simplify(value) for (target, source), value in matrix.items()}


def sparse_difference(lhs: SparseMatrix, rhs: SparseMatrix) -> SparseMatrix:
    keys = lhs.keys() | rhs.keys()
    return {
        key: value for key in keys if (value := simplify(lhs.get(key, 0) - rhs.get(key, 0))) != 0
    }


@dataclass(frozen=True, order=True)
class CoupledState:
    skeleton: tuple[int, ...]  # 0 empty, 1 singly occupied, 2 doubly occupied
    path: tuple[int, ...]
    two_spin: int
    two_m: int
    amplitudes: tuple[tuple[int, object], ...]


def coupled_fock_basis(norbitals: int) -> tuple[CoupledState, ...]:
    """All occupation skeletons and left-associated multiplets, with no multiplicity merge."""
    states: list[CoupledState] = []
    for skeleton in product((0, 1, 2), repeat=norbitals):
        singles = tuple(index for index, occupation in enumerate(skeleton) if occupation == 1)
        ranks = (1,) * len(singles)
        assignments = tuple(product((-1, 1), repeat=len(singles)))
        for path in fusion_paths(ranks):
            two_spin = path[-1] if path else 0
            vector = state_vector(ranks, path)
            for two_m in range(-two_spin, two_spin + 1, 2):
                entries: list[tuple[int, object]] = []
                for magnetic, coefficient in zip(assignments, vector, strict=True):
                    if sum(magnetic) != two_m or coefficient == 0:
                        continue
                    bits = sum(
                        3 << (2 * index) if occupation == 2 else 0
                        for index, occupation in enumerate(skeleton)
                    )
                    for orbital, component in zip(singles, magnetic, strict=True):
                        bits |= 1 << mode_index(orbital, "alpha" if component == 1 else "beta")
                    entries.append((bits, simplify(coefficient)))
                states.append(CoupledState(skeleton, path, two_spin, two_m, tuple(entries)))
    if len(states) != 1 << (2 * norbitals):
        raise ValueError("coupled basis has the wrong dimension")
    return tuple(states)


def validate_coupled_basis(basis: tuple[CoupledState, ...], norbitals: int) -> None:
    """Require an exact orthonormal complete coupled basis, not just the right record count."""
    if len(basis) != 1 << (2 * norbitals):
        raise ValueError("coupled basis has the wrong number of states")
    vectors = [dict(state.amplitudes) for state in basis]
    for left, lhs in enumerate(vectors):
        for right, rhs in enumerate(vectors):
            overlap = simplify(sum(lhs.get(bits, 0) * value for bits, value in rhs.items()))
            if overlap != Integer(left == right):
                raise ValueError("coupled basis is not orthonormal")
    for bits in range(1 << (2 * norbitals)):
        norm = simplify(sum(vector.get(bits, 0) ** 2 for vector in vectors))
        if norm != 1:
            raise ValueError("coupled basis is not complete")


def coupled_element(matrix: SparseMatrix, target: CoupledState, source: CoupledState):
    value = Integer(0)
    for target_bits, target_coefficient in target.amplitudes:
        for source_bits, source_coefficient in source.amplitudes:
            value += (
                target_coefficient * matrix.get((target_bits, source_bits), 0) * source_coefficient
            )
    return simplify(value)


def _coupled_entries(matrix: SparseMatrix, basis: tuple[CoupledState, ...]):
    by_bit: dict[int, list[tuple[int, object]]] = {}
    for index, state in enumerate(basis):
        for bits, coefficient in state.amplitudes:
            by_bit.setdefault(bits, []).append((index, coefficient))
    result: dict[tuple[int, int], object] = {}
    for (target_bits, source_bits), value in matrix.items():
        for target, target_coefficient in by_bit.get(target_bits, ()):
            for source, source_coefficient in by_bit.get(source_bits, ()):
                key = (target, source)
                result[key] = simplify(
                    result.get(key, Integer(0)) + target_coefficient * value * source_coefficient
                )
    return {key: value for key, value in result.items() if value != 0}


def project_reconstruct(
    tensor: Tensor, norbitals: int, basis: tuple[CoupledState, ...] | None = None
):
    """Project every coupled block and exactly reconstruct every magnetic witness."""
    basis = coupled_fock_basis(norbitals) if basis is None else basis
    matrices = {
        two_q: _coupled_entries(matrix, basis)
        for two_q, matrix in component_matrices(tensor, norbitals).items()
    }
    blocks: dict[tuple[CoupledState, CoupledState], object] = {}
    structural_zeros = direct_nonzero = reconstructed_nonzero = 0
    maximum_error = Integer(0)
    for target_index, target in enumerate(basis):
        for source_index, source in enumerate(basis):
            if sum(target.skeleton) - sum(source.skeleton) != tensor.particle_delta:
                continue
            witnesses: list[object] = []
            actuals = {
                two_q: matrix.get((target_index, source_index), Integer(0))
                for two_q, matrix in matrices.items()
            }
            for two_q, actual in actuals.items():
                coefficient = cg(
                    source.two_spin,
                    source.two_m,
                    tensor.two_rank,
                    two_q,
                    target.two_spin,
                    target.two_m,
                )
                if coefficient == 0:
                    structural_zeros += 1
                    if actual != 0:
                        raise ValueError("nonzero matrix element has forbidden CG coefficient")
                    continue
                if actual != 0:
                    direct_nonzero += 1
                    witnesses.append(
                        reduced_matrix_element(
                            actual,
                            source.two_spin,
                            source.two_m,
                            tensor.two_rank,
                            two_q,
                            target.two_spin,
                            target.two_m,
                        )
                    )
            values = {value for value in witnesses if value != 0}
            if len(values) > 1:
                raise ValueError("inconsistent reduced matrix element")
            rme = values.pop() if values else Integer(0)
            if rme != 0:
                blocks[(target, source)] = rme
            for two_q, actual in actuals.items():
                reconstructed = reconstruct_component(
                    rme,
                    source.two_spin,
                    source.two_m,
                    tensor.two_rank,
                    two_q,
                    target.two_spin,
                    target.two_m,
                )
                difference = simplify(actual - reconstructed)
                if difference != 0:
                    raise ValueError(
                        "magnetic component does not reconstruct from its reduced block"
                    )
                if reconstructed != 0:
                    reconstructed_nonzero += 1
                maximum_error = max(maximum_error, abs(complex(difference.evalf(40))))
    key = (
        tensor.family,
        tensor.two_rank,
        tensor.particle_delta,
        tensor.orientation,
        tensor.intermediate_two_rank,
    )
    return {
        "key": key,
        "reduced_blocks": blocks,
        "direct_nonzero": direct_nonzero,
        "reconstructed_nonzero": reconstructed_nonzero,
        "structural_zeros": structural_zeros,
        "maximum_error": maximum_error,
    }


def _multiplet_key(state: CoupledState):
    return state.skeleton, state.path, state.two_spin


def project_reconstruct_multiplets(
    tensor: Tensor, norbitals: int, basis: tuple[CoupledState, ...] | None = None
):
    """Project one RME per multiplet and reconstruct every magnetic component.

    Unlike :func:`project_reconstruct`, this checker deliberately removes ``two_m``
    from the reduced-block key.  Consequently all magnetic witnesses belonging to
    the same source/target multiplets must yield one identical exact RME.  This is
    the strict check needed when translating a literature component convention: a
    component-dependent phase can no longer hide in separate magnetic blocks.
    """
    basis = coupled_fock_basis(norbitals) if basis is None else basis
    matrices = {
        two_q: _coupled_entries(matrix, basis)
        for two_q, matrix in component_matrices(tensor, norbitals).items()
    }
    multiplets: dict[object, list[tuple[int, CoupledState]]] = {}
    for index, state in enumerate(basis):
        multiplets.setdefault(_multiplet_key(state), []).append((index, state))

    blocks: dict[tuple[object, object], object] = {}
    structural_zeros = direct_nonzero = reconstructed_nonzero = 0
    for target_key, targets in multiplets.items():
        for source_key, sources in multiplets.items():
            if sum(target_key[0]) - sum(source_key[0]) != tensor.particle_delta:
                continue
            witnesses: set[object] = set()
            samples: list[tuple[object, object]] = []
            for target_index, target in targets:
                for source_index, source in sources:
                    for two_q, matrix in matrices.items():
                        actual = matrix.get((target_index, source_index), Integer(0))
                        coefficient = cg(
                            source.two_spin,
                            source.two_m,
                            tensor.two_rank,
                            two_q,
                            target.two_spin,
                            target.two_m,
                        )
                        samples.append((actual, coefficient))
                        if coefficient == 0:
                            structural_zeros += 1
                            if actual != 0:
                                raise ValueError(
                                    "nonzero matrix element has forbidden multiplet CG coefficient"
                                )
                        elif actual != 0:
                            direct_nonzero += 1
                            witnesses.add(simplify(actual / coefficient))
            if len(witnesses) > 1:
                raise ValueError("components do not share one reduced multiplet matrix element")
            rme = witnesses.pop() if witnesses else Integer(0)
            if rme != 0:
                blocks[(target_key, source_key)] = rme
            for actual, coefficient in samples:
                reconstructed = simplify(coefficient * rme)
                if simplify(actual - reconstructed) != 0:
                    raise ValueError(
                        "magnetic component does not reconstruct from the multiplet RME"
                    )
                if reconstructed != 0:
                    reconstructed_nonzero += 1

    key = (
        tensor.family,
        tensor.two_rank,
        tensor.particle_delta,
        tensor.orientation,
        tensor.intermediate_two_rank,
    )
    return {
        "key": key,
        "reduced_blocks": blocks,
        "direct_nonzero": direct_nonzero,
        "reconstructed_nonzero": reconstructed_nonzero,
        "structural_zeros": structural_zeros,
        "maximum_error": Integer(0),
    }


def reflection_overlap(family: ThreeBodyFamily, two_forward: int, two_reflected: int, two_m: int):
    """State-vector overlap for the declared forward/reflected three-factor trees.

    three_create uses ((creation,creation),dual) and ((dual,creation),creation);
    three_destroy uses creation,(dual,dual) and ((dual,dual),creation).
    The latter is represented in reversed factor order, where its right tree is
    the left-associated state-vector tree with the exact CG exchange phase.
    """
    assignments = component_assignments((1, 1, 1))
    forward = state_vector((1, 1, 1), (1, two_forward, 1))
    reflected = state_vector((1, 1, 1), (1, two_reflected, 1))
    total = Integer(0)
    for index, assignment in enumerate(assignments):
        if sum(assignment) != two_m:
            continue
        reversed_index = assignments.index(tuple(reversed(assignment)))
        if family == "three_create":
            forward_value = forward[index]
            reflected_value = reflected[reversed_index]
            koszul = -1
        else:
            forward_value = -forward[reversed_index]
            reflected_value = reflected[reversed_index]
            koszul = -1
        total += koszul * reflected_value * forward_value
    return simplify(total)


def reflection_matrix(family: ThreeBodyFamily, two_m: int = 1) -> dict[tuple[int, int], object]:
    return {
        (reflected, forward): reflection_overlap(family, forward, reflected, two_m)
        for reflected in (0, 2)
        for forward in (0, 2)
    }


def scalar_closure_coefficients() -> tuple[object, ...]:
    """The excluded J=3/2 branch cannot close with one spinor to a scalar."""
    return tuple(cg(3, m, 1, -m, 0, 0) for m in range(-3, 4, 2))


def xor_irrep(labels: tuple[int, ...], orbital_irreps: tuple[int, ...]) -> int:
    value = 0
    for label in labels:
        value ^= orbital_irreps[label]
    return value


def coverage_report(
    results: list[dict],
) -> dict[tuple[str, int, int, str, int | None], dict[str, object]]:
    """Aggregate Q1 feedback without collapsing the three-body pair channels."""
    report: dict[tuple[str, int, int, str, int | None], dict[str, object]] = {}
    for result in results:
        row = report.setdefault(
            result["key"],
            {
                "direct_nonzero": 0,
                "reconstructed_nonzero": 0,
                "reduced_blocks": 0,
                "structural_zeros": 0,
                "maximum_error": Integer(0),
            },
        )
        for name in ("direct_nonzero", "reconstructed_nonzero", "structural_zeros"):
            row[name] += result[name]
        row["reduced_blocks"] += len(result["reduced_blocks"])
        row["maximum_error"] = max(row["maximum_error"], result["maximum_error"])
    return report

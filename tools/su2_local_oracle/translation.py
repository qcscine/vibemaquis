r"""Exact translation of the Sharma--Chan SU(2) operator components.

The literal component formulas come from Sharma--Chan, arXiv:1408.5039,
Table II.  They are converted into the frozen project convention fixed by
Wouters, arXiv:1405.1225, Eqs. (3.49)--(3.50):

    C_m = a^\dagger_m,
    Dtilde_m = (-1)^(1/2-m) a_{-m}.

All ranks and magnetic projections are doubled integers.  This module is an
exact derivation/oracle only; production code consumes its generated table.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from sympy import Float, Integer, Matrix, Rational, simplify, sqrt

from tools.su2_canonical_codegen.project import fusion_paths
from tools.su2_rdm_codegen.conventions import cg, triangle

from .car import Action, mode_index
from .local import (
    Tensor,
    component_matrices,
    creation,
    pair_create,
    pair_destroy,
    particle_hole,
    sparse_difference,
    three_create,
)

Term = tuple[object, tuple[Action, ...]]


def _compact(terms: tuple[Term, ...]) -> tuple[Term, ...]:
    combined: dict[tuple[Action, ...], object] = {}
    for coefficient, word in terms:
        combined[word] = simplify(combined.get(word, Integer(0)) + coefficient)
    return tuple((value, word) for word, value in combined.items() if value != 0)


def _literal(
    family: str,
    two_rank: int,
    particle_delta: int,
    labels: tuple[int, ...],
    components: dict[int, tuple[Term, ...]],
) -> Tensor:
    return Tensor(
        family=family,
        two_rank=two_rank,
        particle_delta=particle_delta,
        labels=labels,
        orientation="forward",
        intermediate_two_rank=two_rank if len(labels) == 2 else None,
        written_order=tuple("paper" for _ in labels),
        coupling_tree="Sharma--Chan Table II literal components",
        components={magnetic: _compact(terms) for magnetic, terms in components.items()},
    )


def _create(orbital: int, spin: str) -> Action:
    return "create", mode_index(orbital, spin)


def _destroy(orbital: int, spin: str) -> Action:
    return "annihilate", mode_index(orbital, spin)


def scale_tensor(tensor: Tensor, coefficient: object, family: str | None = None) -> Tensor:
    coefficient = simplify(coefficient)
    return Tensor(
        family or tensor.family,
        tensor.two_rank,
        tensor.particle_delta,
        tensor.labels,
        tensor.orientation,
        tensor.intermediate_two_rank,
        tensor.written_order,
        tensor.coupling_tree,
        {
            magnetic: tuple((simplify(coefficient * value), word) for value, word in terms)
            for magnetic, terms in tensor.components.items()
        },
    )


def add_tensors(family: str, *weighted: tuple[object, Tensor]) -> Tensor:
    if not weighted:
        raise ValueError("at least one tensor is required")
    first = weighted[0][1]
    if any(
        tensor.two_rank != first.two_rank
        or tensor.particle_delta != first.particle_delta
        or set(tensor.components) != set(first.components)
        for _, tensor in weighted
    ):
        raise ValueError("only compatible tensors can be added")
    components = {
        magnetic: _compact(
            tuple(
                (simplify(scale * value), word)
                for scale, tensor in weighted
                for value, word in tensor.components[magnetic]
            )
        )
        for magnetic in first.components
    }
    labels = tuple(label for _, tensor in weighted for label in tensor.labels)
    return _literal(family, first.two_rank, first.particle_delta, labels, components)


def sharma_creation(orbital: int) -> Tensor:
    """Table II ``a`` in the paper's displayed component convention."""
    return _literal(
        "sharma_a",
        1,
        1,
        (orbital,),
        {
            -1: ((Integer(1), (_create(orbital, "beta"),)),),
            1: ((Integer(1), (_create(orbital, "alpha"),)),),
        },
    )


def sharma_creation_pair(first: int, second: int, two_rank: int) -> Tensor:
    """Table II ``A^0/A^1`` literal components."""
    ca = _create(first, "alpha")
    cb = _create(first, "beta")
    da = _create(second, "alpha")
    db = _create(second, "beta")
    if two_rank == 0:
        components = {
            0: (
                (1 / sqrt(2), (ca, db)),
                (-1 / sqrt(2), (cb, da)),
            )
        }
    elif two_rank == 2:
        components = {
            -2: ((Integer(1), (cb, db)),),
            0: ((1 / sqrt(2), (ca, db)), (1 / sqrt(2), (cb, da))),
            2: ((Integer(1), (ca, da)),),
        }
    else:
        raise ValueError("a Table II pair has rank zero or one")
    return _literal("sharma_A", two_rank, 2, (first, second), components)


def sharma_neutral_pair(first: int, second: int, two_rank: int) -> Tensor:
    """Table II ``B^0/B^1`` literal components."""
    ca = _create(first, "alpha")
    cb = _create(first, "beta")
    da = _destroy(second, "alpha")
    db = _destroy(second, "beta")
    if two_rank == 0:
        components = {0: ((1 / sqrt(2), (ca, da)), (1 / sqrt(2), (cb, db)))}
    elif two_rank == 2:
        components = {
            -2: ((Integer(1), (cb, da)),),
            0: ((1 / sqrt(2), (ca, da)), (-1 / sqrt(2), (cb, db))),
            2: ((Integer(-1), (ca, db)),),
        }
    else:
        raise ValueError("a Table II neutral pair has rank zero or one")
    return _literal("sharma_B", two_rank, 0, (first, second), components)


def sharma_pair_complement(first: int, second: int, two_rank: int) -> Tensor:
    """One unit-integral ``P^0/P^1`` summand with displayed order ``a_l a_k``.

    ``first`` is the paper's ``l`` and ``second`` its ``k``.
    """
    la = _destroy(first, "alpha")
    lb = _destroy(first, "beta")
    ka = _destroy(second, "alpha")
    kb = _destroy(second, "beta")
    if two_rank == 0:
        components = {0: ((1 / sqrt(2), (la, kb)), (-1 / sqrt(2), (lb, ka)))}
    elif two_rank == 2:
        components = {
            -2: ((Integer(1), (la, ka)),),
            0: ((1 / sqrt(2), (la, kb)), (1 / sqrt(2), (lb, ka))),
            2: ((Integer(1), (lb, kb)),),
        }
    else:
        raise ValueError("a Table II pair complement has rank zero or one")
    return _literal("sharma_P", two_rank, -2, (first, second), components)


def translate_pair_complement(first: int, second: int, two_rank: int) -> Tensor:
    """Translate Table II ``P`` into the project covariant-annihilator gauge."""
    source = sharma_pair_complement(first, second, two_rank)
    phases = {0: Integer(1)} if two_rank == 0 else {-2: Integer(1), 0: Integer(-1), 2: Integer(1)}
    return Tensor(
        "creation_pair_complement0" if two_rank == 0 else "creation_pair_complement1",
        source.two_rank,
        source.particle_delta,
        source.labels,
        source.orientation,
        source.intermediate_two_rank,
        source.written_order,
        "translated Sharma--Chan P into Dtilde gauge",
        {
            magnetic: tuple((phases[magnetic] * value, word) for value, word in terms)
            for magnetic, terms in source.components.items()
        },
    )


def sharma_single_complement(first: int, second: int, annihilator: int) -> Tensor:
    """One unit-integral Table II ``R`` summand before component translation."""
    components = {
        -1: (
            (
                1 / sqrt(2),
                (
                    _create(first, "alpha"),
                    _create(second, "alpha"),
                    _destroy(annihilator, "alpha"),
                ),
            ),
            (
                1 / sqrt(2),
                (
                    _create(first, "alpha"),
                    _create(second, "beta"),
                    _destroy(annihilator, "beta"),
                ),
            ),
        ),
        1: (
            (
                1 / sqrt(2),
                (
                    _create(first, "beta"),
                    _create(second, "alpha"),
                    _destroy(annihilator, "alpha"),
                ),
            ),
            (
                1 / sqrt(2),
                (
                    _create(first, "beta"),
                    _create(second, "beta"),
                    _destroy(annihilator, "beta"),
                ),
            ),
        ),
    }
    return _literal("sharma_R", 1, 1, (first, second, annihilator), components)


def translate_single_complement(first: int, second: int, annihilator: int) -> Tensor:
    """Translate Table II ``R`` and retain its two project pair channels.

    The paper's displayed doublet label is contravariant for this family, so
    project component ``m`` is paper component ``-m``.  Exact component
    solution then gives ``R = T_0/2 - sqrt(3) T_1/2``, where ``T_J`` is the
    three-operator doublet with intermediate pair rank ``J``.
    """
    source = sharma_single_complement(first, second, annihilator)
    return Tensor(
        "single_complement",
        1,
        1,
        source.labels,
        source.orientation,
        None,
        source.written_order,
        "translated Sharma--Chan R: m_project=-m_paper",
        {magnetic: source.components[-magnetic] for magnetic in source.components},
    )


def translated_single_channels(first: int, second: int, annihilator: int):
    return (
        (Rational(1, 2), three_create(first, second, annihilator, 0)),
        (-sqrt(3) / 2, three_create(first, second, annihilator, 2)),
    )


def translated_neutral_complement(
    first: int, second: int, two_rank: int, direct: object, exchange: object
) -> Tensor:
    """Translate one Table II ``Q`` summand into project ``B`` tensors.

    ``direct`` denotes ``nu_iklj`` and ``exchange`` denotes ``nu_ikjl``.
    """
    if two_rank == 0:
        coefficient = simplify(direct - 2 * exchange)
    elif two_rank == 2:
        coefficient = simplify(direct)
    else:
        raise ValueError("a neutral complement has rank zero or one")
    return scale_tensor(
        particle_hole(first, second, two_rank),
        coefficient,
        "neutral_pair_complement0" if two_rank == 0 else "neutral_pair_complement1",
    )


def sharma_neutral_complement(
    first: int, second: int, two_rank: int, direct: object, exchange: object
) -> Tensor:
    """Literal Table II ``Q`` components for one ``k,l`` summand."""
    ca = _create(first, "alpha")
    cb = _create(first, "beta")
    da = _destroy(second, "alpha")
    db = _destroy(second, "beta")
    if two_rank == 0:
        weight = simplify(-direct + 2 * exchange)
        components = {0: ((weight / sqrt(2), (ca, da)), (weight / sqrt(2), (cb, db)))}
    elif two_rank == 2:
        components = {
            -2: ((-direct, (cb, da)),),
            0: ((-direct / sqrt(2), (ca, da)), (direct / sqrt(2), (cb, db))),
            2: ((direct, (ca, db)),),
        }
    else:
        raise ValueError("a Table II neutral complement has rank zero or one")
    return _literal("sharma_Q", two_rank, 0, (first, second), components)


def assert_same_components(lhs: Tensor, rhs: Tensor, norbitals: int) -> None:
    if lhs.two_rank != rhs.two_rank or set(lhs.components) != set(rhs.components):
        raise AssertionError("tensor metadata differs")
    left = component_matrices(lhs, norbitals)
    right = component_matrices(rhs, norbitals)
    for magnetic in left:
        if sparse_difference(left[magnetic], right[magnetic]):
            raise AssertionError(f"component {magnetic} differs")


def require_exact(tensor: Tensor) -> None:
    for terms in tensor.components.values():
        for coefficient, _ in terms:
            if simplify(coefficient).atoms(Float):
                raise AssertionError("derivation contains a floating-point atom")


@dataclass(frozen=True)
class TranslationRecord:
    project_family: str
    paper_family: str
    citation: str
    two_rank: int
    particle_delta: int
    translation: str
    status: str = "translated"


def translation_records() -> tuple[TranslationRecord, ...]:
    table = "Sharma--Chan arXiv:1408.5039 Table II"
    return (
        TranslationRecord("creation", "a", table, 1, 1, "C_m=a^dagger_m"),
        TranslationRecord("creation_pair0", "A0", table, 0, 2, "[C_i x C_j]^0"),
        TranslationRecord("creation_pair1", "A1", table, 2, 2, "[C_i x C_j]^1"),
        TranslationRecord("neutral_pair0", "B0", table, 0, 0, "paper B0=-[C_i x Dtilde_j]^0"),
        TranslationRecord("neutral_pair1", "B1", table, 2, 0, "paper B1=-[C_i x Dtilde_j]^1"),
        TranslationRecord(
            "creation_pair_complement0", "P0", table, 0, -2, "[Dtilde_l x Dtilde_k]^0"
        ),
        TranslationRecord(
            "creation_pair_complement1",
            "P1",
            table,
            2,
            -2,
            "paper m=0 changes sign in the Dtilde gauge",
        ),
        TranslationRecord(
            "neutral_pair_complement0",
            "Q0",
            table,
            0,
            0,
            "(nu_iklj-2 nu_ikjl)[C_k x Dtilde_l]^0",
        ),
        TranslationRecord(
            "neutral_pair_complement1", "Q1", table, 2, 0, "nu_iklj[C_k x Dtilde_l]^1"
        ),
        TranslationRecord(
            "single_complement",
            "R1/2",
            table,
            1,
            1,
            "m_project=-m_paper; R=T0/2-sqrt(3)T1/2 over intermediate pair rank J=0,1",
        ),
    )


def spin_averaged_left_density(two_left: int, two_right: int, two_total: int) -> Matrix:
    """Trace the right spin from an equal mixture of a coupled total multiplet.

    This is an explicit magnetic-space realization of McCulloch--Gulacsi
    Eqs. (3),(7) and Sharma--Chan Eqs. (37),(38).  A unit reduced multiplet
    weight becomes ``1/(2*j_left+1)`` on each magnetic row, so the project
    ranks and discards by the *multiplet weight*, not by an individual magnetic
    eigenvalue.
    """
    if not triangle(two_left, two_right, two_total):
        raise ValueError("left, right and total spins do not satisfy the triangle rule")
    left_ms = tuple(range(-two_left, two_left + 1, 2))
    right_ms = tuple(range(-two_right, two_right + 1, 2))
    total_ms = tuple(range(-two_total, two_total + 1, 2))
    return Matrix(
        len(left_ms),
        len(left_ms),
        lambda row, column: simplify(
            sum(
                cg(two_left, left_ms[row], two_right, right_m, two_total, total_m)
                * cg(two_left, left_ms[column], two_right, right_m, two_total, total_m)
                for total_m in total_ms
                for right_m in right_ms
            )
            / Integer(two_total + 1)
        ),
    )


@dataclass(frozen=True, order=True)
class ProvenCoefficientKey:
    family: str
    direction: str
    source_particles: int
    source_two_spin: int
    target_particles: int
    target_two_spin: int
    point_group_flux: int
    two_rank: int
    tree: str


@dataclass(frozen=True)
class CoverageSummary:
    orbitals: int
    multiplets: int
    coefficients: int
    by_family: tuple[tuple[str, int], ...]


def _multiplet_signatures(orbital_irreps: tuple[int, ...]):
    signatures = set()
    for skeleton in product((0, 1, 2), repeat=len(orbital_irreps)):
        ranks = (1,) * skeleton.count(1)
        paths = fusion_paths(ranks) if ranks else ((),)
        particles = sum(skeleton)
        irrep = 0
        for occupation, orbital_irrep in zip(skeleton, orbital_irreps, strict=True):
            if occupation == 1:
                irrep ^= orbital_irrep
        for path in paths:
            signatures.add((particles, path[-1] if path else 0, irrep))
    return tuple(sorted(signatures))


def coefficient_coverage(orbital_irreps: tuple[int, ...]) -> CoverageSummary:
    """Enumerate the closed runtime coefficient domain from quantum numbers only."""
    multiplets = _multiplet_signatures(orbital_irreps)
    families = (
        ("identity", 0, 0, "scalar"),
        ("creation", 1, 1, "leaf"),
        ("annihilation", 1, -1, "leaf"),
        ("creation_pair0", 0, 2, "pair0"),
        ("creation_pair1", 2, 2, "pair1"),
        ("annihilation_pair0", 0, -2, "pair0"),
        ("annihilation_pair1", 2, -2, "pair1"),
        ("neutral_pair0", 0, 0, "neutral0"),
        ("neutral_pair1", 2, 0, "neutral1"),
        ("creation_pair_complement0", 0, -2, "pair0"),
        ("creation_pair_complement1", 2, -2, "pair1"),
        ("neutral_pair_complement0", 0, 0, "neutral0"),
        ("neutral_pair_complement1", 2, 0, "neutral1"),
        ("single_complement", 1, 1, "three_pair0"),
        ("single_complement", 1, 1, "three_pair1"),
        ("single_complement_adjoint", 1, -1, "three_pair0"),
        ("single_complement_adjoint", 1, -1, "three_pair1"),
        ("scalar_complement", 0, 0, "scalar"),
    )
    keys: set[ProvenCoefficientKey] = set()
    for family, two_rank, particle_delta, tree in families:
        for source_particles, source_spin, source_irrep in multiplets:
            for target_particles, target_spin, target_irrep in multiplets:
                if target_particles - source_particles != particle_delta:
                    continue
                if not triangle(source_spin, two_rank, target_spin):
                    continue
                for direction in ("left", "right"):
                    key = ProvenCoefficientKey(
                        family,
                        direction,
                        source_particles,
                        source_spin,
                        target_particles,
                        target_spin,
                        source_irrep ^ target_irrep,
                        two_rank,
                        tree,
                    )
                    keys.add(key)
    counts: dict[str, int] = {}
    for key in keys:
        counts[key.family] = counts.get(key.family, 0) + 1
    return CoverageSummary(
        len(orbital_irreps),
        len(multiplets),
        len(keys),
        tuple(sorted(counts.items())),
    )

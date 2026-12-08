"""Derive the reduced one-orbital operator table from adopted second-quantized definitions.

The 23 ``LocalOperatorKind`` definitions below are adopted from QCMaquis 59635575,
``TermMakerSU2::construct_operators`` and ``construct_operator_collection``
(su2u1/term_maker.h:121-423): which operator each kind denotes, its sign, and its ordered
path ``action``.  Every number in the emitted table is derived here by the Wigner–Eckart
projection M[target,source] = CG(j_s m_s, k q | j_t m_t) · RME of the exact CAR matrices
(docs/developer/theory.md §2.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sympy import Integer, simplify, sqrt

from tools.su2_rdm_codegen.conventions import cg

from .car import SparseMatrix
from .local import component_matrices, creation, dual_annihilation, pair_create, particle_hole

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = "tools/su2_local_oracle/generate_local_operator_table.py"

# One-orbital determinant basis (bit 0 = alpha, bit 1 = beta):
# |0>=0, |alpha>=1, |beta>=2, |2>=a+alpha a+beta|0>=3.
STATES = range(4)


@dataclass(frozen=True)
class Sector:
    name: str
    two_spin: int
    particles: int
    states: tuple[tuple[int, int], ...]  # (doubled m, basis state)


SECTORS = (
    Sector("vacuum", 0, 0, ((0, 0),)),
    Sector("single", 1, 1, ((1, 1), (-1, 2))),
    Sector("pair", 0, 2, ((0, 3),)),
)


def _product(lhs: SparseMatrix, rhs: SparseMatrix) -> SparseMatrix:
    result: dict[tuple[int, int], object] = {}
    for (row, inner), left in lhs.items():
        for (inner_rhs, column), right in rhs.items():
            if inner == inner_rhs:
                result[(row, column)] = result.get((row, column), Integer(0)) + left * right
    return {key: simplify(value) for key, value in result.items() if simplify(value) != 0}


def _scale(matrix: SparseMatrix, factor) -> SparseMatrix:
    return {key: simplify(factor * value) for key, value in matrix.items()}


def _transpose(matrix: SparseMatrix) -> SparseMatrix:
    return {(column, row): value for (row, column), value in matrix.items()}


def _diagonal(values) -> SparseMatrix:
    return {(state, state): Integer(value) for state, value in zip(STATES, values) if value}


IDENTITY = _diagonal((1, 1, 1, 1))
PARITY = _diagonal((1, -1, -1, 1))  # P = (-1)^n
NUMBER = _diagonal((0, 1, 1, 2))  # n = n_alpha + n_beta
DOUBLE = _diagonal((0, 0, 0, 1))  # D = n_alpha n_beta
CREATION = component_matrices(creation(0), 1)  # c†_{+1}=a†alpha, c†_{-1}=a†beta
TILDE = component_matrices(dual_annihilation(0), 1)  # c̃_{+1}=a beta, c̃_{-1}=-a alpha
PAIR = component_matrices(pair_create(0, 0, 0), 1)  # A⁰ = [c†×c†]⁰
TRIPLET = component_matrices(particle_hole(0, 0, 2), 1)  # T¹ = [c†×c̃]¹ (B¹ = −T¹)


def _right(tensor: dict[int, SparseMatrix], factor: SparseMatrix, scale=1):
    return {q: _scale(_product(matrix, factor), scale) for q, matrix in tensor.items()}


def _left(factor: SparseMatrix, tensor: dict[int, SparseMatrix], scale=1):
    return {q: _scale(_product(factor, matrix), scale) for q, matrix in tensor.items()}


@dataclass(frozen=True)
class Definition:
    kind: str
    action: int  # adopted ordered path metadata: +rank couple_up, -rank couple_down, 0
    expression: str  # the adopted second-quantized definition
    two_rank: int
    components: dict[int, SparseMatrix]  # doubled q -> exact 4x4 component matrix


def _definition(kind, action, expression, two_rank, components):
    return Definition(kind, action, expression, two_rank, components)


def definitions() -> tuple[Definition, ...]:
    """The adopted definitions, in ``LocalOperatorKind`` enumerator order."""
    neg = Integer(-1)
    flip = _right(TRIPLET, IDENTITY, neg)
    return (
        _definition("identity", 0, "1", 0, {0: IDENTITY}),
        _definition("identity_full", 0, "1", 0, {0: IDENTITY}),
        _definition("fill", 0, "P", 0, {0: PARITY}),
        _definition("create_fill", +1, "c† P", 1, _right(CREATION, PARITY)),
        _definition("create", -1, "−c†", 1, _right(CREATION, IDENTITY, neg)),
        _definition("destroy_fill", +1, "P c̃", 1, _left(PARITY, TILDE)),
        _definition("destroy", -1, "−c̃", 1, _right(TILDE, IDENTITY, neg)),
        _definition("create_fill_couple_down", -1, "c† P", 1, _right(CREATION, PARITY)),
        _definition("destroy_fill_couple_down", -1, "P c̃", 1, _left(PARITY, TILDE)),
        _definition("create_couple_up", +1, "−c†", 1, _right(CREATION, IDENTITY, neg)),
        _definition("destroy_couple_up", +1, "−c̃", 1, _right(TILDE, IDENTITY, neg)),
        _definition("create_fill_count", +1, "−c† n", 1, _right(CREATION, NUMBER, neg)),
        _definition("create_count", -1, "−c† n", 1, _right(CREATION, NUMBER, neg)),
        _definition("destroy_fill_count", +1, "−c̃ D", 1, _right(TILDE, DOUBLE, neg)),
        _definition("destroy_count", -1, "−c̃ D", 1, _right(TILDE, DOUBLE, neg)),
        _definition("count", 0, "n", 0, {0: NUMBER}),
        _definition("double_occupancy", 0, "D", 0, {0: DOUBLE}),
        _definition("empty_to_double", 0, "A⁰/√2", 0, {0: _scale(PAIR[0], 1 / sqrt(2))}),
        _definition(
            "double_to_empty", 0, "(A⁰)†/√2", 0, {0: _scale(_transpose(PAIR[0]), 1 / sqrt(2))}
        ),
        _definition("count_fill", 0, "n P", 0, {0: _product(NUMBER, PARITY)}),
        _definition("flip_flat", 0, "−T¹ = B¹", 2, flip),
        _definition("flip_up", +2, "−T¹ = B¹", 2, flip),
        _definition("flip_down", -2, "−T¹ = B¹", 2, flip),
    )


def _sector_of(state: int) -> tuple[Sector, int]:
    for sector in SECTORS:
        for two_m, basis in sector.states:
            if basis == state:
                return sector, two_m
    raise AssertionError("state outside the one-orbital basis")


@dataclass(frozen=True)
class Entry:
    kind: str
    source: str
    target: str
    value: object


@dataclass(frozen=True)
class KindSpec:
    kind: str
    two_rank: int
    action: int
    particle_delta: int


def derive(definition: Definition) -> tuple[KindSpec, tuple[Entry, ...]]:
    """Wigner–Eckart projection with an exhaustive magnetic reconstruction check."""
    if abs(definition.action) not in (0, definition.two_rank) and definition.two_rank:
        raise AssertionError(f"{definition.kind}: action is not a rank step")
    if set(definition.components) != set(range(-definition.two_rank, definition.two_rank + 1, 2)):
        raise AssertionError(f"{definition.kind}: incomplete tensor components")
    deltas = set()
    rmes: dict[tuple[str, str], object] = {}
    for q, matrix in definition.components.items():
        for (target_state, source_state), value in matrix.items():
            source, source_m = _sector_of(source_state)
            target, target_m = _sector_of(target_state)
            deltas.add(target.particles - source.particles)
            coefficient = cg(
                source.two_spin, source_m, definition.two_rank, q, target.two_spin, target_m
            )
            if coefficient == 0:
                raise AssertionError(f"{definition.kind}: element violates the CG selection rule")
            key = (source.name, target.name)
            rme = simplify(value / coefficient)
            if key in rmes and simplify(rmes[key] - rme) != 0:
                raise AssertionError(f"{definition.kind}: not an irreducible tensor operator")
            rmes[key] = rme
    if len(deltas) > 1:
        raise AssertionError(f"{definition.kind}: inhomogeneous particle number")
    # Reconstruct every magnetic component, including the zeros, from the RMEs.
    for q, matrix in definition.components.items():
        for source in SECTORS:
            for source_m, source_state in source.states:
                for target in SECTORS:
                    for target_m, target_state in target.states:
                        rme = rmes.get((source.name, target.name), Integer(0))
                        expected = simplify(
                            cg(
                                source.two_spin,
                                source_m,
                                definition.two_rank,
                                q,
                                target.two_spin,
                                target_m,
                            )
                            * rme
                        )
                        actual = matrix.get((target_state, source_state), Integer(0))
                        if simplify(actual - expected) != 0:
                            raise AssertionError(f"{definition.kind}: reconstruction failed")
    order = {sector.name: index for index, sector in enumerate(SECTORS)}
    entries = tuple(
        Entry(definition.kind, source, target, rme)
        for (source, target), rme in sorted(
            rmes.items(), key=lambda item: (order[item[0][0]], order[item[0][1]])
        )
    )
    delta = deltas.pop() if deltas else 0
    return KindSpec(definition.kind, definition.two_rank, definition.action, delta), entries


def table() -> tuple[tuple[KindSpec, ...], tuple[Entry, ...]]:
    specs = []
    entries = []
    for definition in definitions():
        spec, rows = derive(definition)
        specs.append(spec)
        entries.extend(rows)
    return tuple(specs), tuple(entries)


def binary64(value) -> str:
    """Correctly rounded binary64 hexadecimal literal of an exact SymPy number."""
    number = float(value.evalf(40))
    if number != float(value.evalf(80)):
        raise AssertionError("binary64 rounding is not stable")
    return number.hex()


def exact_text(value) -> str:
    return str(simplify(value))


def render_cpp() -> bytes:
    specs, entries = table()
    lines = [
        f"// Generated by {GENERATOR}; do not edit.",
        "// Adopted definitions: docs/developer/theory.md §2.2.",
        "// Values: exact Wigner–Eckart RMEs, M[target,source] = CG(js ms, k q | jt mt) · RME.",
        "constexpr auto local_kind_specs = std::to_array<LocalKindSpec>({",
    ]
    for spec in specs:
        lines.append(
            f"    {{LocalOperatorKind::{spec.kind}, {spec.two_rank}, {spec.action}, "
            f"{spec.particle_delta}}},"
        )
    lines.append("});")
    lines.append("")
    lines.append("constexpr auto local_operator_table = std::to_array<LocalTableEntry>({")
    for entry in entries:
        lines.append(
            f"    {{LocalOperatorKind::{entry.kind}, LocalSector::{entry.source}, "
            f"LocalSector::{entry.target}, {binary64(entry.value)}}}, // {exact_text(entry.value)}"
        )
    lines.append("});")
    return ("\n".join(lines) + "\n").encode()


__all__ = [
    "ROOT",
    "SECTORS",
    "Definition",
    "Entry",
    "KindSpec",
    "binary64",
    "definitions",
    "derive",
    "exact_text",
    "render_cpp",
    "table",
]

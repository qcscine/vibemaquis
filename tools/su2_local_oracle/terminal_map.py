"""Exact generic CAR terminal maps for the research-only local SU(2) oracle."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from sympy import Add, Matrix, Mul, Rational, Symbol, expand, simplify, sqrt, srepr, sstr, symbols
from sympy.functions.special.tensor_functions import KroneckerDelta
from sympy.physics.secondquant import NO, AnnihilateFermion, CreateFermion, F, Fd, wicks
from sympy.physics.wigner import clebsch_gordan

from .local import (
    Tensor,
    component_matrices,
    creation,
    dual_annihilation,
    reflected_three_create,
    reflected_three_destroy,
    sparse_difference,
    three_create,
    three_destroy,
    xor_irrep,
)

Direction = Literal["three_create", "three_destroy"]
Labels = tuple[int, int, int]

_DELTA_PR, _DELTA_QR = symbols("δpr δqr")
_DELTA_PQ = Symbol("δpq")
_FORMAL = symbols("pα pβ qα qβ rα rβ", above_fermi=True)
_ROLE_SPIN = {
    _FORMAL[0]: ("p", "alpha"),
    _FORMAL[1]: ("p", "beta"),
    _FORMAL[2]: ("q", "alpha"),
    _FORMAL[3]: ("q", "beta"),
    _FORMAL[4]: ("r", "alpha"),
    _FORMAL[5]: ("r", "beta"),
}


@dataclass(frozen=True)
class TerminalMap:
    """One generic source-rank expansion in the fixed reflected candidate basis."""

    direction: Direction
    input_two_j: int
    coefficients: Matrix
    candidate_rank: int
    residual: Matrix


@dataclass(frozen=True)
class TerminalTarget:
    """One exact target term in a specialized terminal identity."""

    family: str
    intermediate_two_j: int | None
    lower_label: str | None
    delta_predicate: str
    coefficient: object


@dataclass(frozen=True)
class TerminalMapArtifact:
    """Immutable semantic terminal-map record, with no source route or schedule."""

    direction: Direction
    equality_class: str
    delta_predicates: tuple[str, str, str]
    input_family: str
    input_two_j: int
    targets: tuple[TerminalTarget, ...]
    convention_digest: str
    source_digest: str


def _cg(two_a: int, two_ma: int, two_b: int, two_mb: int, two_c: int, two_mc: int):
    return clebsch_gordan(
        Rational(two_a, 2),
        Rational(two_b, 2),
        Rational(two_c, 2),
        Rational(two_ma, 2),
        Rational(two_mb, 2),
        Rational(two_mc, 2),
    )


def _couple(
    lhs: dict[int, object], two_lhs: int, rhs: dict[int, object], two_rhs: int, two_target: int
) -> dict[int, object]:
    components: dict[int, object] = {}
    for two_m in range(-two_target, two_target + 1, 2):
        terms = []
        for lhs_m, lhs_expression in lhs.items():
            for rhs_m, rhs_expression in rhs.items():
                if lhs_m + rhs_m != two_m:
                    continue
                coefficient = _cg(two_lhs, lhs_m, two_rhs, rhs_m, two_target, two_m)
                if coefficient != 0:
                    terms.append(Mul(coefficient, lhs_expression, rhs_expression, evaluate=False))
        components[two_m] = Add(*terms)
    return components


def _formal_spinor(role: str, dual: bool) -> dict[int, object]:
    alpha, beta = {"p": _FORMAL[:2], "q": _FORMAL[2:4], "r": _FORMAL[4:]}[role]
    if dual:
        return {1: F(beta), -1: -F(alpha)}
    return {1: Fd(alpha), -1: Fd(beta)}


def _source_components(direction: Direction, two_j: int) -> dict[int, object]:
    create_p, create_q, create_r = (_formal_spinor(role, False) for role in ("p", "q", "r"))
    dual_p, dual_q, dual_r = (_formal_spinor(role, True) for role in ("p", "q", "r"))
    if direction == "three_create":
        return _couple(_couple(create_p, 1, create_q, 1, two_j), two_j, dual_r, 1, 1)
    return _couple(create_r, 1, _couple(dual_q, 1, dual_p, 1, two_j), two_j, 1)


def _candidate_columns(direction: Direction) -> tuple[dict[int, object], ...]:
    create_p, create_q, create_r = (_formal_spinor(role, False) for role in ("p", "q", "r"))
    dual_p, dual_q, dual_r = (_formal_spinor(role, True) for role in ("p", "q", "r"))
    if direction == "three_create":
        reflected = (
            _couple(_couple(dual_r, 1, create_q, 1, two_j), two_j, create_p, 1, 1)
            for two_j in (0, 2)
        )
        return (
            *reflected,
            {m: _DELTA_PR * create_q[m] for m in (-1, 1)},
            {m: _DELTA_QR * create_p[m] for m in (-1, 1)},
        )
    reflected = (
        _couple(_couple(dual_p, 1, dual_q, 1, two_j), two_j, create_r, 1, 1) for two_j in (0, 2)
    )
    return (
        *reflected,
        {m: _DELTA_PR * dual_q[m] for m in (-1, 1)},
        {m: _DELTA_QR * dual_p[m] for m in (-1, 1)},
    )


def _normal_expression(expression: object):
    expression = expand(wicks(expression, simplify_kronecker_deltas=False))
    replacements: dict[object, object] = {}
    for delta in expression.atoms(KroneckerDelta):
        left, right = delta.args
        left_role, left_spin = _ROLE_SPIN[left]
        right_role, right_spin = _ROLE_SPIN[right]
        if left_spin != right_spin:
            replacements[delta] = 0
        elif left_role == right_role:
            replacements[delta] = 1
        else:
            replacements[delta] = {
                frozenset(("p", "q")): _DELTA_PQ,
                frozenset(("p", "r")): _DELTA_PR,
                frozenset(("q", "r")): _DELTA_QR,
            }[frozenset((left_role, right_role))]
    return expand(expression.xreplace(replacements))


def _coefficient_vector(components: dict[int, object]) -> dict[object, object]:
    entries: dict[object, object] = {}
    for expression in components.values():
        for term in Add.make_args(_normal_expression(expression)):
            normal_terms = term.atoms(NO)
            if normal_terms:
                if len(normal_terms) != 1:
                    raise ValueError("normal ordering did not produce one operator word per term")
                word = normal_terms.pop()
            else:
                fermions = term.atoms(CreateFermion, AnnihilateFermion)
                if len(fermions) != 1:
                    raise ValueError("normal ordering did not produce a terminal operator word")
                word = fermions.pop()
            entries[word] = simplify(entries.get(word, 0) + term / word)
    return {word: coefficient for word, coefficient in entries.items() if coefficient != 0}


def derive_terminal_map(
    direction: Direction, input_two_j: int, candidates: tuple[dict[int, object], ...] | None = None
) -> TerminalMap:
    """Solve the generic Wick-normal-ordered terminal identity with no free parameters."""
    if direction not in ("three_create", "three_destroy") or input_two_j not in (0, 2):
        raise ValueError(
            "terminal maps require direction three_create/three_destroy and intermediate two_j 0/2"
        )
    source = _coefficient_vector(_source_components(direction, input_two_j))
    candidate_columns = candidates or _candidate_columns(direction)
    candidate_vectors = tuple(_coefficient_vector(column) for column in candidate_columns)
    words = tuple(
        sorted(set(source).union(*(set(column) for column in candidate_vectors)), key=srepr)
    )
    matrix = Matrix([[column.get(word, 0) for column in candidate_vectors] for word in words])
    target = Matrix([source.get(word, 0) for word in words])
    try:
        solution, parameters = matrix.gauss_jordan_solve(target)
    except ValueError as error:
        raise ValueError("terminal candidate basis does not close uniquely") from error
    residual = matrix * solution - target
    if parameters.rows or any(value != 0 for value in residual):
        raise ValueError("terminal candidate basis does not close uniquely")
    return TerminalMap(direction, input_two_j, solution, matrix.rank(), residual)


def generate_terminal_maps() -> dict[tuple[Direction, int], TerminalMap]:
    """Regenerate both physical directions and both retained pair ranks."""
    return {
        (direction, two_j): derive_terminal_map(direction, two_j)
        for direction in ("three_create", "three_destroy")
        for two_j in (0, 2)
    }


_EQUALITY_CLASSES: tuple[tuple[str, Labels], ...] = (
    ("distinct", (0, 1, 2)),
    ("p=q!=r", (0, 0, 1)),
    ("p=r!=q", (0, 1, 0)),
    ("q=r!=p", (0, 1, 1)),
    ("all_equal", (0, 0, 0)),
)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _equality_predicates(labels: Labels) -> tuple[str, str, str]:
    p, q, r = labels
    return (
        f"δpq={int(p == q)}",
        f"δpr={int(p == r)}",
        f"δqr={int(q == r)}",
    )


def generate_terminal_artifact() -> tuple[TerminalMapArtifact, ...]:
    """Freeze all equality specializations as compact exact semantic records."""
    source_digest = _digest(Path(__file__).with_name("local.py"))
    convention_digest = _digest(Path(__file__).parents[1] / "su2_rdm_codegen" / "conventions.py")
    maps = generate_terminal_maps()
    records = []
    for equality_class, labels in _EQUALITY_CLASSES:
        delta_pr, delta_qr = _delta_values(labels)
        for direction in ("three_create", "three_destroy"):
            family = f"reflected_{direction}"
            lower_family = "creation" if direction == "three_create" else "dual_annihilation"
            for input_two_j in (0, 2):
                coefficients = maps[direction, input_two_j].coefficients
                targets = [
                    TerminalTarget(family, two_j, None, "true", coefficients[index])
                    for index, two_j in enumerate((0, 2))
                    if coefficients[index] != 0
                ]
                if delta_pr:
                    targets.append(TerminalTarget(lower_family, None, "q", "p=r", coefficients[2]))
                if delta_qr:
                    targets.append(TerminalTarget(lower_family, None, "p", "q=r", coefficients[3]))
                records.append(
                    TerminalMapArtifact(
                        direction,
                        equality_class,
                        _equality_predicates(labels),
                        direction,
                        input_two_j,
                        tuple(targets),
                        convention_digest,
                        source_digest,
                    )
                )
    return tuple(records)


def serialize_terminal_artifact() -> str:
    """Return a stable exact serialization suitable for deterministic-artifact checks."""
    return "\n".join(
        "|".join(
            (
                record.direction,
                record.equality_class,
                ",".join(record.delta_predicates),
                record.input_family,
                str(record.input_two_j),
                record.convention_digest,
                record.source_digest,
                ";".join(
                    ",".join(
                        (
                            target.family,
                            ""
                            if target.intermediate_two_j is None
                            else str(target.intermediate_two_j),
                            target.lower_label or "",
                            target.delta_predicate,
                            sstr(target.coefficient, order="lex"),
                        )
                    )
                    for target in record.targets
                ),
            )
        )
        for record in generate_terminal_artifact()
    )


def expected_terminal_coefficients(direction: Direction, input_two_j: int) -> Matrix:
    """The approved fixed-basis coefficient column, retained as exact SymPy values."""
    table = {
        ("three_create", 0): (-Rational(1, 2), sqrt(3) / 2, 1 / sqrt(2), 1 / sqrt(2)),
        ("three_create", 2): (
            sqrt(3) / 2,
            Rational(1, 2),
            sqrt(Rational(3, 2)),
            -sqrt(Rational(3, 2)),
        ),
        ("three_destroy", 0): (1, 0, 1 / sqrt(2), 1 / sqrt(2)),
        ("three_destroy", 2): (0, 1, sqrt(Rational(3, 2)), -sqrt(Rational(3, 2))),
    }
    return Matrix(table[direction, input_two_j])


def _delta_values(labels: Labels) -> tuple[int, int]:
    p, q, r = labels
    return int(p == r), int(q == r)


def _terminal_tensors(
    direction: Direction, labels: Labels
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    p, q, r = labels
    if direction == "three_create":
        return (
            reflected_three_create(p, q, r, 0),
            reflected_three_create(p, q, r, 2),
            creation(q),
            creation(p),
        )
    return (
        reflected_three_destroy(r, q, p, 0),
        reflected_three_destroy(r, q, p, 2),
        dual_annihilation(q),
        dual_annihilation(p),
    )


def _source_tensor(direction: Direction, labels: Labels, two_j: int) -> Tensor:
    p, q, r = labels
    if direction == "three_create":
        return three_create(p, q, r, two_j)
    return three_destroy(r, q, p, two_j)


def _combined_component(
    tensors: tuple[Tensor, Tensor, Tensor, Tensor], coefficients: Matrix, two_m: int, norbitals: int
):
    result = {}
    for tensor, coefficient in zip(tensors, coefficients, strict=True):
        for key, value in component_matrices(tensor, norbitals)[two_m].items():
            result[key] = simplify(result.get(key, 0) + coefficient * value)
    return {key: value for key, value in result.items() if value != 0}


def verify_fock_terminal_map(
    direction: Direction,
    labels: Labels,
    input_two_j: int,
    *,
    include_contractions: bool = True,
    coefficients: Matrix | None = None,
) -> dict[int, dict[tuple[int, int], object]]:
    """Independently verify one specialized identity through finite bitstring CAR action."""
    p, q, r = labels
    norbitals = max(labels) + 1
    coefficients = Matrix(
        expected_terminal_coefficients(direction, input_two_j)
        if coefficients is None
        else coefficients
    )
    delta_pr, delta_qr = _delta_values(labels)
    if include_contractions:
        coefficients[2] *= delta_pr
        coefficients[3] *= delta_qr
    else:
        coefficients[2] = 0
        coefficients[3] = 0
    source = component_matrices(_source_tensor(direction, labels, input_two_j), norbitals)
    candidates = _terminal_tensors(direction, labels)
    return {
        two_m: sparse_difference(
            source[two_m], _combined_component(candidates, coefficients, two_m, norbitals)
        )
        for two_m in (-1, 1)
    }


def _span_rank(tensors: tuple[Tensor, ...], norbitals: int) -> int:
    columns: list[dict[tuple[int, int, int], object]] = []
    for tensor in tensors:
        column = {
            (two_m, target, source): value
            for two_m, matrix in component_matrices(tensor, norbitals).items()
            for (target, source), value in matrix.items()
        }
        columns.append(column)
    keys = tuple(set().union(*(set(column) for column in columns)))
    return Matrix([[column.get(key, 0) for column in columns] for key in keys]).rank()


def specialized_span_ranks(direction: Direction, labels: Labels) -> tuple[int, int]:
    """Return reflected candidate-span and source-span ranks after equality specialization."""
    norbitals = max(labels) + 1
    delta_pr, delta_qr = _delta_values(labels)
    candidates = _terminal_tensors(direction, labels)
    active = candidates[:2] + tuple(
        tensor for tensor, delta in zip(candidates[2:], (delta_pr, delta_qr), strict=True) if delta
    )
    sources = tuple(_source_tensor(direction, labels, two_j) for two_j in (0, 2))
    return _span_rank(active, norbitals), _span_rank(sources, norbitals)


def validate_terminal_flux(
    direction: Direction,
    labels: Labels,
    orbital_irreps: tuple[int, ...],
    targets: tuple[Tensor, ...] | None = None,
) -> None:
    """Require every active terminal target to retain particle and C1/XOR flux."""
    source = _source_tensor(direction, labels, 0)
    if targets is None:
        delta_pr, delta_qr = _delta_values(labels)
        available = _terminal_tensors(direction, labels)
        targets = available[:2] + tuple(
            tensor
            for tensor, delta in zip(available[2:], (delta_pr, delta_qr), strict=True)
            if delta
        )
    for target in targets:
        if target.particle_delta != source.particle_delta:
            raise ValueError("terminal target violates particle-number flux")
        if xor_irrep(target.labels, orbital_irreps) != xor_irrep(source.labels, orbital_irreps):
            raise ValueError("terminal target violates point-group flux")

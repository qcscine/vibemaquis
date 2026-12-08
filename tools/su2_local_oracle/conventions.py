"""Exact adopted-convention tables of the SU(2) boundary-operator route.

Every emitted constant is derived here from explicit matrices; none is typed.
The conventions are documented in
``docs/developer/theory.md`` §3 and the storage
maps (2.2), (L) and (R) are defined in ``storage.py``.

(a) ``onsite_entries``: each pair-family member at coincident orbitals, built from
    the one-site spinors (2.3)--(2.4), equals one local operator kind times an
    exact factor;
(b) ``adjoint_scale_entries``: the key scale relating a derived family member to
    the tensor adjoint of its stored member, from explicit three-site
    Jordan--Wigner-fill products in both construction orders;
(c) ``adjoint_factor_entries``: the stored-block reduced-adjoint factor on both
    sides from the storage maps (L) and (R) and the tensor adjoint (2.5);
(d) ``verify_left_storage_identity`` / ``verify_right_storage_identity``: the
    bounded recoupling formula, read as the left and the right recurrence,
    transports (L) and (R) through explicitly coupled one- and two-site blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

from sympy import Matrix, simplify

from tools.su2_rdm_codegen.conventions import cg as convention_cg
from tools.su2_rdm_codegen.conventions import triangle
from tools.su2_rdm_codegen.fock4 import local_ladders

from . import local_operator_table
from .recoupling import RecouplingKey, nine_j_route
from .storage import (
    extract,
    left_storage,
    magnetic,
    right_storage,
    rme_storage,
    tensor_adjoint,
)
from .surd import Surd, cg, dimension, phase, projections

ROOT = Path(__file__).resolve().parents[2]
MAX_TWO_SPIN = 32
ADJOINT_RANKS = (0, 1, 2)


# ---------------------------------------------------------------------------
# (c) Reduced-adjoint factor of a stored block.
# ---------------------------------------------------------------------------


def adjoint_factor(two_k: int, source: int, target: int, right: bool) -> Surd:
    """X^ddagger(target -> source) = factor * X(source -> target) for a stored block."""
    storage = right_storage if right else left_storage
    stored = magnetic(storage, two_k, source, target)
    return extract(storage, tensor_adjoint(stored, two_k), two_k, target, source)


def adjoint_factor_entries(max_two_spin: int = MAX_TWO_SPIN):
    rows = []
    for two_k in ADJOINT_RANKS:
        for source, target in product(range(max_two_spin + 1), repeat=2):
            if triangle(source, two_k, target):
                rows.append(
                    (
                        two_k,
                        source,
                        target,
                        adjoint_factor(two_k, source, target, False),
                        adjoint_factor(two_k, source, target, True),
                    )
                )
    return tuple(rows)


def rme_adjoint_factor(two_k: int, source: int, target: int) -> Surd:
    """(2.6) for plain (2.2) RMEs, the reference both stored forms are related to."""
    stored = magnetic(rme_storage, two_k, source, target)
    return extract(rme_storage, tensor_adjoint(stored, two_k), two_k, target, source)


def left_storage_is_scaled_rme(max_two_spin: int = 8) -> int:
    """(L) is sqrt(d_t/d_s) times the (2.2) RME, componentwise."""
    checked = 0
    for two_k in ADJOINT_RANKS:
        for source, target in product(range(max_two_spin + 1), repeat=2):
            if not triangle(source, two_k, target):
                continue
            ratio = Surd.root(Fraction(dimension(source), dimension(target)))
            stored = magnetic(left_storage, two_k, source, target)
            if stored != magnetic(rme_storage, two_k, source, target, ratio):
                raise AssertionError("left storage map is not sqrt(d_t/d_s) * RME")
            checked += len(stored)
    return checked


# ---------------------------------------------------------------------------
# (d) Storage identities through explicitly coupled sites.
# ---------------------------------------------------------------------------


def _table(*key: int) -> Surd:
    """The bounded recoupling formula at a key, exact; inadmissible keys are zero."""
    ket_left, ket_right, incoming, local, outgoing, bra_left, bra_right = key
    triads = (
        (ket_left, abs(ket_left - ket_right), ket_right),
        (bra_left, abs(bra_left - bra_right), bra_right),
        (incoming, local, outgoing),
        (ket_left, incoming, bra_left),
        (abs(ket_left - ket_right), local, abs(bra_left - bra_right)),
        (ket_right, outgoing, bra_right),
    )
    if any(not triangle(*triad) for triad in triads):
        return Surd()
    return Surd.from_sympy(nine_j_route(RecouplingKey(*key)))


# (ket physical spin, bra physical spin, local rank) of every local block shape.
LOCAL_SHAPES = ((0, 1, 1), (1, 0, 1), (1, 1, 2), (1, 1, 0), (0, 0, 0))


def _local(js: int, ms: int, two_l: int, two_r: int, jsp: int, msp: int) -> Surd:
    """Unit (2.2) local operator component."""
    return rme_storage(two_l, two_r, js, ms, jsp, msp)


def verify_left_storage_identity() -> int:
    """Two sites from the vacuum: [O(site 1) x o(site 2)]^J, old first, against (L)."""
    checked = 0
    for (js1, js1p, l1), (js2, js2p, l2) in product(LOCAL_SHAPES, repeat=2):
        stored_1 = _table(0, js1, 0, l1, l1, 0, js1p)
        if stored_1.is_zero():
            continue
        if extract(left_storage, magnetic(rme_storage, l1, js1, js1p), l1, js1, js1p) != stored_1:
            raise AssertionError("left seed does not carry storage (L)")
        for two_j in range(abs(l1 - l2), l1 + l2 + 1, 2):
            for j, jp in product(
                range(abs(js1 - js2), js1 + js2 + 1, 2),
                range(abs(js1p - js2p), js1p + js2p + 1, 2),
            ):
                stored = _table(js1, j, l1, l2, two_j, js1p, jp) * stored_1
                components = {}
                for m1, m2, m1p, m2p in product(
                    projections(js1), projections(js2), projections(js1p), projections(js2p)
                ):
                    ket = cg(js1, m1, js2, m2, j, m1 + m2)
                    bra = cg(js1p, m1p, js2p, m2p, jp, m1p + m2p)
                    if ket.is_zero() or bra.is_zero():
                        continue
                    for r, s in product(projections(l1), projections(l2)):
                        value = (
                            ket
                            * bra
                            * cg(l1, r, l2, s, two_j, r + s)
                            * _local(js1, m1, l1, r, js1p, m1p)
                            * _local(js2, m2, l2, s, js2p, m2p)
                        )
                        label = (r + s, m1p + m2p, m1 + m2)
                        components[label] = components.get(label, Surd()) + value
                components = {
                    key: value for key, value in components.items() if not value.is_zero()
                }
                if stored.is_zero():
                    if components:
                        raise AssertionError("left recurrence misses a nonzero block")
                    continue
                if extract(left_storage, components, two_j, j, jp) != stored:
                    raise AssertionError("left recurrence does not transport storage (L)")
                checked += 1
    return checked


def _right_states(two_total: int, sites: tuple[int, ...], bonds: tuple[int, ...]):
    """Phi^(S M)_{j m}: {(m, M): {site projections: amplitude}} for one bond path.

    ``bonds`` lists the bond spins from the leftmost right-block bond to the
    chain end; each MPS step couples (bond, site) -> next bond.
    """
    states = {}
    for big_m in projections(two_total):
        for m in projections(bonds[0]):
            amplitudes = {}
            for site_m in product(*(projections(site) for site in sites)):
                value, current = Surd.rational(1), m
                for index, site in enumerate(sites):
                    following = current + site_m[index]
                    value = value * cg(
                        bonds[index], current, site, site_m[index], bonds[index + 1], following
                    )
                    current = following
                if current == big_m and not value.is_zero():
                    amplitudes[site_m] = value
            states[(m, big_m)] = amplitudes
    return states


def _right_components(two_total, ket_sites, bra_sites, ket_bonds, bra_bonds, operator):
    """sum_M <Phi_bra|O_Q|Phi_ket> / d_S for a site-wise operator {Q: {(bra, ket): value}}."""
    kets = _right_states(two_total, ket_sites, ket_bonds)
    bras = _right_states(two_total, bra_sites, bra_bonds)
    components = {}
    for (m, big_m), ket in kets.items():
        for (mp, big_mp), bra in bras.items():
            if big_m != big_mp:
                continue
            for two_q, elements in operator.items():
                total = Surd()
                for (bra_m, ket_m), value in elements.items():
                    if bra_m in bra and ket_m in ket:
                        total += bra[bra_m] * ket[ket_m] * value
                if not total.is_zero():
                    label = (two_q, mp, m)
                    components[label] = components.get(label, Surd()) + total * Fraction(
                        1, dimension(two_total)
                    )
    return {key: value for key, value in components.items() if not value.is_zero()}


def _site_operator(shapes, two_j: int | None):
    """Unit local operators, coupled site first when there are two."""
    if len(shapes) == 1:
        ((js, jsp, rank),) = shapes
        return {
            q: {
                ((mp,), (m,)): _local(js, m, rank, q, jsp, mp)
                for m, mp in product(projections(js), projections(jsp))
                if not _local(js, m, rank, q, jsp, mp).is_zero()
            }
            for q in projections(rank)
        }
    (js1, js1p, l1), (js2, js2p, l2) = shapes
    result = {}
    for two_q in projections(two_j):
        elements = {}
        for r in projections(l1):
            coupling = cg(l1, r, l2, two_q - r, two_j, two_q)
            if coupling.is_zero():
                continue
            for m1, m1p, m2, m2p in product(
                projections(js1), projections(js1p), projections(js2), projections(js2p)
            ):
                value = (
                    coupling
                    * _local(js1, m1, l1, r, js1p, m1p)
                    * _local(js2, m2, l2, two_q - r, js2p, m2p)
                )
                if not value.is_zero():
                    label = ((m1p, m2p), (m1, m2))
                    elements[label] = elements.get(label, Surd()) + value
        result[two_q] = elements
    return result


def verify_right_storage_identity(two_totals=(0, 1, 2)) -> int:
    """One and two sites from the chain end: [o(site) x O(old)]^J, site first, against (R)."""
    checked = 0
    for two_total in two_totals:
        for js2, js2p, l2 in LOCAL_SHAPES:
            for j1, j1p in product(
                range(abs(js2 - two_total), js2 + two_total + 1, 2),
                range(abs(js2p - two_total), js2p + two_total + 1, 2),
            ):
                stored_1 = _table(j1, two_total, l2, l2, 0, j1p, two_total)
                components = _right_components(
                    two_total,
                    (js2,),
                    (js2p,),
                    (j1, two_total),
                    (j1p, two_total),
                    _site_operator(((js2, js2p, l2),), None),
                )
                if stored_1.is_zero():
                    if components:
                        raise AssertionError("right seed misses a nonzero block")
                    continue
                if extract(right_storage, components, l2, j1, j1p) != stored_1:
                    raise AssertionError("right seed does not carry storage (R)")
                checked += 1
                for js1, js1p, l1 in LOCAL_SHAPES:
                    for two_j in range(abs(l1 - l2), l1 + l2 + 1, 2):
                        for j, jp in product(
                            range(abs(js1 - j1), js1 + j1 + 1, 2),
                            range(abs(js1p - j1p), js1p + j1p + 1, 2),
                        ):
                            stored = _table(j, j1, two_j, l1, l2, jp, j1p) * stored_1
                            components = _right_components(
                                two_total,
                                (js1, js2),
                                (js1p, js2p),
                                (j, j1, two_total),
                                (jp, j1p, two_total),
                                _site_operator(((js1, js1p, l1), (js2, js2p, l2)), two_j),
                            )
                            if stored.is_zero():
                                if components:
                                    raise AssertionError("right recurrence misses a block")
                                continue
                            if extract(right_storage, components, two_j, j, jp) != stored:
                                raise AssertionError("right recurrence does not transport (R)")
                            checked += 1
    return checked


# ---------------------------------------------------------------------------
# Local operator kinds and one-site spinors as explicit 4x4 matrices.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalKind:
    name: str
    two_rank: int
    action: int
    components: dict


@lru_cache(maxsize=1)
def local_kinds() -> dict[str, LocalKind]:
    """The 23 LocalOperatorKinds as exact one-orbital component matrices.

    Taken from the definitions that also generate the C++ LocalAlgebra table
    (local_operator_table.py), so both tables describe the same operators.
    """
    kinds = {}
    for definition in local_operator_table.definitions():
        components = {}
        for q, entries in definition.components.items():
            matrix = Matrix.zeros(4, 4)
            for (row, column), value in entries.items():
                matrix[row, column] = value
            components[q] = matrix
        kinds[definition.kind] = LocalKind(
            definition.kind, definition.two_rank, definition.action, components
        )
    return kinds


def spinors():
    """c+ (2.3) and ctilde (2.4) on one orbital in the determinant basis (3.1)."""
    ladders = local_ladders()
    creation = {1: Matrix(ladders["create_alpha"]), -1: Matrix(ladders["create_beta"])}
    dual = {1: Matrix(ladders["annihilate_beta"]), -1: -Matrix(ladders["annihilate_alpha"])}
    return creation, dual


def couple_matrices(lhs: dict, lhs_rank: int, rhs: dict, rhs_rank: int, target: int) -> dict:
    """[lhs x rhs]^target = sum CG(lhs q, rhs r|target Q) lhs_q rhs_r, (2.8)."""
    result = {}
    for two_q in projections(target):
        total = None
        for lhs_q, lhs_value in lhs.items():
            rhs_q = two_q - lhs_q
            coefficient = convention_cg(lhs_rank, lhs_q, rhs_rank, rhs_q, target, two_q)
            if rhs_q not in rhs or coefficient == 0:
                continue
            term = coefficient * (lhs_value * rhs[rhs_q])
            total = term if total is None else total + term
        result[two_q] = total.applyfunc(simplify)
    return result


def matrix_tensor_adjoint(components: dict, two_rank: int) -> dict:
    """(T_q)^ddagger = (-1)^(k-q) (T_-q)^T for real matrices, (2.5)."""
    return {-two_q: phase(two_rank + two_q) * value.T for two_q, value in components.items()}


def proportionality(member: dict, reference: dict):
    """Exact f with member = f * reference in every component, else None."""
    if set(member) != set(reference):
        return None
    factor = None
    for two_q, value in member.items():
        for entry, base in zip(value, reference[two_q]):
            if base == 0:
                if simplify(entry) != 0:
                    return None
                continue
            ratio = simplify(entry / base)
            if factor is None:
                factor = ratio
            elif simplify(ratio - factor) != 0:
                return None
    return factor


# ---------------------------------------------------------------------------
# (a) Coincident-orbital members of the pair families.
# ---------------------------------------------------------------------------

# Adopted definitions, keyed (pair particle delta, doubled rank).
ONSITE_DEFINITIONS = {
    (2, 0): "A^0_pp = [c+_p x c+_p]^0",
    (2, 2): "A^1_pp = [c+_p x c+_p]^1 = 0",
    (-2, 0): "Abar^0_pp = (A^0_pp)^ddagger",
    (0, 0): "N^0_pp = B^0_pp = -[c+_p x ctilde_p]^0",
    (0, 2): "N^1_pp = B^1_pp = -[c+_p x ctilde_p]^1",
}


def onsite_member(particle_delta: int, two_rank: int) -> dict:
    creation, dual = spinors()
    if particle_delta == 2:
        return couple_matrices(creation, 1, creation, 1, two_rank)
    if particle_delta == -2:
        return matrix_tensor_adjoint(couple_matrices(creation, 1, creation, 1, two_rank), two_rank)
    if particle_delta == 0:
        return {q: -value for q, value in couple_matrices(creation, 1, dual, 1, two_rank).items()}
    raise ValueError("pair particle delta must be -2, 0 or 2")


def seed_action(two_rank: int, right: bool) -> int:
    """SpinDescriptor action of a kind seeded on the scalar: right_spin - left_spin.

    The left recurrence passes (left, right) = (source, target) ranks, the right
    recurrence (target, source); the source is the rank-0 scalar.
    """
    return -two_rank if right else two_rank


def onsite_entries():
    """(particle_delta, two_rank, left kind, right kind, exact factor) per nonzero member."""
    rows = []
    for particle_delta, two_rank in ONSITE_DEFINITIONS:
        member = onsite_member(particle_delta, two_rank)
        if all(value.is_zero_matrix for value in member.values()):
            continue
        selected = {}
        for right in (False, True):
            candidates = [
                (kind.name, factor)
                for kind in local_kinds().values()
                if kind.two_rank == two_rank and kind.action == seed_action(two_rank, right)
                for factor in (proportionality(member, kind.components),)
                if factor is not None
            ]
            if len(candidates) != 1:
                raise AssertionError(f"onsite member {(particle_delta, two_rank)}: {candidates}")
            selected[right] = candidates[0]
        if simplify(selected[False][1] - selected[True][1]) != 0:
            raise AssertionError("onsite factor depends on the orientation")
        rows.append(
            (particle_delta, two_rank, selected[False][0], selected[True][0], selected[False][1])
        )
    return tuple(rows)


# ---------------------------------------------------------------------------
# (b) Adjoint key scales of the Jordan--Wigner-fill construction.
# ---------------------------------------------------------------------------


def _kron(*matrices: Matrix) -> Matrix:
    result = matrices[0]
    for matrix in matrices[1:]:
        result = Matrix(
            result.rows * matrix.rows,
            result.cols * matrix.cols,
            lambda row, col: (
                result[row // matrix.rows, col // matrix.cols]
                * matrix[row % matrix.rows, col % matrix.cols]
            ),
        )
    return result


def _word(kinds: tuple[str, ...]) -> tuple[int, dict]:
    """Ungraded product of one local kind per site; at most one kind carries spin."""
    table = local_kinds()
    spinful = [name for name in kinds if table[name].two_rank != 0]
    if len(spinful) > 1:
        raise ValueError("a construction word has at most one spinful kind")
    two_rank = table[spinful[0]].two_rank if spinful else 0
    return two_rank, {
        two_q: _kron(
            *(table[name].components[two_q if table[name].two_rank else 0] for name in kinds)
        )
        for two_q in projections(two_rank)
    }


_I = "identity"

# Construction words on the block (p, g, q), p < g < q.  The left
# recurrence appends a site after the old block and couples old x site; the right
# recurrence prepends a site and couples site x old (operator_boundary.cpp,
# build_{left,right}_normal_boundary).
CONSTRUCTION = {
    "left": {
        "creation": (("create_fill", "fill", "fill"),),
        "annihilation": (("destroy_fill", "fill", "fill"),),
        "creation_pair": (("create_fill", "fill", _I), (_I, _I, "create")),
        "annihilation_pair": (("destroy_fill", "fill", _I), (_I, _I, "destroy")),
        "neutral_forward": (("create_fill", "fill", _I), (_I, _I, "destroy")),
        "neutral_reversed": (("destroy_fill", "fill", _I), (_I, _I, "create")),
    },
    "right": {
        "creation": (("fill", "fill", "create"),),
        "annihilation": (("fill", "fill", "destroy"),),
        "creation_pair": (("create_fill", _I, _I), (_I, "fill", "create")),
        "annihilation_pair": (("destroy_fill", _I, _I), (_I, "fill", "destroy")),
        "neutral_forward": (("create_fill", _I, _I), (_I, "fill", "destroy")),
        "neutral_reversed": (("destroy_fill", _I, _I), (_I, "fill", "create")),
    },
}


def construction(orientation: str, member: str, two_rank: int) -> dict:
    words = CONSTRUCTION[orientation][member]
    if len(words) == 1:
        return _word(words[0])[1]
    (first_rank, first), (second_rank, second) = _word(words[0]), _word(words[1])
    return couple_matrices(first, first_rank, second, second_rank, two_rank)


def _onsite(particle_delta: int, two_rank: int, right: bool) -> dict:
    for delta, rank, left_kind, right_kind, factor in onsite_entries():
        if (delta, rank) == (particle_delta, two_rank):
            kind = local_kinds()[right_kind if right else left_kind]
            return {q: factor * value for q, value in kind.components.items()}
    raise KeyError((particle_delta, two_rank))


def local_kind_adjoints():
    """(kind, adjoint kind, sign) with kind^ddagger = sign * adjoint kind, (2.5)."""
    pairs = (
        ("create_fill", "destroy_fill"),
        ("destroy_fill", "create_fill"),
        ("create", "destroy"),
        ("destroy", "create"),
        ("fill", "fill"),
        ("identity", "identity"),
    )
    table = local_kinds()
    rows = []
    for name, partner in pairs:
        kind = table[name]
        sign = proportionality(
            matrix_tensor_adjoint(kind.components, kind.two_rank), table[partner].components
        )
        if sign not in (1, -1):
            raise AssertionError(f"{name} has no signed adjoint partner")
        rows.append((name, partner, sign))
    return tuple(rows)


def _scale(derived: dict, stored: dict, two_rank: int):
    scale = proportionality(derived, matrix_tensor_adjoint(stored, two_rank))
    if scale is None:
        raise AssertionError("derived member is not proportional to the stored adjoint")
    return scale


def adjoint_scale_entries():
    """(stored particle delta, coincident, two_rank, s): derived = s * stored^ddagger."""
    offsite = (
        (1, 1, "creation", "annihilation"),
        (2, 0, "creation_pair", "annihilation_pair"),
        (2, 2, "creation_pair", "annihilation_pair"),
        (0, 0, "neutral_forward", "neutral_reversed"),
        (0, 2, "neutral_forward", "neutral_reversed"),
    )
    rows = []
    for stored_delta, two_rank, stored, derived in offsite:
        scales = {
            _scale(
                construction(orientation, derived, two_rank),
                construction(orientation, stored, two_rank),
                two_rank,
            )
            for orientation in ("left", "right")
        }
        if len(scales) != 1:
            raise AssertionError("adjoint scale depends on the orientation")
        rows.append((stored_delta, False, two_rank, scales.pop()))
    for stored_delta, derived_delta, two_rank in ((2, -2, 0), (0, 0, 0), (0, 0, 2)):
        scales = {
            _scale(
                _onsite(derived_delta, two_rank, right),
                _onsite(stored_delta, two_rank, right),
                two_rank,
            )
            for right in (False, True)
        }
        if len(scales) != 1:
            raise AssertionError("coincident adjoint scale depends on the orientation")
        rows.append((stored_delta, True, two_rank, scales.pop()))
    if any(row[3] not in (1, -1) for row in rows):
        raise AssertionError("an adjoint key scale is not a sign")
    return tuple(sorted(rows))


# ---------------------------------------------------------------------------
# Rendering.
# ---------------------------------------------------------------------------


def _header(name: str) -> list[str]:
    return [
        f"// Generated by tools/su2_local_oracle/generate_conventions.py: {name}.",
        "// Do not edit; regenerate and check with --check.",
    ]


def render_onsite_cpp() -> bytes:
    lines = _header("coincident-orbital pair members")
    lines.append("// {particle_delta, two_rank, left kind, right kind, factor, 1/factor}")
    for particle_delta, two_rank, left_kind, right_kind, factor in onsite_entries():
        exact = Surd.from_sympy(factor)
        reciprocal = Surd.from_sympy(1 / factor)
        lines.append(
            f"    {{{particle_delta}, {two_rank}, LocalOperatorKind::{left_kind}, "
            f"LocalOperatorKind::{right_kind}, {exact.hex()}, {reciprocal.hex()}}}, "
            f"// {ONSITE_DEFINITIONS[(particle_delta, two_rank)]} = {factor} x "
            + (left_kind if left_kind == right_kind else f"{left_kind}|{right_kind}")
        )
    return ("\n".join(lines) + "\n").encode()


def render_adjoint_scale_cpp() -> bytes:
    lines = _header("adjoint key scales")
    lines.append("// {stored particle_delta, coincident, two_rank, scale}")
    for stored_delta, coincident, two_rank, scale in adjoint_scale_entries():
        lines.append(
            f"    {{{stored_delta}, {str(coincident).lower()}, {two_rank}, "
            f"{Surd.from_sympy(scale).hex()}}},"
        )
    return ("\n".join(lines) + "\n").encode()


def render_adjoint_factor_cpp() -> bytes:
    lines = _header("reduced-adjoint factor reference")
    lines.append("// {two_rank, source twoS, target twoS, left factor, right factor}")
    for two_k, source, target, left, right in adjoint_factor_entries():
        lines.append(
            f"    {{{two_k}, {source}, {target}, {left.hex()}, {right.hex()}}}, "
            f"// {left.sympy()} | {right.sympy()}"
        )
    return ("\n".join(lines) + "\n").encode()

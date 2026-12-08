"""Exact structural transition and closure scales for the complementary-operator backend.

Every scale here is a closed exact expression in the frozen cut-projection weights of
``projection`` (and, for right singles, its frozen three-factor tree changes).
The weights are keyed by the active local ranks, the doubled source path and the active
cut, so each scale is site independent: it depends only on that key, a second active
cut, the projected intermediate rank and, for closures, the basis of the outside pair.
The key domain is the reachable leg shapes of each family inside the projection domain.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import defaultdict
from dataclasses import dataclass
from functools import cache

from sympy import Float, Integer, simplify

from tools.su2_canonical_codegen.project import fusion_paths, project_scalar_path
from tools.su2_rdm_codegen.conventions import triangle

from .conventions import onsite_entries
from .projection import (
    MAX_ACTIVE_FACTORS,
    ROOT,
    TreeKey,
    projection_entries,
    tree_entries,
)

# Family and outside-pair codes are part of the C++ table key.
LEFT_SINGLE, RIGHT_SINGLE, LEFT_SCALAR, LEFT_CLOSURE, RIGHT_CLOSURE, RIGHT_SCALAR = range(6)
FAMILY_NAMES = (
    "left_single",
    "right_single",
    "left_scalar",
    "left_closure",
    "right_closure",
    "right_scalar",
)
DISTINCT, ONSITE_NEUTRAL, ONSITE_CHARGE = range(3)

# Active-rank words of an elementary leg group: one leg is a rank-1 factor; two legs on
# one site reduce to a rank-0 (removed) or rank-2 factor; three legs on one site reduce
# to a rank-1 factor.
TWO_LEG_SHAPES = ((), (1, 1), (2,))
THREE_LEG_SHAPES = ((1,), (1, 1, 1), (1, 2), (2, 1))


@dataclass(frozen=True, order=True)
class ScaleKey:
    family: int
    ranks: tuple[int, ...]
    source_path: tuple[int, ...]
    outer_cut: int
    inner_cut: int
    outside: int


@cache
def _weights() -> dict:
    """Projection weights grouped by ``(ranks, source_path, cut)``."""
    grouped = defaultdict(list)
    for key, value in projection_entries():
        grouped[(key.ranks, key.source_path, key.cut)].append(value)
    return dict(grouped)


@cache
def _trees() -> dict:
    return dict(tree_entries())


def _components(ranks, path, cut):
    return _weights()[(ranks, path, cut)]


def _tree(a: int, b: int, c: int, ab: int, bc: int, total: int):
    if not all(
        (triangle(a, b, ab), triangle(ab, c, total), triangle(b, c, bc), triangle(a, bc, total))
    ):
        return Integer(0)
    return _trees()[TreeKey(a, b, c, ab, bc, total)]


def _basis_ratio(outside: int, two_rank: int):
    """Exact ratio of the public pair basis to the projected coupled pair (outside pair).

    Distinct-orbital pairs are the coupled pair itself. A coincident-orbital pair is
    stored as factor x local kind (conventions.onsite_entries), so the
    ratio is the reciprocal of that derived factor.
    """
    if outside == DISTINCT:
        return Integer(1)
    particle_deltas = (2, -2) if outside == ONSITE_CHARGE else (0,)
    factors = {
        simplify(factor)
        for delta, rank, _left, _right, factor in onsite_entries()
        if delta in particle_deltas and rank == two_rank
    }
    if len(factors) != 1:
        raise AssertionError(f"no unique onsite factor for outside={outside}, rank={two_rank}")
    return simplify(1 / factors.pop())


def _unique_ratio(numerators, denominators):
    ratios = {simplify(n / d) for n in numerators for d in denominators}
    if len(ratios) != 1:
        raise AssertionError(f"structural ratio is not unique: {ratios}")
    return ratios.pop()


def left_single_rows(ranks, path, final_cut, pair_cut):
    """``final.weight / pair.weight`` per pair rank (Sharma-Chan Eq. (33) projection)."""
    finals = _components(ranks, path, final_cut)
    if any(final.two_rank != 1 for final in finals):
        raise AssertionError("single complement is not a doublet")
    rows = {}
    for rank in sorted({pair.two_rank for pair in _components(ranks, path, pair_cut)}):
        pairs = [
            pair.weight for pair in _components(ranks, path, pair_cut) if pair.two_rank == rank
        ]
        rows[rank] = _unique_ratio([final.weight for final in finals], pairs)
    return rows


def left_scalar_rows(ranks, path, final_cut, single_cut):
    """``final.weight / single.weight`` for the doublet single."""
    finals = _components(ranks, path, final_cut)
    if any(final.two_rank != 0 for final in finals):
        raise AssertionError("scalar complement is not scalar")
    singles = [
        single.weight for single in _components(ranks, path, single_cut) if single.two_rank == 1
    ]
    return {1: _unique_ratio([final.weight for final in finals], singles)} if singles else {}


def right_scalar_rows(ranks, path, final_cut, single_cut):
    """``V(mu) / single.weight`` with ``V`` the final scalar in the ``a x (rest)_1`` basis.

    The right scalar is built as ``[a x single]_0`` from the injection factor ``a`` and the
    doublet single at the inner cut, which stores ``sum_mu W(inner, mu) R_mu``. Each final
    component (all factors right of the outer cut) is projected at the inner cut; the
    resulting coefficient ``V(mu)`` of ``[a x R_mu]_0`` divided by ``W(inner, mu)`` must be
    one ratio for every ``mu``.
    """
    finals = _components(ranks, path, final_cut)
    if final_cut != 0 or any(final.two_rank != 0 or final.left_path for final in finals):
        raise AssertionError("right scalar complement is not a scalar right of its cut")
    singles = {
        (single.left_path, single.right_path): single.weight
        for single in _components(ranks, path, single_cut)
    }
    if not singles or any(left[-1] != 1 for left, _ in singles):
        raise AssertionError("right scalar single is not a doublet")
    projected = defaultdict(lambda: Integer(0))
    for final in finals:
        for edge in project_scalar_path(ranks, final.right_path, single_cut):
            component = edge.component
            projected[(component.left_path, component.right_path)] += final.weight * edge.weight
    if {key for key, value in projected.items() if simplify(value) != 0} != set(singles):
        raise AssertionError("right scalar final and single have different supports")
    return {1: _unique_ratio([projected[key] / singles[key] for key in singles], [Integer(1)])}


def right_single_rows(ranks, path, final_cut, pair_cut):
    """Recouple ``((a b)_ab c)_1`` to ``(a (b c)_bc)_1`` and divide by the pair weight."""
    a, b, c = ranks[final_cut:]
    finals = _components(ranks, path, final_cut)
    if any(final.two_rank != 1 for final in finals):
        raise AssertionError("right single complement is not a doublet")
    rows = {}
    for pair in _components(ranks, path, pair_cut):
        if pair.two_rank in rows:
            raise AssertionError("right single pair rank has several projected paths")
        desired = sum(
            (
                final.weight * _tree(a, b, c, final.right_path[1], pair.two_rank, 1)
                for final in finals
            ),
            Integer(0),
        )
        rows[pair.two_rank] = simplify(desired / pair.weight)
    return rows


def left_closure_rows(ranks, path, next_cut, old_cut, outside):
    """``sum W(next, prefix rank r) / (sum W(old, rank r) * beta_outside(r))``."""
    numerator = defaultdict(lambda: Integer(0))
    for component in _components(ranks, path, next_cut):
        rank = component.left_path[old_cut - 1] if old_cut else 0
        numerator[rank] += component.weight
    rows = {}
    for rank, value in numerator.items():
        denominator = sum(
            (c.weight for c in _components(ranks, path, old_cut) if c.two_rank == rank),
            Integer(0),
        )
        if denominator == 0:
            raise AssertionError("left closure has no public pair component")
        rows[rank] = simplify(value / (denominator * _basis_ratio(outside, rank)))
    return rows


def right_closure_rows(ranks, path, next_cut, old_cut, outside):
    """``1 / (sum W(old, r) * beta_outside(r))`` with ``r`` the source rank after the site."""
    rank = path[old_cut - 1] if old_cut else 0
    denominator = sum(
        (c.weight for c in _components(ranks, path, old_cut) if c.two_rank == rank), Integer(0)
    )
    if denominator == 0:
        raise AssertionError("right closure has no public pair component")
    return {rank: simplify(1 / (denominator * _basis_ratio(outside, rank)))}


def _scalar_paths(ranks):
    if len(ranks) > MAX_ACTIVE_FACTORS:
        return ()
    if not ranks:
        return ((),)
    return tuple(path for path in fusion_paths(ranks) if path[-1] == 0)


def _onsite_bases(site_ranks):
    """Outside-pair bases of two legs reduced on one site."""
    return (ONSITE_NEUTRAL, ONSITE_CHARGE) if site_ranks == () else (ONSITE_NEUTRAL,)


def structural_keys():
    """Every reachable family key: the leg shapes the C++ compilers admit, all scalar paths."""
    keys = []
    for prefix in TWO_LEG_SHAPES:
        # left single: 2-leg prefix | injection | external single.
        ranks = prefix + (1, 1)
        keys += [(LEFT_SINGLE, ranks, len(ranks) - 1, len(ranks) - 2, DISTINCT)]
        # left closure, single: 2-leg prefix | site (1 leg) | external single.
        keys += [(LEFT_CLOSURE, ranks, len(prefix) + 1, len(prefix), DISTINCT)]
        # right closure, single, suffix reduced on one site: external | site | suffix.
        if len(prefix) != 2:
            ranks = (1, 1) + prefix
            keys += [(RIGHT_CLOSURE, ranks, 1, 2, DISTINCT)]
        for site in ((), (2,)):
            # scalar closures: 2-leg prefix with both outside legs reduced on the site.
            for outside in _onsite_bases(site):
                ranks = prefix + site
                keys += [(LEFT_CLOSURE, ranks, len(ranks), len(prefix), outside)]
                ranks = site + prefix
                keys += [(RIGHT_CLOSURE, ranks, 0, len(site), outside)]
    for prefix in THREE_LEG_SHAPES:
        ranks = prefix + (1,)
        keys += [(LEFT_SCALAR, ranks, len(ranks), len(ranks) - 1, DISTINCT)]
        # right scalar: injection | 3-leg suffix, the mirror of the left scalar.
        keys += [(RIGHT_SCALAR, (1,) + prefix, 0, 1, DISTINCT)]
    keys += [(RIGHT_SINGLE, (1, 1, 1, 1), 1, 2, DISTINCT)]
    return tuple(
        ScaleKey(family, ranks, path, outer, inner, outside)
        for family, ranks, outer, inner, outside in sorted(set(keys))
        for path in _scalar_paths(ranks)
    )


_ROWS = {
    LEFT_SINGLE: lambda k: left_single_rows(k.ranks, k.source_path, k.outer_cut, k.inner_cut),
    RIGHT_SINGLE: lambda k: right_single_rows(k.ranks, k.source_path, k.outer_cut, k.inner_cut),
    LEFT_SCALAR: lambda k: left_scalar_rows(k.ranks, k.source_path, k.outer_cut, k.inner_cut),
    LEFT_CLOSURE: lambda k: left_closure_rows(
        k.ranks, k.source_path, k.outer_cut, k.inner_cut, k.outside
    ),
    RIGHT_CLOSURE: lambda k: right_closure_rows(
        k.ranks, k.source_path, k.outer_cut, k.inner_cut, k.outside
    ),
    RIGHT_SCALAR: lambda k: right_scalar_rows(k.ranks, k.source_path, k.outer_cut, k.inner_cut),
}


def _padded_tuple(values: tuple[int, ...]) -> tuple[int, ...]:
    return values + (0,) * (MAX_ACTIVE_FACTORS - len(values))


def _cpp_order(item):
    key, two_rank, _ = item
    return (
        key.family,
        len(key.ranks),
        _padded_tuple(key.ranks),
        _padded_tuple(key.source_path),
        key.outer_cut,
        key.inner_cut,
        key.outside,
        two_rank,
    )


@cache
def scale_entries():
    """Exact scales in the C++ key order; an exact zero stays an explicit entry."""
    result = []
    for key in structural_keys():
        for two_rank, value in _ROWS[key.family](key).items():
            value = simplify(value)
            if value.atoms(Float):
                raise AssertionError("structural scale contains a Float")
            result.append((key, two_rank, value))
    return tuple(sorted(result, key=_cpp_order))


def _binary64(value: object):
    number = float(value.evalf(60))
    bits = struct.unpack(">Q", struct.pack(">d", number))[0]
    return number.hex(), f"{bits:016x}"


def _padded(values: tuple[int, ...]) -> str:
    return "{" + ", ".join(str(item) for item in _padded_tuple(values)) + "}"


def render_cpp() -> bytes:
    lines = ["// Generated by tools.su2_local_oracle.generate_transitions; do not edit."]
    for key, two_rank, value in scale_entries():
        hexadecimal, _ = _binary64(value)
        lines.append(
            "    {{"
            f"{key.family}, {len(key.ranks)}, {_padded(key.ranks)}, {_padded(key.source_path)}, "
            f"{key.outer_cut}, {key.inner_cut}, {key.outside}"
            f"}}, {{{two_rank}, {hexadecimal}}}}},"
        )
    return ("\n".join(lines) + "\n").encode()


def build_manifest():
    values = []
    for key, two_rank, value in scale_entries():
        hexadecimal, bits = _binary64(value)
        values.append(
            {
                "key": {
                    "family": FAMILY_NAMES[key.family],
                    "ranks": list(key.ranks),
                    "source_path": list(key.source_path),
                    "outer_cut": key.outer_cut,
                    "inner_cut": key.inner_cut,
                    "outside": ("distinct", "onsite_neutral", "onsite_charge")[key.outside],
                },
                "two_rank": two_rank,
                "exact": str(value),
                "binary64": hexadecimal,
                "bits": bits,
            }
        )
    source_files = (
        ROOT / "tools/su2_rdm_codegen/conventions.py",
        ROOT / "tools/su2_canonical_codegen/project.py",
        ROOT / "tools/su2_local_oracle/projection.py",
        ROOT / "tools/su2_local_oracle/transitions.py",
    )
    manifest = {
        "schema": 1,
        "provenance": {
            "classification": "exact closed forms in the frozen cut projection",
            "sources": [
                {
                    "work": "Sharma and Chan spin-adapted DMRG",
                    "arxiv": "1408.5039",
                    "equations": ["33", "Table II"],
                },
                {
                    "work": "McCulloch and Gulacsi non-Abelian DMRG",
                    "arxiv": "cond-mat/0012319",
                    "equations": ["8"],
                },
            ],
            "restricted_implementation_source_used": False,
        },
        "derivations": {
            "left_single": "W(outer, final) / W(inner, pair rank r)",
            "left_scalar": "W(outer, final) / W(inner, doublet single)",
            "right_single": "sum_final W(outer, final) T(a,b,c; ab_final, r, 1) / W(inner, r)",
            "left_closure": "sum W(outer, prefix rank r) / (sum W(inner, r) beta_outside(r))",
            "right_closure": "1 / (sum W(inner, r) beta_outside(r)), r = source rank after site",
            "right_scalar": "sum_final W(outer, final) P(final -> a x mu at inner) / W(inner, mu)",
            "beta_outside": "distinct 1; onsite neutral sqrt(2) (r=0) or 1 (r=2); onsite charge "
            "1/sqrt(2)",
        },
        "domain": {
            "two_leg_shapes": [list(shape) for shape in TWO_LEG_SHAPES],
            "three_leg_shapes": [list(shape) for shape in THREE_LEG_SHAPES],
            "maximum_active_factors": MAX_ACTIVE_FACTORS,
        },
        "exact_zero_policy": "emitted as exact 0; consumers skip it without a threshold",
        "runtime_contract": {"lookup_miss": "hard failure", "fallback": False},
        "generator_sources": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        },
        "entry_count": len(values),
        "entries": values,
    }
    semantic = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["semantic_sha256"] = hashlib.sha256(semantic).hexdigest()
    return manifest


def render_json() -> bytes:
    return (json.dumps(build_manifest(), sort_keys=True, separators=(",", ":")) + "\n").encode()

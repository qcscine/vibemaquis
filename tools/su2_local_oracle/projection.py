"""Frozen exact cut projections for the complementary-operator backend.

The source paths contain at most four elementary fermion legs.  CAR reduction can
place several legs on one site, so a local factor has doubled rank 0, 1, or 2.
Rank-zero factors do not change a coupling path and are removed from the table key;
production expands them back into the full site path after lookup.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from sympy import Float, Integer, simplify, sqrt

from tools.su2_canonical_codegen.project import (
    fusion_paths,
    project_scalar_path,
    reconstruct,
    state_vector,
)
from tools.su2_rdm_codegen.conventions import cg, six_j, triangle

MAX_ACTIVE_FACTORS = 4
MAX_LOCAL_TWO_RANK = 2
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, order=True)
class ProjectionKey:
    ranks: tuple[int, ...]
    source_path: tuple[int, ...]
    cut: int


@dataclass(frozen=True, order=True)
class ProjectionValue:
    two_rank: int
    left_path: tuple[int, ...]
    right_path: tuple[int, ...]
    weight: object


@dataclass(frozen=True, order=True)
class TreeKey:
    a: int
    b: int
    c: int
    ab: int
    bc: int
    total: int


def _compact_path(path: tuple[int, ...], ranks: tuple[int, ...]) -> tuple[int, ...]:
    return () if not ranks else path


def projection_entries():
    result: list[tuple[ProjectionKey, ProjectionValue]] = []
    for length in range(MAX_ACTIVE_FACTORS + 1):
        rank_words = (
            ((),) if length == 0 else product(range(1, MAX_LOCAL_TWO_RANK + 1), repeat=length)
        )
        for ranks in rank_words:
            paths = ((),) if not ranks else fusion_paths(ranks)
            for source_path in paths:
                if ranks and source_path[-1] != 0:
                    continue
                for cut in range(length + 1):
                    if not ranks:
                        values = ((0, (), (), Integer(1)),)
                    else:
                        edges = project_scalar_path(ranks, source_path, cut)
                        if reconstruct(ranks, cut, edges) != state_vector(ranks, source_path):
                            raise AssertionError("cut projection does not reconstruct exactly")
                        values = tuple(
                            (
                                edge.component.two_rank,
                                _compact_path(edge.component.left_path, ranks[:cut]),
                                _compact_path(edge.component.right_path, ranks[cut:]),
                                simplify(edge.weight),
                            )
                            for edge in edges
                        )
                    key = ProjectionKey(ranks, source_path, cut)
                    for two_rank, left_path, right_path, weight in values:
                        if weight.atoms(Float):
                            raise AssertionError("projection table contains a Float")
                        result.append(
                            (key, ProjectionValue(two_rank, left_path, right_path, weight))
                        )
    return tuple(
        sorted(
            result,
            key=lambda item: (
                len(item[0].ranks),
                item[0].ranks + (0,) * (MAX_ACTIVE_FACTORS - len(item[0].ranks)),
                item[0].source_path + (0,) * (MAX_ACTIVE_FACTORS - len(item[0].source_path)),
                item[0].cut,
                item[1].two_rank,
                item[1].left_path,
                item[1].right_path,
            ),
        )
    )


def direct_tree_recoupling(key: TreeKey):
    """Exact magnetic overlap between ``((a b)ab c)total`` and ``(a (b c)bc)total``."""
    result = Integer(0)
    magnetic = key.total
    for ma in range(-key.a, key.a + 1, 2):
        for mb in range(-key.b, key.b + 1, 2):
            for mc in range(-key.c, key.c + 1, 2):
                mab = ma + mb
                mbc = mb + mc
                if mab + mc != magnetic or ma + mbc != magnetic:
                    continue
                result += (
                    cg(key.a, ma, key.b, mb, key.ab, mab)
                    * cg(key.ab, mab, key.c, mc, key.total, magnetic)
                    * cg(key.b, mb, key.c, mc, key.bc, mbc)
                    * cg(key.a, ma, key.bc, mbc, key.total, magnetic)
                )
    return simplify(result)


def six_j_tree_recoupling(key: TreeKey):
    exponent_twice = key.a + key.b + key.c + key.total
    if exponent_twice % 2:
        raise AssertionError("admissible recoupling has a half-integral phase exponent")
    phase = Integer(-1) ** (exponent_twice // 2)
    return simplify(
        phase
        * sqrt((key.ab + 1) * (key.bc + 1))
        * six_j(key.a, key.b, key.ab, key.c, key.total, key.bc)
    )


def tree_entries():
    result = []
    for a, b, c in product(range(MAX_LOCAL_TWO_RANK + 1), repeat=3):
        for ab in range(a + b + 1):
            for bc in range(b + c + 1):
                for total in range(a + b + c + 1):
                    key = TreeKey(a, b, c, ab, bc, total)
                    if not all(
                        (
                            triangle(a, b, ab),
                            triangle(ab, c, total),
                            triangle(b, c, bc),
                            triangle(a, bc, total),
                        )
                    ):
                        continue
                    direct = direct_tree_recoupling(key)
                    if simplify(direct - six_j_tree_recoupling(key)) != 0:
                        raise AssertionError(f"direct/6j tree disagreement for {key}")
                    if direct.atoms(Float):
                        raise AssertionError("tree table contains a Float")
                    result.append((key, direct))
    return tuple(sorted(result))


def _binary64(value: object):
    number = float(value.evalf(25))
    bits = struct.unpack(">Q", struct.pack(">d", number))[0]
    return number.hex(), f"{bits:016x}"


def _padded(values: tuple[int, ...]) -> str:
    items = values + (0,) * (MAX_ACTIVE_FACTORS - len(values))
    return "{" + ", ".join(str(item) for item in items) + "}"


def render_cpp() -> bytes:
    lines = [
        "// Generated by tools.su2_local_oracle.generate_projection; do not edit.",
        "#if defined(VM_PROJECTION_ROWS)",
    ]
    for key, value in projection_entries():
        hexadecimal, _ = _binary64(value.weight)
        lines.append(
            "    {{"
            f"{len(key.ranks)}, {_padded(key.ranks)}, {_padded(key.source_path)}, {key.cut}"
            "}, {"
            f"{value.two_rank}, {len(value.left_path)}, {_padded(value.left_path)}, "
            f"{len(value.right_path)}, {_padded(value.right_path)}, {hexadecimal}"
            "}},"
        )
    lines.extend(("#elif defined(VM_TREE_ROWS)", "// Three-factor tree changes."))
    for key, value in tree_entries():
        hexadecimal, _ = _binary64(value)
        fields = ", ".join(str(item) for item in key.__dict__.values())
        lines.append(f"    {{{{{fields}}}, {hexadecimal}}},")
    lines.append("#endif")
    return ("\n".join(lines) + "\n").encode()


def build_manifest():
    projections = []
    for key, value in projection_entries():
        hexadecimal, bits = _binary64(value.weight)
        projections.append(
            {
                "key": {
                    "ranks": list(key.ranks),
                    "source_path": list(key.source_path),
                    "cut": key.cut,
                },
                "value": {
                    "two_rank": value.two_rank,
                    "left_path": list(value.left_path),
                    "right_path": list(value.right_path),
                    "exact": str(value.weight),
                    "binary64": hexadecimal,
                    "bits": bits,
                },
            }
        )
    trees = []
    for key, value in tree_entries():
        hexadecimal, bits = _binary64(value)
        trees.append(
            {
                "key": list(key.__dict__.values()),
                "exact": str(value),
                "binary64": hexadecimal,
                "bits": bits,
            }
        )
    source_files = (
        ROOT / "tools/su2_rdm_codegen/conventions.py",
        ROOT / "tools/su2_canonical_codegen/project.py",
        ROOT / "tools/su2_local_oracle/projection.py",
    )
    manifest = {
        "schema": 1,
        "provenance": {
            "classification": "project-derived exact translation of literature SU(2) product laws",
            "sources": [
                {
                    "work": "Sharma and Chan spin-adapted DMRG",
                    "arxiv": "1408.5039",
                    "equations": ["33", "Table II", "A4-A8"],
                },
                {
                    "work": "McCulloch and Gulacsi non-Abelian DMRG",
                    "arxiv": "cond-mat/0012319",
                    "equations": ["8"],
                },
                {
                    "work": "Wouters PhD thesis",
                    "arxiv": "1405.1225",
                    "equations": ["2.31", "2.35", "3.49-3.55"],
                },
            ],
            "restricted_implementation_source_used": False,
        },
        "domain": {
            "maximum_active_factors": MAX_ACTIVE_FACTORS,
            "maximum_local_two_rank": MAX_LOCAL_TWO_RANK,
            "rank_zero_policy": "remove before lookup and expand without changing the running rank",
        },
        "projection_derivation": "exact magnetic CG basis overlap with exact reconstruction",
        "tree_derivations": [
            "exact magnetic CG overlap",
            "Wigner 6j recoupling identity",
        ],
        "runtime_contract": {"lookup_miss": "hard failure", "fallback": False},
        "generator_sources": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        },
        "projection_entry_count": len(projections),
        "tree_entry_count": len(trees),
        "projections": projections,
        "tree_recouplings": trees,
    }
    semantic = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["semantic_sha256"] = hashlib.sha256(semantic).hexdigest()
    return manifest


def render_json() -> bytes:
    return (json.dumps(build_manifest(), sort_keys=True, separators=(",", ":")) + "\n").encode()

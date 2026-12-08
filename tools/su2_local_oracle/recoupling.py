"""Exact recoupling oracle over 2S <= 32 for the runtime recoupling (test only)."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

from sympy import Float, simplify, sqrt

from tools.su2_rdm_codegen.conventions import nine_j, triangle

from .storage import extract, left_storage, magnetic, right_storage, rme_storage
from .surd import Surd, cg

MAX_TWO_SPIN = 32
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, order=True)
class RecouplingKey:
    ket_left: int
    ket_right: int
    incoming_rank: int
    local_rank: int
    outgoing_rank: int
    bra_left: int
    bra_right: int


def nine_j_route(key: RecouplingKey):
    a, c, d, e, f, g, i = (
        key.ket_left,
        key.ket_right,
        key.incoming_rank,
        key.local_rank,
        key.outgoing_rank,
        key.bra_left,
        key.bra_right,
    )
    b, h = abs(a - c), abs(g - i)
    return simplify(sqrt((i + 1) * (a + 1) * (h + 1) * (f + 1)) * nine_j(a, b, c, d, e, f, g, h, i))


def _composite_components(ket, bra, operator, site, two_rank, site_first, couple_states):
    """Components of [old x site]^J (old first) or [site x old]^J (site first).

    ``couple_states(m_old, m_site)`` gives (state projection, CG of the state coupling)
    for the ket or bra labels; operator and site components are explicit storage-map
    matrices of the old block and the local operator.
    """
    (two_k, old), (two_l, local) = operator, site
    components: dict[tuple[int, int, int], Surd] = {}
    for (two_q, m_old_bra, m_old_ket), old_value in old.items():
        for (two_r, m_site_bra, m_site_ket), site_value in local.items():
            m_ket, ket_coupling = couple_states(ket, m_old_ket, m_site_ket)
            m_bra, bra_coupling = couple_states(bra, m_old_bra, m_site_bra)
            if ket_coupling.is_zero() or bra_coupling.is_zero():
                continue
            two_total = two_q + two_r
            coupling = (
                cg(two_l, two_r, two_k, two_q, two_rank, two_total)
                if site_first
                else cg(two_k, two_q, two_l, two_r, two_rank, two_total)
            )
            if coupling.is_zero():
                continue
            label = (two_total, m_bra, m_ket)
            components[label] = components.get(label, Surd()) + (
                ket_coupling * bra_coupling * coupling * old_value * site_value
            )
    return components


def left_six_cg_route(key: RecouplingKey) -> Surd:
    """Left reading: old block (L) x local (2.2), (W, s) -> j, extracted with (L)."""
    a, c, d, e, f, g, i = (
        key.ket_left,
        key.ket_right,
        key.incoming_rank,
        key.local_rank,
        key.outgoing_rank,
        key.bra_left,
        key.bra_right,
    )
    b, h = abs(a - c), abs(g - i)

    def couple_states(state, m_old, m_site):
        old_spin, site_spin, total = state
        m_total = m_old + m_site
        return m_total, cg(old_spin, m_old, site_spin, m_site, total, m_total)

    components = _composite_components(
        (a, b, c),
        (g, h, i),
        (d, magnetic(left_storage, d, a, g)),
        (e, magnetic(rme_storage, e, b, h)),
        f,
        False,
        couple_states,
    )
    return extract(left_storage, components, f, c, i) if components else Surd()


def right_six_cg_route(key: RecouplingKey) -> Surd:
    """Right reading: local (2.2) x old block (R), (j, s) -> W, extracted with (R)."""
    a, c, d, e, f, g, i = (
        key.ket_left,
        key.ket_right,
        key.incoming_rank,
        key.local_rank,
        key.outgoing_rank,
        key.bra_left,
        key.bra_right,
    )
    b, h = abs(a - c), abs(g - i)

    def couple_states(state, m_old, m_site):
        new_spin, site_spin, old_spin = state
        m_new = m_old - m_site
        return m_new, cg(new_spin, m_new, site_spin, m_site, old_spin, m_old)

    components = _composite_components(
        (a, b, c),
        (g, h, i),
        (f, magnetic(right_storage, f, c, i)),
        (e, magnetic(rme_storage, e, b, h)),
        d,
        True,
        couple_states,
    )
    return extract(right_storage, components, d, a, g) if components else Surd()


def keys(max_two_spin: int = MAX_TWO_SPIN):
    for ket_left in range(max_two_spin + 1):
        for ket_right in range(max_two_spin + 1):
            ket_physical = abs(ket_left - ket_right)
            if ket_physical > 1 or not triangle(ket_left, ket_physical, ket_right):
                continue
            for incoming_rank in range(3):
                for local_rank in range(3):
                    for outgoing_rank in range(3):
                        if not triangle(incoming_rank, local_rank, outgoing_rank):
                            continue
                        for bra_left in range(max_two_spin + 1):
                            for bra_right in range(max_two_spin + 1):
                                bra_physical = abs(bra_left - bra_right)
                                key = RecouplingKey(
                                    ket_left,
                                    ket_right,
                                    incoming_rank,
                                    local_rank,
                                    outgoing_rank,
                                    bra_left,
                                    bra_right,
                                )
                                if bra_physical > 1:
                                    continue
                                if all(
                                    (
                                        triangle(bra_left, bra_physical, bra_right),
                                        triangle(ket_left, incoming_rank, bra_left),
                                        triangle(ket_physical, local_rank, bra_physical),
                                        triangle(ket_right, outgoing_rank, bra_right),
                                    )
                                ):
                                    yield key


def entries(max_two_spin: int = MAX_TWO_SPIN, verify_six_cg: bool = False):
    result = []
    for key in keys(max_two_spin):
        value = nine_j_route(key)
        if value.atoms(Float):
            raise AssertionError("recoupling table contains a floating-point atom")
        if verify_six_cg:
            exact = Surd.from_sympy(value)
            if left_six_cg_route(key) != exact or right_six_cg_route(key) != exact:
                raise AssertionError(f"9j/six-CG disagreement for {key}")
        result.append((key, value))
    return tuple(result)


def _binary64(value: object):
    number = float(value.evalf(25))
    bits = struct.unpack(">Q", struct.pack(">d", number))[0]
    return number.hex(), f"{bits:016x}"


def build_manifest(verify_six_cg: bool = False):
    values = []
    for key, value in entries(verify_six_cg=verify_six_cg):
        hexadecimal, bits = _binary64(value)
        values.append(
            {
                "key": list(key.__dict__.values()),
                "exact": str(value),
                "binary64": hexadecimal,
                "bits": bits,
            }
        )
    manifest = {
        "schema": 1,
        "max_two_spin": MAX_TWO_SPIN,
        "local_and_operator_rank_bound": 2,
        "route_9j": "sqrt((bra_right+1)(ket_left+1)(bra_physical+1)(outgoing_rank+1))*W9j",
        "independent_route": (
            "six Clebsch-Gordan tensors contracted under the adopted left (L) and right (R) "
            "storage maps, with no normalization ratio"
        ),
        "entry_count": len(values),
        "generator_sources": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                ROOT / "tools/su2_rdm_codegen/conventions.py",
                ROOT / "tools/su2_local_oracle/recoupling.py",
                ROOT / "tools/su2_local_oracle/storage.py",
                ROOT / "tools/su2_local_oracle/surd.py",
            )
        },
        "entries": values,
    }
    semantic = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["semantic_sha256"] = hashlib.sha256(semantic).hexdigest()
    return manifest


def render_json() -> bytes:
    return (json.dumps(build_manifest(), sort_keys=True, separators=(",", ":")) + "\n").encode()


def render_cpp() -> bytes:
    lines = []
    for key, value in entries():
        hexadecimal, _ = _binary64(value)
        fields = ", ".join(str(item) for item in key.__dict__.values())
        lines.append(f"    {{{{{fields}}}, {hexadecimal}}},")
    return ("\n".join(lines) + "\n").encode()

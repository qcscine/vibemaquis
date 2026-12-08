"""Exact doubled-spin and local Wigner–Eckart conventions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from sympy import Integer, Rational, sqrt, simplify
from sympy.physics.wigner import clebsch_gordan, wigner_6j, wigner_9j


def half(two_value: int):
    return Rational(two_value, 2)


def triangle(two_a: int, two_b: int, two_c: int) -> bool:
    return (
        min(two_a, two_b, two_c) >= 0
        and abs(two_a - two_b) <= two_c <= two_a + two_b
        and (two_a + two_b + two_c) % 2 == 0
    )


def fuse(two_a: int, two_b: int) -> tuple[int, ...]:
    return tuple(range(abs(two_a - two_b), two_a + two_b + 1, 2))


@lru_cache(maxsize=None)
def cg(two_a: int, two_ma: int, two_b: int, two_mb: int, two_c: int, two_mc: int):
    if two_ma + two_mb != two_mc or not triangle(two_a, two_b, two_c):
        return Integer(0)
    if abs(two_ma) > two_a or abs(two_mb) > two_b or abs(two_mc) > two_c:
        return Integer(0)
    return simplify(
        clebsch_gordan(
            half(two_a),
            half(two_b),
            half(two_c),
            half(two_ma),
            half(two_mb),
            half(two_mc),
        )
    )


def six_j(a: int, b: int, c: int, d: int, e: int, f: int):
    return simplify(wigner_6j(*map(half, (a, b, c, d, e, f))))


def nine_j(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int):
    return simplify(wigner_9j(*map(half, (a, b, c, d, e, f, g, h, i))))


def reduced_matrix_element(
    matrix_element, two_js: int, two_ms: int, two_k: int, two_q: int, two_jt: int, two_mt: int
):
    """Project the frozen component convention M[target,source]=CG*RME."""
    coefficient = cg(two_js, two_ms, two_k, two_q, two_jt, two_mt)
    if coefficient == 0:
        if matrix_element != 0:
            raise ValueError("nonzero matrix element violates the SU(2) triangle/component rule")
        return Integer(0)
    return simplify(matrix_element / coefficient)


def reconstruct_component(
    rme, two_js: int, two_ms: int, two_k: int, two_q: int, two_jt: int, two_mt: int
):
    return simplify(cg(two_js, two_ms, two_k, two_q, two_jt, two_mt) * rme)


def reduced_adjoint(rme, two_source: int, two_target: int, target_particles: int):
    """Accepted left-to-right project reduced adjoint, kept distinct from † and dual."""
    parity = -1 if target_particles & 1 else 1
    return simplify(rme * parity * sqrt(Rational(two_target + 1, two_source + 1)))


def dual_component(raw_two_m: int) -> tuple[int, int]:
    """Raw annihilator σ to covariant spinor component and phase.

    D̃_m=(-1)^(1/2-m) D_-m, so raw D_σ contributes phase -σ to m=-σ.
    Applying the map twice gives the spinor pivotal factor -1.
    """
    if raw_two_m not in (-1, 1):
        raise ValueError("a spinor component must be ±1 in doubled notation")
    return -raw_two_m, -raw_two_m


def su2_swap_phase(two_a: int, two_b: int, two_c: int) -> int:
    """Condon–Shortley exchange phase for two legs coupled to c."""
    exponent_twice = two_a + two_b - two_c
    if exponent_twice % 2:
        raise ValueError("nonintegral SU(2) exchange exponent")
    return -1 if (exponent_twice // 2) & 1 else 1


def graded_swap_phase(two_a: int, two_b: int, two_c: int, grade_a: int, grade_b: int) -> int:
    phase = su2_swap_phase(two_a, two_b, two_c)
    if grade_a & grade_b:
        phase = -phase
    return phase


@dataclass(frozen=True)
class LocalMultiplet:
    name: str
    two_spin: int
    particle_number: int
    magnetic_rows: tuple[tuple[int, int], ...]  # (two_m, explicit Fock index)


LOCAL_MULTIPLETS = (
    LocalMultiplet("vacuum", 0, 0, ((0, 0),)),
    LocalMultiplet("single", 1, 1, ((1, 1), (-1, 2))),
    LocalMultiplet("pair", 0, 2, ((0, 3),)),
)


def project_local_rmes(components: dict[int, object], two_rank: int):
    """Derive every nonzero reduced local block from explicit component matrices."""
    blocks = []
    for source in LOCAL_MULTIPLETS:
        for target in LOCAL_MULTIPLETS:
            candidates = []
            for two_ms, source_index in source.magnetic_rows:
                for two_mt, target_index in target.magnetic_rows:
                    two_q = two_mt - two_ms
                    matrix = components.get(two_q)
                    if matrix is None:
                        continue
                    element = matrix[target_index, source_index]
                    coefficient = cg(
                        source.two_spin, two_ms, two_rank, two_q, target.two_spin, two_mt
                    )
                    if coefficient != 0:
                        candidates.append(simplify(element / coefficient))
                    elif element != 0:
                        raise ValueError("local tensor violates the frozen component convention")
            nonzero = {value for value in candidates if value != 0}
            if len(nonzero) > 1:
                raise ValueError(
                    f"inconsistent local RME for {source.name}->{target.name}: {nonzero}"
                )
            if nonzero:
                blocks.append(
                    {
                        "source": source.name,
                        "target": target.name,
                        "two_rank": two_rank,
                        "particle_delta": target.particle_number - source.particle_number,
                        "rme": nonzero.pop(),
                    }
                )
    return blocks

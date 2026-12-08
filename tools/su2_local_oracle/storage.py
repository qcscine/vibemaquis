"""Adopted reduced-storage maps of the SU(2) operator boundaries.

Blocks are keyed (source/ket spin s, target/bra spin t) and hold one number per
multiplet pair.  Each map below gives the coefficient multiplying that stored
number in an explicit magnetic matrix element; it is the adopted definition, not
a correction factor.  Components are keyed ``(two_q, two_m_target, two_m_source)``.

* (2.2), local operators: ``M_q[t m_t, s m_s] = CG(s m_s, k q|t m_t) * RME``.
* (L), left boundaries on the left-coupled block basis (4.1):
  ``M_q[t m_t, s m_s] = (-1)^(k+q) CG(t -m_t, k q|s -m_s) * X``.
* (R), right boundaries on the right states ``Phi^(S M)_{j m}`` defined by the MPS
  coupling ``(j, j_site) -> j_old`` towards the chain-end spin S:
  ``sum_M <Phi_t m_t|T_q|Phi_s m_s> = (d_S/d_s) (-1)^(s-t+k) sqrt(d_k) CG(t m_t, k q|s m_s) * R``.
  The common factor d_S is dropped here; every use is linear and S-independent.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

from .surd import Surd, cg, dimension, phase, projections


def rme_storage(two_k: int, two_q: int, source: int, m_source: int, target: int, m_target: int):
    return cg(source, m_source, two_k, two_q, target, m_target)


def left_storage(two_k: int, two_q: int, source: int, m_source: int, target: int, m_target: int):
    return cg(target, -m_target, two_k, two_q, source, -m_source) * phase(two_k + two_q)


def right_storage(two_k: int, two_q: int, source: int, m_source: int, target: int, m_target: int):
    value = cg(target, m_target, two_k, two_q, source, m_source)
    if value.is_zero():
        return value
    scale = Surd.root(Fraction(dimension(two_k), dimension(source) ** 2))
    return value * scale * phase(source - target + two_k)


def magnetic(storage, two_k: int, source: int, target: int, stored: Surd | None = None):
    """Explicit components of a stored block value (default one)."""
    value = Surd.rational(1) if stored is None else stored
    result = {}
    for two_q, m_target, m_source in product(
        projections(two_k), projections(target), projections(source)
    ):
        coefficient = storage(two_k, two_q, source, m_source, target, m_target)
        if not coefficient.is_zero():
            result[(two_q, m_target, m_source)] = coefficient * value
    return result


def tensor_adjoint(components: dict, two_k: int) -> dict:
    """(T^k_q)^ddagger = (-1)^(k-q) (T^k_-q)^dagger componentwise, (2.5), real values."""
    return {
        (-minus_q, m_source, m_target): value * phase(two_k + minus_q)
        for (minus_q, m_target, m_source), value in components.items()
    }


def extract(storage, components: dict, two_k: int, source: int, target: int) -> Surd:
    """The unique stored value reproducing every component; fails otherwise."""
    witnesses = set()
    covered = 0
    for two_q, m_target, m_source in product(
        projections(two_k), projections(target), projections(source)
    ):
        actual = components.get((two_q, m_target, m_source), Surd())
        covered += not actual.is_zero()
        coefficient = storage(two_k, two_q, source, m_source, target, m_target)
        if coefficient.is_zero():
            if not actual.is_zero():
                raise AssertionError("component outside the Wigner--Eckart support")
            continue
        witnesses.add(actual.divide(coefficient))
    if covered != sum(not value.is_zero() for value in components.values()):
        raise AssertionError("component outside the block's magnetic labels")
    if len(witnesses) != 1:
        raise AssertionError("components do not share one stored value")
    return witnesses.pop()

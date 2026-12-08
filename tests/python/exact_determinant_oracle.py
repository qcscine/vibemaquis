from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ExactEigensystem:
    energies: np.ndarray
    vectors: np.ndarray
    spin_square: np.ndarray
    hamiltonian: np.ndarray


def _strings(norb: int, particles: int) -> list[int]:
    return [
        sum(1 << orbital for orbital in occupied)
        for occupied in itertools.combinations(range(norb), particles)
    ]


def _basis(fixture: dict[str, Any]) -> tuple[list[int], list[int], list[tuple[int, int, int]]]:
    norb = int(fixture["norb"])
    nelec = int(fixture["nelec"])
    ms2 = int(fixture["ms2"])
    nalpha = (nelec + ms2) // 2
    nbeta = (nelec - ms2) // 2
    alpha = _strings(norb, nalpha)
    beta = _strings(norb, nbeta)
    target_pg = int(fixture["target_pg"])
    orbsym = [int(value) for value in fixture["orbsym"]]
    selected: list[tuple[int, int, int]] = []
    for alpha_index, alpha_word in enumerate(alpha):
        for beta_index, beta_word in enumerate(beta):
            point_group = 0
            for orbital, irrep in enumerate(orbsym):
                if ((alpha_word >> orbital) ^ (beta_word >> orbital)) & 1:
                    point_group ^= irrep
            if point_group == target_pg:
                # PySCF's CI basis is alpha-string major, beta-string minor and
                # uses all alpha spin orbitals before all beta spin orbitals.
                selected.append((alpha_index, beta_index, alpha_word | (beta_word << norb)))
    if not selected:
        raise AssertionError(f"{fixture['name']}: exact determinant sector is empty")
    return alpha, beta, selected


def _apply_mode(state: int, mode: int, create: bool) -> tuple[int, float] | None:
    mask = 1 << mode
    occupied = bool(state & mask)
    if occupied == create:
        return None
    sign = -1.0 if (state & (mask - 1)).bit_count() & 1 else 1.0
    return ((state | mask) if create else (state & ~mask), sign)


def _apply_written(state: int, operators: list[tuple[int, bool]]) -> tuple[int, float] | None:
    sign = 1.0
    for mode, create in reversed(operators):
        applied = _apply_mode(state, mode, create)
        if applied is None:
            return None
        state, local_sign = applied
        sign *= local_sign
    return state, sign


def _operator_matrix(
    states: list[int], terms: list[tuple[float, list[tuple[int, bool]]]]
) -> np.ndarray:
    lookup = {state: index for index, state in enumerate(states)}
    result = np.zeros((len(states), len(states)), dtype=float)
    for column, source in enumerate(states):
        for coefficient, operators in terms:
            applied = _apply_written(source, operators)
            if applied is not None and applied[0] in lookup:
                result[lookup[applied[0]], column] += coefficient * applied[1]
    return result


def _hamiltonian(fixture: dict[str, Any], states: list[int]) -> np.ndarray:
    norb = int(fixture["norb"])
    h1e = np.asarray(fixture["h1e"], dtype=float)
    eri = np.asarray(fixture["eri"], dtype=float)
    terms: list[tuple[float, list[tuple[int, bool]]]] = []
    for p, q, spin in itertools.product(range(norb), range(norb), range(2)):
        coefficient = float(h1e[p, q])
        if coefficient:
            terms.append((coefficient, [(p + spin * norb, True), (q + spin * norb, False)]))
    for p, q, r, s, sigma, tau in itertools.product(
        range(norb), range(norb), range(norb), range(norb), range(2), range(2)
    ):
        coefficient = 0.5 * float(eri[p, q, r, s])
        if coefficient:
            terms.append(
                (
                    coefficient,
                    [
                        (p + sigma * norb, True),
                        (r + tau * norb, True),
                        (s + tau * norb, False),
                        (q + sigma * norb, False),
                    ],
                )
            )
    result = _operator_matrix(states, terms)
    result += float(fixture["ecore"]) * np.eye(len(states))
    asymmetry = float(np.max(np.abs(result - result.T)))
    if asymmetry > 2.0e-13:
        raise AssertionError(f"{fixture['name']}: exact Hamiltonian asymmetry={asymmetry:.3e}")
    return 0.5 * (result + result.T)


def _spin_square(fixture: dict[str, Any], states: list[int]) -> np.ndarray:
    norb = int(fixture["norb"])
    ms = 0.5 * int(fixture["ms2"])
    terms: list[tuple[float, list[tuple[int, bool]]]] = []
    for p, q in itertools.product(range(norb), repeat=2):
        terms.append(
            (
                0.5,
                [
                    (p, True),
                    (p + norb, False),
                    (q + norb, True),
                    (q, False),
                ],
            )
        )
        terms.append(
            (
                0.5,
                [
                    (p + norb, True),
                    (p, False),
                    (q, True),
                    (q + norb, False),
                ],
            )
        )
    result = _operator_matrix(states, terms)
    result += ms * ms * np.eye(len(states))
    return 0.5 * (result + result.T)


def _verify_eigensystem(
    fixture: dict[str, Any],
    backend: str,
    hamiltonian: np.ndarray,
    energies: np.ndarray,
    vectors: np.ndarray,
) -> None:
    orthogonality = float(np.max(np.abs(vectors.T @ vectors - np.eye(vectors.shape[1]))))
    residuals = np.linalg.norm(hamiltonian @ vectors - vectors * energies[np.newaxis, :], axis=0)
    maximum_residual = float(np.max(residuals))
    if orthogonality > 2.0e-11 or maximum_residual > 2.0e-11:
        raise AssertionError(
            f"{fixture['name']}/{backend}: exact diagonalization failed: "
            f"orthogonality={orthogonality:.3e}, residual={maximum_residual:.3e}, "
            "tolerances=(2e-11,2e-11)"
        )


def solve_exact(fixture: dict[str, Any], backend: str) -> ExactEigensystem:
    alpha, beta, selected = _basis(fixture)
    states = [entry[2] for entry in selected]
    hamiltonian = _hamiltonian(fixture, states)
    spin_square = _spin_square(fixture, states)
    if backend == "su2":
        spin_values, spin_vectors = np.linalg.eigh(spin_square)
        spin = 0.5 * int(fixture["twoS"])
        target_spin_square = spin * (spin + 1.0)
        mask = np.abs(spin_values - target_spin_square) <= 2.0e-10
        if not np.any(mask):
            raise AssertionError(f"{fixture['name']}/su2: exact spin sector is empty")
        sector_basis = spin_vectors[:, mask]
        reduced_hamiltonian = sector_basis.T @ hamiltonian @ sector_basis
        energies, reduced_vectors = np.linalg.eigh(reduced_hamiltonian)
        vectors = sector_basis @ reduced_vectors
        spin_residual = float(
            np.max(np.linalg.norm(spin_square @ vectors - target_spin_square * vectors, axis=0))
        )
        if spin_residual > 2.0e-10:
            raise AssertionError(
                f"{fixture['name']}/su2: S^2 residual={spin_residual:.3e}, tolerance=2e-10"
            )
    else:
        raise ValueError(f"unknown backend: {backend}")
    _verify_eigensystem(fixture, backend, hamiltonian, energies, vectors)

    full_dimension = len(alpha) * len(beta)
    embedded = np.zeros((full_dimension, vectors.shape[1]), dtype=float)
    for row, (alpha_index, beta_index, _state) in enumerate(selected):
        embedded[alpha_index * len(beta) + beta_index, :] = vectors[row, :]
    return ExactEigensystem(energies, embedded, spin_square, hamiltonian)


def clusters_covering_roots(
    energies: np.ndarray, requested: int, tolerance: float
) -> list[list[int]]:
    clusters: list[list[int]] = []
    for root, energy in enumerate(energies):
        if clusters and abs(float(energy) - float(energies[clusters[-1][0]])) <= tolerance:
            clusters[-1].append(root)
        else:
            clusters.append([root])
    return [cluster for cluster in clusters if cluster[0] < requested]

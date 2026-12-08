"""Systems of the FCI benchmark: active-space Hamiltonians and the total spins to target.

Each system is either a PySCF molecule with an active space (written to an FCIDUMP by
build_references.py) or an FCIDUMP already tracked in the repository. Every system is
solved for each listed total spin 2S; one FCIDUMP serves all of them, its MS2 being the
smallest projection of the electron count's parity.

`exact` systems are small enough that a large bond-dimension cap truncates nothing, so
DMRG must reproduce FCI to solver precision. `truncated` systems are compared along a
bond-dimension ladder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ANGSTROM_PER_BOHR = 0.529177210903


@dataclass(frozen=True)
class System:
    name: str
    description: str
    spins: tuple[int, ...]  # target 2S values
    tier: str  # "exact" or "truncated"
    atom: tuple[tuple[str, tuple[float, float, float]], ...] = ()  # Angstrom
    basis: str = "sto-3g"
    charge: int = 0
    scf_spin: int = 0  # 2S of the SCF reference
    ncas: int = 0
    nelecas: int = 0
    avas: tuple[str, ...] = ()  # AVAS AO labels choosing the active space instead of ncas
    fcidump: str = ""  # a tracked FCIDUMP, relative to the repository root
    expect_ground_spin: int | None = None  # 2S of the known ground state, as a sanity check


def chain(count: int, spacing_bohr: float) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    step = spacing_bohr * ANGSTROM_PER_BOHR
    return tuple(("H", (0.0, 0.0, step * i)) for i in range(count))


def ring(count: int, spacing_bohr: float) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    radius = spacing_bohr * ANGSTROM_PER_BOHR / (2.0 * math.sin(math.pi / count))
    return tuple(
        (
            "H",
            (
                radius * math.cos(2.0 * math.pi * i / count),
                radius * math.sin(2.0 * math.pi * i / count),
                0.0,
            ),
        )
        for i in range(count)
    )


def diatomic(a: str, b: str, length: float) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    return ((a, (0.0, 0.0, 0.0)), (b, (0.0, 0.0, length)))


def atom(symbol: str) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    return ((symbol, (0.0, 0.0, 0.0)),)


def water(oh: float) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    half = math.radians(104.52 / 2.0)
    return (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, oh * math.sin(half), oh * math.cos(half))),
        ("H", (0.0, -oh * math.sin(half), oh * math.cos(half))),
    )


def methylene() -> tuple[tuple[str, tuple[float, float, float]], ...]:
    # Triplet CH2: r(CH) = 1.075 A, angle 133.9 degrees.
    half = math.radians(133.9 / 2.0)
    return (
        ("C", (0.0, 0.0, 0.0)),
        ("H", (1.075 * math.sin(half), 0.0, 1.075 * math.cos(half))),
        ("H", (-1.075 * math.sin(half), 0.0, 1.075 * math.cos(half))),
    )


def acene(rings: int) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Planar linear acene in the xy plane: regular hexagons, C-C 1.40 A, C-H 1.09 A."""
    cc, ch = 1.40, 1.09
    carbons: list[tuple[float, float]] = []
    for k in range(rings):
        cx = k * math.sqrt(3.0) * cc
        for j in range(6):
            angle = math.radians(30.0 + 60.0 * j)
            point = (round(cx + cc * math.cos(angle), 6), round(cc * math.sin(angle), 6))
            if all(math.dist(point, other) > 1e-3 for other in carbons):
                carbons.append(point)
    result: list[tuple[str, tuple[float, float, float]]] = [("C", (x, y, 0.0)) for x, y in carbons]
    for x, y in carbons:
        neighbors = [p for p in carbons if 0.1 < math.dist((x, y), p) < 1.5 * cc]
        if len(neighbors) == 2:
            mx = sum(p[0] for p in neighbors) / 2.0
            my = sum(p[1] for p in neighbors) / 2.0
            norm = math.hypot(x - mx, y - my)
            result.append(("H", (x + ch * (x - mx) / norm, y + ch * (y - my) / norm, 0.0)))
    return tuple(result)


SYSTEMS: tuple[System, ...] = (
    # Tracked C2 fixtures (scripts/generate_fcidumps.py: cc-pVDZ, canonical active spaces).
    System(
        "c2_cas44",
        "C2 CAS(4,4) (tracked fixture)",
        (0, 2, 4),
        "exact",
        fcidump="tests/data/c2-ccpvdz-cas44.fcidump",
    ),
    System(
        "c2_cas66",
        "C2 CAS(6,6) (tracked fixture)",
        (0, 2, 4),
        "exact",
        fcidump="tests/data/c2-ccpvdz-cas66.fcidump",
    ),
    System(
        "c2_cas88",
        "C2 CAS(8,8) (tracked fixture)",
        (0, 2, 4),
        "exact",
        fcidump="tests/data/c2-ccpvdz-cas88.fcidump",
    ),
    # Hydrogen chains and rings, STO-3G, every orbital active: weak to strong correlation.
    System(
        "h8_chain_r1.8",
        "Linear H8, 1.8 bohr, STO-3G full space",
        (0, 2, 4, 6, 8),
        "exact",
        atom=chain(8, 1.8),
        ncas=8,
        nelecas=8,
        expect_ground_spin=0,
    ),
    System(
        "h8_chain_r3.6",
        "Linear H8, 3.6 bohr (strongly correlated), STO-3G full space",
        (0, 2, 4, 8),
        "exact",
        atom=chain(8, 3.6),
        ncas=8,
        nelecas=8,
        expect_ground_spin=0,
    ),
    System(
        "h10_ring_r2.0",
        "H10 ring, 2.0 bohr, STO-3G full space",
        (0, 2, 10),
        "exact",
        atom=ring(10, 2.0),
        ncas=10,
        nelecas=10,
        expect_ground_spin=0,
    ),
    System(
        "h12_chain_r2.5",
        "Linear H12, 2.5 bohr, STO-3G full space",
        (0, 2, 4),
        "exact",
        atom=chain(12, 2.5),
        ncas=12,
        nelecas=12,
        expect_ground_spin=0,
    ),
    # Molecules and atoms, cc-pVDZ, canonical SCF orbitals.
    System(
        "h2o_eq_cas88",
        "H2O at equilibrium, CAS(8,8)",
        (0, 2, 4),
        "exact",
        atom=water(0.9572),
        basis="cc-pvdz",
        ncas=8,
        nelecas=8,
        expect_ground_spin=0,
    ),
    System(
        "h2o_2re_cas88",
        "H2O with both O-H bonds doubled, CAS(8,8)",
        (0, 2, 4),
        "exact",
        atom=water(2.0 * 0.9572),
        basis="cc-pvdz",
        ncas=8,
        nelecas=8,
    ),
    System(
        "n2_eq_cas10_8",
        "N2 at 1.0977 A, valence CAS(10,8)",
        (0, 2, 4, 6),
        "exact",
        atom=diatomic("N", "N", 1.0977),
        basis="cc-pvdz",
        ncas=8,
        nelecas=10,
        expect_ground_spin=0,
    ),
    System(
        "n2_2.0_cas10_8",
        "N2 stretched to 2.0 A, valence CAS(10,8)",
        (0, 2, 4, 6),
        "exact",
        atom=diatomic("N", "N", 2.0),
        basis="cc-pvdz",
        ncas=8,
        nelecas=10,
    ),
    System(
        "n2_cas14_10",
        "N2 at 1.0977 A, every electron in 10 orbitals: CAS(14,10)",
        (0, 2, 4, 6),
        "exact",
        atom=diatomic("N", "N", 1.0977),
        basis="cc-pvdz",
        ncas=10,
        nelecas=14,
        expect_ground_spin=0,
    ),
    System(
        "o2_cas12_8",
        "O2 at 1.2075 A, ROHF triplet orbitals, valence CAS(12,8)",
        (0, 2, 4),
        "exact",
        atom=diatomic("O", "O", 1.2075),
        basis="cc-pvdz",
        scf_spin=2,
        ncas=8,
        nelecas=12,
        expect_ground_spin=2,
    ),
    System(
        "ch2_cas66",
        "Triplet methylene, ROHF orbitals, CAS(6,6)",
        (0, 2, 4),
        "exact",
        atom=methylene(),
        basis="cc-pvdz",
        scf_spin=2,
        ncas=6,
        nelecas=6,
        expect_ground_spin=2,
    ),
    System(
        "no_cas11_8",
        "NO radical at 1.1508 A, ROHF doublet orbitals, valence CAS(11,8)",
        (1, 3, 5),
        "exact",
        atom=diatomic("N", "O", 1.1508),
        basis="cc-pvdz",
        scf_spin=1,
        ncas=8,
        nelecas=11,
        expect_ground_spin=1,
    ),
    System(
        "cn_cas9_8",
        "CN radical at 1.1718 A, ROHF doublet orbitals, valence CAS(9,8)",
        (1, 3, 5),
        "exact",
        atom=diatomic("C", "N", 1.1718),
        basis="cc-pvdz",
        scf_spin=1,
        ncas=8,
        nelecas=9,
        expect_ground_spin=1,
    ),
    System(
        "n_atom_cas5_8",
        "N atom, ROHF quartet orbitals, CAS(5,8)",
        (1, 3, 5),
        "exact",
        atom=atom("N"),
        basis="cc-pvdz",
        scf_spin=3,
        ncas=8,
        nelecas=5,
        expect_ground_spin=3,
    ),
    System(
        "fe2plus_cas6_5",
        "Fe2+ ion, ROHF quintet orbitals, 3d shell CAS(6,5)",
        (0, 2, 4),
        "exact",
        atom=atom("Fe"),
        basis="cc-pvdz",
        charge=2,
        scf_spin=4,
        ncas=5,
        nelecas=6,
        expect_ground_spin=4,
    ),
    System(
        "cr2_cas12_12",
        "Cr2 at 1.6788 A, RHF orbitals, CAS(12,12)",
        (0, 2, 4, 12),
        "exact",
        atom=diatomic("Cr", "Cr", 1.6788),
        basis="cc-pvdz",
        ncas=12,
        nelecas=12,
    ),
    System(
        "lih_cas4_12",
        "LiH at 1.5949 A, every electron in 12 orbitals: CAS(4,12)",
        (0, 2, 4),
        "exact",
        atom=diatomic("Li", "H", 1.5949),
        basis="cc-pvdz",
        ncas=12,
        nelecas=4,
        expect_ground_spin=0,
    ),
    System(
        "f_atom_cas9_5",
        "F atom, every electron in 1s2s2p: one hole, CAS(9,5)",
        (1,),
        "exact",
        atom=atom("F"),
        basis="cc-pvdz",
        scf_spin=1,
        ncas=5,
        nelecas=9,
    ),
    System(
        "h2plus_cas1_10",
        "H2+ at 1.06 A, one electron in every orbital: CAS(1,10)",
        (1,),
        "exact",
        atom=diatomic("H", "H", 1.06),
        basis="cc-pvdz",
        charge=1,
        scf_spin=1,
        ncas=10,
        nelecas=1,
    ),
    System(
        "naphthalene_pi",
        "Naphthalene pi space (AVAS C 2pz), CAS(10,10)",
        (0, 2, 4),
        "exact",
        atom=acene(2),
        basis="cc-pvdz",
        avas=("C 2pz",),
        expect_ground_spin=0,
    ),
    # Stress set: degenerate multiplets, symmetric rings, and bond-stretching scans where
    # the ground state's character changes, where DMRG can be trapped in an excited state.
    System(
        "c_atom_cas4_8",
        "C atom, ROHF triplet orbitals, CAS(4,8)",
        (0, 2, 4),
        "exact",
        atom=atom("C"),
        basis="cc-pvdz",
        scf_spin=2,
        ncas=8,
        nelecas=4,
        expect_ground_spin=2,
    ),
    System(
        "o_atom_cas6_8",
        "O atom, ROHF triplet orbitals, CAS(6,8)",
        (0, 2, 4),
        "exact",
        atom=atom("O"),
        basis="cc-pvdz",
        scf_spin=2,
        ncas=8,
        nelecas=6,
        expect_ground_spin=2,
    ),
    System(
        "mn2plus_cas5_5",
        "Mn2+ ion, ROHF sextet orbitals, 3d shell CAS(5,5)",
        (1, 3, 5),
        "exact",
        atom=atom("Mn"),
        basis="cc-pvdz",
        charge=2,
        scf_spin=5,
        ncas=5,
        nelecas=5,
        expect_ground_spin=5,
    ),
    System(
        "co2plus_cas7_5",
        "Co2+ ion, ROHF quartet orbitals, 3d shell CAS(7,5)",
        (1, 3),
        "exact",
        atom=atom("Co"),
        basis="cc-pvdz",
        charge=2,
        scf_spin=3,
        ncas=5,
        nelecas=7,
        expect_ground_spin=3,
    ),
    System(
        "h4_square_r2.0",
        "Square H4, 2.0 bohr, STO-3G full space",
        (0, 2, 4),
        "exact",
        atom=ring(4, 2.0),
        ncas=4,
        nelecas=4,
    ),
    System(
        "h6_ring_r2.0",
        "H6 ring, 2.0 bohr, STO-3G full space",
        (0, 2, 4, 6),
        "exact",
        atom=ring(6, 2.0),
        ncas=6,
        nelecas=6,
        expect_ground_spin=0,
    ),
    System(
        "h8_ring_r2.0",
        "H8 ring, 2.0 bohr, STO-3G full space",
        (0, 2, 4, 8),
        "exact",
        atom=ring(8, 2.0),
        ncas=8,
        nelecas=8,
    ),
    System(
        "benzene_pi",
        "Benzene pi space (AVAS C 2pz), CAS(6,6)",
        (0, 2, 4),
        "exact",
        atom=acene(1),
        basis="cc-pvdz",
        avas=("C 2pz",),
        expect_ground_spin=0,
    ),
    *(
        System(
            f"n2_{r}_cas10_8",
            f"N2 at {r} A, valence CAS(10,8)",
            (0, 2, 4, 6),
            "exact",
            atom=diatomic("N", "N", r),
            basis="cc-pvdz",
            ncas=8,
            nelecas=10,
        )
        for r in (1.4, 1.8, 2.4, 3.0)
    ),
    *(
        System(
            f"h2o_{x}re_cas88",
            f"H2O with both O-H bonds at {x} times equilibrium, CAS(8,8)",
            (0, 2, 4),
            "exact",
            atom=water(x * 0.9572),
            basis="cc-pvdz",
            ncas=8,
            nelecas=8,
        )
        for x in (1.5, 2.5, 3.0)
    ),
    *(
        System(
            f"h8_chain_r{r}",
            f"Linear H8, {r} bohr, STO-3G full space",
            (0, 2, 4, 8),
            "exact",
            atom=chain(8, r),
            ncas=8,
            nelecas=8,
        )
        for r in (2.4, 3.0, 4.5)
    ),
    # Larger spaces: compared along a bond-dimension ladder.
    System(
        "h14_chain_r1.8",
        "Linear H14, 1.8 bohr, STO-3G full space",
        (0, 2),
        "truncated",
        atom=chain(14, 1.8),
        ncas=14,
        nelecas=14,
        expect_ground_spin=0,
    ),
    System(
        "h15_chain_r1.8",
        "Linear H15, 1.8 bohr, STO-3G full space",
        (1, 3),
        "truncated",
        atom=chain(15, 1.8),
        scf_spin=1,
        ncas=15,
        nelecas=15,
        expect_ground_spin=1,
    ),
    System(
        "h16_lowdin_r1.8",
        "Linear H16, 1.8 bohr, Lowdin orbitals (tracked fixture), CAS(16,16)",
        (0, 2),
        "truncated",
        fcidump="tests/data/h16-sto3g-lowdin-1.8bohr.fcidump",
        expect_ground_spin=0,
    ),
    System(
        "h16_chain_r3.0",
        "Linear H16, 3.0 bohr (strongly correlated), STO-3G full space",
        (0, 2),
        "truncated",
        atom=chain(16, 3.0),
        ncas=16,
        nelecas=16,
        expect_ground_spin=0,
    ),
    System(
        "anthracene_pi",
        "Anthracene pi space (AVAS C 2pz), CAS(14,14)",
        (0, 2, 4),
        "truncated",
        atom=acene(3),
        basis="cc-pvdz",
        avas=("C 2pz",),
        expect_ground_spin=0,
    ),
    System(
        "n2_1.6_cas10_16",
        "N2 stretched to 1.6 A, CAS(10,16)",
        (0, 2),
        "truncated",
        atom=diatomic("N", "N", 1.6),
        basis="cc-pvdz",
        ncas=16,
        nelecas=10,
    ),
    System(
        "o2_cas12_16",
        "O2 at 1.2075 A, ROHF triplet orbitals, CAS(12,16)",
        (0, 2, 4),
        "truncated",
        atom=diatomic("O", "O", 1.2075),
        basis="cc-pvdz",
        scf_spin=2,
        ncas=16,
        nelecas=12,
        expect_ground_spin=2,
    ),
)


def by_name() -> dict[str, System]:
    return {system.name: system for system in SYSTEMS}

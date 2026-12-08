"""Derive every SU(2) Hamiltonian lowering coefficient from adopted term templates.

Adopted (docs/developer/theory.md §§2.1-2.4): the topology
dispatch and per-topology term templates of QCMaquis 59635575 (su2u1/model.hpp:48-380,
su2u1/term_maker.h:425-934), transcribed below as *structure only*: per term, which reduced
local kind sits on which distinct source site.  No coefficient, sign, or permutation phase is
transcribed.  The Jordan–Wigner carrier rule (TaggedMPOMaker::insert_filling) is adopted too.

Derived here: for every aligned source pattern (the rank of each index among the distinct
site values) the exact many-body operator of each template is built on a layout with a gap
site between consecutive active sites, the exact second-quantized Hamiltonian piece of the
canonical source row is built from CAR, and the template coefficients are solved exactly.
The templates must be linearly independent and the reconstruction exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

from sympy import Integer, Rational, nsimplify, simplify, sqrt
from sympy.polys.matrices import DomainMatrix

from tools.su2_rdm_codegen.conventions import cg

from .car import apply_ladder, sparse_word_matrix
from .local_operator_table import binary64, definitions, exact_text

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = "tools/su2_local_oracle/generate_lowering_table.py"

Template = tuple[tuple[int, str], ...]  # (slot, kind) in increasing slot order

# ---------------------------------------------------------------------------
# Adopted structure.  Bundles: term_maker.h:372-423.

CREATE = {
    "couple_up": "create_couple_up",
    "couple_down": "create",
    "fill_couple_up": "create_fill",
    "fill_couple_down": "create_fill_couple_down",
}
DESTROY = {
    "couple_up": "destroy_couple_up",
    "couple_down": "destroy",
    "fill_couple_up": "destroy_fill",
    "fill_couple_down": "destroy_fill_couple_down",
}
CREATE_COUNT = {"couple_down": "create_count", "fill_couple_up": "create_fill_count"}
DESTROY_COUNT = {"couple_down": "destroy_count", "fill_couple_up": "destroy_fill_count"}
COUNT = {"no_couple": "count", "fill_no_couple": "count_fill"}
FLIP = {"couple_up": "flip_up", "couple_down": "flip_down", "no_couple": "flip_flat"}


def _template(factors: list[tuple[int, str]]) -> Template:
    ordered = tuple(sorted(factors, key=lambda factor: factor[0]))
    if len({site for site, _ in ordered}) != len(ordered):
        raise AssertionError("a template placed two reduced factors on one site")
    return ordered


def two_term(first, second, first_kind, second_kind):
    """TermMakerSU2::two_term, term_maker.h:425-435."""
    return [_template([(first, first_kind), (second, second_kind)])]


def positional_two_term(first, second, first_kind, first_fill, second_kind, second_fill):
    """TermMakerSU2::positional_two_term, term_maker.h:437-461 (structure only)."""
    if first < second:
        return [_template([(first, first_fill), (second, second_kind)])]
    return [_template([(second, second_fill), (first, first_kind)])]


def three_term(
    boson_site, first, second, boson, boson_fill, first_kind, first_fill, second_kind, second_fill
):
    """TermMakerSU2::three_term, term_maker.h:463-510 (structure only)."""
    forward = first < second
    left, right = min(first, second), max(first, second)
    between = left < boson_site < right
    return [
        _template(
            [
                (boson_site, boson_fill if between else boson),
                (left, first_fill if forward else second_fill),
                (right, second_kind if forward else first_kind),
            ]
        )
    ]


def four_term(max_two_spin, i, j, k, l, creator, destroyer):
    """TermMakerSU2::four_term, term_maker.h:512-579 (structure only)."""
    ordered = sorted(
        [(i, creator), (j, creator), (k, destroyer), (l, destroyer)], key=lambda item: item[0]
    )
    slots = (
        ("fill_couple_up", "couple_up", "fill_couple_down", "couple_down")
        if max_two_spin == 2
        else ("fill_couple_up", "couple_down", "fill_couple_up", "couple_down")
    )
    return [_template([(site, bundle[slot]) for (site, bundle), slot in zip(ordered, slots)])]


def spin_sum_two(i, k, l, j):
    """SpinSumSU2::two_term[A,B1,B2,C], term_maker.h:628-645 and 719-809."""
    if i == j and k == l and j != k:
        return two_term(i, k, COUNT["no_couple"], COUNT["no_couple"])
    if i == k and j == l and j != k:
        return two_term(i, j, "empty_to_double", "double_to_empty")
    if i == l and j == k and i != j:
        return positional_two_term(
            i, j, FLIP["couple_down"], FLIP["couple_up"], FLIP["couple_down"], FLIP["couple_up"]
        ) + two_term(i, j, COUNT["no_couple"], COUNT["no_couple"])
    if i == k == l:
        same, other = i, j
    elif k == l == j:
        same, other = j, i
    elif i == l == j:
        same, other = i, k
    elif i == k == j:
        same, other = i, l
    else:
        raise AssertionError("unexpected two-site ordering")
    if i == k:
        return positional_two_term(
            same,
            other,
            CREATE_COUNT["couple_down"],
            CREATE_COUNT["fill_couple_up"],
            DESTROY["couple_down"],
            DESTROY["fill_couple_up"],
        )
    return positional_two_term(
        same,
        other,
        DESTROY_COUNT["couple_down"],
        DESTROY_COUNT["fill_couple_up"],
        CREATE["couple_down"],
        CREATE["fill_couple_up"],
    )


def spin_sum_three(i, k, l, j):
    """SpinSumSU2::three_term[A,B], term_maker.h:647-656 and 811-934."""
    if i == j or k == l:
        same = i
        if k == l:
            same, k, l = k, i, j
        return three_term(
            same,
            k,
            l,
            COUNT["no_couple"],
            COUNT["fill_no_couple"],
            CREATE["couple_down"],
            CREATE["fill_couple_up"],
            DESTROY["couple_down"],
            DESTROY["fill_couple_up"],
        )
    out = []
    if i == k:
        out += three_term(
            i,
            min(l, j),
            max(l, j),
            "empty_to_double",
            "empty_to_double",
            DESTROY["couple_down"],
            DESTROY["fill_couple_up"],
            DESTROY["couple_down"],
            DESTROY["fill_couple_up"],
        )
    if j == l:
        out += three_term(
            j,
            min(i, k),
            max(i, k),
            "double_to_empty",
            "double_to_empty",
            CREATE["couple_down"],
            CREATE["fill_couple_up"],
            CREATE["couple_down"],
            CREATE["fill_couple_up"],
        )
    if j == k or i == l:
        same, first, second = (j, l, i) if j == k else (i, j, k)
        plain = (
            CREATE["couple_down"],
            CREATE["fill_couple_up"],
            DESTROY["couple_down"],
            DESTROY["fill_couple_up"],
        )
        if same < min(first, second):
            out += three_term(
                same,
                first,
                second,
                FLIP["couple_up"],
                FLIP["couple_up"],
                CREATE["couple_down"],
                CREATE["fill_couple_down"],
                DESTROY["couple_down"],
                DESTROY["fill_couple_down"],
            )
            out += three_term(same, first, second, COUNT["no_couple"], COUNT["no_couple"], *plain)
        elif same > max(first, second):
            out += three_term(
                same,
                first,
                second,
                FLIP["couple_down"],
                FLIP["couple_down"],
                CREATE["couple_up"],
                CREATE["fill_couple_up"],
                DESTROY["couple_up"],
                DESTROY["fill_couple_up"],
            )
            out += three_term(same, first, second, COUNT["no_couple"], COUNT["no_couple"], *plain)
        else:
            out += three_term(same, first, second, FLIP["no_couple"], FLIP["no_couple"], *plain)
            out += three_term(
                same, first, second, COUNT["fill_no_couple"], COUNT["fill_no_couple"], *plain
            )
    if not out:
        raise AssertionError("unexpected three-site ordering")
    return out


def align(index):
    """IndexTuple::align(true) / maquis::detail::alignArray, utils/align.h:39-59."""
    i, j, k, l = index
    if i < j:
        i, j = j, i
    if k < l:
        k, l = l, k
    if i < k:
        i, k, j, l = k, i, l, j
    if i == k and j < l:
        j, l = l, j
    return (i, j, k, l)


def spin_sum_four(i, k, l, j):
    """SpinSumSU2::four_term, term_maker.h:658-716 (branch structure only)."""
    ia, ja, ka, la = align((i, j, k, l))
    if ka > la > ja or ka > ja > la:
        return four_term(2, i, k, l, j, CREATE, DESTROY) + four_term(1, i, k, l, j, CREATE, DESTROY)
    if ja > ka > la:
        return four_term(1, i, k, l, j, CREATE, DESTROY)
    raise AssertionError("unexpected four-site ordering")


def templates(pattern) -> list[tuple[str, Template]]:
    """Topology dispatch of qc_su2::create_terms, su2u1/model.hpp:66-375 (structure only).

    ``pattern`` is the aligned source tuple written as ranks among its distinct sites, with
    -1 for absent legs; the slots of the returned templates are those ranks.
    """
    if pattern == (-1, -1, -1, -1):
        return [("core", ((0, "identity"),))]
    i, j, k, l = pattern
    if k == -1:
        if i == j:
            return [("one_body_diagonal", ((i, "count"),))]
        terms = positional_two_term(
            j, i, "create", "create_fill", "destroy", "destroy_fill"
        ) + positional_two_term(i, j, "create", "create_fill", "destroy", "destroy_fill")
        return [("one_body_hopping", term) for term in terms]

    def tag(topology, terms):
        return [(topology, term) for term in terms]

    if i == j == k == l:
        return [("two_body_iiii", ((i, "double_occupancy"),))]
    if (i == j == k != l) or (i != j and j == k == l):
        same, other = (i, l) if i == j else (l, i)
        return tag("two_body_three_same", spin_sum_two(same, same, same, other)) + tag(
            "two_body_three_same", spin_sum_two(same, other, same, same)
        )
    if i == j and k == l and j != k:
        return tag("two_body_density", spin_sum_two(i, k, k, i))
    if i == k and j == l and i != j:
        return (
            tag("two_body_pair_hopping", spin_sum_two(i, i, j, j))
            + tag("two_body_pair_hopping", spin_sum_two(j, j, i, i))
            + tag("two_body_exchange", spin_sum_two(i, j, i, j))
        )
    if (i == j and j != k and k != l) or (k == l and i != j and j != k):
        calls = ((i, k, l, i), (i, l, k, i)) if i == j else ((i, k, k, j), (j, k, k, i))
        return [
            term
            for call in calls
            for term in tag("two_body_three_index_pair", spin_sum_three(*call))
        ]
    if ((i == k and j != l) or j == k or (j == l and i != k)) and i != j and k != l:
        calls = ((i, k, l, j), (i, l, k, j), (j, k, l, i), (j, l, k, i))
        return [
            term
            for call in calls
            for term in tag("two_body_three_index_mixed", spin_sum_three(*call))
        ]
    if i != j and j != k and k != l and i != k and j != l:
        calls = ((i, k, l, j), (i, l, k, j), (j, k, l, i), (j, l, k, i))
        return [
            term for call in calls for term in tag("two_body_four_distinct", spin_sum_four(*call))
        ]
    raise AssertionError("unsupported two-electron topology")


def patterns() -> list[tuple[int, int, int, int]]:
    """Every aligned source pattern: core, both one-body patterns, all two-body patterns."""
    result = [(-1, -1, -1, -1), (0, 0, -1, -1), (1, 0, -1, -1)]
    for index in product(range(4), repeat=4):
        distinct = sorted(set(index))
        if distinct != list(range(len(distinct))) or align(index) != index:
            continue
        result.append(index)
    return sorted(result)


# ---------------------------------------------------------------------------
# Adopted Jordan–Wigner carrier rule: TaggedMPOMaker::insert_filling,
# generate_mpo/tagged_mpo_maker_optim.hpp:391-448, 565-677 and 736-764.

SPECS = {definition.kind: definition for definition in definitions()}


def is_fermionic(kind: str) -> bool:
    definition = SPECS[kind]
    return bool(definition.two_rank % 2)


@dataclass(frozen=True)
class Factor:
    site: int
    kind: str
    carrier: bool


def finish_term(active: list[tuple[int, str]]) -> tuple[tuple[Factor, ...], tuple[int, ...]]:
    """Insert gap carriers; return factors and running doubled bond spins."""
    remaining = sum(is_fermionic(kind) for _, kind in active)
    running = 0
    factors = []
    bonds = [0]
    for position, (site, kind) in enumerate(active):
        factors.append(Factor(site, kind, False))
        running += SPECS[kind].action
        bonds.append(running)
        remaining -= is_fermionic(kind)
        if position + 1 == len(active):
            continue
        for gap in range(site + 1, active[position + 1][0]):
            carrier = "fill" if remaining % 2 else ("identity_full" if running > 1 else "identity")
            factors.append(Factor(gap, carrier, True))
            bonds.append(running)
    if running != 0:
        raise AssertionError("template is not a scalar")
    return tuple(factors), tuple(bonds)


# ---------------------------------------------------------------------------
# Exact operators in a canonical tensor-product basis.  Active sites expand into 4x4 matrix
# units (target, source); passive sites (gaps, spectators) carry I or P, which are linearly
# independent diagonal operators.  The Fock state of L sites is Σ_s local_s << 2s, so the
# spin-orbital mode of (site s, spin σ) is 2s+σ (orbital-major, alpha then beta).

LOCAL_IDENTITY = {(state, state): Integer(1) for state in range(4)}
LOCAL_PARITY = {(state, state): Integer(-1 if state in (1, 2) else 1) for state in range(4)}


def _local_ladder(spin: int, create: bool):
    """One-site ladder a(†)_σ from CAR on the two local modes (alpha=0, beta=1)."""
    matrix = {}
    for source in range(4):
        applied = apply_ladder(source, spin, create)
        if applied is not None:
            matrix[(applied[0], source)] = Integer(applied[1])
    return matrix


def _mul(lhs, rhs):
    result = {}
    for (row, inner), left in lhs.items():
        for (inner_rhs, column), right in rhs.items():
            if inner == inner_rhs:
                result[(row, column)] = result.get((row, column), 0) + left * right
    return {key: value for key, value in result.items() if value != 0}


def jw_factors(nsites: int, site: int, spin: int, create: bool):
    """Tensor-product (Koszul) form of one global CAR ladder operator."""
    return tuple(
        LOCAL_PARITY
        if other < site
        else (_local_ladder(spin, create) if other == site else LOCAL_IDENTITY)
        for other in range(nsites)
    )


def check_jw_factorization(nsites: int = 3) -> None:
    """The tensor-product ladder equals the global CAR ladder (car.py) exactly."""
    for site in range(nsites):
        for spin in (0, 1):
            for create in (True, False):
                factors = jw_factors(nsites, site, spin, create)
                dense = {}
                for source in range(1 << (2 * nsites)):
                    for target in range(1 << (2 * nsites)):
                        value = Integer(1)
                        for s, factor in enumerate(factors):
                            value *= factor.get(((target >> 2 * s) & 3, (source >> 2 * s) & 3), 0)
                        if value != 0:
                            dense[(target, source)] = value
                word = (("create" if create else "annihilate", 2 * site + spin),)
                if dense != sparse_word_matrix(2 * nsites, word):
                    raise AssertionError("Jordan-Wigner tensor factorization disagrees with CAR")


def _expand(factors, coefficient, active_sites, operator):
    """Add coefficient · ⊗factors to the canonical dictionary ``operator``."""
    choices = []
    for site, factor in enumerate(factors):
        if site in active_sites:
            choices.append(tuple(factor.items()))
            continue
        if any(row != column for row, column in factor):
            raise AssertionError("passive site carries a non-diagonal operator")
        diagonal = [factor.get((state, state), Integer(0)) for state in range(4)]
        if diagonal[0] != diagonal[3] or diagonal[1] != diagonal[2]:
            raise AssertionError("passive site operator is outside span{I, P}")
        even, odd = diagonal[0], diagonal[1]
        options = []
        if even + odd != 0:
            options.append(("I", (even + odd) / 2))
        if even - odd != 0:
            options.append(("P", (even - odd) / 2))
        choices.append(tuple(options))
    for selection in product(*choices):
        value = coefficient
        for _, weight in selection:
            value = value * weight
        key = tuple(label for label, _ in selection)
        operator[key] = operator.get(key, Integer(0)) + value


def hamiltonian_piece(pattern, sites, nsites):
    """Exact CAR operator of one canonical source row (unit source value).

    core: 1; one-body (i,j): Σσ a†iσ ajσ (+ a†jσ aiσ if i≠j); two-body (ijkl):
    ½ Σ_{distinct real-orbital orbit (pq|rs)} Σστ a†pσ a†rτ asτ aqσ.
    """
    active = set(sites)
    operator: dict = {}
    if pattern == (-1, -1, -1, -1):
        _expand(tuple(LOCAL_IDENTITY for _ in range(nsites)), Integer(1), active, operator)
        return operator
    site_of = [sites[slot] if slot >= 0 else -1 for slot in pattern]
    words = []
    if pattern[2] == -1:
        i, j = site_of[:2]
        pairs = {(i, j), (j, i)}
        for p, q in sorted(pairs):
            for sigma in (0, 1):
                words.append((Integer(1), ((p, sigma, True), (q, sigma, False))))
    else:
        i, j, k, l = site_of
        orbit = {
            (i, j, k, l),
            (j, i, k, l),
            (i, j, l, k),
            (j, i, l, k),
            (k, l, i, j),
            (l, k, i, j),
            (k, l, j, i),
            (l, k, j, i),
        }
        for p, q, r, s in sorted(orbit):
            for sigma in (0, 1):
                for tau in (0, 1):
                    words.append(
                        (
                            Rational(1, 2),
                            ((p, sigma, True), (r, tau, True), (s, tau, False), (q, sigma, False)),
                        )
                    )
    for coefficient, word in words:
        local = [LOCAL_IDENTITY] * nsites
        for site, spin, create in word:
            ladder = jw_factors(nsites, site, spin, create)
            local = [_mul(left, right) for left, right in zip(local, ladder)]
        if all(local_factor for local_factor in local):
            _expand(tuple(local), coefficient, active, operator)
    return operator


def template_operator(template: Template, sites, nsites):
    """Left-associated CG coupling along the running bond spins, carriers in the gaps."""
    factors, bonds = finish_term([(sites[slot], kind) for slot, kind in template])
    active = set(sites)
    for factor in factors:
        if factor.carrier == (factor.site in active):
            raise AssertionError("carrier/active site layout mismatch")
    operator: dict = {}

    def visit(position, two_m, weight, chosen):
        if position == len(factors):
            if two_m == 0:
                local = [LOCAL_IDENTITY] * nsites
                for site, matrix in chosen:
                    local[site] = matrix
                _expand(tuple(local), weight, active, operator)
            return
        factor = factors[position]
        definition = SPECS[factor.kind]
        left, right = bonds[position], bonds[position + 1]
        for q, matrix in definition.components.items():
            coupling = cg(left, two_m, definition.two_rank, q, right, two_m + q)
            if coupling != 0 and matrix:
                visit(position + 1, two_m + q, weight * coupling, chosen + [(factor.site, matrix)])

    visit(0, 0, Integer(1), [])
    return operator, factors, bonds


def layout(pattern, gap: bool):
    """Active site of each slot; one leading, one trailing and (if gap) one inner spectator."""
    if pattern == (-1, -1, -1, -1):
        return (0,), 2
    count = max(pattern) + 1
    stride = 2 if gap else 1
    sites = tuple(1 + stride * slot for slot in range(count))
    return sites, sites[-1] + 2


@dataclass(frozen=True)
class Row:
    pattern: tuple[int, int, int, int]
    topology: str
    coefficient: object
    template: Template


def _canonical(value):
    value = nsimplify(simplify(value), [sqrt(2), sqrt(3)])
    return simplify(value)


def solve(pattern, gap: bool = True):
    """Exact unique template coefficients for one pattern on one layout."""
    entries = templates(pattern)
    sites, nsites = layout(pattern, gap)
    target = hamiltonian_piece(pattern, sites, nsites)
    columns = [template_operator(template, sites, nsites)[0] for _, template in entries]
    keys = sorted(set(target).union(*columns), key=repr)
    matrix = [[column.get(key, Integer(0)) for column in columns] for key in keys]
    rhs = [[target.get(key, Integer(0))] for key in keys]
    system = DomainMatrix.from_list_sympy(len(keys), len(columns), matrix, extension=True)
    if system.rank() != len(columns):
        raise AssertionError(f"templates of pattern {pattern} are linearly dependent")
    augmented = DomainMatrix.from_list_sympy(
        len(keys), len(columns) + 1, [row + b for row, b in zip(matrix, rhs)], extension=True
    )
    if augmented.rank() != len(columns):
        raise AssertionError(f"templates of pattern {pattern} cannot reconstruct H exactly")
    reduced, pivots = augmented.rref()
    if tuple(pivots) != tuple(range(len(columns))):
        raise AssertionError("unexpected rref pivots")
    dense = reduced.to_Matrix()
    solution = [_canonical(dense[row, len(columns)]) for row in range(len(columns))]
    for key, row, b in zip(keys, matrix, rhs):
        residual = simplify(sum(value * x for value, x in zip(row, solution)) - b[0])
        if residual != 0:
            raise AssertionError(f"pattern {pattern}: inexact reconstruction at {key}")
    return [
        Row(pattern, topology, value, template)
        for (topology, template), value in zip(entries, solution)
    ]


def table() -> tuple[Row, ...]:
    check_jw_factorization()
    rows = []
    carriers = set()
    for pattern in patterns():
        derived = solve(pattern, gap=True)
        contiguous = solve(pattern, gap=False)
        if [row.coefficient for row in derived] != [row.coefficient for row in contiguous]:
            raise AssertionError(f"pattern {pattern}: coefficients depend on the layout")
        sites, _ = layout(pattern, gap=True)
        for row in derived:
            factors, _ = finish_term([(sites[slot], kind) for slot, kind in row.template])
            carriers.update(factor.kind for factor in factors if factor.carrier)
        rows.extend(derived)
    if carriers != {"identity", "identity_full", "fill"}:
        raise AssertionError("the gap layouts do not exercise every carrier kind")
    return tuple(rows)


def render_cpp() -> bytes:
    lines = [
        f"// Generated by {GENERATOR}; do not edit.",
        "// Adopted templates and their coefficients: docs/developer/theory.md §2.4.",
        "// Coefficients: exact unique solution reproducing the CAR Hamiltonian piece of each",
        "// aligned source pattern; {pattern}, topology, coefficient, factor count, {slot, kind}.",
    ]
    for row in table():
        pattern = ", ".join(str(slot) for slot in row.pattern)
        factors = ", ".join(f"{{{slot}, LocalOperatorKind::{kind}}}" for slot, kind in row.template)
        lines.append(
            f"    {{{{{pattern}}}, IntegralTopology::{row.topology}, {binary64(row.coefficient)}, "
            f"{len(row.template)}, {{{{{factors}}}}}}}, // {exact_text(row.coefficient)}"
        )
    return ("\n".join(lines) + "\n").encode()

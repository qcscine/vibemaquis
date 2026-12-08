"""Exact coefficient-free projection of a scalar TaggedTerm coupling path.

This module is an offline algebra/compiler oracle. It owns no source scalar and
imports no production backend implementation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import product

from sympy import Integer, Matrix, simplify

from tools.su2_rdm_codegen.conventions import cg, fuse


@dataclass(frozen=True, order=True)
class ComponentKey:
    two_rank: int
    left_path: tuple[int, ...]
    right_path: tuple[int, ...]


@dataclass(frozen=True)
class ProjectionEdge:
    component: ComponentKey
    weight: object


@dataclass(frozen=True, order=True)
class FamilyKey:
    family: str
    two_rank: int
    intermediate_two_rank: int
    orbitals: tuple[int, ...]
    adjoint: bool = False
    coefficient_bearing: bool = False


@dataclass(frozen=True, order=True)
class TaggedComponentKey:
    domain: str
    two_rank: int
    left_family: FamilyKey
    right_family: FamilyKey
    left_path: tuple[int, ...]
    right_path: tuple[int, ...]
    left_operators: tuple[tuple[int, int], ...]
    right_operators: tuple[tuple[int, int], ...]
    factor_word: tuple[tuple[int, int, bool], ...]


@dataclass(frozen=True)
class TaggedProjectionEdge:
    component: TaggedComponentKey
    weight: object


@dataclass(frozen=True)
class AdjointKey:
    key: FamilyKey
    phase: int
    conjugate_coefficient: bool = True
    swap_internal_pair: bool = False


def component_assignments(ranks: tuple[int, ...]):
    return tuple(product(*(range(-rank, rank + 1, 2) for rank in ranks)))


@cache
def fusion_paths(ranks: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    if not ranks:
        return ((0,),)
    paths = [(ranks[0],)]
    for rank in ranks[1:]:
        paths = [path + (target,) for path in paths for target in fuse(path[-1], rank)]
    return tuple(paths)


def validate_path(ranks: tuple[int, ...], path: tuple[int, ...], root: int | None = None) -> None:
    if not ranks:
        if path != (0,) or root not in (None, 0):
            raise ValueError("empty factor list must use the scalar path")
        return
    if len(path) != len(ranks) or path[0] != ranks[0]:
        raise ValueError("coupling path does not start at the first factor rank")
    for previous, rank, target in zip(path[:-1], ranks[1:], path[1:], strict=True):
        if target not in fuse(previous, rank):
            raise ValueError("coupling path violates an SU(2) triangle")
    if root is not None and path[-1] != root:
        raise ValueError("coupling path has the wrong root")


@cache
def state_vector(ranks: tuple[int, ...], path: tuple[int, ...]) -> Matrix:
    validate_path(ranks, path)
    if not ranks:
        return Matrix([Integer(1)])
    values = []
    for components in component_assignments(ranks):
        amplitude = Integer(1)
        magnetic = components[0]
        for previous, rank, component, target in zip(
            path[:-1], ranks[1:], components[1:], path[1:], strict=True
        ):
            target_magnetic = magnetic + component
            amplitude *= cg(previous, magnetic, rank, component, target, target_magnetic)
            magnetic = target_magnetic
        values.append(simplify(amplitude))
    return Matrix(values)


def _side_amplitude(ranks: tuple[int, ...], path: tuple[int, ...], components: tuple[int, ...]):
    if not ranks:
        return Integer(1), 0
    amplitude = Integer(1)
    magnetic = components[0]
    for previous, rank, component, target in zip(
        path[:-1], ranks[1:], components[1:], path[1:], strict=True
    ):
        target_magnetic = magnetic + component
        amplitude *= cg(previous, magnetic, rank, component, target, target_magnetic)
        magnetic = target_magnetic
    return simplify(amplitude), magnetic


def cut_basis(ranks: tuple[int, ...], cut: int) -> tuple[Matrix, tuple[ComponentKey, ...]]:
    if not 0 <= cut <= len(ranks):
        raise ValueError("cut is outside the factor path")
    left_ranks = ranks[:cut]
    right_ranks = ranks[cut:]
    assignments = component_assignments(ranks)
    columns = []
    keys = []
    for left_path in fusion_paths(left_ranks):
        left_root = left_path[-1]
        for right_path in fusion_paths(right_ranks):
            if right_path[-1] != left_root:
                continue
            values = []
            for components in assignments:
                left, left_m = _side_amplitude(left_ranks, left_path, components[:cut])
                right, right_m = _side_amplitude(right_ranks, right_path, components[cut:])
                values.append(
                    simplify(left * right * cg(left_root, left_m, left_root, right_m, 0, 0))
                )
            columns.append(Matrix(values))
            keys.append(ComponentKey(left_root, left_path, right_path))
    if not columns:
        return Matrix.zeros(len(assignments), 0), ()
    return Matrix.hstack(*columns), tuple(keys)


def project_scalar_path(
    ranks: tuple[int, ...], path: tuple[int, ...], cut: int
) -> tuple[ProjectionEdge, ...]:
    """Project one unit-coefficient scalar path into left/right coupled components."""
    validate_path(ranks, path, 0)
    source = state_vector(ranks, path)
    basis, keys = cut_basis(ranks, cut)
    weights = (basis.T * source).applyfunc(simplify)
    reconstructed = (basis * weights).applyfunc(simplify)
    if reconstructed != source:
        raise ValueError("cut projection does not reconstruct the source path")
    return tuple(
        ProjectionEdge(key, weight)
        for key, weight in zip(keys, weights, strict=True)
        if weight != 0
    )


def reconstruct(ranks: tuple[int, ...], cut: int, edges: tuple[ProjectionEdge, ...]) -> Matrix:
    basis, keys = cut_basis(ranks, cut)
    by_key = {edge.component: edge.weight for edge in edges}
    return (basis * Matrix([by_key.get(key, Integer(0)) for key in keys])).applyfunc(simplify)


def side_family(legs: int, particle_delta: int, two_rank: int) -> str:
    """Project-owned family name determined only after elementary support classification."""
    if legs == 0:
        return "scalar"
    if legs == 1 and two_rank == 1 and particle_delta in (-1, 1):
        return "annihilation" if particle_delta == -1 else "creation"
    if legs == 2 and particle_delta == 2:
        return f"creation_pair{two_rank // 2}"
    if legs == 2 and particle_delta == -2:
        return f"annihilation_pair{two_rank // 2}"
    if legs == 2 and particle_delta == 0:
        return f"neutral_pair{two_rank // 2}"
    if legs == 3 and two_rank == 1 and particle_delta in (-1, 1):
        return "single_complement_adjoint" if particle_delta == -1 else "single_complement"
    raise ValueError("support/rank/particle flux has no canonical family")


def projection_domain(
    left_legs: int,
    left_particle_delta: int,
    right_legs: int,
    right_particle_delta: int,
    two_rank: int,
) -> str:
    if left_particle_delta + right_particle_delta != 0:
        raise ValueError("scalar projection must have zero total particle flux")
    if (left_legs, right_legs) in ((0, 0), (0, 2), (2, 0), (0, 4), (4, 0)):
        return "scalar_complement"
    if (left_legs, right_legs) == (1, 1) and two_rank == 1:
        return "one_body"
    if {left_legs, right_legs} == {1, 3} and two_rank == 1:
        return "upsilon"
    if (left_legs, right_legs) == (2, 2):
        if abs(left_particle_delta) == 2:
            return "lambda"
        if left_particle_delta == 0:
            return "xi"
    raise ValueError("support/flux/rank has no coefficient projection domain")


_ELEMENTARY_ACTIONS = {
    0: (),
    1: (),
    2: (),
    3: (1,),
    4: (1,),
    5: (-1,),
    6: (-1,),
    7: (1,),
    8: (-1,),
    9: (1,),
    10: (-1,),
    11: (1, 1, -1),
    12: (1, 1, -1),
    13: (1, -1, -1),
    14: (1, -1, -1),
    15: (1, -1),
    16: (1, 1, -1, -1),
    17: (1, 1),
    18: (-1, -1),
    19: (1, -1),
    20: (1, -1),
    21: (1, -1),
    22: (1, -1),
}


def tagged_elementary_operators(term) -> tuple[tuple[int, int], ...]:
    operators = []
    for factor in term["factors"]:
        try:
            actions = _ELEMENTARY_ACTIONS[factor["kind"]]
        except KeyError as error:
            raise ValueError("unknown LocalOperatorKind ordinal") from error
        if factor["carrier"] and actions:
            raise ValueError("explicit carrier cannot own elementary legs")
        if sum(actions) != factor["particle_delta"]:
            raise ValueError("local factor particle flux disagrees with its elementary recipe")
        operators.extend((factor["site"], action) for action in actions)
    operators.sort(key=lambda item: (-item[1], item[0]))
    expected = Counter(index for index in term["source_indices"] if index >= 0)
    if Counter(site for site, _ in operators) != expected:
        raise ValueError("source_indices and reduced local factors disagree on elementary support")
    return tuple(operators)


def _family(
    operators: tuple[tuple[int, int], ...],
    two_rank: int,
    intermediate: int,
    coefficient_bearing: bool,
    domain: str,
) -> FamilyKey:
    delta = sum(action for _, action in operators)
    legs = len(operators)
    orbitals = tuple(site for site, _ in operators)
    if coefficient_bearing and domain == "scalar_complement":
        return FamilyKey("scalar_complement", 0, -1, (), coefficient_bearing=True)
    if legs == 0:
        return FamilyKey("identity", 0, -1, ())
    if legs == 1:
        return FamilyKey("creation", 1, -1, orbitals, delta < 0, coefficient_bearing)
    if legs == 2:
        if coefficient_bearing:
            name = "creation_pair_complement" if abs(delta) == 2 else "neutral_pair_complement"
            return FamilyKey(name, two_rank, -1, orbitals, delta > 0, True)
        name = "creation_pair" if abs(delta) == 2 else "neutral_pair"
        return FamilyKey(name, two_rank, -1, orbitals, delta < 0, False)
    if legs == 3 and coefficient_bearing:
        return FamilyKey(
            "single_complement" if delta > 0 else "single_complement_adjoint",
            1,
            intermediate,
            orbitals,
            coefficient_bearing=True,
        )
    return FamilyKey("word", two_rank, intermediate, orbitals)


def _three_leg_intermediate(term, side: str, path: tuple[int, ...]) -> int:
    selected = [
        (factor, coupled)
        for factor, coupled in zip(
            (
                factor
                for factor in term["factors"]
                if (factor["site"] < term["cut"]) == (side == "left")
            ),
            path,
            strict=True,
        )
        if _ELEMENTARY_ACTIONS[factor["kind"]]
    ]
    if any(factor["rank"] == 2 for factor, _ in selected):
        return 2
    if any(len(_ELEMENTARY_ACTIONS[factor["kind"]]) >= 2 for factor, _ in selected):
        return 0
    return selected[1][1] if len(selected) >= 2 else 0


def tagged_term_semantic_key(term):
    return (
        tuple((factor["site"], factor["kind"], factor["carrier"]) for factor in term["factors"]),
        tuple(tuple(spin) for spin in term["bond_path"]),
    )


def validate_unique_tagged_terms(terms) -> None:
    keys = [tagged_term_semantic_key(term) for term in terms]
    if len(keys) != len(set(keys)):
        raise ValueError("canonical compiler requires final aggregated TaggedTerms")


def project_tagged_term(term, spatial_cut: int) -> tuple[TaggedProjectionEdge, ...]:
    factors = term["factors"]
    if not 0 <= spatial_cut <= term["nsites"]:
        raise ValueError("cut is outside the lattice")
    if len(term["bond_path"]) != len(factors) + 1:
        raise ValueError("TaggedTerm bond path does not match its factor count")
    if term["bond_path"][0][0] != 0 or term["bond_path"][-1][0] != 0:
        raise ValueError("TaggedTerm path must have scalar endpoints")
    ranks = tuple(factor["rank"] for factor in factors)
    path = tuple(spin[0] for spin in term["bond_path"][1:])
    factor_cut = sum(factor["site"] < spatial_cut for factor in factors)
    operators = tagged_elementary_operators(term)
    left_operators = tuple(item for item in operators if item[0] < spatial_cut)
    right_operators = tuple(item for item in operators if item[0] >= spatial_cut)
    abstract_edges = project_scalar_path(ranks, path, factor_cut)
    result = []
    for edge in abstract_edges:
        domain = projection_domain(
            len(left_operators),
            sum(action for _, action in left_operators),
            len(right_operators),
            sum(action for _, action in right_operators),
            edge.component.two_rank,
        )
        if domain == "upsilon":
            coefficient_side = "left" if len(left_operators) == 3 else "right"
        elif domain == "scalar_complement":
            coefficient_side = "left" if left_operators else "right"
        else:
            coefficient_side = "right"
        term_with_cut = {**term, "cut": spatial_cut}
        left_intermediate = (
            _three_leg_intermediate(term_with_cut, "left", edge.component.left_path)
            if len(left_operators) == 3
            else -1
        )
        right_intermediate = (
            _three_leg_intermediate(term_with_cut, "right", edge.component.right_path)
            if len(right_operators) == 3
            else -1
        )
        component = TaggedComponentKey(
            domain,
            edge.component.two_rank,
            _family(
                left_operators,
                edge.component.two_rank,
                left_intermediate,
                coefficient_side == "left",
                domain,
            ),
            _family(
                right_operators,
                edge.component.two_rank,
                right_intermediate,
                coefficient_side == "right",
                domain,
            ),
            edge.component.left_path,
            edge.component.right_path,
            left_operators,
            right_operators,
            tuple((factor["site"], factor["kind"], factor["carrier"]) for factor in factors),
        )
        result.append(TaggedProjectionEdge(component, edge.weight))
    return tuple(result)


def adjoint_family_key(key: FamilyKey) -> AdjointKey:
    if key.family == "creation":
        return AdjointKey(
            FamilyKey(
                "creation",
                key.two_rank,
                key.intermediate_two_rank,
                key.orbitals,
                not key.adjoint,
                key.coefficient_bearing,
            ),
            -1 if key.adjoint else 1,
        )
    if key.family == "creation_pair":
        return AdjointKey(
            FamilyKey(
                "creation_pair",
                key.two_rank,
                key.intermediate_two_rank,
                key.orbitals,
                not key.adjoint,
                key.coefficient_bearing,
            ),
            1,
        )
    if key.family == "neutral_pair":
        return AdjointKey(
            FamilyKey(
                "neutral_pair",
                key.two_rank,
                key.intermediate_two_rank,
                tuple(reversed(key.orbitals)),
                coefficient_bearing=key.coefficient_bearing,
            ),
            -1 if key.two_rank == 2 else 1,
        )
    if key.family == "creation_pair_complement":
        return AdjointKey(
            FamilyKey(
                "creation_pair_complement",
                key.two_rank,
                key.intermediate_two_rank,
                key.orbitals,
                not key.adjoint,
                key.coefficient_bearing,
            ),
            1,
        )
    if key.family == "neutral_pair_complement":
        return AdjointKey(
            FamilyKey(
                "neutral_pair_complement",
                key.two_rank,
                key.intermediate_two_rank,
                key.orbitals,
                not key.adjoint,
                key.coefficient_bearing,
            ),
            -1 if key.two_rank == 2 else 1,
            swap_internal_pair=True,
        )
    if key.family == "single_complement":
        return AdjointKey(
            FamilyKey(
                "single_complement_adjoint",
                1,
                key.intermediate_two_rank,
                key.orbitals,
                coefficient_bearing=key.coefficient_bearing,
            ),
            1,
        )
    if key.family == "single_complement_adjoint":
        return AdjointKey(
            FamilyKey(
                "single_complement",
                1,
                key.intermediate_two_rank,
                key.orbitals,
                coefficient_bearing=key.coefficient_bearing,
            ),
            -1,
        )
    if key.family in ("scalar_complement", "identity"):
        return AdjointKey(key, 1)
    raise ValueError("family has no canonical adjoint map")


def contract_sources(source_values, edge_sets):
    """Consume each source scalar once into deterministic component sums."""
    if len(source_values) != len(edge_sets):
        raise ValueError("one edge set is required per source slot")
    result = {}
    for term_id, (source, edges) in enumerate(zip(source_values, edge_sets, strict=True)):
        for edge in sorted(edges, key=lambda item: item.component):
            key = edge.component
            result[key] = simplify(result.get(key, Integer(0)) + source * edge.weight)
    return {key: value for key, value in sorted(result.items()) if value != 0}

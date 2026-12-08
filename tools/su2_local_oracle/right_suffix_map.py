"""Exact research-only T2 right-suffix tree map; no recurrence or CAR execution."""

# ruff: noqa: E501
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sympy import ImmutableMatrix, Matrix, eye, simplify, sqrt, sympify

from tools.su2_canonical_codegen.project import component_assignments, fusion_paths, state_vector
from tools.su2_rdm_codegen.conventions import six_j

ROLES_BY_SLOT = ("p", "q", "r")
NATURAL_FACTORS = ("creation(r)", "dual_annihilation(q)", "dual_annihilation(p)")
PERSISTENT_FACTORS = ("dual_annihilation(p)", "dual_annihilation(q)", "creation(r)")
NATURAL_ASSOCIATION = "creation(r)x(dual_annihilation(q)xdual_annihilation(p))"
PERSISTENT_ASSOCIATION = "(dual_annihilation(p)xdual_annihilation(q))xcreation(r)"
THREE_ACTIVE_RANKS, ROOT = (1, 1, 1), 1


@dataclass(frozen=True)
class ConventionMetadata:
    """Frozen conventions consumed by the tree map, never an executable CAR recipe."""

    dual_annihilation: str = "dual_annihilation(m)=(-1)^((1-m)/2) a[-m]"
    graded_leaf_reversal: int = -1
    jw_carrier: str = "finite-bitstring oracle only; no runtime carrier"


FROZEN_CONVENTIONS = ConventionMetadata()


@dataclass(frozen=True)
class LeafKey:
    semantic_role: str
    active_local_slot: int
    global_label: int
    factor: str


@dataclass(frozen=True)
class TreeKey:
    representation: str
    tree_tag: str
    leaves: tuple[LeafKey, LeafKey, LeafKey]
    association: str
    leaf_ranks: tuple[int, int, int]
    flux: int


@dataclass(frozen=True)
class TaggedCoordinates:
    tree_tag: str
    global_labels_by_active_slot: tuple[int, int, int]
    leaf_ranks: tuple[int, int, int]
    sector: tuple[int, int, int]
    flux: int
    values: ImmutableMatrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", ImmutableMatrix(self.values))


@dataclass(frozen=True)
class TaggedTransform:
    source_tree_tag: str
    target_tree_tag: str
    source_global_labels_by_active_slot: tuple[int, int, int]
    target_global_labels_by_active_slot: tuple[int, int, int]
    source_leaf_ranks: tuple[int, int, int]
    target_leaf_ranks: tuple[int, int, int]
    sector: tuple[int, int, int]
    flux: int
    matrix: ImmutableMatrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", ImmutableMatrix(self.matrix))


@dataclass(frozen=True)
class StateRecord:
    skeleton: tuple[int, int, int]
    two_j: int
    two_m: int
    inner_two_j: int


@dataclass(frozen=True)
class SectorRecord:
    sector: tuple[int, int, int]
    natural: tuple[StateRecord, ...]
    persistent: tuple[StateRecord, ...]
    expected_overlap: ImmutableMatrix


@dataclass(frozen=True)
class SectorLift:
    sector: tuple[int, int, int]
    generated_overlap: ImmutableMatrix
    expected_overlap: ImmutableMatrix
    forward: ImmutableMatrix
    inverse: ImmutableMatrix


@dataclass(frozen=True)
class ActiveFamilySpan:
    source: tuple[int, int, int]
    target: tuple[int, int, int]
    components: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    family_span: tuple[tuple[str, int], ...]


E0B_GLOBAL_IRREPS = {0: 0, 1: 1, 2: 2}


def _require_exact(values: tuple[int, ...], expected: tuple[int, ...], name: str) -> None:
    if (
        len(values) != len(expected)
        or len(set(values)) != len(values)
        or set(values) != set(expected)
    ):
        raise ValueError(f"{name} has duplicate, missing, or extraneous entries")


def make_tree_key(
    representation: str,
    global_labels_by_active_slot: tuple[int, int, int],
    *,
    leaf_ranks: tuple[int, int, int] = THREE_ACTIVE_RANKS,
    flux: int = 0,
) -> TreeKey:
    """Construct the real active-slot→global-label bijection for one tree."""
    if len(global_labels_by_active_slot) != 3 or len(set(global_labels_by_active_slot)) != 3:
        raise ValueError("active-local to global labels must be a complete unique bijection")
    if len(leaf_ranks) != 3:
        raise ValueError("tree key has missing or extraneous leaf ranks")
    if representation == "natural":
        roles, factors, association = ("r", "q", "p"), NATURAL_FACTORS, NATURAL_ASSOCIATION
    elif representation == "persistent":
        roles, factors, association = (
            ("p", "q", "r"),
            PERSISTENT_FACTORS,
            PERSISTENT_ASSOCIATION,
        )
    else:
        raise ValueError("unknown tree representation")
    labels = dict(zip(range(3), global_labels_by_active_slot, strict=True))
    slots = {role: index for index, role in enumerate(ROLES_BY_SLOT)}
    key = TreeKey(
        representation,
        representation,
        tuple(
            LeafKey(role, slots[role], labels[slots[role]], factor)
            for role, factor in zip(roles, factors, strict=True)
        ),
        association,
        leaf_ranks,
        flux,
    )
    validate_tree_key(key)
    return key


def validate_tree_key(key: TreeKey) -> None:
    expected = {
        "natural": (NATURAL_FACTORS, ("r", "q", "p"), NATURAL_ASSOCIATION),
        "persistent": (PERSISTENT_FACTORS, ("p", "q", "r"), PERSISTENT_ASSOCIATION),
    }
    try:
        factors, roles, association = expected[key.representation]
    except KeyError as error:
        raise ValueError("unknown tree representation") from error
    if key.tree_tag != key.representation or key.association != association:
        raise ValueError("tree tag or association disagrees with representation")
    if (
        tuple(leaf.factor for leaf in key.leaves) != factors
        or tuple(leaf.semantic_role for leaf in key.leaves) != roles
    ):
        raise ValueError("tree leaf order disagrees with representation")
    slots = tuple(leaf.active_local_slot for leaf in key.leaves)
    labels = tuple(leaf.global_label for leaf in key.leaves)
    _require_exact(slots, (0, 1, 2), "active-local slots")
    if len(set(labels)) != 3:
        raise ValueError("global labels must be unique")
    if any(leaf.semantic_role != ROLES_BY_SLOT[leaf.active_local_slot] for leaf in key.leaves):
        raise ValueError("semantic role and active-local slot disagree")
    if len(key.leaf_ranks) != 3:
        raise ValueError("tree key has missing or extraneous leaf ranks")


def active_to_global(key: TreeKey, active_slots: tuple[int, ...] = (0, 1, 2)) -> tuple[int, ...]:
    validate_tree_key(key)
    _require_exact(active_slots, (0, 1, 2), "requested active-local slots")
    lookup = {leaf.active_local_slot: leaf.global_label for leaf in key.leaves}
    return tuple(lookup[slot] for slot in active_slots)


def global_to_active(key: TreeKey, global_labels: tuple[int, ...]) -> tuple[int, ...]:
    validate_tree_key(key)
    if len(global_labels) != 3 or len(set(global_labels)) != 3:
        raise ValueError("requested global labels have duplicate, missing, or extraneous entries")
    lookup = {leaf.global_label: leaf.active_local_slot for leaf in key.leaves}
    if set(global_labels) != set(lookup):
        raise ValueError("requested global labels have duplicate, missing, or extraneous entries")
    return tuple(lookup[label] for label in global_labels)


def _graded_reverse_sign() -> int:
    return FROZEN_CONVENTIONS.graded_leaf_reversal


def three_active_vectors(
    natural: TreeKey, persistent: TreeKey
) -> tuple[Matrix, Matrix, tuple[tuple[int, ...], ...]]:
    """Use the established library vectors for the natural and persistent three-active trees."""
    if natural.representation != "natural" or persistent.representation != "persistent":
        raise ValueError("three-active vectors require natural and persistent tree keys")
    if natural.leaf_ranks != THREE_ACTIVE_RANKS or persistent.leaf_ranks != THREE_ACTIVE_RANKS:
        raise ValueError("three-active vectors require three spin-half leaves")
    if active_to_global(natural) != active_to_global(persistent):
        raise ValueError("natural/persistent active embeddings disagree")
    assignments = component_assignments(THREE_ACTIVE_RANKS)
    paths = tuple(path for path in fusion_paths(THREE_ACTIVE_RANKS) if path[-1] == ROOT)
    persistent_vectors = Matrix.hstack(*(state_vector(THREE_ACTIVE_RANKS, path) for path in paths))
    reverse_index = {entry: index for index, entry in enumerate(assignments)}
    natural_vectors = Matrix(
        len(assignments),
        len(paths),
        lambda row, column: (
            _graded_reverse_sign()
            * state_vector(THREE_ACTIVE_RANKS, paths[column])[
                reverse_index[tuple(reversed(assignments[row]))]
            ]
        ),
    )
    return natural_vectors, persistent_vectors, paths


def racah_overlap(paths: tuple[tuple[int, ...], ...]) -> ImmutableMatrix:
    return ImmutableMatrix(
        len(paths),
        len(paths),
        lambda row, column: simplify(
            sqrt((paths[row][1] + 1) * (paths[column][1] + 1))
            * six_j(1, 1, paths[row][1], 1, ROOT, paths[column][1])
        ),
    )


def three_active_transform(
    natural: TreeKey, persistent: TreeKey, sector: tuple[int, int, int]
) -> TaggedTransform:
    natural_vectors, persistent_vectors, paths = three_active_vectors(natural, persistent)
    overlap = ImmutableMatrix(simplify(persistent_vectors.H * natural_vectors / (ROOT + 1)))
    if overlap != racah_overlap(paths) or simplify(overlap * overlap.H) != eye(overlap.rows):
        raise ValueError("library recoupling failed exact Racah/unitarity validation")
    return tagged_transform(natural, persistent, sector, overlap)


def tagged_coordinates(
    key: TreeKey, sector: tuple[int, int, int], values: Matrix
) -> TaggedCoordinates:
    return TaggedCoordinates(
        key.tree_tag, active_to_global(key), key.leaf_ranks, sector, key.flux, values
    )


def tagged_transform(
    source: TreeKey, target: TreeKey, sector: tuple[int, int, int], matrix: Matrix
) -> TaggedTransform:
    return TaggedTransform(
        source.tree_tag,
        target.tree_tag,
        active_to_global(source),
        active_to_global(target),
        source.leaf_ranks,
        target.leaf_ranks,
        sector,
        source.flux,
        matrix,
    )


def transform_coordinates(
    value: TaggedCoordinates,
    source: TreeKey,
    target: TreeKey,
    *,
    dimensions: tuple[int, int],
    transform: TaggedTransform,
) -> TaggedCoordinates:
    """Apply U or U† after validating every immutable coordinate-domain field."""
    validate_tree_key(source)
    validate_tree_key(target)
    source_dimension, target_dimension = dimensions
    if source.tree_tag != value.tree_tag:
        raise ValueError("source tree tag does not match tagged coordinates")
    direct = (source.tree_tag, target.tree_tag) == (
        transform.source_tree_tag,
        transform.target_tree_tag,
    )
    reverse = (source.tree_tag, target.tree_tag) == (
        transform.target_tree_tag,
        transform.source_tree_tag,
    )
    if not (direct or reverse) or source.tree_tag == target.tree_tag:
        raise ValueError("source/target tree tags do not match transform")
    if {source.tree_tag, target.tree_tag} != {"natural", "persistent"}:
        raise ValueError("source and target tree tags are not a natural/persistent pair")
    if value.sector != transform.sector:
        raise ValueError("coordinate sector does not match transform sector")
    sector_flux = transform.sector[1]
    if any(flux != sector_flux for flux in (value.flux, source.flux, target.flux, transform.flux)):
        raise ValueError("explicit flux must equal the transform sector flux")
    source_embedding, target_embedding = (
        (
            transform.source_global_labels_by_active_slot,
            transform.target_global_labels_by_active_slot,
        )
        if direct
        else (
            transform.target_global_labels_by_active_slot,
            transform.source_global_labels_by_active_slot,
        )
    )
    source_ranks, target_ranks = (
        (transform.source_leaf_ranks, transform.target_leaf_ranks)
        if direct
        else (transform.target_leaf_ranks, transform.source_leaf_ranks)
    )
    if (
        active_to_global(source) != active_to_global(target)
        or transform.source_global_labels_by_active_slot
        != transform.target_global_labels_by_active_slot
    ):
        raise ValueError("source/target active-slot global embeddings disagree")
    if (
        source.leaf_ranks != target.leaf_ranks
        or transform.source_leaf_ranks != transform.target_leaf_ranks
    ):
        raise ValueError("source/target leaf ranks disagree")
    if (active_to_global(source), active_to_global(target), value.global_labels_by_active_slot) != (
        source_embedding,
        target_embedding,
        source_embedding,
    ):
        raise ValueError("coordinate/tree active-slot global embedding disagrees with transform")
    if (source.leaf_ranks, target.leaf_ranks, value.leaf_ranks) != (
        source_ranks,
        target_ranks,
        source_ranks,
    ):
        raise ValueError("coordinate/tree leaf ranks disagree with transform")
    overlap = transform.matrix if direct else transform.matrix.H
    if (
        value.values.rows != source_dimension
        or overlap.rows != target_dimension
        or overlap.cols != source_dimension
    ):
        raise ValueError("coordinate or transform dimensions do not match")
    return tagged_coordinates(target, transform.sector, simplify(overlap * value.values))


def _state_ranks(state: StateRecord) -> tuple[int, int, int]:
    return tuple(1 if occupation == 1 else 0 for occupation in state.skeleton)


def _right_tree_exchange_phase(ranks: tuple[int, int, int], root: int) -> int:
    exponent = (sum(ranks) - root) // 2
    if sum(ranks) - root != 2 * exponent:
        raise ValueError("right-tree exchange phase has nonintegral exponent")
    return -1 if exponent & 1 else 1


def _state_vector(record: StateRecord, representation: str) -> Matrix:
    """Adapt frozen E0b path records to library state_vector; no basis generation occurs here."""
    ranks = _state_ranks(record)
    assignments = component_assignments(ranks)
    if representation == "persistent":
        vector = state_vector(ranks, (ranks[0], record.inner_two_j, record.two_j))
    elif representation == "natural":
        reversed_ranks = tuple(reversed(ranks))
        reversed_assignments = component_assignments(reversed_ranks)
        reverse_index = {entry: index for index, entry in enumerate(reversed_assignments)}
        reversed_vector = state_vector(
            reversed_ranks, (reversed_ranks[0], record.inner_two_j, record.two_j)
        )
        vector = _right_tree_exchange_phase(ranks, record.two_j) * Matrix(
            [reversed_vector[reverse_index[tuple(reversed(entry))]] for entry in assignments]
        )
    else:
        raise ValueError("unknown E0b tree representation")
    return Matrix(
        [
            vector[index] if sum(entry) == record.two_m else 0
            for index, entry in enumerate(assignments)
        ]
    )


def state_record_vector(record: StateRecord, representation: str) -> Matrix:
    """Return one frozen-record library vector for independent test projection."""
    return _state_vector(record, representation)


def _fixture_path() -> Path:
    return Path(__file__).parents[2] / "tests" / "oracle" / "fixtures" / "su2_right_suffix_e0b.json"


def _record(data: dict[str, Any]) -> StateRecord:
    return StateRecord(tuple(data["skeleton"]), data["two_j"], data["two_m"], data["inner_two_j"])


def _fixture_data(path: Path | None = None) -> dict[str, Any]:
    data = json.loads((path or _fixture_path()).read_text())
    if data.get("schema") != "vibemaquis-su2-right-suffix-e0b-v1" or data.get(
        "global_labels_by_active_slot"
    ) != [0, 1, 2]:
        raise ValueError("unrecognized right-suffix E0b fixture")
    return data


def load_e0b_records(path: Path | None = None) -> tuple[SectorRecord, ...]:
    """Load frozen independent E0b paths and exact overlap oracle without disposable inputs."""
    records = []
    for item in _fixture_data(path)["sectors"]:
        expected = ImmutableMatrix(
            [[sympify(value) for value in row] for row in item["expected_overlap"]]
        )
        records.append(
            SectorRecord(
                tuple(item["sector"]),
                tuple(_record(row) for row in item["natural"]),
                tuple(_record(row) for row in item["persistent"]),
                expected,
            )
        )
    return tuple(records)


def load_active_family_spans(path: Path | None = None) -> tuple[ActiveFamilySpan, ...]:
    """Load accepted rank/nullity oracle data for the fourteen active three_destroy family spans."""
    return tuple(
        ActiveFamilySpan(
            tuple(item["source"]),
            tuple(item["target"]),
            tuple(
                (name, tuple(sorted(values.items())))
                for name, values in sorted(item["components"].items())
            ),
            tuple(sorted(item["family_span"].items())),
        )
        for item in _fixture_data(path)["active_family_spans"]
    )


def _state_key(record: StateRecord) -> tuple[tuple[int, int, int], int, int, int]:
    return record.skeleton, record.two_j, record.two_m, record.inner_two_j


def derive_state_sector(
    record: StateRecord,
    global_labels_by_active_slot: tuple[int, int, int] = (0, 1, 2),
    orbital_irreps_by_global_label: dict[int, int] = E0B_GLOBAL_IRREPS,
) -> tuple[int, int, int]:
    """Derive N, XOR irrep, and spin from frozen state content and an explicit embedding."""
    if len(global_labels_by_active_slot) != 3 or len(set(global_labels_by_active_slot)) != 3:
        raise ValueError("active global embedding must be complete and unique")
    irrep = 0
    for label, occupation in zip(global_labels_by_active_slot, record.skeleton, strict=True):
        if occupation == 1:
            try:
                irrep ^= orbital_irreps_by_global_label[label]
            except KeyError as error:
                raise ValueError("active global label has no orbital irrep") from error
    return sum(record.skeleton), irrep, record.two_j


def _gram(states: tuple[StateRecord, ...], representation: str) -> ImmutableMatrix:
    vectors = tuple(_state_vector(state, representation) for state in states)
    return ImmutableMatrix(
        len(states),
        len(states),
        lambda row, column: simplify(
            vectors[row].dot(vectors[column])
            if states[row].skeleton == states[column].skeleton
            else 0
        ),
    )


def validate_e0b_records(records: tuple[SectorRecord, ...]) -> None:
    """Fail closed on incomplete E0b partitions before any lift is generated."""
    if len(records) != 27 or len({record.sector for record in records}) != len(records):
        raise ValueError("E0b sector records are duplicate or incomplete")
    partitions = {"natural": {}, "persistent": {}}
    total = {"natural": 0, "persistent": 0}
    for record in records:
        for representation, states in (
            ("natural", record.natural),
            ("persistent", record.persistent),
        ):
            if len({_state_key(state) for state in states}) != len(states):
                raise ValueError(f"E0b {representation} state keys are duplicate")
            if any(derive_state_sector(state) != record.sector for state in states):
                raise ValueError(f"E0b {representation} state sector is not derived from its state")
            if _gram(states, representation) != eye(len(states)):
                raise ValueError(f"E0b {representation} Gram matrix is not identity")
            total[representation] += len(states)
            for state in states:
                partitions[representation][state.skeleton] = (
                    partitions[representation].get(state.skeleton, 0) + 1
                )
        if len(record.natural) != len(record.persistent):
            raise ValueError("E0b sector has unequal source/target multiplicity spaces")
        if record.expected_overlap.shape != (len(record.persistent), len(record.natural)):
            raise ValueError("E0b expected overlap dimensions disagree with sector records")
    if (
        total != {"natural": 64, "persistent": 64}
        or partitions["natural"] != partitions["persistent"]
    ):
        raise ValueError("E0b basis partitions are incomplete")
    for skeleton, count in partitions["natural"].items():
        if count != 2 ** sum(occupation == 1 for occupation in skeleton):
            raise ValueError("E0b skeleton partition is incomplete")


def generate_sector_lifts(
    records: tuple[SectorRecord, ...] | None = None,
) -> tuple[SectorLift, ...]:
    """Generate every frozen E0b lift with library vectors and validate all records exactly."""
    checked_records = records or load_e0b_records()
    validate_e0b_records(checked_records)
    lifts = []
    for record in checked_records:
        natural_vectors = tuple(_state_vector(state, "natural") for state in record.natural)
        persistent_vectors = tuple(
            _state_vector(state, "persistent") for state in record.persistent
        )
        overlap = ImmutableMatrix(
            len(record.persistent),
            len(record.natural),
            lambda row, column: simplify(
                persistent_vectors[row].dot(natural_vectors[column])
                if record.persistent[row].skeleton == record.natural[column].skeleton
                else 0
            ),
        )
        if overlap != record.expected_overlap:
            raise ValueError(
                f"E0b library lift disagrees with independent record for sector {record.sector}"
            )
        natural_key = make_tree_key(
            "natural", (0, 1, 2), leaf_ranks=_state_ranks(record.natural[0]), flux=record.sector[1]
        )
        persistent_key = make_tree_key(
            "persistent",
            (0, 1, 2),
            leaf_ranks=_state_ranks(record.persistent[0]),
            flux=record.sector[1],
        )
        transform = tagged_transform(natural_key, persistent_key, record.sector, overlap)
        forward = ImmutableMatrix.hstack(
            *(
                transform_coordinates(
                    tagged_coordinates(natural_key, record.sector, eye(overlap.cols).col(index)),
                    natural_key,
                    persistent_key,
                    dimensions=overlap.shape,
                    transform=transform,
                ).values
                for index in range(overlap.cols)
            )
        )
        inverse = ImmutableMatrix.hstack(
            *(
                transform_coordinates(
                    tagged_coordinates(persistent_key, record.sector, eye(overlap.rows).col(index)),
                    persistent_key,
                    natural_key,
                    dimensions=(overlap.rows, overlap.cols),
                    transform=transform,
                ).values
                for index in range(overlap.rows)
            )
        )
        if (
            forward != overlap
            or inverse != overlap.H
            or simplify(overlap.H * overlap) != eye(overlap.cols)
            or simplify(overlap * overlap.H) != eye(overlap.rows)
        ):
            raise ValueError(f"tagged E0b transform did not reproduce sector {record.sector}")
        lifts.append(SectorLift(record.sector, overlap, record.expected_overlap, forward, inverse))
    return tuple(lifts)


def serialize_sector_lifts(records: tuple[SectorRecord, ...] | None = None) -> str:
    """Stable serialization for cross-process determinism checks."""
    return "\n".join(
        f"{lift.sector}|{lift.generated_overlap.tolist()}|{lift.inverse.tolist()}"
        for lift in generate_sector_lifts(records)
    )

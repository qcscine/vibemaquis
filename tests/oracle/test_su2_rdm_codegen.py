"""Independent exact G2 oracle suite; no production evaluator is imported."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from functools import lru_cache
from itertools import product
from pathlib import Path

from sympy import Integer, Matrix, Rational, eye, simplify, sqrt, sympify, zeros

from tools.su2_rdm_codegen.conventions import (
    LOCAL_MULTIPLETS,
    cg,
    dual_component,
    fuse,
    graded_swap_phase,
    project_local_rmes,
    reconstruct_component,
    reduced_adjoint,
    su2_swap_phase,
    triangle,
)
from tools.su2_rdm_codegen.emit import artifact_bytes
from tools.su2_rdm_codegen.fock4 import (
    apply_ladder,
    apply_word,
    local_ladders,
    local_tensor_families,
    spin_traced_rdm_matrix,
)
from tools.su2_rdm_codegen.rdm import (
    actions_from_partition,
    channel_coefficients,
    explicit_spin_trace,
    known_three_site_witness,
    reconstructed_spin_trace,
    restricted_growth_strings,
    scalar_dimensions,
)
from tools.su2_rdm_codegen.runtime_local import derive_family_adapters, runtime_local_operators
from tools.su2_rdm_codegen.trees import (
    adjacent_swap_transform,
    balanced,
    basis_matrix,
    f_move_closed_6j,
    left_associated,
    overlap,
    permutation_transform,
    permute_vector,
)

ROOT = Path(__file__).resolve().parents[2]
Action = tuple[str, int]


def full_binary_shapes(items: tuple[int, ...]):
    if len(items) == 1:
        return (items[0],)
    values = []
    for split in range(1, len(items)):
        for lhs in full_binary_shapes(items[:split]):
            for rhs in full_binary_shapes(items[split:]):
                values.append((lhs, rhs))
    return tuple(values)


def right_associated(items: tuple[int, ...]):
    if len(items) == 1:
        return items[0]
    return (items[0], right_associated(items[1:]))


def exact_zero(matrix: Matrix) -> bool:
    return all(simplify(value) == 0 for value in matrix)


def frozen_koszul_product(permutation: tuple[int, ...], grades: tuple[int, ...]) -> int:
    """Independent Koszul product from the frozen two-spinor exchange rule."""
    valid_order = sorted(permutation) == list(range(len(permutation)))
    if not valid_order or len(grades) != len(permutation):
        raise ValueError("invalid graded permutation")
    phase = 1
    for new_left in range(len(permutation)):
        for new_right in range(new_left + 1, len(permutation)):
            if permutation[new_left] <= permutation[new_right]:
                continue
            old_left = permutation[new_left]
            old_right = permutation[new_right]
            # The quotient removes the SU(2) exchange phase and leaves exactly
            # the independently frozen Koszul contribution for this crossing.
            phase *= graded_swap_phase(
                1, 1, 0, grades[old_left], grades[old_right]
            ) * su2_swap_phase(1, 1, 0)
    return phase


def reference_component_permutation(
    vector: Matrix, permutation: tuple[int, ...], grades: tuple[int, ...]
) -> Matrix:
    """Bit-index component permutation independent of trees.permute_vector."""
    count = len(permutation)
    if vector.rows != 1 << count:
        raise ValueError("component vector has the wrong extent")
    sign = frozen_koszul_product(permutation, grades)
    result = [Integer(0)] * vector.rows
    for target_index in range(vector.rows):
        source_index = 0
        for new_position, old_position in enumerate(permutation):
            target_bit = (target_index >> (count - 1 - new_position)) & 1
            source_index |= target_bit << (count - 1 - old_position)
        result[target_index] = sign * vector[source_index]
    return Matrix(result)


# This reference is intentionally structured independently from fock4.py: it
# neither imports nor calls apply_ladder/apply_word/operator_sparse.
def reference_ladder(bits: int, kind: str, mode: int):
    if bits < 0 or mode < 0 or kind not in ("create", "annihilate"):
        raise ValueError("invalid reference ladder action")
    occupied = 1 if bits & (1 << mode) else 0
    wanted = 0 if kind == "create" else 1
    if occupied != wanted:
        return None
    lower_occupied = sum(1 for lower in range(mode) if bits & (1 << lower))
    sign = -1 if lower_occupied % 2 else 1
    target = bits ^ (1 << mode)
    return target, sign


def reference_word(bits: int, written: tuple[Action, ...]):
    coefficient = 1
    current = bits
    index = len(written)
    while index:
        index -= 1
        result = reference_ladder(current, written[index][0], written[index][1])
        if result is None:
            return None
        current, sign = result
        coefficient *= sign
    return current, coefficient


def spin_words(creators, annihilators):
    rank = len(creators)
    for spins in product((0, 1), repeat=rank):
        written = [("create", 2 * p + spin) for p, spin in zip(creators, spins, strict=True)]
        written.extend(
            ("annihilate", 2 * annihilators[i] + spins[i]) for i in reversed(range(rank))
        )
        yield tuple(written)


def spin_action(evaluator, creators, annihilators, source):
    values = {}
    for written in spin_words(creators, annihilators):
        result = evaluator(source, written)
        if result is not None:
            target, sign = result
            values[target] = values.get(target, 0) + sign
    return {target: value for target, value in values.items() if value}


def engine_spin_action(creators, annihilators, source):
    return spin_action(lambda bits, word: apply_word(bits, word), creators, annihilators, source)


def reference_spin_action(creators, annihilators, source):
    return spin_action(reference_word, creators, annihilators, source)


def matrix_column(matrix, source):
    return {
        target: int(matrix[target, source])
        for target in range(matrix.rows)
        if matrix[target, source] != 0
    }


def valid_source_for_word(written):
    current = {}
    initial = {}
    for kind, mode in reversed(written):
        required = 0 if kind == "create" else 1
        if mode in current:
            if current[mode] != required:
                return None
        else:
            initial[mode] = required
        current[mode] = 1 - required
    return sum(value << mode for mode, value in initial.items())


def meaningful_sources(creators, annihilators, support):
    values = {valid_source_for_word(word) for word in spin_words(creators, annihilators)}
    values.discard(None)
    if not values:
        mask = (1 << (2 * support)) - 1
        values = {0, mask, 0x5555 & mask, 0xAAAA & mask}
    return tuple(sorted(values))


def is_restricted_growth(partition):
    if not partition or partition[0] != 0:
        return False
    maximum = 0
    for value in partition[1:]:
        if value < 0 or value > maximum + 1:
            return False
        maximum = max(maximum, value)
    return True


# Independent hard-coded local JW matrices, row-major target/source order.
LOCAL_REFERENCE = {
    ("create", 0): ((0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0)),
    ("annihilate", 0): ((0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0)),
    ("create", 1): ((0, 0, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, -1, 0, 0)),
    ("annihilate", 1): ((0, 0, 1, 0), (0, 0, 0, -1), (0, 0, 0, 0), (0, 0, 0, 0)),
}
IDENTITY4 = tuple(tuple(int(row == col) for col in range(4)) for row in range(4))


def matmul4(lhs, rhs):
    return tuple(
        tuple(sum(lhs[row][inner] * rhs[inner][col] for inner in range(4)) for col in range(4))
        for row in range(4)
    )


def reference_local_word_matrix(written):
    value = IDENTITY4
    for action in written:
        value = matmul4(value, LOCAL_REFERENCE[action])
    return value


def fock_constructed_runtime_operators():
    """Independent Fock-matrix meaning of every recorded runtime LocalAlgebra row.

    The generator takes the runtime values as an explicit input; this rebuilds
    each one from local Fock components and the frozen projection, so a wrong
    transcription fails here as well as in the C++ cross-check.
    """
    local = local_ladders()
    parity = local["parity"]
    number = local["number"]
    docc = local["double_occupancy"]
    create = {1: local["create_alpha"], -1: local["create_beta"]}
    destroy = {1: local["annihilate_beta"], -1: -local["annihilate_alpha"]}
    cp = {q: matrix * parity for q, matrix in create.items()}
    pcp = {q: parity * matrix * parity for q, matrix in create.items()}
    pd = {q: parity * matrix for q, matrix in destroy.items()}
    pdp = {q: parity * matrix * parity for q, matrix in destroy.items()}
    vector = local_tensor_families()["particle_hole_vector"]["components"]
    specs = [
        ("identity", 0, 0, {0: local["identity"]}),
        ("identity_full", 0, 0, {0: local["identity"]}),
        ("fill", 0, 0, {0: parity}),
        ("create_fill", 1, 1, cp),
        ("create", 1, -1, pcp),
        ("destroy_fill", 1, 1, pd),
        ("destroy", 1, -1, pdp),
        ("create_fill_couple_down", 1, -1, cp),
        ("destroy_fill_couple_down", 1, -1, pd),
        ("create_couple_up", 1, 1, pcp),
        ("destroy_couple_up", 1, 1, pdp),
        ("create_fill_count", 1, 1, {q: matrix * number for q, matrix in cp.items()}),
        ("create_count", 1, -1, {q: matrix * number for q, matrix in pcp.items()}),
        ("destroy_fill_count", 1, 1, {q: matrix * docc for q, matrix in pd.items()}),
        ("destroy_count", 1, -1, {q: matrix * docc for q, matrix in pdp.items()}),
        ("count", 0, 0, {0: number}),
        ("double_occupancy", 0, 0, {0: docc}),
        ("empty_to_double", 0, 0, {0: local["empty_to_double"]}),
        ("double_to_empty", 0, 0, {0: local["double_to_empty"]}),
        ("count_fill", 0, 0, {0: number * parity}),
        ("flip_flat", 2, 0, {q: -matrix for q, matrix in vector.items()}),
        ("flip_up", 2, 2, {q: -matrix for q, matrix in vector.items()}),
        ("flip_down", 2, -2, {q: -matrix for q, matrix in vector.items()}),
    ]
    return {
        name: (rank, action, project_local_rmes(components, rank))
        for name, rank, action, components in specs
    }


# Regression pin: the hand-typed adapter literals that the generated table replaced.
EXPECTED_FAMILY_ADAPTERS = {
    ("create", -1): ("create", "-1"),
    ("create", 1): ("create_couple_up", "-1"),
    ("create_source_parity", -1): ("create_fill_couple_down", "1"),
    ("create_source_parity", 1): ("create_fill", "1"),
    ("destroy_dual", -1): ("destroy", "-1"),
    ("destroy_dual", 1): ("destroy_couple_up", "-1"),
    ("destroy_source_parity", -1): ("destroy_fill_couple_down", "-1"),
    ("destroy_source_parity", 1): ("destroy_fill", "-1"),
    ("double_occupancy", 0): ("double_occupancy", "1"),
    ("double_to_empty", 0): ("double_to_empty", "1"),
    ("empty_to_double", 0): ("empty_to_double", "1"),
    ("identity", 0): ("identity", "1"),
    ("number", 0): ("count", "1"),
    ("pair_create_scalar", 0): ("empty_to_double", "sqrt(2)"),
    ("pair_destroy_scalar", 0): ("double_to_empty", "-sqrt(2)"),
    ("parity", 0): ("fill", "1"),
    ("particle_hole_scalar", 0): ("count", "-sqrt(2)/2"),
    ("particle_hole_vector", -2): ("flip_down", "-1"),
    ("particle_hole_vector", 0): ("flip_flat", "-1"),
    ("particle_hole_vector", 2): ("flip_up", "-1"),
}

EXPECTED_FAMILY_BLOCKS = {
    "create": (("vacuum", "single", 1, "1"), ("single", "pair", 1, "-sqrt(2)")),
    "create_source_parity": (("vacuum", "single", 1, "1"), ("single", "pair", 1, "sqrt(2)")),
    "destroy_dual": (("single", "vacuum", -1, "-sqrt(2)"), ("pair", "single", -1, "-1")),
    "destroy_source_parity": (("single", "vacuum", -1, "sqrt(2)"), ("pair", "single", -1, "-1")),
    "double_occupancy": (("pair", "pair", 0, "1"),),
    "double_to_empty": (("pair", "vacuum", -2, "1"),),
    "empty_to_double": (("vacuum", "pair", 2, "1"),),
    "identity": (
        ("vacuum", "vacuum", 0, "1"),
        ("single", "single", 0, "1"),
        ("pair", "pair", 0, "1"),
    ),
    "number": (("single", "single", 0, "1"), ("pair", "pair", 0, "2")),
    "pair_create_scalar": (("vacuum", "pair", 2, "sqrt(2)"),),
    "pair_destroy_scalar": (("pair", "vacuum", -2, "-sqrt(2)"),),
    "parity": (
        ("vacuum", "vacuum", 0, "1"),
        ("single", "single", 0, "-1"),
        ("pair", "pair", 0, "1"),
    ),
    "particle_hole_scalar": (
        ("single", "single", 0, "-sqrt(2)/2"),
        ("pair", "pair", 0, "-sqrt(2)"),
    ),
    "particle_hole_vector": (("single", "single", 0, "-sqrt(6)/2"),),
}


class FockTests(unittest.TestCase):
    def test_car_nilpotency_and_independent_action_all_eight_modes(self):
        for modes in range(1, 9):
            dimension = 1 << modes
            for mode in range(modes):
                for bits in range(dimension):
                    for kind in ("create", "annihilate"):
                        self.assertEqual(
                            apply_ladder(bits, mode, kind == "create"),
                            reference_ladder(bits, kind, mode),
                        )
                        first = apply_ladder(bits, mode, kind == "create")
                        self.assertIsNone(
                            None
                            if first is None
                            else apply_ladder(first[0], mode, kind == "create")
                        )
                for other in range(modes):
                    for bits in range(dimension):
                        left = apply_word(bits, (("annihilate", mode), ("create", other)))
                        right = apply_word(bits, (("create", other), ("annihilate", mode)))
                        total = {}
                        for value in (left, right):
                            if value is not None:
                                total[value[0]] = total.get(value[0], 0) + value[1]
                        total = {key: value for key, value in total.items() if value}
                        self.assertEqual(total, {bits: 1} if mode == other else {})

    def test_all_local_words_through_length_eight_against_independent_matrices(self):
        alphabet = tuple(LOCAL_REFERENCE)
        level = [((), IDENTITY4)]
        checked = 1
        for _length in range(1, 9):
            next_level = []
            for prefix, prefix_matrix in level:
                for action in alphabet:
                    written = prefix + (action,)
                    reference = matmul4(prefix_matrix, LOCAL_REFERENCE[action])
                    self.assertEqual(reference, reference_local_word_matrix(written))
                    for source in range(4):
                        actual = apply_word(source, written)
                        expected_column = {
                            row: reference[row][source]
                            for row in range(4)
                            if reference[row][source]
                        }
                        actual_column = {} if actual is None else {actual[0]: actual[1]}
                        self.assertEqual(actual_column, expected_column)
                    next_level.append((written, reference))
                    checked += 1
            level = next_level
        self.assertEqual(checked, 87381)

    def test_explicit_long_word_right_to_left_anchors(self):
        anchors = (
            (
                ("create", 4),
                ("create", 2),
                ("annihilate", 0),
                ("create", 3),
                ("annihilate", 7),
                ("annihilate", 6),
            ),
            (
                ("annihilate", 3),
                ("annihilate", 6),
                ("annihilate", 0),
                ("create", 0),
                ("annihilate", 4),
                ("create", 4),
                ("create", 6),
                ("annihilate", 5),
            ),
        )
        for word in anchors:
            source = valid_source_for_word(word)
            self.assertIsNotNone(source)
            self.assertEqual(apply_word(source, word), reference_word(source, word))
            self.assertNotEqual(
                apply_word(source, word), reference_word(source, tuple(reversed(word)))
            )

    def test_recorded_runtime_operators_have_fock_meaning(self):
        recorded = runtime_local_operators()
        self.assertEqual(len(recorded), 23)
        constructed = fock_constructed_runtime_operators()
        self.assertEqual([item["name"] for item in recorded], list(constructed))
        for item in recorded:
            rank, action, blocks = constructed[item["name"]]
            self.assertEqual((item["two_rank"], item["action"]), (rank, action), item["name"])
            expected = {(b["source"], b["target"]): (b["particle_delta"], b["rme"]) for b in blocks}
            actual = {
                (b["source"], b["target"]): (b["particle_delta"], b["rme"]) for b in item["blocks"]
            }
            self.assertEqual(set(actual), set(expected), item["name"])
            for slot, (delta, value) in expected.items():
                self.assertEqual(actual[slot][0], delta)
                self.assertEqual(simplify(actual[slot][1] - value), 0, (item["name"], slot))

    def test_family_adapter_is_exact_unique_and_pins_replaced_literals(self):
        families = local_tensor_families()
        runtime = {item["name"]: item for item in runtime_local_operators()}
        slots = [(a.name, b.name) for a in LOCAL_MULTIPLETS for b in LOCAL_MULTIPLETS]

        def dense(blocks):
            values = {(b["source"], b["target"]): b["rme"] for b in blocks}
            return [values.get(slot, Integer(0)) for slot in slots]

        rows = derive_family_adapters()
        actual = {(row["family"], row["action"]): (row["kind"], str(row["scale"])) for row in rows}
        self.assertEqual(actual, EXPECTED_FAMILY_ADAPTERS)
        for row in rows:
            family = dense(families[row["family"]]["blocks"])
            kind = runtime[row["kind"]]
            self.assertEqual(
                (kind["two_rank"], kind["action"]),
                (families[row["family"]]["two_rank"], row["action"]),
            )
            for lhs, rhs in zip(family, dense(kind["blocks"]), strict=True):
                self.assertEqual(simplify(lhs - row["scale"] * rhs), 0)
            # Every other proportional kind with the same descriptor is an exact alias.
            for other in runtime.values():
                if other["name"] == row["kind"] or (other["two_rank"], other["action"]) != (
                    kind["two_rank"],
                    kind["action"],
                ):
                    continue
                if dense(other["blocks"]) == dense(kind["blocks"]):
                    self.assertGreater(
                        list(runtime).index(other["name"]), list(runtime).index(row["kind"])
                    )
                    continue
                candidate = dense(other["blocks"])
                pivot = next(i for i, value in enumerate(candidate) if value != 0)
                scale = family[pivot] / candidate[pivot]
                self.assertFalse(
                    scale != 0
                    and all(
                        simplify(lhs - scale * rhs) == 0
                        for lhs, rhs in zip(family, candidate, strict=True)
                    ),
                    other["name"],
                )

    def test_local_matrices_and_required_reduced_families(self):
        local = local_ladders()
        for action, expected in LOCAL_REFERENCE.items():
            name = f"{action[0]}_{'alpha' if action[1] == 0 else 'beta'}"
            self.assertEqual(
                tuple(tuple(int(local[name][row, col]) for col in range(4)) for row in range(4)),
                expected,
            )
        families = local_tensor_families()
        self.assertEqual(set(families), set(EXPECTED_FAMILY_BLOCKS))
        for name, family in families.items():
            actual = tuple(
                (block["source"], block["target"], block["particle_delta"], str(block["rme"]))
                for block in family["blocks"]
            )
            self.assertEqual(actual, EXPECTED_FAMILY_BLOCKS[name])
            self.assertTrue(family["blocks"])
            for block in family["blocks"]:
                source = next(item for item in LOCAL_MULTIPLETS if item.name == block["source"])
                target = next(item for item in LOCAL_MULTIPLETS if item.name == block["target"])
                witnessed = False
                for two_ms, source_index in source.magnetic_rows:
                    for two_mt, target_index in target.magnetic_rows:
                        two_q = two_mt - two_ms
                        if two_q not in family["components"]:
                            continue
                        actual_component = family["components"][two_q][target_index, source_index]
                        expected_component = reconstruct_component(
                            block["rme"],
                            source.two_spin,
                            two_ms,
                            family["two_rank"],
                            two_q,
                            target.two_spin,
                            two_mt,
                        )
                        self.assertEqual(simplify(actual_component - expected_component), 0)
                        witnessed |= expected_component != 0
                self.assertTrue(witnessed)

    def test_reduced_adjoint_on_every_accepted_pair(self):
        adapters = {item["name"]: item for item in runtime_local_operators()}
        pairs = (
            ("create_fill", "destroy_fill"),
            ("create", "destroy"),
            ("empty_to_double", "double_to_empty"),
            ("create_fill_count", "destroy_fill_count"),
            ("create_count", "destroy_count"),
            ("create_fill_couple_down", "destroy_fill_couple_down"),
            ("create_couple_up", "destroy_couple_up"),
        )
        particles = {item.name: item.particle_number for item in LOCAL_MULTIPLETS}
        for forward_name, reverse_name in pairs:
            forward = adapters[forward_name]
            reverse = adapters[reverse_name]
            reverse_blocks = {
                (block["source"], block["target"]): block["rme"] for block in reverse["blocks"]
            }
            for block in forward["blocks"]:
                source = next(item for item in LOCAL_MULTIPLETS if item.name == block["source"])
                target = next(item for item in LOCAL_MULTIPLETS if item.name == block["target"])
                expected = reduced_adjoint(
                    block["rme"], source.two_spin, target.two_spin, particles[target.name]
                )
                self.assertEqual(simplify(reverse_blocks[(target.name, source.name)] - expected), 0)


class FusionTests(unittest.TestCase):
    def test_scalar_counts_orthogonality_and_spin_trace(self):
        self.assertEqual(scalar_dimensions(), {1: 1, 2: 2, 3: 5, 4: 14})
        for rank in range(1, 5):
            shape = left_associated(2 * rank)
            variances = (1,) * rank + (-1,) * rank
            basis = basis_matrix(shape, variances)
            self.assertEqual(simplify(basis.T * basis), eye(basis.cols))
            self.assertEqual(reconstructed_spin_trace(rank), explicit_spin_trace(rank))
        self.assertEqual([str(value) for value in channel_coefficients(1)], ["-sqrt(2)"])
        self.assertEqual([str(value) for value in channel_coefficients(2)], ["-1", "sqrt(3)"])

    @staticmethod
    @lru_cache(maxsize=None)
    def explicit_f(a, b, c, total, e, f):
        value = Integer(0)
        for ma in range(-a, a + 1, 2):
            for mb in range(-b, b + 1, 2):
                for mc in range(-c, c + 1, 2):
                    me = ma + mb
                    mf = mb + mc
                    mt = ma + mb + mc
                    if mt != total:  # one normalized highest-weight component
                        continue
                    value += (
                        cg(a, ma, b, mb, e, me)
                        * cg(e, me, c, mc, total, mt)
                        * cg(b, mb, c, mc, f, mf)
                        * cg(a, ma, f, mf, total, mt)
                    )
        return simplify(value)

    def test_general_bounded_f_and_r_formula_anchors(self):
        f_count = r_count = 0
        for a, b, c, total in product(range(5), repeat=4):
            for e in fuse(a, b):
                if not triangle(e, c, total):
                    continue
                for f in fuse(b, c):
                    if not triangle(a, f, total):
                        continue
                    self.assertEqual(
                        f_move_closed_6j(a, b, c, total, e, f),
                        self.explicit_f(a, b, c, total, e, f),
                    )
                    f_count += 1
        for a, b in product(range(5), repeat=2):
            for coupled in fuse(a, b):
                for ma in range(-a, a + 1, 2):
                    for mb in range(-b, b + 1, 2):
                        mc = ma + mb
                        original = cg(a, ma, b, mb, coupled, mc)
                        for grade_a, grade_b in product((0, 1), repeat=2):
                            koszul = -1 if grade_a and grade_b else 1
                            swapped = cg(b, mb, a, ma, coupled, mc)
                            self.assertEqual(
                                simplify(koszul * original),
                                simplify(
                                    graded_swap_phase(a, b, coupled, grade_a, grade_b) * swapped
                                ),
                            )
                            self.assertEqual(abs(su2_swap_phase(a, b, coupled)), 1)
                            r_count += 1
        self.assertGreaterEqual(f_count, 800)
        self.assertGreaterEqual(r_count, 500)

    def test_all_four_leaf_pentagon_paths(self):
        shapes = full_binary_shapes((0, 1, 2, 3))
        variances = (1, 1, -1, -1)
        for source in shapes:
            for target in shapes:
                direct = overlap(source, target, variances)
                for intermediate in shapes:
                    via = overlap(intermediate, target, variances) * overlap(
                        source, intermediate, variances
                    )
                    self.assertEqual(simplify(direct - via), zeros(2))
        self.assertEqual(len(shapes), 5)

    def test_six_and_eight_leaf_recoupling_path_independence(self):
        for leaves, dimension in ((6, 5), (8, 14)):
            items = tuple(range(leaves))
            shapes = (
                left_associated(leaves),
                balanced(items),
                right_associated(items),
                (balanced(items[: leaves // 2]), balanced(items[leaves // 2 :])),
            )
            variances = (1,) * (leaves // 2) + (-1,) * (leaves // 2)
            for source in shapes:
                for target in shapes:
                    direct = overlap(source, target, variances)
                    self.assertEqual(direct.shape, (dimension, dimension))
                    for intermediate in shapes:
                        via = overlap(intermediate, target, variances) * overlap(
                            source, intermediate, variances
                        )
                        self.assertTrue(exact_zero(direct - via))

    @staticmethod
    def adjacent_sequence(shape, variances, permutation, root=0):
        order = list(range(len(permutation)))
        current_variances = list(variances)
        matrix = eye(basis_matrix(shape, tuple(variances), root).cols)
        for target_position, wanted in enumerate(permutation):
            current_position = order.index(wanted)
            while current_position > target_position:
                position = current_position - 1
                step = adjacent_swap_transform(shape, tuple(current_variances), position, root)
                matrix = step * matrix
                order[position], order[position + 1] = order[position + 1], order[position]
                current_variances[position], current_variances[position + 1] = (
                    current_variances[position + 1],
                    current_variances[position],
                )
                current_position -= 1
        return simplify(matrix), tuple(current_variances)

    def test_adjacent_swaps_and_permutation_composition_through_eight_leaves(self):
        for leaves in (4, 6, 8):
            shape = left_associated(leaves)
            variances = (1,) * (leaves // 2) + (-1,) * (leaves // 2)
            permutations = (tuple(reversed(range(leaves))), tuple(range(1, leaves)) + (0,))
            for permutation in permutations:
                direct = permutation_transform(shape, shape, variances, permutation)
                via, permuted_variances = self.adjacent_sequence(shape, variances, permutation)
                self.assertEqual(permuted_variances, tuple(variances[i] for i in permutation))
                self.assertTrue(exact_zero(direct - via))
            first, second = permutations
            first_matrix = permutation_transform(shape, shape, variances, first)
            first_variances = tuple(variances[i] for i in first)
            second_matrix = permutation_transform(shape, shape, first_variances, second)
            composed = tuple(first[i] for i in second)
            direct = permutation_transform(shape, shape, variances, composed)
            self.assertTrue(exact_zero(direct - second_matrix * first_matrix))

    def test_higher_leaf_component_permutations_use_independent_koszul_signs(self):
        cases = (
            (tuple(reversed(range(6))), (1,) * 6, -1),
            ((2, 5, 0, 4, 1, 3), (1, 0, 1, 1, 0, 1), -1),
            (tuple(reversed(range(8))), (1,) * 8, 1),
            ((7, 6, 5, 4, 3, 2, 0, 1), (1,) * 8, -1),
            ((7, 2, 5, 0, 6, 1, 4, 3), (1, 1, 0, 1, 0, 1, 1, 0), -1),
        )
        odd_anchors = 0
        for permutation, grades, expected_sign in cases:
            vector = Matrix(range(1, (1 << len(permutation)) + 1))
            reference = reference_component_permutation(vector, permutation, grades)
            actual = permute_vector(vector, permutation, grades)
            self.assertEqual(frozen_koszul_product(permutation, grades), expected_sign)
            self.assertEqual(actual, reference)

            ungraded = reference_component_permutation(vector, permutation, (0,) * len(permutation))
            if expected_sign == -1:
                odd_anchors += 1
                self.assertEqual(actual, -ungraded)
                self.assertNotEqual(actual, ungraded)
            else:
                self.assertEqual(actual, ungraded)
        self.assertEqual(odd_anchors, 4)

    def test_two_oriented_reassociating_f_r_hexagons(self):
        source = ((0, 1), 2)
        variances = (1, 1, -1)
        for permutation, target in (
            ((1, 2, 0), ((1, 2), 0)),
            ((2, 0, 1), (2, (0, 1))),
        ):
            direct = permutation_transform(source, target, variances, permutation, 1)
            braided, target_variances = self.adjacent_sequence(source, variances, permutation, 1)
            reassociated = overlap(source, target, target_variances, 1) * braided
            self.assertTrue(exact_zero(direct - reassociated))

    def test_both_cup_cap_snakes_and_pivotal_sign(self):
        dual = Matrix([[0, -1], [1, 0]])
        inverse_dual = -dual
        self.assertEqual(dual * inverse_dual, eye(2))
        self.assertEqual(inverse_dual * dual, eye(2))
        self.assertEqual(dual * dual, -eye(2))
        for raw_column, raw in enumerate((-1, 1)):
            effective, phase = dual_component(raw)
            effective_row = (-1, 1).index(effective)
            self.assertEqual(dual[effective_row, raw_column], phase)


class RDMOracleTests(unittest.TestCase):
    def test_complete_rank_one_and_two_matrices_k_le_four(self):
        count = columns = 0
        for norbitals in range(1, 5):
            for p, q in product(range(norbitals), repeat=2):
                matrix = spin_traced_rdm_matrix(norbitals, (p,), (q,))
                for source in range(matrix.cols):
                    self.assertEqual(
                        matrix_column(matrix, source), reference_spin_action((p,), (q,), source)
                    )
                    columns += 1
                count += 1
            for p, q, r, s in product(range(norbitals), repeat=4):
                matrix = spin_traced_rdm_matrix(norbitals, (p, r), (q, s))
                for source in range(matrix.cols):
                    self.assertEqual(
                        matrix_column(matrix, source), reference_spin_action((p, r), (q, s), source)
                    )
                    columns += 1
                count += 1
        self.assertEqual(count, 384)
        self.assertGreater(columns, 50000)

    def test_three_site_counterexample(self):
        self.assertEqual(known_three_site_witness(), (5, 20, 1))
        self.assertEqual(engine_spin_action((0, 1), (1, 2), 20), {5: 1})
        self.assertEqual(reference_spin_action((0, 1), (1, 2), 20), {5: 1})

    def test_all_4140_rank_four_equality_partitions_independently(self):
        partitions = tuple(restricted_growth_strings(8))
        self.assertEqual(len(partitions), 4140)
        self.assertEqual(len(set(partitions)), 4140)
        self.assertTrue(all(is_restricted_growth(partition) for partition in partitions))
        # Independent inverse census: every RGS maps to one set partition and back.
        canonical_sets = {
            tuple(
                tuple(index for index, value in enumerate(partition) if value == block)
                for block in range(max(partition) + 1)
            )
            for partition in partitions
        }
        self.assertEqual(len(canonical_sets), 4140)
        complete_columns = sparse_columns = 0
        for partition in partitions:
            support = max(partition) + 1
            creators, annihilators = actions_from_partition(partition)
            if support <= 4:
                matrix = spin_traced_rdm_matrix(support, creators, annihilators)
                for source in range(1 << (2 * support)):
                    expected = reference_spin_action(creators, annihilators, source)
                    self.assertEqual(matrix_column(matrix, source), expected)
                    complete_columns += 1
            else:
                sources = meaningful_sources(creators, annihilators, support)
                self.assertTrue(sources)
                for source in sources:
                    expected = reference_spin_action(creators, annihilators, source)
                    actual = engine_spin_action(creators, annihilators, source)
                    self.assertEqual(actual, expected)
                    sparse_columns += 1
        self.assertEqual(complete_columns, 499316)
        self.assertGreater(sparse_columns, 1000)

    def test_rank_three_and_four_distinct_support_complete_actions(self):
        for rank in (3, 4):
            creators = tuple(range(rank))
            annihilators = tuple(reversed(range(rank)))
            matrix = spin_traced_rdm_matrix(rank, creators, annihilators)
            nonzero = 0
            for source in range(1 << (2 * rank)):
                expected = reference_spin_action(creators, annihilators, source)
                actual = matrix_column(matrix, source)
                self.assertEqual(actual, expected)
                nonzero += bool(expected)
            self.assertGreater(nonzero, 0)

    def test_invalid_bounded_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            spin_traced_rdm_matrix(1, (), ())
        with self.assertRaises(ValueError):
            spin_traced_rdm_matrix(1, (1,), (0,))
        with self.assertRaises(ValueError):
            permutation_transform(
                left_associated(4), left_associated(4), (1, 1, -1, -1), (0, 0, 2, 3)
            )
        vector = Matrix(range(16))
        with self.assertRaises(ValueError):
            permute_vector(vector, (0, 1, 2, 3), (1, 0))
        with self.assertRaises(ValueError):
            permute_vector(vector, (0, 1, 2, 3), (1, 0, 2, 1))
        with self.assertRaises(ValueError):
            dual_component(0)


class ArtifactTests(unittest.TestCase):
    def test_checked_artifacts_cross_process_reproducibility_and_provenance(self):
        subprocess.run(
            [sys.executable, "-m", "tools.su2_rdm_codegen.generate", "--check"],
            cwd=ROOT,
            check=True,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        script = (
            "import hashlib; from tools.su2_rdm_codegen.emit import artifact_bytes; "
            "print(' '.join(hashlib.sha256(x).hexdigest() for x in artifact_bytes()))"
        )
        hashes = []
        for seed in ("1", "987654321", "random"):
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONHASHSEED": seed},
            )
            hashes.append(result.stdout.strip())
        self.assertEqual(len(set(hashes)), 1)

        manifest = json.loads((ROOT / "tests/data/su2_rdm/conventions.json").read_text())
        self.assertEqual(manifest["bounds"]["scalar_dimensions"], {"1": 1, "2": 2, "3": 5, "4": 14})
        provenance = manifest["provenance"]
        self.assertFalse(provenance["external_formulas_or_numerical_tables_copied"])
        compatibility = provenance["compatibility_map"]
        self.assertEqual(
            compatibility["classification"],
            "QCMaquis-adopted LocalOperatorKind names/actions with derived values",
        )
        self.assertEqual(
            provenance["interpreter"], {"implementation": "CPython", "version": "3.12.3"}
        )
        self.assertEqual(provenance["resolved_packages"], {"mpmath": "1.3.0", "sympy": "1.14.0"})
        locked = " ".join(provenance["locked_requirements"]["lines"])
        self.assertIn("a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c", locked)
        self.assertIn("e091cc3e99d2141a0ba2847328f5479b05d94a6635cb96148ccb3f34671bd8f5", locked)
        for source in ("__init__.py", "generate.py", "requirements.lock"):
            self.assertTrue(any(path.endswith(source) for path in manifest["generator_sources"]))

    def test_cpp_and_json_artifacts_have_identical_semantics(self):
        manifest = json.loads((ROOT / "tests/data/su2_rdm/conventions.json").read_text())
        cpp = (ROOT / "src/dmrg/measurement/su2/su2_rdm_tables.inc").read_text()
        scalar_pattern = re.compile(r"\{(\d+), (\d+), (\d+), \{([^}]*)\}, ([^}]+)\},")
        scalar_rows = scalar_pattern.findall(cpp.split("struct LocalReducedBlock")[0])
        expected_scalar = sum(len(rank["channels"]) for rank in manifest["ranks"])
        self.assertEqual(len(scalar_rows), expected_scalar)
        local_pattern = re.compile(
            r'\{"([^"]+)", "([^"]+)", "([^"]+)", (-?\d+), (-?\d+), (-?\d+), ([^}]+)\},'
        )
        local_rows = local_pattern.findall(cpp)
        expected_local = []
        for adapter in manifest["runtime_local_operators"]:
            for block in adapter["reduced_blocks"]:
                expected_local.append(
                    (
                        adapter["name"],
                        block["source"],
                        block["target"],
                        str(adapter["two_rank"]),
                        str(adapter["action"]),
                        str(block["particle_delta"]),
                        float(sympify(block["rme"])),
                    )
                )
        actual_local = [
            (family, source, target, rank, action, delta, float.fromhex(value))
            for family, source, target, rank, action, delta, value in local_rows
        ]
        self.assertEqual(actual_local, expected_local)
        adapter_pattern = re.compile(r"^    \{(\d+), (-?\d+), (\d+), ([^}]+)\},$", re.MULTILINE)
        adapter_rows = adapter_pattern.findall(cpp.split("local_family_adapters[] = {")[1])
        family_ids = {
            family["name"]: index for index, family in enumerate(manifest["local_fock_algebra"])
        }
        expected_adapters = [
            (
                family_ids[row["family"]],
                row["action"],
                row["kind_index"],
                float.fromhex(row["binary64"].split("|")[0]),
            )
            for row in manifest["local_family_adapters"]
        ]
        actual_adapters = [
            (int(family), int(action), int(kind), float.fromhex(value))
            for family, action, kind, value in adapter_rows
        ]
        self.assertEqual(actual_adapters, expected_adapters)
        generated_json, generated_cpp = artifact_bytes()
        self.assertEqual(
            hashlib.sha256(generated_json).hexdigest(),
            hashlib.sha256((ROOT / "tests/data/su2_rdm/conventions.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            generated_cpp,
            (ROOT / "src/dmrg/measurement/su2/su2_rdm_tables.inc").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()

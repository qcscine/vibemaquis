"""Deterministic provenance-rich artifacts for the bounded algebra."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import struct
from fractions import Fraction
from pathlib import Path

from sympy import Matrix, Rational, simplify, sympify

from .fock4 import local_tensor_families, matrix_entries
from .local_reduction import all_local_reductions
from .rdm import channel_coefficients, rdm_variances, scalar_dimensions
from .runtime_local import derive_family_adapters, runtime_local_operators
from .trees import (
    adjacent_swap_transform,
    balanced,
    canonical_scalar_states,
    left_associated,
    overlap,
    shape_text,
)

ROOT = Path(__file__).resolve().parents[2]
CONVENTIONS = ROOT / "tools/su2_rdm_codegen/GENERIC_SU2_RDM_CONVENTIONS.md"
JSON_PATH = ROOT / "tests/data/su2_rdm/conventions.json"
CPP_PATH = ROOT / "src/dmrg/measurement/su2/su2_rdm_tables.inc"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exact(value) -> str:
    return str(simplify(value))


def correctly_rounded(value) -> float:
    """IEEE binary64 nearest to an exact real, proven by exact midpoint comparison."""
    exact_value = sympify(value)
    if exact_value.is_Rational:
        return float(Fraction(int(exact_value.p), int(exact_value.q)))
    candidate = float(exact_value.evalf(40))
    for neighbour in (-math.inf, math.inf):
        midpoint = (Fraction(candidate) + Fraction(math.nextafter(candidate, neighbour))) / 2
        difference = exact_value - Rational(midpoint.numerator, midpoint.denominator)
        inside = difference.is_positive if neighbour < 0 else difference.is_negative
        if inside is not True:
            raise ValueError(f"cannot prove binary64 rounding of {exact_value}")
    return candidate


def binary64(value) -> str:
    number = correctly_rounded(value)
    bits = f"{struct.unpack('>Q', struct.pack('>d', number))[0]:016x}"
    return f"{number.hex()}|{bits}"


def sparse_matrix(matrix: Matrix):
    # Compact reviewed tuple schema: "row,column|exact|binary64-hex|bits".
    return [
        f"{row},{column}|{exact(matrix[row, column])}|{binary64(matrix[row, column])}"
        for row in range(matrix.rows)
        for column in range(matrix.cols)
        if matrix[row, column] != 0
    ]


def _local_manifest():
    result = []
    for name, family in sorted(local_tensor_families().items()):
        components = []
        for two_q, matrix in sorted(family["components"].items()):
            components.append({"two_q": two_q, "matrix": matrix_entries(matrix)})
        blocks = []
        for block in family["blocks"]:
            blocks.append(
                {
                    **{key: value for key, value in block.items() if key != "rme"},
                    "rme": exact(block["rme"]),
                    "binary64": binary64(block["rme"]),
                }
            )
        result.append(
            {
                "name": name,
                "two_rank": family["two_rank"],
                "components": components,
                "reduced_blocks": blocks,
            }
        )
    return result


def _runtime_manifest():
    result = []
    for adapter in runtime_local_operators():
        result.append(
            {
                "name": adapter["name"],
                "two_rank": adapter["two_rank"],
                "action": adapter["action"],
                "reduced_blocks": [
                    {
                        **{key: value for key, value in block.items() if key != "rme"},
                        "rme": exact(block["rme"]),
                        "binary64": binary64(block["rme"]),
                    }
                    for block in adapter["blocks"]
                ],
            }
        )
    return result


def _family_adapter_manifest():
    return [
        {
            "family": row["family"],
            "action": row["action"],
            "kind": row["kind"],
            "kind_index": row["kind_index"],
            "scale": exact(row["scale"]),
            "binary64": binary64(row["scale"]),
        }
        for row in derive_family_adapters()
    ]


def _local_reduction_manifest():
    return [
        {
            "actions": list(key.actions),
            "incoming_two_spin": key.incoming_two_spin,
            "path": list(key.path),
            "source_parity": key.source_parity,
            "terms": [
                {
                    "family": term.family,
                    "two_rank": term.two_rank,
                    "coefficient": exact(term.coefficient),
                    "binary64": binary64(term.coefficient),
                }
                for term in terms
            ],
        }
        for key, terms in all_local_reductions()
    ]


def build_manifest():
    environment = {
        "implementation": platform.python_implementation(),
        "version": platform.python_version(),
        "sympy": importlib.metadata.version("sympy"),
        "mpmath": importlib.metadata.version("mpmath"),
    }
    expected_environment = {
        "implementation": "CPython",
        "version": "3.12.3",
        "sympy": "1.14.0",
        "mpmath": "1.3.0",
    }
    if environment != expected_environment:
        raise RuntimeError(f"unreviewed generator environment: {environment}")
    ranks = []
    for rank in range(1, 5):
        leaves = 2 * rank
        shape = left_associated(leaves)
        states = canonical_scalar_states(leaves)
        coefficients = channel_coefficients(rank)
        braids = []
        variances = rdm_variances(rank)
        for position in range(leaves - 1):
            matrix = adjacent_swap_transform(shape, variances, position)
            braids.append({"position": position, "entries": sparse_matrix(matrix)})
        balanced_shape = balanced(tuple(range(leaves)))
        f_matrix = overlap(shape, balanced_shape, variances)
        ranks.append(
            {
                "particle_rank": rank,
                "leaf_count": leaves,
                "scalar_dimension": len(states),
                "canonical_shape": shape_text(shape),
                "balanced_shape": shape_text(balanced_shape),
                "channels": [
                    {
                        "index": index,
                        "internal_two_spins": list(state.semantic()),
                        "spin_trace_coefficient": exact(coefficients[index]),
                        "binary64": binary64(coefficients[index]),
                    }
                    for index, state in enumerate(states)
                ],
                "canonical_to_balanced": sparse_matrix(f_matrix),
                "adjacent_graded_braids": braids,
            }
        )
    source_files = [
        ROOT / "tools/su2_rdm_codegen/__init__.py",
        ROOT / "tools/su2_rdm_codegen/conventions.py",
        ROOT / "tools/su2_rdm_codegen/emit.py",
        ROOT / "tools/su2_rdm_codegen/fock4.py",
        ROOT / "tools/su2_rdm_codegen/generate.py",
        ROOT / "tools/su2_rdm_codegen/local_reduction.py",
        ROOT / "tools/su2_rdm_codegen/rdm.py",
        ROOT / "tools/su2_rdm_codegen/requirements.lock",
        ROOT / "tools/su2_rdm_codegen/runtime_local.py",
        ROOT / "tools/su2_rdm_codegen/trees.py",
        ROOT / "tools/su2_local_oracle/car.py",
        ROOT / "tools/su2_local_oracle/local.py",
        ROOT / "tools/su2_local_oracle/local_operator_table.py",
    ]
    lock_path = ROOT / "tools/su2_rdm_codegen/requirements.lock"
    lock_lines = [
        line.strip()
        for line in lock_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    manifest = {
        "bounds": {
            "max_particle_rank": 4,
            "max_leaves": 8,
            "scalar_dimensions": scalar_dimensions(),
        },
        "convention_sha256": sha256(CONVENTIONS.read_bytes()),
        "generator_sources": {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes())
            for path in sorted(source_files)
        },
        "provenance": {
            "derivation": "project-owned explicit magnetic/Fock projection",
            "interpreter": {
                "implementation": environment["implementation"],
                "version": environment["version"],
            },
            "resolved_packages": {"sympy": environment["sympy"], "mpmath": environment["mpmath"]},
            "locked_requirements": {
                "sha256": sha256(lock_path.read_bytes()),
                "lines": lock_lines,
            },
            "fermion_authority": "tools/su2_rdm_codegen/fock4.py integer bit action",
            "external_formulas_or_numerical_tables_copied": False,
            "compatibility_map": {
                "classification": (
                    "QCMaquis-adopted LocalOperatorKind names/actions with derived values"
                ),
                "authority": "QCMaquis 59635575; see src/dmrg/hamiltonian/model.cpp notice",
                "role": (
                    "runtime LocalAlgebra values are the target of the derived family adapter; "
                    "never an input to the generated RDM algebra"
                ),
            },
        },
        "local_fock_algebra": _local_manifest(),
        "local_reductions": _local_reduction_manifest(),
        "runtime_local_operators": _runtime_manifest(),
        "local_family_adapters": _family_adapter_manifest(),
        "ranks": ranks,
    }
    semantic = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    manifest["semantic_sha256"] = sha256(semantic)
    return manifest


def render_json(manifest) -> bytes:
    # Machine artifact: one deterministic line keeps generated support LOC bounded.
    return (
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode()


def _cpp_float(exact_value: str) -> str:
    return correctly_rounded(exact_value).hex()


def render_cpp(manifest) -> bytes:
    lines = [
        "// DO NOT EDIT: generated by tools.su2_rdm_codegen.generate.",
        "// Exact magnetic/Fock projection derived by tools/su2_rdm_codegen.",
        f"// semantic_sha256={manifest['semantic_sha256']}",
        "#pragma once",
        "#include <array>",
        "#include <cstdint>",
        "namespace vibemaquis::generated_su2_rdm {",
        f'inline constexpr const char semantic_sha256[] = "{manifest["semantic_sha256"]}";',
        "struct ScalarChannel { std::uint8_t rank, index, length; std::array<std::int8_t, 7> internal; double coefficient; };",
        "inline constexpr ScalarChannel scalar_channels[] = {",
    ]
    for rank in manifest["ranks"]:
        for channel in rank["channels"]:
            path = channel["internal_two_spins"]
            padded = path + [-1] * (7 - len(path))
            lines.append(
                "    {"
                + f"{rank['particle_rank']}, {channel['index']}, {len(path)}, "
                + "{"
                + ", ".join(map(str, padded))
                + "}, "
                + _cpp_float(channel["spin_trace_coefficient"])
                + "},"
            )
    lines.extend(
        [
            "};",
            "struct BraidEntry { std::uint8_t rank, position, row, column; double coefficient; };",
            "inline constexpr BraidEntry braid_entries[] = {",
        ]
    )
    for rank in manifest["ranks"]:
        for braid in rank["adjacent_graded_braids"]:
            for entry in braid["entries"]:
                indices, exact_value, _hex_value, _bits = entry.split("|")
                row, column = indices.split(",")
                lines.append(
                    f"    {{{rank['particle_rank']}, {braid['position']}, {row}, {column}, "
                    f"{_cpp_float(exact_value)}}},"
                )
    lines.extend(
        [
            "};",
            "struct LocalComponent { const char* family; std::int8_t two_rank, two_q; std::array<double, 16> matrix; };",
            "inline constexpr LocalComponent local_components[] = {",
        ]
    )
    for family in manifest["local_fock_algebra"]:
        for component in family["components"]:
            flattened = [value for row in component["matrix"] for value in row]
            values = ", ".join(_cpp_float(value) for value in flattened)
            lines.append(
                f'    {{"{family["name"]}", {family["two_rank"]}, {component["two_q"]}, '
                f"{{{values}}}}},"
            )
    family_names = [family["name"] for family in manifest["local_fock_algebra"]]
    lines.extend(
        [
            "};",
            "inline constexpr const char* local_family_names[] = {"
            + ", ".join(f'"{name}"' for name in family_names)
            + "};",
            "struct LocalReduction { std::uint8_t length, action_mask; bool source_parity; std::int8_t incoming; std::array<std::int8_t,4> path; std::uint8_t count; std::array<std::uint8_t,3> family; std::array<double,3> coefficient; };",
            "inline constexpr LocalReduction local_reductions[] = {",
        ]
    )
    family_ids = {name: index for index, name in enumerate(family_names)}
    reduction_rows = []
    for reduction in manifest["local_reductions"]:
        actions = reduction["actions"]
        mask = sum((action == 1) << index for index, action in enumerate(actions))
        path = reduction["path"] + [-1] * (4 - len(reduction["path"]))
        terms = reduction["terms"]
        if len(terms) > 3:
            raise ValueError("bounded local reduction exceeds three terms")
        families = [family_ids[term["family"]] for term in terms] + [0] * (3 - len(terms))
        coefficients = [_cpp_float(term["coefficient"]) for term in terms] + ["0x0.0p+0"] * (
            3 - len(terms)
        )
        reduction_rows.append(
            f"{{{len(actions)}, {mask}, {str(reduction['source_parity']).lower()}, "
            f"{reduction['incoming_two_spin']}, "
            f"{{{', '.join(map(str, path))}}}, {len(terms)}, "
            f"{{{', '.join(map(str, families))}}}, "
            f"{{{', '.join(coefficients)}}}}}"
        )
    for begin in range(0, len(reduction_rows), 3):
        lines.append("    " + ", ".join(reduction_rows[begin : begin + 3]) + ",")
    lines.extend(
        [
            "};",
            "struct LocalReducedBlock { const char* family; const char* source; const char* target; std::int8_t two_rank, action, particle_delta; double rme; };",
            "inline constexpr LocalReducedBlock local_blocks[] = {",
        ]
    )
    for family in manifest["runtime_local_operators"]:
        for block in family["reduced_blocks"]:
            lines.append(
                f'    {{"{family["name"]}", "{block["source"]}", "{block["target"]}", '
                f"{family['two_rank']}, {family['action']}, {block['particle_delta']}, "
                f"{_cpp_float(block['rme'])}}},"
            )
    runtime_names = [family["name"] for family in manifest["runtime_local_operators"]]
    lines.extend(
        [
            "};",
            "// Index i names LocalOperatorKind(i); a C++ test pins the enumerator order.",
            "inline constexpr const char* runtime_local_operator_names[] = {"
            + ", ".join(f'"{name}"' for name in runtime_names)
            + "};",
            "// family indexes local_family_names; kind indexes runtime_local_operator_names.",
            "struct LocalFamilyAdapter { std::uint8_t family; std::int8_t action; std::uint8_t kind; double scale; };",
            "inline constexpr LocalFamilyAdapter local_family_adapters[] = {",
        ]
    )
    for row in manifest["local_family_adapters"]:
        if runtime_names[row["kind_index"]] != row["kind"]:
            raise ValueError("family adapter kind index is inconsistent")
        lines.append(
            f"    {{{family_ids[row['family']]}, {row['action']}, {row['kind_index']}, "
            f"{_cpp_float(row['scale'])}}},"
        )
    lines.extend(["};", "} // namespace vibemaquis::generated_su2_rdm", ""])
    return "\n".join(lines).encode()


def payload_sha256(json_bytes: bytes, cpp_bytes: bytes) -> str:
    """SHA-256 over both generated payloads, each framed by its path and byte length.

    ``json_bytes`` is the canonical manifest rendering without ``payload_sha256``;
    scripts/verify_su2_rdm_artifacts.py recomputes this without SymPy.
    """
    digest = hashlib.sha256()
    for path, data in ((JSON_PATH, json_bytes), (CPP_PATH, cpp_bytes)):
        name = path.relative_to(ROOT).as_posix().encode()
        digest.update(name + b"\0" + str(len(data)).encode() + b"\0" + data)
    return digest.hexdigest()


def artifact_bytes():
    manifest = build_manifest()
    cpp_bytes = render_cpp(manifest)
    manifest["payload_sha256"] = payload_sha256(render_json(manifest), cpp_bytes)
    return render_json(manifest), cpp_bytes


def write_artifacts(json_path: Path = JSON_PATH, cpp_path: Path = CPP_PATH):
    json_bytes, cpp_bytes = artifact_bytes()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    cpp_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_bytes(json_bytes)
    cpp_path.write_bytes(cpp_bytes)

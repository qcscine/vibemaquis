#!/usr/bin/env python3
"""Verify dependency-free provenance for checked-in generic-SU(2) artifacts.

This gate checks provenance hashes, cross-artifact digest identity, and the
payload digest the generator records over the exact bytes of the generated
manifest and C++ table, so a hand edit to any coefficient in either file fails.
It does not rederive the generated algebra; ``python -m
tools.su2_rdm_codegen.generate --check`` regenerates both files byte for byte and
``make check-oracles`` checks the algebra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

MANIFEST = Path("tests/data/su2_rdm/conventions.json")
TABLES = Path("src/dmrg/measurement/su2/su2_rdm_tables.inc")
CONVENTIONS = Path("tools/su2_rdm_codegen/GENERIC_SU2_RDM_CONVENTIONS.md")
LOCK = Path("tools/su2_rdm_codegen/requirements.lock")
GENERATOR_SOURCES = {
    "tools/su2_rdm_codegen/__init__.py",
    "tools/su2_rdm_codegen/conventions.py",
    "tools/su2_rdm_codegen/emit.py",
    "tools/su2_rdm_codegen/fock4.py",
    "tools/su2_rdm_codegen/generate.py",
    "tools/su2_rdm_codegen/local_reduction.py",
    "tools/su2_rdm_codegen/rdm.py",
    "tools/su2_rdm_codegen/requirements.lock",
    "tools/su2_rdm_codegen/runtime_local.py",
    "tools/su2_rdm_codegen/trees.py",
    "tools/su2_local_oracle/car.py",
    "tools/su2_local_oracle/local.py",
    "tools/su2_local_oracle/local_operator_table.py",
}
EXPECTED_PROVENANCE = {
    "derivation": "project-owned explicit magnetic/Fock projection",
    "fermion_authority": "tools/su2_rdm_codegen/fock4.py integer bit action",
}
EXPECTED_COMPATIBILITY = {
    "classification": "QCMaquis-adopted LocalOperatorKind names/actions with derived values",
    "authority": "QCMaquis 59635575; see src/dmrg/hamiltonian/model.cpp notice",
    "role": (
        "runtime LocalAlgebra values are the target of the derived family adapter; "
        "never an input to the generated RDM algebra"
    ),
}


class VerificationError(RuntimeError):
    """A checked artifact violated the provenance contract."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require_file(root: Path, relative: Path) -> Path:
    path = root / relative
    if not path.is_file():
        raise VerificationError(f"missing required artifact: {relative}")
    return path


def canonical_json(manifest: dict[str, object]) -> bytes:
    """The generator's deterministic one-line manifest rendering."""
    return (
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")


def payload_sha256(json_bytes: bytes, cpp_bytes: bytes) -> str:
    """Mirror of tools.su2_rdm_codegen.emit.payload_sha256 (path- and length-framed)."""
    digest = hashlib.sha256()
    for path, data in ((MANIFEST, json_bytes), (TABLES, cpp_bytes)):
        name = path.as_posix().encode("utf-8")
        digest.update(name + b"\0" + str(len(data)).encode("utf-8") + b"\0" + data)
    return digest.hexdigest()


def require_object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise VerificationError(f"{name} must be a JSON object")
    return value


def normalized_lock_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def verify(source: Path) -> str:
    root = source.resolve()
    manifest_path = require_file(root, MANIFEST)
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = require_object(json.loads(manifest_bytes.decode("utf-8")), "manifest")
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise VerificationError(f"invalid manifest JSON: {error}") from error
    if manifest_bytes != canonical_json(manifest):
        raise VerificationError("manifest is not in the generator's canonical rendering")
    recorded_payload = manifest.get("payload_sha256")
    if not isinstance(recorded_payload, str):
        raise VerificationError("manifest payload_sha256 must be a string")

    recorded_semantic = manifest.get("semantic_sha256")
    if not isinstance(recorded_semantic, str):
        raise VerificationError("manifest semantic_sha256 must be a string")
    semantic_payload = dict(manifest)
    del semantic_payload["semantic_sha256"]
    del semantic_payload["payload_sha256"]
    semantic = sha256(
        json.dumps(
            semantic_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    )
    if recorded_semantic != semantic:
        raise VerificationError(
            f"manifest semantic digest mismatch: recorded {recorded_semantic}, computed {semantic}"
        )

    sources = require_object(manifest.get("generator_sources"), "generator_sources")
    for name in sources:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise VerificationError(f"generator source escapes repository root: {name}")
    if set(sources) != GENERATOR_SOURCES:
        missing = sorted(GENERATOR_SOURCES - set(sources))
        extra = sorted(set(sources) - GENERATOR_SOURCES)
        raise VerificationError(
            f"generator source inventory mismatch: missing={missing}, extra={extra}"
        )
    for name, recorded_digest in sources.items():
        relative = Path(name)
        path = require_file(root, relative)
        try:
            path.resolve().relative_to(root)
        except ValueError as error:
            raise VerificationError(f"generator source escapes repository root: {name}") from error
        actual_digest = sha256(path.read_bytes())
        if recorded_digest != actual_digest:
            raise VerificationError(f"generator source digest mismatch: {name}")

    convention_path = require_file(root, CONVENTIONS)
    if manifest.get("convention_sha256") != sha256(convention_path.read_bytes()):
        raise VerificationError("convention digest mismatch")

    provenance = require_object(manifest.get("provenance"), "provenance")
    for key, expected in EXPECTED_PROVENANCE.items():
        if provenance.get(key) != expected:
            raise VerificationError(f"provenance {key} must be exactly {expected!r}")
    if provenance.get("external_formulas_or_numerical_tables_copied") is not False:
        raise VerificationError("provenance must deny copied external formulas/numerical tables")

    lock_path = require_file(root, LOCK)
    locked = require_object(provenance.get("locked_requirements"), "locked_requirements")
    if locked.get("sha256") != sha256(lock_path.read_bytes()):
        raise VerificationError("locked requirements digest mismatch")
    if locked.get("lines") != normalized_lock_lines(lock_path):
        raise VerificationError("locked requirements normalized lines mismatch")

    compatibility = require_object(provenance.get("compatibility_map"), "compatibility_map")
    for key, expected in EXPECTED_COMPATIBILITY.items():
        if compatibility.get(key) != expected:
            raise VerificationError(f"compatibility_map {key} must be exactly {expected!r}")

    tables_path = require_file(root, TABLES)
    tables_bytes = tables_path.read_bytes()
    unrecorded = {key: value for key, value in manifest.items() if key != "payload_sha256"}
    payload = payload_sha256(canonical_json(unrecorded), tables_bytes)
    if recorded_payload != payload:
        raise VerificationError(
            f"generated payload digest mismatch: recorded {recorded_payload}, computed {payload}"
        )
    try:
        tables = tables_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise VerificationError(f"generated C++ artifact is not UTF-8: {error}") from error
    if not tables.startswith("// DO NOT EDIT: generated by tools.su2_rdm_codegen.generate.\n"):
        raise VerificationError("generated C++ banner is missing")
    if "namespace vibemaquis::generated_su2_rdm {" not in tables:
        raise VerificationError("generated C++ namespace is missing")
    comments = re.findall(r"^// semantic_sha256=([0-9a-f]{64})$", tables, re.MULTILINE)
    constants = re.findall(
        r'^inline constexpr const char semantic_sha256\[\] = "([0-9a-f]{64})";$',
        tables,
        re.MULTILINE,
    )
    if len(comments) != 1 or len(constants) != 1:
        raise VerificationError(
            f"generated C++ must contain exactly one digest comment and constant; "
            f"found {len(comments)} and {len(constants)}"
        )
    if comments[0] != semantic or constants[0] != semantic:
        raise VerificationError("generated C++ digest does not match manifest semantic digest")
    return semantic


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1], help="repository root"
    )
    args = parser.parse_args()
    try:
        digest = verify(args.source)
    except (OSError, VerificationError) as error:
        print(f"error: {error}")
        return 1
    print(f"SU2 RDM artifact provenance verified: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

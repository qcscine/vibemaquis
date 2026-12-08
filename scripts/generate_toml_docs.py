#!/usr/bin/env python3
"""Refresh TOML key types/defaults from schema, preserving curated groups and prose.

Every schema key must appear exactly once in its section. New keys require an
explicit place and description in the reference rather than a monolithic table.
Behavioral prose is maintained in the document; schema changes need prose review.
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "src/frontend/frontend_schema.hpp"
DOC = ROOT / "docs/user/input.md"
BEGIN = "<!-- BEGIN GENERATED TOML KEYS -->"
END = "<!-- END GENERATED TOML KEYS -->"


def descriptors() -> list[tuple[str, str, str, str, str]]:
    text = SCHEMA.read_text(encoding="utf-8")
    # Named array defaults, e.g. `default_max_bond_dims{64, 128, 256, 512}`.
    array_defaults = {
        name: "[" + ",".join(item.strip() for item in values.split(",")) + "]"
        for name, values in re.findall(r"\b(default_\w+)\{([^}]+)\}", text)
    }
    for required in ("default_max_bond_dims", "default_min_bond_dims"):
        if required not in array_defaults:
            raise RuntimeError(f"{required} metadata is missing")
    pattern = re.compile(
        r'Descriptor\s*\{\s*FieldId::\w+,\s*"([a-z][a-z0-9_.]*)",\s*"[^"]*",\s*'
        r'"[^"]*",\s*ValueCategory::(\w+),\s*(.*?),\s*'
        r'((?:"(?:[^"\\]|\\.)*"\s*)+),\s*'
        r'((?:"(?:[^"\\]|\\.)*"\s*)+)\},',
        re.DOTALL,
    )
    type_names = {
        "integer": "integer",
        "floating": "float",
        "boolean": "boolean",
        "string": "string",
        "integer_array": "integer array",
        "float_array": "float array",
        "integer_pairs": "array of integer pairs",
    }
    derived = {
        "dmrg.init.warmup.bond_dim": "first `dmrg.bond_dims.max` entry",
        "system.spin_twice": "`abs(FCIDUMP MS2)`",
        "system.orbital_order": "identity `[0,...,NORB-1]`",
        "measure.roots": "every root",
    }
    matches = pattern.findall(text)
    expected_descriptors = len(re.findall(r"\bDescriptor\s*\{\s*FieldId::", text))
    if len(matches) != expected_descriptors:
        raise RuntimeError(
            f"parsed {len(matches)} of {expected_descriptors} frontend schema descriptors"
        )

    def literal_text(value: str) -> str:
        return "".join(
            ast.literal_eval(literal) for literal in re.findall(r'"(?:[^"\\]|\\.)*"', value)
        )

    rows: list[tuple[str, str, str, str, str]] = []
    for key, category, default, description_literal, constraint_literal in matches:
        description = literal_text(description_literal)
        if not description:
            raise RuntimeError(f"frontend schema description is empty for {key}")
        if category == "table":
            continue
        constraint = literal_text(constraint_literal)
        if not constraint:
            raise RuntimeError(f"frontend schema constraint is empty for {key}")
        # Keys that also take one string.
        value_type = {
            "dmrg.extrapolation.bond_dims": '`"auto"` or integer array',
            "system.orbital_order": '`"fiedler"` or integer array',
        }.get(key, type_names[category])
        default = " ".join(default.split())
        if default == "NoDefault::required":
            default_text = "**required**, nonempty"
        elif default == "NoDefault::absent":
            default_text = "absent"
        elif default == "NoDefault::derived":
            default_text = derived[key]
        elif match := re.fullmatch(r'std::string_view\{"([^"]+)"\}', default):
            default_text = f'`"{match.group(1)}"`'
        elif match := re.fullmatch(r"std::int64_t\{(\d+)\}", default):
            default_text = f"`{match.group(1)}`"
        elif match := re.fullmatch(r"(?:Integer|Float)ArrayDefault\{(default_\w+)\}", default):
            default_text = f"`{array_defaults[match.group(1)]}`"
        elif default in ("true", "false"):
            default_text = f"`{default}`"
        elif default in ("IntegerArrayDefault{}", "FloatArrayDefault{}"):
            default_text = "`[]`"
        elif re.fullmatch(r"\d+\.\d+e-\d+", default):
            default_text = f"`{default}`"
        else:
            raise RuntimeError(f"unknown default metadata for {key}: {default}")

        rows.append((key, description, value_type, default_text, constraint))
    if not rows:
        raise RuntimeError("frontend schema contains no leaf descriptors")
    return rows


def render(document: str) -> str:
    start = document.find(BEGIN)
    end = document.find(END)
    if start < 0 or end < start:
        raise RuntimeError(f"{DOC} is missing generated-table markers")
    end += len(END)
    metadata = {key: (kind, default) for key, _, kind, default, _ in descriptors()}
    seen: set[str] = set()
    section = None
    lines = []
    for line in document[start:end].splitlines():
        if heading := re.fullmatch(r"#{3,4} `\[([a-z_.]+)\]`(?: — .*)?", line):
            section = heading.group(1)
        if row := re.fullmatch(r"\| `([a-z][a-z0-9_.]*)` \| (.*?) \| (.*?) \|", line):
            key, _, description = row.groups()
            if key not in metadata:
                raise RuntimeError(f"unknown TOML key in reference: {key}")
            if key in seen:
                raise RuntimeError(f"duplicate TOML key in reference: {key}")
            if key.rpartition(".")[0] != section:
                raise RuntimeError(f"{key} is outside its TOML section")
            if not description.strip():
                raise RuntimeError(f"empty TOML key description: {key}")
            seen.add(key)
            kind, default = metadata[key]
            line = f"| `{key}` | {kind}; {default} | {description} |"
        lines.append(line)
    if missing := metadata.keys() - seen:
        raise RuntimeError(f"TOML keys missing from reference: {', '.join(sorted(missing))}")
    return document[:start] + "\n".join(lines) + document[end:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    current = DOC.read_text(encoding="utf-8")
    expected = render(current)
    if args.check:
        if current != expected:
            print(f"{DOC.relative_to(ROOT)} is stale; run scripts/generate_toml_docs.py")
            return 1
        return 0
    DOC.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

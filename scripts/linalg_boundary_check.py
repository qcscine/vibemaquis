#!/usr/bin/env python3
"""Reject direct BLAS/LAPACK C API coupling outside vm::linalg backends."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ALLOWED = {
    pathlib.PurePosixPath("src/linalg/detail/host_blas.hpp"),
    pathlib.PurePosixPath("src/linalg/host_backend.cpp"),
}
TEST_FIXTURES = pathlib.PurePosixPath("tests/contract/fixtures/linalg_boundary")
SUFFIXES = {".cxx", ".cc", ".cpp", ".h", ".hpp"}
INCLUDE_PATTERN = re.compile(
    r"^\s*#\s*include\s*[<\"](?:mkl|cblas|lapacke)(?:\.h)?[>\"]", re.MULTILINE
)
INCLUDE_PREFIX = re.compile(r"^\s*#\s*include\s*$")
RAW_LITERAL = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')
PATTERNS = [
    re.compile(r"\bcblas_[A-Za-z0-9_]+\b"),
    re.compile(r"\bLAPACKE_[A-Za-z0-9_]+\b"),
    re.compile(r"\b(?:CBLAS_[A-Za-z0-9_]+|Cblas[A-Za-z0-9_]+|lapack_int)\b"),
    re.compile(
        r"\b(?:LAPACK_COL_MAJOR|LAPACK_ROW_MAJOR|LAPACK_WORK_MEMORY_ERROR|LAPACK_TRANSPOSE_MEMORY_ERROR)\b"
    ),
]


def mask_cpp(text: str, *, preserve_include_headers: bool = False) -> str:
    """Blank comments and literals while preserving offsets and line positions."""
    output: list[str] = []
    i = 0
    line_start = 0
    state = "code"
    quote = ""
    preserve_literal = False

    def append_masked(fragment: str, *, preserve: bool = False) -> None:
        nonlocal line_start
        for char in fragment:
            output.append(char if preserve or char == "\n" else " ")
            if char == "\n":
                line_start = len(output)

    while i < len(text):
        char = text[i]
        following = text[i + 1] if i + 1 < len(text) else ""
        if state == "code":
            if char == "/" and following == "/":
                append_masked(text[i : i + 2])
                i += 2
                state = "line"
                continue
            if char == "/" and following == "*":
                append_masked(text[i : i + 2])
                i += 2
                state = "block"
                continue
            raw = RAW_LITERAL.match(text, i)
            if raw and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                terminator = f'){raw.group(1)}"'
                end = text.find(terminator, raw.end())
                end = len(text) if end < 0 else end + len(terminator)
                append_masked(text[i:end])
                i = end
                continue
            if char in {'"', "'"}:
                prefix = "".join(output[line_start:])
                preserve_literal = (
                    preserve_include_headers and char == '"' and INCLUDE_PREFIX.fullmatch(prefix)
                )
                append_masked(char, preserve=preserve_literal)
                quote = char
                state = "literal"
                i += 1
                continue
            append_masked(char, preserve=True)
            i += 1
            continue
        if state == "line":
            append_masked(char)
            i += 1
            if char == "\n":
                state = "code"
            continue
        if state == "block":
            if char == "*" and following == "/":
                append_masked(text[i : i + 2])
                i += 2
                state = "code"
            else:
                append_masked(char)
                i += 1
            continue
        if char == "\\" and following:
            append_masked(text[i : i + 2], preserve=preserve_literal)
            i += 2
            continue
        append_masked(char, preserve=preserve_literal)
        i += 1
        if char == quote:
            state = "code"
            preserve_literal = False
    return "".join(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path, required=True)
    arguments = parser.parse_args()
    root = arguments.source.resolve()
    violations: list[str] = []
    for top in (root / "src", root / "include", root / "tests"):
        if not top.is_dir():
            continue
        for path in sorted(top.rglob("*")):
            if not path.is_file() or path.suffix not in SUFFIXES:
                continue
            relative = pathlib.PurePosixPath(path.relative_to(root).as_posix())
            if relative in ALLOWED or relative.is_relative_to(TEST_FIXTURES):
                continue
            text = path.read_text(encoding="utf-8")
            include_view = mask_cpp(text, preserve_include_headers=True)
            for match in INCLUDE_PATTERN.finditer(include_view):
                line_number = include_view.count("\n", 0, match.start()) + 1
                violations.append(f"{relative}:{line_number}: forbidden {match.group(0).strip()}")
            cleaned = mask_cpp(text)
            for line_number, line in enumerate(cleaned.splitlines(), start=1):
                for pattern in PATTERNS:
                    if match := pattern.search(line):
                        violations.append(f"{relative}:{line_number}: forbidden {match.group(0)}")
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    print("linear-algebra vendor boundary is clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

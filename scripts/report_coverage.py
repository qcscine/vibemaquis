#!/usr/bin/env python3
"""Report production C++ coverage for one build tree: LLVM profiles (Clang) or gcov data (GCC)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def gcov_report(build_dir: Path) -> int:
    root = Path(__file__).resolve().parent.parent
    output = build_dir / "coverage.txt"
    subprocess.run(
        [
            shutil.which("gcovr") or "gcovr",
            "--root",
            str(root),
            "--filter",
            f"{root}/src/",
            "--filter",
            f"{root}/include/",
            # A header's lambdas map to slightly different lines through nvcc and the host compiler.
            "--merge-mode-functions=merge-use-line-min",
            # nvcc deletes the host stubs it generates; they are not repository sources.
            "--gcov-ignore-errors=source_not_found",
            "--txt",
            str(output),
            "--print-summary",
            "-j",
            str(os.cpu_count() or 1),
            str(build_dir),  # only this tree's gcov data
        ],
        check=True,
    )
    print(output.read_text(), end="")
    print(f"Coverage report: {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("build_dir", type=Path)
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    if next(build_dir.rglob("*.gcda"), None) is not None:
        return gcov_report(build_dir)
    profiles = sorted((build_dir / "profiles").glob("*.profraw"))
    objects = sorted(
        path for path in (build_dir / "tests" / "unit").glob("test_*") if executable(path)
    )
    cli = build_dir / "vibemaquis"
    if executable(cli):
        objects.append(cli)
    if not profiles or not objects:
        raise SystemExit("coverage needs profiles and C++ test executables")

    profdata = build_dir / "coverage.profdata"
    subprocess.run(
        [
            shutil.which("llvm-profdata") or "llvm-profdata",
            "merge",
            "-sparse",
            *profiles,
            "-o",
            profdata,
        ],
        check=True,
    )
    report = subprocess.run(
        [
            shutil.which("llvm-cov") or "llvm-cov",
            "report",
            objects[0],
            f"-instr-profile={profdata}",
            *(f"-object={path}" for path in objects[1:]),
            "--ignore-filename-regex=(^|/)(tests|build|_deps)(/|$)",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout
    output = build_dir / "coverage.txt"
    output.write_text(report)
    print(report, end="")
    print(f"Coverage report: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

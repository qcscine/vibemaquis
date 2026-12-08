#!/usr/bin/env python3
"""Analyze production sources with clang-tidy from the configured toolchain."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def version(command: str) -> str:
    return subprocess.run([command, "--version"], check=True, text=True, capture_output=True).stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--clang-tidy", default="")
    parser.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or os.cpu_count() or 1),
    )
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    cache = (build_dir / "CMakeCache.txt").read_text()
    compiler_entry = re.search(r"^CMAKE_CXX_COMPILER:[^=]+=(.+)$", cache, re.MULTILINE)
    if compiler_entry is None:
        raise SystemExit("No C++ compiler in the clang-tidy build cache; reconfigure it first.")
    compiler = Path(compiler_entry[1])
    compiler_version = version(str(compiler))
    clang = re.search(r"clang version (\d+)", compiler_version)
    upstream_clang = clang is not None and "Apple clang" not in compiler_version

    candidates = (
        [args.clang_tidy]
        if args.clang_tidy
        else [
            str(compiler.parent / "clang-tidy"),
            str(compiler.resolve().parent / "clang-tidy"),
            *([f"clang-tidy-{clang[1]}"] if upstream_clang else []),
            "clang-tidy",
        ]
    )
    tidy = next((path for name in candidates if name and (path := shutil.which(name))), None)
    if tidy is None:
        raise SystemExit(
            "clang-tidy was not found; install it or set CLANG_TIDY=/path/to/clang-tidy."
        )
    tidy_version = re.search(r"LLVM version (\d+)", version(tidy))
    if tidy_version is None or int(tidy_version[1]) < 18:
        raise SystemExit(f"{tidy}: clang-tidy 18 or newer is required.")
    if upstream_clang and tidy_version[1] != clang[1]:
        raise SystemExit(
            f"clang-tidy {tidy_version[1]} ({tidy}) does not match Clang {clang[1]} "
            f"({compiler}). Set CLANG_TIDY to the compiler's matching clang-tidy."
        )

    source_dir = Path(__file__).resolve().parents[1]
    entries = json.loads((build_dir / "compile_commands.json").read_text())
    files = list(
        dict.fromkeys(
            entry["file"]
            for entry in entries
            if Path(entry["file"]).resolve().is_relative_to(source_dir / "src")
        )
    )
    if not files:
        raise SystemExit("No production translation units in the compile database.")
    jobs = max(1, min(args.jobs, len(files)))
    print(
        f"Using {tidy} for {len(files)} production translation units, {jobs} at a time", flush=True
    )

    # One clang-tidy process per translation unit; each prints its findings as it finishes.
    def analyze(file: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [tidy, "--quiet", "-p", str(build_dir), "--extra-arg=-Wno-unknown-pragmas", file],
            check=False,
            text=True,
            capture_output=True,
        )

    status = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(analyze, file): file for file in files}
        for done, future in enumerate(as_completed(pending), start=1):
            result = future.result()
            findings = "\n".join(
                line
                for line in (result.stdout + result.stderr).splitlines()
                if not re.fullmatch(r"\d+ warnings? generated\.", line.strip())
            ).strip()
            print(f"[{done}/{len(files)}] {pending[future]}", flush=True)
            if findings:
                print(findings, flush=True)
            if result.returncode != 0:
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())

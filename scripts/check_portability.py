"""Fail on C/C++ constructs that build or behave differently across platforms and compilers.

Each rule names a construct that compiled and passed on Linux with GCC but broke, or would
break, on macOS (Apple Clang or LLVM with libc++) or another Linux libc:

- weak symbols (``__attribute__((weak))``, ``[[gnu::weak]]``, ``#pragma weak``): an undefined
  weak reference resolves to null on ELF but fails to link on macOS;
- glibc-internal headers (``#include <bits/...>``): absent on musl and older glibc;
- ``"/proc/..."`` and ``"/sys/..."`` paths outside an ``#if ... __linux__`` branch: they do not
  exist on macOS.

A line that must keep such a construct carries ``// portable: <reason>``. CUDA-only code (the
GPU backend) is Linux-only by construction and is checked only for the
first two rules.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = re.compile(r"^(src|include|python/bindings|tests|tools)/.*\.(c|cc|cpp|cu|cuh|h|hpp|inc)$")
LINUX_ONLY = re.compile(r"^src/dmrg/backend/cuda/")
ALLOWED = re.compile(r"//\s*portable:\s*\S")

EVERYWHERE = (
    (
        re.compile(r"__attribute__\s*\(\(\s*weak\b|\[\[\s*gnu::weak\b|#\s*pragma\s+weak\b"),
        "weak symbol: resolves to null on ELF but does not link on macOS; look the symbol up "
        "with dlsym instead",
    ),
    (
        re.compile(r"#\s*include\s*<bits/"),
        "glibc-internal header: include the public POSIX or C++ header instead",
    ),
)
LINUX_PATH = (
    re.compile(r"\"/(proc|sys)/"),
    "Linux-only path outside an `#if ... __linux__` branch",
)
CONDITIONAL = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)")


def tracked_sources() -> list[str]:
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    ).stdout.decode()
    return sorted(path for path in listed.split("\0") if SOURCES.match(path))


def check_text(path: str, text: str) -> list[str]:
    rules = list(EVERYWHERE)
    check_paths = not LINUX_ONLY.match(path)
    # One entry per open conditional: is its current branch guarded by __linux__?
    branches: list[bool] = []
    failures = []
    for number, line in enumerate(text.splitlines(), 1):
        conditional = CONDITIONAL.match(line)
        if conditional:
            kind, condition = conditional.groups()
            if kind in ("if", "ifdef", "ifndef"):
                branches.append(kind != "ifndef" and "__linux__" in condition)
            elif kind == "elif" and branches:
                branches[-1] = "__linux__" in condition
            elif kind == "else" and branches:
                branches[-1] = False
            elif kind == "endif" and branches:
                branches.pop()
            continue
        if ALLOWED.search(line):
            continue
        active = rules + ([LINUX_PATH] if check_paths and not any(branches) else [])
        for pattern, reason in active:
            if pattern.search(line):
                failures.append(f"{path}:{number}: {reason}")
    return failures


def main() -> int:
    failures = []
    for path in tracked_sources():
        failures += check_text(path, (ROOT / path).read_text(encoding="utf-8"))
    for failure in failures:
        print(failure)
    if failures:
        print(
            f"{len(failures)} portability problem(s); fix them, or justify a line with "
            "'// portable: <reason>'",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

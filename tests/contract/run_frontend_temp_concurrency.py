#!/usr/bin/env python3
"""Prove frontend test temporary directories are process-unique and owned."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def worker(executable: Path, ready: Path, start: Path) -> int:
    ready.write_text("ready\n", encoding="utf-8")
    deadline = time.monotonic() + 30
    while not start.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("timed out waiting for concurrent start")
        time.sleep(0.01)
    os.execv(str(executable), [str(executable), "[frontend][run]"])
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ready", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--start", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    require(args.executable is not None, "--executable is required")
    executable = args.executable.resolve()
    if args.worker:
        require(args.ready is not None and args.start is not None, "worker paths are required")
        return worker(executable, args.ready, args.start)

    with tempfile.TemporaryDirectory(prefix="vibemaquis-frontend-concurrency-") as raw:
        root = Path(raw)
        start = root / "start"
        processes: list[subprocess.Popen[str]] = []
        traces: list[Path] = []
        for participant in range(2):
            ready = root / f"ready-{participant}"
            trace = root / f"trace-{participant}"
            traces.append(trace)
            environment = os.environ.copy()
            environment["VM_FRONTEND_TEMP_TRACE"] = str(trace)
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--executable",
                        str(executable),
                        "--ready",
                        str(ready),
                        "--start",
                        str(start),
                    ],
                    env=environment,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            )

        deadline = time.monotonic() + 30
        while not all((root / f"ready-{index}").exists() for index in range(2)):
            require(time.monotonic() < deadline, "workers did not reach the start barrier")
            time.sleep(0.01)
        start.write_text("start\n", encoding="utf-8")

        outputs = [process.communicate(timeout=180) for process in processes]
        for participant, (process, output) in enumerate(zip(processes, outputs)):
            stdout, stderr = output
            require(
                process.returncode == 0,
                f"frontend process {participant} failed with {process.returncode}:\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}",
            )

        recorded = [
            [Path(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            for trace in traces
        ]
        for participant, paths in enumerate(recorded):
            require(paths, f"frontend process {participant} recorded no paths")
            require(len(set(paths)) == len(paths), "one process reused a temporary directory")
            require(
                all(path.name.startswith("vibemaquis-frontend-run-") for path in paths),
                "frontend temporary directory prefix changed",
            )
        require(set(recorded[0]).isdisjoint(recorded[1]), "concurrent processes shared a path")
        require(
            all(not path.exists() for paths in recorded for path in paths),
            "an owned frontend temporary directory was not cleaned",
        )

    print(
        f"frontend temporary directories: 2 concurrent processes, "
        f"{sum(map(len, recorded))} unique owned paths"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

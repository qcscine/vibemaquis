"""Generate or byte-check bounded generic SU(2) RDM artifacts."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .emit import CPP_PATH, JSON_PATH, artifact_bytes, write_artifacts


def check() -> None:
    expected_json, expected_cpp = artifact_bytes()
    failures = []
    for path, expected in ((JSON_PATH, expected_json), (CPP_PATH, expected_cpp)):
        if not path.exists():
            failures.append(f"missing {path}")
        elif path.read_bytes() != expected:
            failures.append(f"stale {path}")
    if failures:
        raise SystemExit("; ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        # The implementation generates in memory; exercise an independent temp write too.
        with tempfile.TemporaryDirectory(prefix="vm-su2-rdm-check-") as directory:
            root = Path(directory)
            write_artifacts(root / "manifest.json", root / "tables.inc")
            generated = ((root / "manifest.json").read_bytes(), (root / "tables.inc").read_bytes())
            if generated != artifact_bytes():
                raise SystemExit("temporary generation was not deterministic")
        check()
    else:
        write_artifacts()


if __name__ == "__main__":
    main()

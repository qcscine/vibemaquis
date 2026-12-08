"""Generate or byte-check the exact recoupling oracle table (test only)."""

from __future__ import annotations

import argparse

from .recoupling import ROOT, render_cpp, render_json

JSON_ARTIFACT = ROOT / "tests/oracle/fixtures/su2_recoupling.json"
CPP_ARTIFACT = ROOT / "tests/unit/dmrg/contraction/recoupling_table.inc"


def check() -> None:
    expected = ((JSON_ARTIFACT, render_json()), (CPP_ARTIFACT, render_cpp()))
    failures = [
        str(path) for path, value in expected if not path.exists() or path.read_bytes() != value
    ]
    if failures:
        raise SystemExit("stale or missing recoupling artifacts: " + ", ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        JSON_ARTIFACT.write_bytes(render_json())
        CPP_ARTIFACT.write_bytes(render_cpp())


if __name__ == "__main__":
    main()

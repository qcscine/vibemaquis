"""Generate or byte-check the literature-equation derivation ledger."""

from __future__ import annotations

import argparse
from pathlib import Path

from .manifest import ROOT, render_manifest

ARTIFACT = ROOT / "tests/oracle/fixtures/su2_derivation.json"


def check() -> None:
    expected = render_manifest()
    if not ARTIFACT.exists():
        raise SystemExit(f"missing {ARTIFACT}")
    if ARTIFACT.read_bytes() != expected:
        raise SystemExit(f"stale {ARTIFACT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        Path(ARTIFACT).write_bytes(render_manifest())


if __name__ == "__main__":
    main()

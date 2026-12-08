"""Generate or byte-check the derived one-orbital reduced operator table."""

from __future__ import annotations

import argparse

from .local_operator_table import ROOT, render_cpp

CPP_ARTIFACT = ROOT / "src/dmrg/hamiltonian/local_operator_table.inc"


def check() -> None:
    if not CPP_ARTIFACT.exists() or CPP_ARTIFACT.read_bytes() != render_cpp():
        raise SystemExit(f"stale or missing local operator table: {CPP_ARTIFACT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        CPP_ARTIFACT.write_bytes(render_cpp())


if __name__ == "__main__":
    main()

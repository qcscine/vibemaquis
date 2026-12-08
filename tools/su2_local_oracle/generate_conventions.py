"""Generate or byte-check the adopted-convention tables of the boundary-operator route."""

from __future__ import annotations

import argparse

from .conventions import (
    ROOT,
    left_storage_is_scaled_rme,
    render_adjoint_factor_cpp,
    render_adjoint_scale_cpp,
    render_onsite_cpp,
    verify_left_storage_identity,
    verify_right_storage_identity,
)
from .surd import cross_check_cg

ONSITE_ARTIFACT = ROOT / "src/dmrg/contraction/onsite_pair_table.inc"
ADJOINT_SCALE_ARTIFACT = ROOT / "src/dmrg/contraction/adjoint_scale_table.inc"
ADJOINT_FACTOR_ARTIFACT = ROOT / "tests/unit/dmrg/contraction/adjoint_factor_reference.inc"


def artifacts():
    return (
        (ONSITE_ARTIFACT, render_onsite_cpp()),
        (ADJOINT_SCALE_ARTIFACT, render_adjoint_scale_cpp()),
        (ADJOINT_FACTOR_ARTIFACT, render_adjoint_factor_cpp()),
    )


def verify() -> None:
    cross_check_cg()
    left_storage_is_scaled_rme()
    verify_left_storage_identity()
    verify_right_storage_identity()


def check() -> None:
    failures = [
        str(path) for path, value in artifacts() if not path.exists() or path.read_bytes() != value
    ]
    if failures:
        raise SystemExit("stale or missing convention artifacts: " + ", ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    verify()
    for path, value in artifacts():
        path.write_bytes(value)


if __name__ == "__main__":
    main()

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import vibemaquis as vm

FCIDUMP = Path(__file__).resolve().parents[1] / "data" / "frontend" / "tiny_c1.fcidump"


class _Comm:
    def __init__(self, size: int) -> None:
        self.size = size

    def Get_size(self) -> int:  # noqa: N802 (mpi4py's name)
        return self.size

    def py2f(self) -> int:
        return 0


def test_a_single_rank_or_none_runs_alone() -> None:
    vm.set_communicator(_Comm(1))
    vm.set_communicator(None)


def test_several_ranks_need_mpi_initialized_in_an_mpi_build() -> None:
    # Without MPI in the build, or without MPI initialized, there is nothing to attach to.
    with pytest.raises(RuntimeError, match="MPI"):
        vm.set_communicator(_Comm(2))
    vm.set_communicator(None)


def test_two_ranks_join_one_run() -> None:
    pytest.importorskip("mpi4py")
    launcher = shutil.which("mpiexec")
    if launcher is None:
        pytest.skip("no mpiexec")
    # The CPU backend refuses several ranks: each rank seeing that error shows both joined.
    script = textwrap.dedent(
        f"""
        from mpi4py import MPI
        import vibemaquis as vm

        opts = vm.DMRGOpts(execution=vm.Execution(backend=vm.Backend.CPU), max_bond_dims=(4,), max_sweeps=2)
        try:
            vm.set_communicator(MPI.COMM_WORLD)
        except RuntimeError as error:  # a build without MPI
            print("no MPI build:", error, flush=True)
            raise SystemExit(3)
        try:
            vm.run({str(FCIDUMP)!r}, opts)
        except vm.ValidationFailedError as error:
            print(f"rank {{MPI.COMM_WORLD.rank}} joined:", error, flush=True)
        vm.set_communicator(None)
        alone = vm.run({str(FCIDUMP)!r}, opts, raise_on_failure=False)
        if alone.status != vm.Status.VALIDATION_FAILED:
            print(f"rank {{MPI.COMM_WORLD.rank}} alone: ok", flush=True)
        """
    )
    process = subprocess.run(
        [launcher, "-n", "2", sys.executable, "-c", script],
        text=True,
        capture_output=True,
        timeout=120,
    )
    if process.returncode == 3 or "no MPI build" in process.stdout:
        pytest.skip("vibemaquis built without MPI")
    output = process.stdout + process.stderr
    assert process.returncode == 0, output
    for rank in (0, 1):
        assert f"rank {rank} joined:" in output and "several MPI ranks" in output, output
        assert f"rank {rank} alone: ok" in output, output

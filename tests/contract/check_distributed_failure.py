"""A rank rejecting startup must terminate peers waiting in a collective."""

import argparse
import os
import signal
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--fcidump", type=Path, required=True)
    parser.add_argument("--numproc-flag", required=True)
    parser.add_argument(
        "--case",
        choices=("invalid-device", "shared-device", "output-preflight"),
        default="invalid-device",
    )
    parser.add_argument("launcher", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="vm-rank-failure-") as temporary:
        root = Path(temporary)
        configs = []
        first_device = 2**63 - 1 if args.case == "invalid-device" else 0
        for name, device in (("rank0", first_device), ("rank1", 0)):
            config = root / f"{name}.toml"
            text = f'[input]\nfcidump="{args.fcidump.resolve().as_posix()}"\n'
            if args.case == "output-preflight":
                progress = "progress.jsonl" if name == "rank0" else "missing/progress.jsonl"
                text += f'[output]\nprogress_jsonl="{progress}"\n'
            else:
                text += (
                    f'[dmrg]\nexecution.backend="cuda"\nexecution.gpu_devices=[{device}]\n'
                    "bond_dims.max=[4]\nsweeps.max=4\n"
                )
            config.write_text(text, encoding="utf-8")
            configs.append(config)
        command = [
            *args.launcher,
            args.numproc_flag,
            "1",
            str(args.binary),
            str(configs[0]),
            ":",
            args.numproc_flag,
            "1",
            str(args.binary),
            str(configs[1]),
        ]
        process = subprocess.Popen(
            command,
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise RuntimeError("one rank failed but its peer did not terminate") from None
        if process.returncode == 0:
            raise RuntimeError(f"invalid startup unexpectedly succeeded:\n{output}")
        expected = {
            "invalid-device": "CUDA device index is out of range",
            "shared-device": "every rank of a distributed run needs its own GPU",
            "output-preflight": "cannot inspect parent of progress JSONL output",
        }[args.case]
        if expected not in output:
            raise RuntimeError(f"run did not reach the expected startup failure:\n{output}")
        if args.case == "output-preflight" and list(root.glob("*.jsonl")):
            raise RuntimeError("a rank created progress before every rank passed preflight")
        print("Rank failure terminated the distributed run.")


if __name__ == "__main__":
    main()

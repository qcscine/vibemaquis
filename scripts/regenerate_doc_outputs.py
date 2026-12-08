"""Regenerate the literalincludes in docs/index.md and docs/user/features.md.

n2-{quiet,sweep,site,timing}.txt uses the quickstart TOML: vibemaquis n2.toml
with -q, no verbosity flag, -v or -vv, respectively.
H14 uses examples/h14-extrapolation.toml; retain only its extrapolation table.
params.txt is vibemaquis --params. All runs use --backend cpu -j 14 and a fresh
scratch directory, with single-threaded BLAS and the default Davidson controls.

Absolute scratch paths become /path/to/vibemaquis. Replace elapsed times, rates,
percentages and host memory with named placeholders; retain work/apply counts.
Summary detail rows without work are omitted: their presence/order depends on
wall time (human_progress.cpp suppresses rows below 0.05 s). Keep top-level
phases, the main-thread total and H·v work. All other text and digits are exact.
"""

import argparse
import difflib
import os
import re
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "docs/outputs"


def normalize(output, scratch):
    output = output.replace(str(scratch), "/path/to/vibemaquis")
    output = re.sub(r"\(current use \d+ MB\)", "(current use <memory> MB)", output)
    lines = []
    summary = False
    for line in output.splitlines():
        if line.startswith("Run summary"):
            summary = True
        if summary:
            if line.startswith("  peak host "):
                line = "  peak host <memory>"
            elif re.match(r"  H·v: \d+ applies,", line):
                line = re.sub(r"[\d.]+ s/apply", "<time> s/apply", line)
            elif re.match(r"\s+\S.*\s+\d+\.\d+\s+\d+\.\d+", line):
                label, fields = line[:40], line[40:].split()
                if label.startswith("    ") and len(fields) == 2:
                    continue
                fields[:2] = ["<time>", "<share>"]
                if len(fields) > 2:
                    fields[-2:] = ["<rate>"]
                line = label + "  ".join(fields)
        elif re.match(r"\s+(?:\d+–\d+|\d+)\s+\d+/\d+\s+-\d+\.", line):
            line = re.sub(r"\s+[\d.]+\s+[\d.]+$", "  <rate>  <time>", line)
        elif re.match(r"\s+\S.*\s+\d+\.\d+\s+[\d.]+%$", line):
            line = re.sub(r"[\d.]+\s+[\d.]+%$", "<time>  <share>", line)
        lines.append(line.rstrip())
    return "\n".join(lines) + "\n"


def run(executable, arguments, directory):
    env = dict(os.environ)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = "1"
    env["LC_ALL"] = "C"
    result = subprocess.run(
        [str(executable), *arguments],
        cwd=directory,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"CLI failed ({result.returncode}): {arguments}\n{result.stderr}")
    return result.stdout


def generate(executable, h14):
    quickstart = (REPO / "docs/index.md").read_text()
    n2_input = re.search(r'```toml\n(\[input\]\nfcidump = "benchmarks/.*?\n)```', quickstart, re.S)
    if n2_input is None:
        raise ValueError("Cannot find the N2 quickstart TOML in docs/index.md")
    outputs = {}
    with tempfile.TemporaryDirectory(prefix="vibemaquis-docs-") as temporary:
        # resolve(): on macOS the CLI prints /private/var/... for the /var/... temporary directory.
        scratch = Path(temporary).resolve()
        (scratch / "benchmarks").symlink_to(REPO / "benchmarks", target_is_directory=True)
        (scratch / "n2.toml").write_text(n2_input[1])
        for verbosity, flags in (
            ("quiet", ["-q"]),
            ("sweep", []),
            ("site", ["-v"]),
            ("timing", ["-vv"]),
        ):
            checkpoint = scratch / "n2.h5"
            checkpoint.unlink(missing_ok=True)
            output = run(executable, ["n2.toml", "--backend", "cpu", "-j", "14", *flags], scratch)
            outputs[f"n2-{verbosity}.txt"] = normalize(output, scratch)
        if h14:
            (scratch / "examples").mkdir()
            (scratch / "examples/h14-extrapolation.toml").write_text(
                (REPO / "examples/h14-extrapolation.toml").read_text()
            )
            output = run(
                executable,
                ["examples/h14-extrapolation.toml", "--backend", "cpu", "-j", "14"],
                scratch,
            )
            table = re.search(r"^Extrapolation   E =.*?(?=\n\n)", output, re.M | re.S)
            if table is None:
                raise ValueError("H14 output has no extrapolation table")
            outputs["h14-extrapolation.txt"] = table[0] + "\n"
        outputs["params.txt"] = run(executable, ["--params"], scratch)
    return outputs


# |ΔE| between consecutive steps is rounding noise (~1e-14 Eh) that differs between CPUs and BLAS
# builds; --check ignores that column and compares everything else exactly.
STEP_DELTA = re.compile(r"^(\s+(?:\d+–\d+|\d+)\s+\d+/\d+\s+-\d+\.\d+\s+)\d\.\d+e[-+]\d+", re.M)


def comparable(text):
    return STEP_DELTA.sub(r"\1<delta>", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=REPO / "build/default/vibemaquis")
    parser.add_argument(
        "--check", action="store_true", help="compare without writing files; skips the slow H14 run"
    )
    args = parser.parse_args()
    outputs = generate(args.executable.resolve(), h14=not args.check)
    different = False
    for name, output in outputs.items():
        path = OUTPUTS / name
        if args.check:
            expected = path.read_text()
            if comparable(expected) != comparable(output):
                different = True
                print(
                    "".join(
                        difflib.unified_diff(
                            expected.splitlines(keepends=True),
                            output.splitlines(keepends=True),
                            fromfile=str(path),
                            tofile="current CPU output",
                        )
                    )
                )
        else:
            path.write_text(output)
            print(f"Wrote {path.relative_to(REPO)}")
    if different:
        parser.exit(
            1,
            "Docs output changed; run scripts/regenerate_doc_outputs.py "
            "with this build's --executable.\n",
        )


if __name__ == "__main__":
    main()

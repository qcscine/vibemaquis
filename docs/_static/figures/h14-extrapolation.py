r"""Reproduce the H14 documentation figure with matplotlib (no solver needed).

    python3 docs/_static/figures/h14-extrapolation.py

To replace the recorded data, run from the repository root with a compiled CLI:

    vibemaquis examples/h14-extrapolation.toml \
        --results-file /tmp/h14.result.yaml --log-file /tmp/h14.progress.jsonl \
        > /tmp/h14.stdout.txt
    python3 docs/_static/figures/h14-extrapolation.py \
        --record /tmp/h14.result.yaml --binary /path/to/vibemaquis \
        --stdout /tmp/h14.stdout.txt

Recording also needs PyYAML. The JSON keeps the actual sweep/fit fields, resolved
solver controls, reference source, input hashes, and executable hash. Floating
point digits in that archive preserve the output, not a claim of accuracy.
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STEM = HERE / "h14-extrapolation"
LIGHT_COLORS = {
    "background": "#fbf1c7",
    "ink": "#3c3836",
    "muted": "#665c54",
    "grid": "#d5c4a1",
    "main": "#076678",
    "backward": "#af3a03",
    "fit": "#8f3f71",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(result_path, binary, stdout_path):
    import yaml

    result = yaml.safe_load(result_path.read_text())
    root = result["roots"][0]
    fit = root["extrapolation"]
    controls = result["configuration"]["dmrg"]
    if result["status"] != "converged" or not fit["complete"] or fit["skipped"]:
        raise ValueError("A converged run with a complete extrapolation is required")
    if controls["davidson_tol"] != 1e-5 or controls["davidson_max_iterations"] != 1000:
        raise ValueError("Use the standard Davidson controls for this figure")
    lines = stdout_path.read_text().splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("Extrapolation   E ="))
    end = next(i for i in range(start, len(lines)) if not lines[i].strip())
    excerpt_path = REPO / "docs/outputs/h14-extrapolation.txt"
    excerpt_path.write_text("".join(lines[start:end]))
    reference_path = REPO / "benchmarks/accuracy/data/references.json"
    reference = json.loads(reference_path.read_text())["systems"]["h14_chain_r1.8"]
    source = "examples/h14-extrapolation.toml"
    input_path = reference["fcidump"]
    fields = ("sweep_index", "requested_bond_dimension", "energy", "extrapolation")
    return {
        "provenance": {
            "captured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "command_argv": [
                str(binary.resolve()),
                source,
                "--results-file",
                str(result_path),
                "--log-file",
                result["configuration"]["output"]["progress_jsonl"],
            ],
            "source": source,
            "source_sha256": sha256(REPO / source),
            "fcidump": input_path,
            "fcidump_sha256": sha256(REPO / input_path),
            "binary": str(binary.resolve()),
            "binary_sha256": sha256(binary),
            "checkout_revision_at_capture": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
            ).strip(),
            "result_yaml_sha256": sha256(result_path),
            "stdout": str(stdout_path),
            "stdout_sha256": sha256(stdout_path),
            "cli_excerpt": str(excerpt_path.relative_to(REPO)),
            "cli_excerpt_sha256": sha256(excerpt_path),
            "cli_excerpt_lines": [start + 1, end],
            "reference_source": str(reference_path.relative_to(REPO)),
            "reference_source_sha256": sha256(reference_path),
            "reference_field": "systems.h14_chain_r1.8.spins.0.energy",
            "reference_residual": reference["spins"]["0"]["residual"],
            "energy_unit": "hartree",
        },
        "status": result["status"],
        "wall_seconds": result["wall_seconds"],
        "dmrg": controls,
        "full_ci_energy": reference["spins"]["0"]["energy"],
        "main_energy": root["energy"],
        "sweeps": [{field: sweep[field] for field in fields} for sweep in root["sweeps"]],
        "extrapolation": fit,
    }


def plot(data, theme="light"):
    COLORS = LIGHT_COLORS
    if theme == "dark":
        COLORS = {
            "background": "#282828",
            "ink": "#ebdbb2",
            "muted": "#bdae93",
            "grid": "#504945",
            "main": "#83a598",
            "backward": "#fe8019",
            "fit": "#d3869b",
        }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "axes.edgecolor": COLORS["muted"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "svg.hashsalt": "h14-extrapolation",
            "svg.fonttype": "none",
        }
    )
    fci = data["full_ci_energy"]
    fit = data["extrapolation"]
    points = fit["points"]

    def offset(energy):
        return (energy - fci) * 1000  # mEh

    fig, (history, regression) = plt.subplots(
        1, 2, figsize=(11.6, 5.6), gridspec_kw={"width_ratios": [1.23, 1]}
    )
    fig.patch.set_facecolor(COLORS["background"])
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.72, wspace=0.26)
    fig.text(0.075, 0.94, "Energy extrapolation", fontsize=19, weight="bold")
    fig.text(0.075, 0.885, "H₁₄ chain  ·  1.8 bohr  ·  STO-3G  ·  CAS(14,14)", fontsize=12)
    handles = [
        Line2D([], [], color=COLORS["main"], marker="o", label="Main sweeps"),
        Line2D([], [], color=COLORS["backward"], marker="s", label="Backward sweeps"),
        Line2D([], [], color=COLORS["fit"], label="Linear fit"),
        Line2D([], [], color=COLORS["ink"], ls="--", label="Full CI"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.068, 0.845),
        ncol=4,
        frameon=False,
        fontsize=10.5,
        columnspacing=1.7,
    )
    for ax in (history, regression):
        ax.set_facecolor(COLORS["background"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.7)
        ax.set_axisbelow(True)
        ax.axhline(0, color=COLORS["ink"], ls=(0, (5, 3)), lw=1.3)
        ax.tick_params(length=3)

    sweeps = data["sweeps"]
    main = [s for s in sweeps if not s["extrapolation"]]
    backward = [s for s in sweeps if s["extrapolation"]]
    for group, color, marker in ((main, COLORS["main"], "o"), (backward, COLORS["backward"], "s")):
        history.plot(
            [s["sweep_index"] for s in group],
            [offset(s["energy"]) for s in group],
            color=color,
            marker=marker,
            ms=3.2,
            lw=1.4,
        )
    for i, point in enumerate(points[1:]):
        group = [s for s in backward if s["requested_bond_dimension"] == point["bond_dim"]]
        start, end = group[0]["sweep_index"] - 0.5, group[-1]["sweep_index"] + 0.5
        history.axvspan(start, end, color=COLORS["backward"], alpha=0.045 + 0.035 * (i % 2))
        history.text(
            (start + end) / 2,
            0.94,
            str(point["bond_dim"]),
            transform=history.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            color=COLORS["backward"],
        )
    history.axvline(main[-1]["sweep_index"] + 0.5, color=COLORS["muted"], lw=0.8, ls=":")
    history.text(
        (main[0]["sweep_index"] + main[-1]["sweep_index"]) / 2,
        0.94,
        "D = " + " → ".join(str(d) for d in data["dmrg"]["max_bond_dims"]),
        transform=history.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=10,
        color=COLORS["main"],
    )
    history.set_yscale("symlog", linthresh=1, linscale=1)
    history.set_ylim(-0.2, max(offset(s["energy"]) for s in sweeps) * 1.35)
    history.set_yticks([0, 0.5, 1, 2, 5, 10, 30, 120])
    history.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    history.yaxis.set_minor_locator(NullLocator())
    history.set_xlim(-1, sweeps[-1]["sweep_index"] + 1)
    history.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    history.set_xlabel("Sweep index (starts at 0)")
    history.set_ylabel("Energy − full CI (mEh)")
    history.set_title("a   Sweep chronology", loc="left", fontsize=12, weight="bold", pad=12)

    largest_discarded = max(p["discarded_fraction"] for p in points)
    exponent = int(np.floor(np.log10(largest_discarded)))
    scale = 10.0**exponent
    x = np.linspace(0, largest_discarded * 1.08, 200)
    regression.plot(
        x / scale, offset(fit["energy"] + fit["slope"] * x), color=COLORS["fit"], lw=1.6
    )
    for i, point in enumerate(points):
        px, py = point["discarded_fraction"] / scale, offset(point["energy"])
        color = COLORS["main"] if i == 0 else COLORS["backward"]
        regression.plot(px, py, "o" if i == 0 else "s", color=color, ms=6, zorder=3)
        regression.annotate(
            f"D = {point['bond_dim']}",
            (px, py),
            xytext=(-7, 9),
            textcoords="offset points",
            ha="right",
            fontsize=10,
            color=color,
        )
    regression.plot(0, offset(fit["energy"]), "*", color=COLORS["fit"], ms=12, zorder=4)
    regression.annotate(
        f"E₀: {offset(fit['energy']):+.2f} mEh",
        (0, offset(fit["energy"])),
        xytext=(12, -16),
        textcoords="offset points",
        color=COLORS["fit"],
        va="center",
        fontsize=10,
        weight="bold",
    )
    regression.text(
        0.04,
        0.89,
        f"R² = {fit['r_squared']:.4f}",
        transform=regression.transAxes,
        fontsize=10,
        color=COLORS["fit"],
    )
    regression.set_xlim(-0.07 * x[-1] / scale, x[-1] / scale)
    low = min(0, offset(fit["energy"]))
    high = offset(fit["energy"] + fit["slope"] * x[-1])
    margin = (high - low) * 0.18
    regression.set_ylim(low - margin, high + margin)
    regression.yaxis.set_major_locator(MaxNLocator(nbins=5))
    regression.xaxis.set_major_locator(MaxNLocator(nbins=5))
    superscript = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    regression.set_xlabel(f"Largest discarded fraction δ (×10{superscript})")
    regression.set_title(
        "b   Zero-discarded-fraction fit", loc="left", fontsize=12, weight="bold", pad=12
    )
    fig.text(
        0.075,
        0.087,
        f"All {len(sweeps)} recorded sweeps shown. "
        "Panel a: symmetric log scale, linear below 1 mEh.",
        fontsize=9.5,
        color=COLORS["muted"],
    )
    fig.text(
        0.075,
        0.043,
        f"Full CI: {fci:.6f} Eh. The fit is not variational; its error estimate is heuristic.",
        fontsize=9.5,
        color=COLORS["muted"],
    )
    for suffix in ("svg", "png"):
        output = HERE / f"{STEM.name}{'-dark' if theme == 'dark' else ''}.{suffix}"
        fig.savefig(
            output,
            dpi=200,
            metadata={"Date": None} if suffix == "svg" else {},
        )
        if suffix == "svg":
            output.write_text(
                "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
            )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="Replace JSON from a solver result YAML")
    parser.add_argument("--binary", type=Path, help="Executable used for --record (for its hash)")
    parser.add_argument(
        "--stdout", type=Path, help="CLI stdout used for --record and the report excerpt"
    )
    parser.add_argument("--theme", choices=("light", "dark", "both"), default="both")
    args = parser.parse_args()
    data_path = STEM.with_suffix(".json")
    if args.record:
        if args.binary is None or args.stdout is None:
            parser.error("--record requires --binary and --stdout")
        data = record(args.record, args.binary, args.stdout)
        data_path.write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = json.loads(data_path.read_text())
    for theme in ("light", "dark") if args.theme == "both" else (args.theme,):
        plot(data, theme)


if __name__ == "__main__":
    main()

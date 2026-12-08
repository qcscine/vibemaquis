#!/usr/bin/env python3
"""Focused subprocess contract for the unified strict TOML DMRG CLI."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def invoke(exe: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run([str(exe), *args], cwd=cwd, text=True, capture_output=True, check=False)
    diagnostics = []
    for line in result.stderr.splitlines(keepends=True):
        if not line.startswith("Operation timing (before trailing report), rank "):
            diagnostics.append(line)
            continue
        fields = dict(field.split("=") for field in line.split(": ", 1)[1].strip().split(", "))
        seconds = {key: float(value) for key, value in fields.items()}
        wall = seconds.pop("wall_seconds")
        details = {
            key: seconds.pop(key)
            for key in list(seconds)
            if key.startswith(("cleanup_", "checkpoint_"))
            and key not in {"checkpoint_load_validate", "checkpoint_copy", "checkpoint_write"}
        }
        require(all(value >= 0 for value in details.values()), "negative operation detail")
        if result.returncode == 2 and seconds["input"] == 0:
            # Argument rejection has no measured host-buffer release.
            require(details["cleanup_host"] == 0, "CLI argument handling absorbed as host frees")
            require(
                details["cleanup_unattributed"] == seconds["cleanup"],
                "unmeasured CLI cleanup was attributed",
            )
        if details:
            cleanup = sum(value for key, value in details.items() if key.startswith("cleanup_"))
            checkpoint = sum(
                value
                for key, value in details.items()
                if key.startswith("checkpoint_") and not key.startswith("checkpoint_norm_")
            )
            require(
                abs(cleanup - seconds["cleanup"]) <= 1e-7 * max(1, wall),
                "cleanup detail sum differs",
            )
            require(
                abs(checkpoint - seconds["checkpoint_load_validate"]) <= 1e-7 * max(1, wall),
                "checkpoint detail sum differs",
            )
        require(all(value >= 0 for value in seconds.values()), "negative operation interval")
        require("mpi_finalize" in seconds and "cleanup" in seconds, "incomplete operation footer")
        require(seconds["unaccounted"] == 0, "unaccounted CLI interval")
        require(abs(sum(seconds.values()) - wall) <= 1e-7 * max(1, wall), "CLI phase sum differs")
    result.stderr = "".join(diagnostics)
    return result


def rejected(result: subprocess.CompletedProcess[str], context: str) -> None:
    require(result.returncode == 2, f"{context}: expected exit 2: {result.stderr}")
    require(result.stderr.startswith("configuration error:"), f"{context}: wrong diagnostic")


def rejected_with(result: subprocess.CompletedProcess[str], context: str, message: str) -> None:
    require(result.returncode == 2, f"{context}: expected exit 2: {result.stderr}")
    require(
        result.stderr.startswith(f"configuration error: {message}"),
        f"{context}: wrong diagnostic: {result.stderr}",
    )


def config(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text('[input]\nfcidump="tiny.fcidump"\n' + body, encoding="utf-8")
    return path


def require_complete_root(root: dict) -> None:
    require(
        list(root)
        == [
            "status",
            "energy",
            "wf_available",
            "root_index",
            "objective_kind",
            "message",
            "norm",
            "objective",
            "maximum_independent_residual_norm",
            "absolute_normalized_overlaps",
            "physical_h_napplies",
            "independent_residual_napplies",
            "local_niterations",
            "initial_requested_bond_dimension",
            "initial_retained_bond_dimension",
            "initial_retained_full_bond_dimension",
            "initial_structural_minimum_exceeded_cap",
            "instabilities",
            "extrapolation",
            "wall_seconds",
            "sweeps",
            "updates",
        ],
        "root result shape changed",
    )
    require(root["updates"] and root["sweeps"], "successful trace is incomplete")
    ground = root["objective_kind"] == "physical"
    require(
        root["local_niterations"] is not None,
        "root local-iteration availability is untruthful",
    )
    for field in (
        "initial_requested_bond_dimension",
        "initial_retained_bond_dimension",
        "initial_retained_full_bond_dimension",
        "initial_structural_minimum_exceeded_cap",
    ):
        require((root[field] is not None) == ground, f"{field} availability is untruthful")
    for update in root["updates"]:
        require(
            list(update)
            == [
                "root_index",
                "sweep_index",
                "bond_index",
                "direction",
                "requested_bond_dimension",
                "retained_bond_dimension",
                "retained_full_bond_dimension",
                "energy",
                "objective",
                "objective_kind",
                "independent_residual_norm",
                "nconstraints",
                "numerical_constraint_rank",
                "maximum_constraint_leakage",
                "discarded_weight",
                "discarded_fraction",
                "capacity_discarded_weight",
                "maximum_limited",
                "local_niterations",
                "physical_h_napplies",
                "independent_residual_napplies",
                "nsolves",
                "stability_gap",
                "wall_seconds",
            ],
            "root update shape changed",
        )
        require((update["nsolves"] is not None) == ground, "nsolves availability is untruthful")
        require(
            update["local_niterations"] is not None,
            "update local-iteration availability is untruthful",
        )
    for sweep in root["sweeps"]:
        require(
            list(sweep)
            == [
                "root_index",
                "sweep_index",
                "requested_bond_dimension",
                "energy",
                "energy_delta",
                "objective",
                "objective_delta",
                "objective_kind",
                "maximum_independent_residual_norm",
                "absolute_normalized_overlaps",
                "maximum_absolute_normalized_overlap",
                "maximum_discarded_weight",
                "nupdates",
                "stability_instabilities",
                "objective_converged",
                "residual_accepted",
                "overlap_accepted",
                "order_accepted",
                "converged",
                "wall_seconds",
                "extrapolation",
            ],
            "root sweep shape changed",
        )
        require(
            sweep["maximum_discarded_weight"] is not None
            and (sweep["nupdates"] is not None) == ground,
            "sweep telemetry availability is untruthful",
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--cuda-enabled", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve()

    with tempfile.TemporaryDirectory(prefix="vibemaquis-cli-") as raw:
        root = Path(raw)
        case, elsewhere = root / "case", root / "elsewhere"
        case.mkdir()
        elsewhere.mkdir()
        shutil.copy2(args.fixture, case / "tiny.fcidump")
        shutil.copy2(args.fixture.parent / "tiny_c1_four_roots.fcidump", case / "four.fcidump")
        scalar = config(case, "scalar.toml", "")
        fixed_threads = config(case, "fixed-threads.toml", "[dmrg]\nexecution.cpu_threads=1\n")

        for help_args in (("--help",), ("-h",)):
            result = invoke(exe, elsewhere, *help_args)
            require(result.returncode == 0, f"help failed: {help_args}")
            require("vibemaquis INPUT.toml" in result.stdout, "direct-run help missing")
            require("vibemaquis run" not in result.stdout, "removed run command advertised")
            require(
                "vibemaquis validate" not in result.stdout, "removed validate command advertised"
            )
            require("-q" in result.stdout and "-vv" in result.stdout, "verbosity shortcuts missing")
            require("-j THREADS" in result.stdout, "thread override missing")
            require("--results-file PATH" in result.stdout, "result output option missing")
            require("--log-file PATH" in result.stdout, "log output option missing")
            require("quiet|sweep|site|timing" in result.stdout, "verbosity vocabulary missing")
            require("--params" in result.stdout, "params option missing from help")
            require("--keys" not in result.stdout, "removed keys option advertised")

        # Every schema parameter, one per line; details of a section or a parameter;
        # an unknown name is a configuration error.
        params = invoke(exe, elsewhere, "--params")
        require(params.returncode == 0 and not params.stderr, params.stderr)
        listed = {line.split()[0] for line in params.stdout.splitlines() if line.startswith("  ")}
        require(
            {
                "input.fcidump",
                "system.irrep",
                "dmrg.bond_dims.max",
                "output.measure",
                "measure.orb_q_info",
                "measure.rdm1",
                "measure.rdm2",
                "measure.rdm12",
                "measure.rdm3",
                "measure.rdm3_fock",
                "measure.trdm12",
                "measure.trdm3",
                "measure.trdm3_fock",
            }
            <= listed,
            "parameter list incomplete",
        )
        require("[64, 128, 256, 512]" in params.stdout, "parameter list lacks defaults")
        require(
            "--params SECTION|PARAMETER" in params.stdout and "--keys" not in params.stdout,
            "parameter list advertises the wrong details command",
        )
        noise = invoke(exe, elsewhere, "--params", "dmrg.sweeps.noise")
        require(
            noise.returncode == 0 and noise.stdout.startswith("dmrg.sweeps.noise (float array"),
            "parameter details missing",
        )
        section = invoke(exe, elsewhere, "--params", "measure")
        require(
            section.returncode == 0 and "measure.bond_dim (" in section.stdout,
            "section details missing",
        )
        for table in (
            "dmrg",
            "dmrg.bond_dims",
            "dmrg.sweeps",
            "dmrg.davidson",
            "dmrg.init",
            "dmrg.init.warmup",
            "dmrg.roots",
            "dmrg.execution",
            "dmrg.extrapolation",
        ):
            details = invoke(exe, elsewhere, "--params", table)
            actual = {
                line.split()[0]
                for line in details.stdout.splitlines()
                if line.startswith(table + ".")
            }
            expected = {key for key in listed if key.startswith(table + ".")}
            require(
                details.returncode == 0 and actual == expected and actual,
                f"nested table details differ: {table}: {details.stderr}",
            )
        for old in (
            "dmrg.max_bond_dims",
            "dmrg.davidson_tol",
            "output.measurements",
            "output.meas",
            "dmrg.bond",
        ):
            require(
                invoke(exe, elsewhere, "--params", old).returncode == 2,
                f"removed or partial key accepted: {old}",
            )
        unknown = invoke(exe, elsewhere, "--params", "dmrg.nope")
        require(
            unknown.returncode == 2 and "no TOML section or key dmrg.nope" in unknown.stderr,
            "unknown parameter accepted",
        )
        for removed_args in (("--keys",), ("--keys", "dmrg.sweeps.noise")):
            removed = invoke(exe, elsewhere, *removed_args)
            require(
                removed.returncode == 2 and "--keys" in removed.stderr and not removed.stdout,
                f"removed keys option accepted: {removed_args}",
            )

        positional_only = invoke(
            exe, elsewhere, "-f", "--results-file=positional.yaml", "--", str(scalar)
        )
        require(positional_only.returncode == 0, positional_only.stderr)
        require(not positional_only.stderr, "positional-only run wrote stderr")
        resolved = load_yaml(case / "positional.yaml")["configuration"]
        resolved_threads = resolved["dmrg"]["cpu_threads"]
        require(resolved_threads > 0, "automatic CPU thread count was not resolved")

        thread_override = invoke(
            exe,
            elsewhere,
            "-f",
            "-j",
            "2",
            str(fixed_threads),
            "--results-file=fixed-2.yaml",
        )
        require(thread_override.returncode == 0, thread_override.stderr)
        require(
            load_yaml(case / "fixed-2.yaml")["configuration"]["dmrg"]["cpu_threads"] == 2,
            "-j was ignored",
        )
        automatic_override = invoke(
            exe, elsewhere, "-f", str(fixed_threads), "-j", "0", "--results-file=fixed-0.yaml"
        )
        require(automatic_override.returncode == 0, automatic_override.stderr)
        require(
            load_yaml(case / "fixed-0.yaml")["configuration"]["dmrg"]["cpu_threads"] > 0,
            "-j 0 was not resolved",
        )

        for cli_args, message in (
            (("--help", "--help"), "help must be used alone"),
            (("run", "--help"), "help must be used alone"),
            (("validate", "-h"), "help must be used alone"),
            ((str(scalar), "-j"), "missing value for -j"),
            (
                (str(scalar), "-j", "many"),
                "invalid integer for -j: many",
            ),
            (
                (str(scalar), "-j", "-9223372036854775809"),
                "invalid integer for -j: -9223372036854775809",
            ),
            (
                (str(fixed_threads), "-j", "-1"),
                "dmrg.execution.cpu_threads must be non-negative",
            ),
            ((str(scalar), "-j", "1", "-j", "2"), "repeated option -j"),
            (
                (str(scalar), "--results-file"),
                "missing value for --results-file",
            ),
            (
                (str(scalar), "--results-file="),
                "empty value for --results-file",
            ),
            (
                (str(scalar), "--result-json=retired.json"),
                "unknown option --result-json",
            ),
            (
                (str(scalar), "--progress-jsonl=retired.jsonl"),
                "unknown option --progress-jsonl",
            ),
            (("",), "requires a nonempty INPUT.toml"),
        ):
            rejected_with(invoke(exe, elsewhere, *cli_args), "CLI edge case", message)

        for index, grammar in enumerate(
            (
                (),
                ("run", str(scalar)),
                ("validate", str(scalar)),
                ("excited", str(scalar)),
                (str(scalar), "extra"),
                (str(scalar), "--bad=x"),
            )
        ):
            rejected(invoke(exe, elsewhere, *grammar), f"grammar {index}")

        for index, options in enumerate(
            (
                ("-q", "-v"),
                ("-v", "-vv"),
                ("-q", "--verbosity=quiet"),
                ("--verbosity", "site", "--verbosity", "timing"),
                ("-vvv",),
            )
        ):
            rejected(invoke(exe, elsewhere, "-f", str(scalar), *options), f"verbosity {index}")

        require(resolved["dmrg"]["backend"] == "cpu", "CPU backend default missing")
        require(resolved["dmrg"]["gpu_devices"] == [], "GPU device default missing")
        require(resolved["dmrg"]["nroots"] == 1, "scalar nroots missing")
        require(resolved["dmrg"]["excited_method"] == "sequential", "method missing")
        require(resolved["dmrg"]["weights"] == [], "scalar weights changed")

        cuda = config(
            case, "cuda.toml", '[dmrg]\nexecution.backend="cuda"\nexecution.gpu_devices=[0]\n'
        )
        cuda_run = invoke(
            exe, elsewhere, "-f", str(cuda), "--verbosity=quiet", "--results-file=cuda.yaml"
        )
        cuda_result = load_yaml(case / "cuda.yaml")
        cuda_resolved = cuda_result["configuration"]
        if args.cuda_enabled:
            require(cuda_resolved["dmrg"]["backend"] == "cuda", "CUDA backend not resolved")
            require(cuda_resolved["dmrg"]["gpu_devices"] == [0], "CUDA devices not resolved")
            require(cuda_run.returncode == 0, f"CUDA run failed: {cuda_run.stderr}")
            require(cuda_result["status"] == "converged", "CUDA run did not converge")
            require(len(cuda_result["roots"]) == 1, "CUDA root missing")
            require(cuda_result["roots"][0]["wf_available"], "CUDA success did not retain WF")
        else:
            require(cuda_run.returncode == 2, "CPU-only CUDA run did not preserve solver failure")
            require(
                cuda_run.stderr.startswith("validation_failed: "), "CUDA failure reason missing"
            )
            require(
                cuda_result["status"] == "validation_failed",
                "CUDA status changed",
            )
        invalid_backend = config(case, "invalid-backend.toml", '[dmrg]\nexecution.backend="hip"\n')
        rejected(invoke(exe, elsewhere, "-f", str(invalid_backend)), "invalid backend")

        huge = config(
            case,
            "huge-state_avg.toml",
            '[dmrg]\nroots.count=9223372036854775807\nroots.method="state_avg"\n',
        )
        huge_run = invoke(exe, elsewhere, "-f", str(huge))
        require(
            huge_run.returncode == 2
            and huge_run.stderr.startswith("validation_failed: requested roots exceed"),
            "huge StateAvg exit changed",
        )
        require(
            "exact SU2 sector dimension"
            in load_yaml(case / "huge-state_avg.result.yaml")["message"],
            "huge StateAvg allocated before exact-sector preflight",
        )

        quiet = invoke(exe, elsewhere, "-f", str(scalar), "-q")
        require(quiet.returncode == 0 and not quiet.stderr, f"scalar run failed: {quiet.stderr}")
        require("VibeMaquis DMRG" not in quiet.stdout, "quiet printed metadata")
        require("Result: converged (✓)" in quiet.stdout, "quiet final summary missing")
        require(
            re.search(
                r"^  Checkpoint:\s+" + re.escape(str(case / "scalar.chkp.h5")) + r"$",
                quiet.stdout,
                re.MULTILINE,
            )
            is not None,
            "default checkpoint path not printed",
        )
        require("MPO Bond Dim: [1, 2, 1]" in quiet.stdout, "quiet MPO profile missing")
        require(
            re.search(
                rf"^Run summary · .* · CPU, {resolved_threads} threads?$",
                quiet.stdout,
                re.MULTILINE,
            )
            is not None,
            "resolved CPU thread count missing",
        )
        require(
            re.search(r"^  H·v: 10 applies", quiet.stdout, re.MULTILINE) is not None,
            "concise H·v label missing",
        )
        require(
            "Physical H·v applications" not in quiet.stdout,
            "retired H·v summary label leaked",
        )
        host_memory = re.search(
            r"^  peak host ([0-9]+\.[0-9]{2}) (MiB|GiB)$",
            quiet.stdout,
            re.MULTILINE,
        )
        require(host_memory is not None, "nonzero peak host RSS missing")
        require(float(host_memory.group(1)) > 0.0, "peak host RSS was zero")
        require("GPU minimum/device" not in quiet.stdout, "CPU printed a GPU-memory line")
        require("scalar.result.yaml" in quiet.stdout, "derived result path missing")
        require((case / "scalar.chkp.h5").is_file(), "default checkpoint beside the TOML missing")
        kept = (case / "scalar.chkp.h5").read_bytes()
        guarded = invoke(exe, elsewhere, str(scalar), "-q")
        require(guarded.returncode == 2, "an existing checkpoint was not guarded")
        require(
            "scalar.chkp.h5 exists" in guarded.stderr and "-f/--force" in guarded.stderr,
            "checkpoint guard message changed",
        )
        require((case / "scalar.chkp.h5").read_bytes() == kept, "guarded checkpoint was modified")
        resume_in_place = config(
            case,
            "scalar-resume.toml",
            'restart="scalar.chkp.h5"\n[output]\nchkp="scalar.chkp.h5"\n',
        )
        resumed = invoke(exe, elsewhere, str(resume_in_place), "-q")
        require(resumed.returncode == 0, f"resume in place was refused: {resumed.stderr}")
        repeated_force = invoke(exe, elsewhere, "-f", "--force", str(scalar))
        require(repeated_force.returncode == 2, "repeated --force was accepted")
        explicit = config(case, "explicit-chkp.toml", '[output]\nchkp="explicit.h5"\n')
        first_explicit = invoke(exe, elsewhere, str(explicit), "-q")
        require(first_explicit.returncode == 0, first_explicit.stderr)
        explicit_bytes = (case / "explicit.h5").read_bytes()
        guarded_explicit = invoke(exe, elsewhere, str(explicit), "-q")
        require(
            guarded_explicit.returncode == 2 and "explicit.h5 exists" in guarded_explicit.stderr,
            "an existing explicit output.chkp was not guarded",
        )
        require(
            (case / "explicit.h5").read_bytes() == explicit_bytes, "guarded explicit file changed"
        )
        other_restart = config(
            case,
            "other-restart.toml",
            'restart="scalar.chkp.h5"\n[output]\nchkp="explicit.h5"\n',
        )
        refused_other = invoke(exe, elsewhere, str(other_restart), "-q")
        require(
            refused_other.returncode == 2 and "explicit.h5 exists" in refused_other.stderr,
            "a restart from another file replaced an existing checkpoint",
        )
        explicit_mtime = (case / "explicit.h5").stat().st_mtime_ns
        forced_long = invoke(exe, elsewhere, "--force", str(explicit), "-q")
        require(forced_long.returncode == 0, f"--force run failed: {forced_long.stderr}")
        require(
            (case / "explicit.h5").stat().st_mtime_ns > explicit_mtime,
            "--force did not replace the checkpoint",
        )
        require(not quiet.stdout.lstrip().startswith("{"), "run leaked compact result YAML")
        result = load_yaml(case / "scalar.result.yaml")
        require(
            list(result)
            == [
                "status",
                "excited_method",
                "symmetry",
                "restart",
                "checkpoint_fallback_reason",
                "message",
                "input",
                "weights",
                "roots",
                "timing",
                "configuration",
                "warnings",
                "wall_seconds",
                "operation",
            ],
            "unified result top-level shape changed",
        )
        require(result["status"] == "converged", "scalar did not converge")
        require(
            isinstance(result["configuration"]["dmrg"]["energy_tol"], float),
            "scientific-notation YAML scalar lost its numeric type",
        )
        require(result["excited_method"] == "sequential", "scalar method not canonical")
        require(result["restart"] is None, "fresh run reported a restart")
        require(
            result["checkpoint_fallback_reason"] == "", "ordinary fresh run reported a fallback"
        )
        require(len(result["roots"]) == 1, "scalar root missing")
        require(result["roots"][0]["wf_available"], "scalar WF unavailable")
        require(result["roots"][0]["energy"] is not None, "scalar energy missing")
        require(result["roots"][0]["updates"], "scalar trace missing")
        require_complete_root(result["roots"][0])
        timing = result["timing"]
        require(
            timing["kind"] == "host_observed_no_device_synchronization",
            "scalar timing boundary is missing",
        )
        setup = timing["setup"]
        require(
            setup["total_wall_seconds"] >= setup["mps_wall_seconds"] >= 0.0
            and setup["initial_boundary_wall_seconds"] >= 0.0,
            "scalar setup timing is invalid",
        )
        require("boundary_totals" not in timing, "obsolete generic boundary timing remains")
        require(
            timing["phase_totals"]["boundary_wall_seconds"] > 0.0,
            "scalar boundary phase timing is missing",
        )
        require(
            len(timing["update_phases"]) == len(result["roots"][0]["updates"]),
            "scalar timing update coverage differs",
        )
        for update in timing["update_phases"]:
            phase = update["phase_wall_seconds"]
            ranks = update["rank_telemetry"]
            require(
                ranks["phase.descriptor"] == [phase["descriptor_wall_seconds"]],
                "rank phase missing",
            )
            require(ranks["split.largest_block_rows"][0] > 0, "split shape missing")
            require(ranks["split.largest_block_seconds"][0] > 0, "split timing missing")
            require(all(value >= 0.0 for value in phase.values()), "negative phase wall")
            require("boundary" not in update, "obsolete generic boundary timing remains")
            accounted = sum(value for key, value in phase.items() if key != "update_wall_seconds")
            require(
                abs(accounted - phase["update_wall_seconds"])
                <= 1.0e-9 * max(1.0, phase["update_wall_seconds"]),
                "phase walls do not reconcile",
            )

        default_run = invoke(exe, elsewhere, "-f", str(scalar))
        require(default_run.returncode == 0 and not default_run.stderr, default_run.stderr)
        require("VibeMaquis DMRG" in default_run.stdout, "default metadata missing")
        require("System: 2 orb, 2 elec, SU2" in default_run.stdout, "system summary changed")
        require("Method:" not in default_run.stdout, "single-root method was printed")
        require(
            "Bond Schedule: [64, 128, 256, 512]" in default_run.stdout,
            "bond schedule formatting changed",
        )
        require("\nSweeps\n" in default_run.stdout, "default sweep table missing")
        require("Bond updates" not in default_run.stdout, "default printed site rows")
        require(
            "Max Bond Dim" in default_run.stdout and "Bond Dim:" in default_run.stdout,
            "bond vocabulary changed",
        )
        require("Mred" not in default_run.stdout, "retired Mred leaked")

        site_run = invoke(exe, elsewhere, "-f", str(scalar), "-v")
        require(site_run.returncode == 0 and not site_run.stderr, site_run.stderr)
        require("0–1" in site_run.stdout, "site table missing")
        require(
            "Sweep 0 · 0 → 1 · Max Bond Dim 64" in site_run.stdout
            and "Sweep 1 · 0 ← 1 · Max Bond Dim 128" in site_run.stdout,
            "site sweep headings missing",
        )
        require("\nSweeps\n" not in site_run.stdout, "site printed sweep summary rows")
        require("  Sw  " not in site_run.stdout, "site retained sweep column")
        require(
            site_run.stdout.count("     Bond    Bond Dim")
            == len(re.findall(r"^Sweep \d+ · ", site_run.stdout, re.MULTILINE))
            > 1,
            "site did not reprint each sweep bond header",
        )
        require("Phase" not in site_run.stdout, "site printed timing phases")

        timing_run = invoke(exe, elsewhere, "-f", str(scalar), "-vv", "--log-file=timing.jsonl")
        require(timing_run.returncode == 0 and not timing_run.stderr, timing_run.stderr)
        for phase in (
            "Merge",
            "Descriptors",
            "Diagonal",
            "Local Solve",
            "H·v Apply",
            "Split",
            "Gauge",
            "Boundary",
            "Other/Unattributed",
        ):
            require(phase in timing_run.stdout, f"timing phase missing: {phase}")
        require("\nSweeps\n" not in timing_run.stdout, "timing printed sweep summary rows")
        require("  Sw  " not in timing_run.stdout, "timing retained sweep column")
        require(
            timing_run.stdout.count("     Bond    Bond Dim")
            == len(re.findall(r"^Sweep \d+ · ", timing_run.stdout, re.MULTILINE))
            > 1,
            "timing did not reprint each sweep bond header",
        )
        timing_events = [
            json.loads(line) for line in (case / "timing.jsonl").read_text().splitlines()
        ]
        timing_result = load_yaml(case / "scalar.result.yaml")
        updates = [event for event in timing_events if event["stage"] == "update_complete"]
        require(
            len(updates) == len(timing_result["roots"][0]["updates"]),
            "timing update events missing",
        )
        for event, trace in zip(updates, timing_result["roots"][0]["updates"], strict=True):
            require(
                event["independent_residual_norm"] == trace["independent_residual_norm"],
                "raw progress rounded the local residual",
            )
            phase = event["phase_wall_seconds"]
            attributed = sum(value for key, value in phase.items() if key != "update")
            require(
                abs(attributed - phase["update"]) <= 1e-12,
                "raw progress phase walls do not reconcile",
            )

        timing_toml = config(case, "timing.toml", '[output]\nverbosity="timing"\n')
        timing_from_toml = invoke(exe, elsewhere, "-f", str(timing_toml))
        require("Other/Unattributed" in timing_from_toml.stdout, "TOML timing ignored")
        require((case / "timing.result.yaml").is_file(), "TOML timing result missing")

        shared = (
            '[input]\nfcidump="four.fcidump"\n'
            "[dmrg]\nbond_dims.max=[4]\nsweeps.max=6\nsweeps.noise=[]\n"
            "sweeps.energy_tol=1e-11\nbond_dims.discarded_weight_cutoff=0.0\ndavidson.max_iterations=32\n"
            "davidson.tol=1e-12\n"
        )
        sequential = case / "sequential.toml"
        sequential.write_text(
            shared + 'roots.count=4\nroots.method="sequential"\n', encoding="utf-8"
        )
        seq = invoke(
            exe,
            elsewhere,
            "-f",
            str(sequential),
            "--verbosity=timing",
            "--results-file=seq.yaml",
            "--log-file=seq.jsonl",
        )
        require(seq.returncode == 0 and not seq.stderr, f"sequential run failed: {seq.stderr}")
        require(
            "Result: converged" in seq.stdout and "seq.yaml" in seq.stdout,
            "sequential human summary missing",
        )
        require(
            "Root 0 · Sweep 0" in seq.stdout and "Root 3 · Sweep 0" in seq.stdout,
            "sequential timing lost root-prefixed site rows",
        )
        require("\nSweeps\n" not in seq.stdout, "sequential timing printed sweep rows")
        seq_result = load_yaml(case / "seq.yaml")
        require(len(seq_result["roots"]) == 4, "sequential roots missing")
        seq_updates = sum(len(root["updates"]) for root in seq_result["roots"])
        require(
            "Timing Breakdown Unavailable" not in seq.stdout
            and seq.stdout.count("Local Solve") == seq_updates,
            "sequential timing omitted a root's phase breakdown",
        )
        require(
            len(seq_result["timing"]["update_phases"]) == seq_updates
            and [phase["root_index"] for phase in seq_result["timing"]["update_phases"]]
            == [i for i, root in enumerate(seq_result["roots"]) for _ in root["updates"]],
            "sequential timing records are not attributed to their roots",
        )
        for root_index, root in enumerate(seq_result["roots"]):
            for sweep_trace in root["sweeps"]:
                sweep_index = sweep_trace["sweep_index"]
                arrow = "→" if sweep_index % 2 == 0 else "←"
                heading = (
                    f"Root {root_index} · Sweep {sweep_index} · "
                    f"0 {arrow} 2 · Max Bond Dim "
                    f"{sweep_trace['requested_bond_dimension']}"
                )
                require(seq.stdout.count(heading) == 1, f"missing sequential heading: {heading}")
        require(all(root["wf_available"] for root in seq_result["roots"]), "sequential WF missing")
        require(
            all(root["root_index"] == i for i, root in enumerate(seq_result["roots"])),
            "sequential trace/root mismatch",
        )
        require(seq_result["configuration"]["dmrg"]["nroots"] == 4, "resolved roots missing")
        events = [json.loads(line) for line in (case / "seq.jsonl").read_text().splitlines()]
        require(
            [event["sequence"] for event in events] == list(range(len(events))),
            "sequential progress is not contiguous",
        )
        require(
            [e["context_root_index"] for e in events if e["stage"] == "root_begin"] == [0, 1, 2, 3],
            "sequential root contexts changed",
        )
        for root_index, root in enumerate(seq_result["roots"]):
            require_complete_root(root)
            update_events = [
                event
                for event in events
                if event["stage"] == "update_complete" and event["context_root_index"] == root_index
            ]
            sweep_events = [
                event
                for event in events
                if event["stage"] == "sweep_complete" and event["context_root_index"] == root_index
            ]
            require(len(update_events) == len(root["updates"]), "sequential update events missing")
            require(len(sweep_events) == len(root["sweeps"]), "sequential sweep events missing")
            for event, trace in zip(update_events, root["updates"], strict=True):
                for field in (
                    "sweep_index",
                    "bond_index",
                    "requested_bond_dimension",
                    "retained_bond_dimension",
                    "physical_h_napplies",
                    "energy",
                    "independent_residual_norm",
                    "wall_seconds",
                ):
                    require(event[field] == trace[field], f"sequential update {field} differs")
            for event, trace in zip(sweep_events, root["sweeps"], strict=True):
                require(
                    event["maximum_independent_residual_norm"]
                    == trace["maximum_independent_residual_norm"],
                    "sequential sweep residual differs",
                )
        require(not list(case.glob(".vm-*")), "sequential output left reservation")

        averaged = case / "state_avg.toml"
        averaged.write_text(
            shared + 'roots.count=4\nroots.method="state_avg"\nroots.weights=[1,2,3,4]\n',
            encoding="utf-8",
        )
        ave = invoke(
            exe, elsewhere, "-f", str(averaged), "--verbosity=timing", "--log-file=ave.jsonl"
        )
        require(ave.returncode == 0 and not ave.stderr, f"StateAvg run failed: {ave.stderr}")
        require(
            "Roots 0–3 · Sweep 0" in ave.stdout and "Rt     Bond" in ave.stdout,
            "StateAvg timing lost per-root live rows",
        )
        require("\nSweeps\n" not in ave.stdout, "StateAvg timing printed sweep rows")
        ave_result = load_yaml(case / "state_avg.result.yaml")
        require(
            "Timing Breakdown Unavailable" not in ave.stdout
            and ave.stdout.count("Local Solve") == len(ave_result["roots"][0]["updates"]),
            "StateAvg timing does not print one phase breakdown per shared update",
        )
        require(ave_result["excited_method"] == "state_avg", "StateAvg identity missing")
        for sweep_trace in ave_result["roots"][0]["sweeps"]:
            sweep_index = sweep_trace["sweep_index"]
            arrow = "→" if sweep_index % 2 == 0 else "←"
            heading = (
                f"Roots 0–3 · Sweep {sweep_index} · 0 {arrow} 2 · "
                f"Max Bond Dim {sweep_trace['requested_bond_dimension']}"
            )
            require(ave.stdout.count(heading) == 1, f"missing StateAvg heading: {heading}")
        require(
            ave.stdout.count("  Rt     Bond    Bond Dim") == len(ave_result["roots"][0]["sweeps"]),
            "StateAvg did not reprint each sweep bond header",
        )
        require(ave_result["weights"] == [0.1, 0.2, 0.3, 0.4], "weights not normalized")
        require(len(ave_result["roots"]) == 4, "StateAvg roots missing")
        ave_events = [json.loads(line) for line in (case / "ave.jsonl").read_text().splitlines()]
        require(ave_events[0]["stage"] == "state_avg_begin", "StateAvg progress start changed")
        require(
            ave_events[-1]["stage"] == "state_avg_sweep_complete",
            "StateAvg progress terminal changed",
        )
        require(
            all(event["context_root_index"] is None for event in ave_events),
            "StateAvg progress gained root context",
        )
        ave_updates = [
            event for event in ave_events if event["stage"] == "state_avg_update_complete"
        ]
        ave_sweeps = [event for event in ave_events if event["stage"] == "state_avg_sweep_complete"]
        require(
            len(ave_updates) == len(ave_result["roots"][0]["updates"]),
            "StateAvg update events missing",
        )
        require(
            len(ave_sweeps) == len(ave_result["roots"][0]["sweeps"]),
            "StateAvg sweep events missing",
        )
        for index, event in enumerate(ave_updates):
            for root_index, root in enumerate(ave_result["roots"]):
                trace = root["updates"][index]
                require(
                    event["energies"][root_index] == trace["energy"],
                    "StateAvg event energy differs",
                )
                require(
                    event["independent_residual_norms"][root_index]
                    == trace["independent_residual_norm"],
                    "StateAvg event residual differs",
                )
                require(
                    event["physical_h_napplies"][root_index] == trace["physical_h_napplies"],
                    "StateAvg event apply count differs",
                )

        # A multi-root checkpoint restarts the same root set.
        roots_body = 'roots.count=4\nroots.method="state_avg"\nroots.weights=[1,2,3,4]\n'
        written = case / "roots-chkp.toml"
        written.write_text(shared + roots_body + '[output]\nchkp="roots.h5"\n', encoding="utf-8")
        wrote = invoke(exe, elsewhere, "-f", str(written))
        require(wrote.returncode == 0, f"multi-root checkpoint run failed: {wrote.stderr}")
        require((case / "roots.h5").is_file(), "multi-root checkpoint missing")
        restarted = case / "roots-restart.toml"
        restarted.write_text(
            shared.replace("[input]\n", '[input]\nrestart="roots.h5"\n') + roots_body,
            encoding="utf-8",
        )
        restart = invoke(exe, elsewhere, "-f", str(restarted))
        require(restart.returncode == 0, f"multi-root restart failed: {restart.stderr}")
        restart_roots = load_yaml(case / "roots-restart.result.yaml")["roots"]
        written_roots = load_yaml(case / "roots-chkp.result.yaml")["roots"]
        for restored, original in zip(restart_roots, written_roots, strict=True):
            require(
                abs(restored["energy"] - original["energy"]) <= 1e-10,
                "multi-root restart energy differs",
            )
        require(
            load_yaml(case / "roots-restart.result.yaml")["restart"] == "continued",
            "multi-root restart did not continue",
        )
        reweighted = case / "roots-reweighted.toml"
        reweighted.write_text(
            shared
            + 'roots.count=4\nroots.method="state_avg"\n'
            + '[dmrg.init]\nmethod="chkp"\nchkp="roots.h5"\n',
            encoding="utf-8",
        )
        reweighting = invoke(exe, elsewhere, "-f", str(reweighted))
        require(reweighting.returncode == 0, f"reweighted restart failed: {reweighting.stderr}")
        require(
            load_yaml(case / "roots-reweighted.result.yaml")["restart"] == "started",
            "other weights did not start a new run",
        )
        mismatch = case / "roots-mismatch.toml"
        mismatch.write_text(
            shared.replace("[input]\n", '[input]\nrestart="roots.h5"\n')
            + 'roots.count=3\nroots.method="state_avg"\n',
            encoding="utf-8",
        )
        require(
            invoke(exe, elsewhere, "-f", str(mismatch)).returncode != 0,
            "multi-root restart accepted another root count",
        )

        invalid_bodies = (
            "[dmrg]\nroots.count=0\n",
            '[dmrg]\nroots.count=2\nroots.method="bad"\n',
            '[dmrg]\nroots.count=2\nroots.method="sequential"\nroots.weights=[1,2]\n',
            '[dmrg]\nroots.count=3\nroots.method="state_avg"\nroots.weights=[1,2]\n',
            '[dmrg]\nroots.count=3\nroots.method="state_avg"\nroots.weights=[1,0,1]\n',
            '[dmrg]\nroots.count=3\nroots.method="state_avg"\nroots.weights=[0,0,0]\n',
            '[system]\nsymmetry="su2"\n[dmrg]\nroots.count=2\n',
        )
        for index, body in enumerate(invalid_bodies):
            invalid = config(case, f"invalid-{index}.toml", body)
            rejected(invoke(exe, elsewhere, "-f", str(invalid)), f"invalid DMRG {index}")

        removed = config(case, "removed-excited.toml", "[excited]\nnumber_of_roots=2\n")
        removed_result = invoke(exe, elsewhere, "-f", str(removed))
        rejected(removed_result, "removed excited table")
        require(
            "unknown TOML key excited" in removed_result.stderr,
            "removed table diagnostic changed",
        )

        too_many = config(case, "too-many.toml", "[dmrg]\nroots.count=4\n")
        failed = invoke(exe, elsewhere, "-f", str(too_many), "--verbosity=quiet")
        require(failed.returncode == 2, "solver validation failure exit changed")
        require("exact SU2 sector dimension" in failed.stderr, "failure reason not printed")
        failed_result = load_yaml(case / "too-many.result.yaml")
        require(failed_result["status"] == "validation_failed", "failure status missing")
        require(
            "exact SU2 sector dimension" in failed_result["message"], "preflight detail missing"
        )
        require(
            all(not root["wf_available"] for root in failed_result["roots"]), "failure leaked a WF"
        )

        chkp = config(
            case,
            "chkp.toml",
            '[output]\nverbosity="quiet"\nchkp="state.vmchk"\nresult_yaml="atomic.yaml"\n',
        )
        atomic = invoke(exe, elsewhere, "-f", str(chkp))
        require(atomic.returncode == 0, f"checkpoint run failed: {atomic.stderr}")
        require((case / "state.vmchk").is_file(), "checkpoint not written")
        require(
            re.search(
                r"^  Checkpoint:\s+" + re.escape(str(case / "state.vmchk")) + r"$",
                atomic.stdout,
                re.MULTILINE,
            )
            is not None,
            "checkpoint output path missing from result summary",
        )
        require(
            load_yaml(case / "atomic.yaml")["status"] == "converged",
            "result not written",
        )
        require(not list(case.glob(".vm-*")), "atomic run left reservations")

        restart = case / "restart.toml"
        restart.write_text(
            '[input]\nfcidump="tiny.fcidump"\nrestart="state.vmchk"\n'
            '[output]\nchkp="state.vmchk"\n',
            encoding="utf-8",
        )
        restarted = invoke(exe, elsewhere, "-f", str(restart))
        require(restarted.returncode == 0, restarted.stderr)
        require(
            load_yaml(case / "restart.result.yaml")["restart"] == "continued",
            "same-integral restart did not continue",
        )

        # Other integrals on the same orbitals start a new run from the checkpoint's MPS.
        (case / "shifted.fcidump").write_text(
            "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n"
            " -0.8 2 1 0 0\n 0.25 1 1 0 0\n 0.5 1 1 1 1\n 0.1 0 0 0 0\n",
            encoding="utf-8",
        )
        cold = case / "cold.toml"
        cold.write_text(
            '[input]\nfcidump="shifted.fcidump"\n[output]\nverbosity="quiet"\n',
            encoding="utf-8",
        )
        require(invoke(exe, elsewhere, "-f", str(cold)).returncode == 0, "cold shifted run failed")
        refused_resume = case / "changed-resume.toml"
        refused_resume.write_text(
            '[input]\nfcidump="shifted.fcidump"\nrestart="state.vmchk"\n',
            encoding="utf-8",
        )
        refused_run = invoke(exe, elsewhere, "-f", str(refused_resume))
        require(refused_run.returncode == 2, "resume accepted changed integrals")
        require(
            'dmrg.init.method = "chkp"' in refused_run.stderr, "resume error omitted chkp guidance"
        )
        seeded = case / "seeded.toml"
        seeded.write_text(
            '[input]\nfcidump="shifted.fcidump"\n'
            '[dmrg.init]\nmethod="chkp"\nchkp="state.vmchk"\n'
            '[measure]\nrdm12=true\n[output]\nverbosity="quiet"\nmeasure="seeded.measurements.h5"\n',
            encoding="utf-8",
        )
        seeded_run = invoke(exe, elsewhere, "-f", str(seeded))
        require(seeded_run.returncode == 0, seeded_run.stderr)
        seeded_result = load_yaml(case / "seeded.result.yaml")
        require(seeded_result["restart"] == "started", "new integrals did not restart anew")
        require(
            abs(
                seeded_result["roots"][0]["energy"]
                - load_yaml(case / "cold.result.yaml")["roots"][0]["energy"]
            )
            < 1.0e-9,
            "seeded run missed the cold energy",
        )
        require(
            (case / "seeded.measurements.h5").read_bytes().startswith(b"\x89HDF\r\n\x1a\n"),
            "measurement output is not HDF5",
        )
        rdm_alias = case / "rdm-alias.toml"
        rdm_alias.write_text(
            '[input]\nfcidump="tiny.fcidump"\n[output]\nmeasure="tiny.fcidump"\n',
            encoding="utf-8",
        )
        rejected(
            invoke(exe, elsewhere, "-f", str(rdm_alias)), "measurement output aliasing an input"
        )
        chkp_bytes = (case / "state.vmchk").read_bytes()
        chkp_mtime = (case / "state.vmchk").stat().st_mtime_ns
        incompatible = case / "restart-incompatible.toml"
        incompatible.write_text(
            '[input]\nfcidump="tiny.fcidump"\nrestart="state.vmchk"\n[dmrg]\nseed=7\n',
            encoding="utf-8",
        )
        rejected(invoke(exe, elsewhere, "-f", str(incompatible)), "incompatible restart")
        require(
            (case / "state.vmchk").read_bytes() == chkp_bytes
            and (case / "state.vmchk").stat().st_mtime_ns == chkp_mtime,
            "invalid restart input mutated checkpoint",
        )

        collision = invoke(exe, elsewhere, "-f", str(scalar), "--results-file=tiny.fcidump")
        rejected(collision, "input/output collision")
        symbolic = case / "symbolic.jsonl"
        symbolic.symlink_to("tiny.fcidump")
        rejected(
            invoke(exe, elsewhere, "-f", str(scalar), "--log-file=symbolic.jsonl"),
            "symlink input collision",
        )
        hard = case / "hard.jsonl"
        os.link(case / "tiny.fcidump", hard)
        rejected(
            invoke(exe, elsewhere, "-f", str(scalar), "--log-file=hard.jsonl"),
            "hard-link input collision",
        )

        (case / "replace-result.yaml").write_text("old result", encoding="utf-8")
        replacement = invoke(
            exe,
            elsewhere,
            "-f",
            str(scalar),
            "--verbosity=quiet",
            "--results-file=replace-result.yaml",
        )
        require(replacement.returncode == 0, replacement.stderr)
        require(
            load_yaml(case / "replace-result.yaml")["status"] == "converged",
            "existing result target was not replaced",
        )
        existing = case / "existing.jsonl"
        existing.write_text("preserve\n", encoding="utf-8")
        progress_failure = invoke(exe, elsewhere, "-f", str(scalar), "--log-file=existing.jsonl")
        require(progress_failure.returncode == 3, "existing progress output accepted")
        require(existing.read_text() == "preserve\n", "existing progress output overwritten")

        overlong = invoke(exe, elsewhere, "-f", str(scalar), "--results-file=" + "x" * 4097)
        require(overlong.returncode == 3, "overlong output path exit changed")
        require("File name too long" in overlong.stderr, "overlong path diagnostic missing")
        missing_parent = invoke(
            exe,
            elsewhere,
            "-f",
            str(scalar),
            "--results-file=missing/output.yaml",
        )
        require(missing_parent.returncode == 3, "missing output parent exit changed")
        require("I/O error" in missing_parent.stderr, "missing parent taxonomy changed")

        nonconverged = config(
            case,
            "nonconverged.toml",
            "[dmrg]\nbond_dims.max=[3]\nsweeps.max=1\nsweeps.noise=[]\n",
        )
        max_sweeps = invoke(
            exe,
            elsewhere,
            "-f",
            str(nonconverged),
            "--verbosity=quiet",
            "--results-file=nonconverged.yaml",
        )
        # Reaching max_sweeps is a result, not a failure: exit 0, its warning reports it.
        require(max_sweeps.returncode == 0, max_sweeps.stderr)
        require(not max_sweeps.stderr, "quiet max_sweeps run wrote stderr")
        require("Result: max_sweeps (✗)" in max_sweeps.stdout, "quiet max_sweeps summary missing")
        require(
            load_yaml(case / "nonconverged.yaml")["status"] == "max_sweeps",
            "canonical nonconvergence result was not written",
        )

        dev_full = Path("/dev/full")
        if dev_full.exists():
            with dev_full.open("wb") as stream:
                failure = subprocess.run(
                    [str(exe), "--help"],
                    cwd=elsewhere,
                    stdout=stream,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            require(failure.returncode == 3, "stdout failure did not return 3")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

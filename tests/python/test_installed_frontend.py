from __future__ import annotations

import ast
import gc
import inspect
import json
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
import vibemaquis as vm

FCIDUMP = """&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END
 -1.0 2 1 0 0
 0.0 0 0 0 0
"""
REMOVED = {
    "transition_rdm12",
    "transition_rdm3",
    "transition_rdm3_fock",
    "Config",
    "Excited" + "StateConfig",
    "RunResult",
    "StatefulRun",
    "Excited" + "StateResult",
    "Excited" + "StateSet",
    "Excited" + "StateMethod",
    "run_with_state",
    "run_" + "excited" + "_states",
    "Wave" + "function",
    "RootTrace",
    "DenseRdmTensor",
    "OrbitalInformationConvention",
    "load_wavefunction",
    "ParticleRdmResult",
    "ParticleRDMResult",
    "SelectedParticleRdmResult",
    "SelectedParticleRDMResult",
    "OrbitalInformationResult",
    "RDM12",
    "ParticleRdmStatus",
    "ParticleRDMStatus",
    "OrbitalInformationStatus",
}


@pytest.fixture
def input_path(tmp_path: Path) -> Path:
    (tmp_path / "tiny.fcidump").write_text(FCIDUMP)
    path = tmp_path / "input.toml"
    path.write_text('[input]\nfcidump = "tiny.fcidump"\n')
    return path


def controls(**extra: object) -> dict[str, object]:
    return {
        "dmrg.bond_dims.max": [4],
        "dmrg.sweeps.max": 4,
        "dmrg.sweeps.noise": [],
        "dmrg.sweeps.stability_check": False,
        "output.verbosity": "quiet",
    } | extra


def test_unified_public_surface_and_stub() -> None:
    required = {
        "Backend",
        "DMRGOpts",
        "DMRGResult",
        "RootResult",
        "OrbQInfo",
        "RootUpdateTrace",
        "RootSweepTrace",
        "Extrapolation",
        "ExtrapolationPoint",
        "OrbQInfoConvention",
        "WF",
        "Sym",
        "SU2Sector",
        "MultiRootMethod",
        "rdm1",
        "rdm2",
        "rdm12",
        "overlap",
        "trdm12",
        "trdm3",
        "trdm3_fock",
        "compress",
        "selected_rdms",
        "orb_q_info",
        "load_wf",
        "run",
    }
    assert required <= set(vm.__all__)
    for name in (
        "compress",
        "rdm1",
        "rdm2",
        "rdm12",
        "rdm3",
        "rdm3_fock",
        "overlap",
        "trdm12",
        "trdm3",
        "trdm3_fock",
        "selected_rdms",
        "orb_q_info",
    ):
        assert inspect.signature(getattr(vm, name)).parameters["execution"].default is None
    for name in required - {
        "run",
        "load_wf",
        "OrbQInfo",
        "rdm1",
        "rdm2",
        "rdm12",
        "overlap",
        "trdm12",
        "trdm3",
        "trdm3_fock",
        "compress",
        "selected_rdms",
        "orb_q_info",
    }:
        assert getattr(vm, name) is getattr(vm._core, name)
    for name in REMOVED:
        assert name not in vm.__all__
        assert not hasattr(vm, name)
        assert not hasattr(vm._core, name)
    assert not hasattr(vm, "DenseRDMTensor")
    assert not hasattr(vm, "OrbQInfoTensor")
    assert not hasattr(vm._core, "_run_with_state")
    assert not hasattr(vm._core, "_run_" + "excited_states")
    assert not hasattr(vm._core, "_run_multi_root")
    assert not hasattr(vm._core, "_run_integrals_with_state")
    for retired in (
        "particle_rdms",
        "selected_particle_rdms",
        "evaluate_root_ensemble_particle_rdms",
        "orbital_information",
    ):
        assert not hasattr(vm, retired)
    stub = Path(vm.__file__).with_name("_core.pyi").read_text()
    stub_lines = set(stub.splitlines())
    assert "class Backend(Enum):" in stub_lines
    assert "        davidson_tol: float = 1e-5," in stub_lines
    assert '        backend: Backend | Literal["cpu", "cuda"] = Backend.CPU,' in stub_lines
    assert "        gpu_devices: Iterable[int] | None = None," in stub_lines
    assert "    def backend(self) -> Backend:" in stub_lines
    assert "    def gpu_devices(self) -> tuple[int, ...]:" in stub_lines
    for name in REMOVED:
        assert f"class {name}:" not in stub_lines
        assert not any(line.startswith(f"def {name}(") for line in stub_lines)


def test_core_stub_matches_runtime() -> None:
    tree = ast.parse(Path(vm._core.__file__).with_name("_core.pyi").read_text())
    classes = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    }
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    runtime_classes = {
        name
        for name in dir(vm._core)
        if not name.startswith("_") and isinstance(getattr(vm._core, name), type)
    }
    runtime_functions = {
        name
        for name in dir(vm._core)
        if callable(getattr(vm._core, name)) and not isinstance(getattr(vm._core, name), type)
    }
    assert set(classes) == runtime_classes
    assert set(functions) == runtime_functions

    def parameters(arguments: ast.arguments) -> list[ast.arg]:
        return [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]

    def check_signature(stub: ast.FunctionDef, runtime: object) -> None:
        doc = getattr(runtime, "__doc__", None)
        if not doc:
            return
        signature = doc.splitlines()[0]
        runtime_def = ast.parse(f"def {signature}: ...").body[0]
        assert isinstance(runtime_def, ast.FunctionDef)
        expected = [arg.arg for arg in parameters(stub.args) if arg.arg not in {"self", "cls"}]
        actual_args = [
            arg for arg in parameters(runtime_def.args) if arg.arg not in {"self", "cls"}
        ]
        assert len(expected) == len(actual_args)
        positional_only = {arg.arg for arg in runtime_def.args.posonlyargs}
        assert all(
            left == right.arg or (right.arg in positional_only and right.arg.startswith("arg"))
            for left, right in zip(expected, actual_args, strict=True)
        )

    for name, node in classes.items():
        runtime = getattr(vm._core, name)
        assert ast.get_docstring(node)
        assert runtime.__doc__
        enum = any(isinstance(base, ast.Name) and base.id == "Enum" for base in node.bases)
        if enum:
            members = {
                target.id
                for statement in node.body
                if isinstance(statement, ast.Assign)
                for target in statement.targets
                if isinstance(target, ast.Name)
            }
            assert members == set(runtime.__members__)
            continue
        declared = {
            statement.name
            for statement in node.body
            if isinstance(statement, ast.FunctionDef) and not statement.name.startswith("_")
        }
        assert declared == {
            attribute for attribute in runtime.__dict__ if not attribute.startswith("_")
        }
        for statement in node.body:
            if not isinstance(statement, ast.FunctionDef):
                continue
            if statement.name == "__init__":
                check_signature(statement, runtime.__init__)
            elif not statement.name.startswith("_"):
                member = getattr(runtime, statement.name)
                assert ast.get_docstring(statement)
                assert member.__doc__
                if callable(member):
                    check_signature(statement, member)

    for name, node in functions.items():
        runtime = getattr(vm._core, name)
        if not name.startswith("_"):
            assert ast.get_docstring(node)
            assert runtime.__doc__
        check_signature(node, runtime)


def test_opts_direct_constructor_is_typed_read_only_and_source_free(tmp_path: Path) -> None:
    opts = vm.DMRGOpts(
        sector=vm.SU2Sector(0),
        orbital_order=(2, 1),
        init_method="occ",
        init_occ=(1.8, 0.2),
        max_bond_dims=(3, 5),
        min_bond_dims=(2,),
        max_sweeps=3,
        energy_tol=1e-7,
        discarded_weight_cutoff=0.0,
        davidson_max_iterations=32,
        davidson_tol=1e-11,
        execution=vm.Execution(cpu_threads=1, backend=vm.Backend.CUDA, gpu_devices=(2, 0)),
        nroots=1,
        excited_method=vm.MultiRootMethod.STATE_AVG,
        chkp=tmp_path / "out.chk",
    )
    assert isinstance(opts.sector, vm.SU2Sector)
    assert opts.sector.spin_twice == 0
    assert opts.orbital_order == (2, 1) and opts.max_bond_dims == (3, 5)
    assert opts.min_bond_dims == (2,)
    assert opts.init_occ == (1.8, 0.2)
    assert opts.excited_method == vm.MultiRootMethod.STATE_AVG
    assert opts.execution.backend == vm.Backend.CUDA and opts.execution.gpu_devices == (2, 0)
    assert opts.restart is None
    assert opts.toml_path is None and opts.fcidump_path is None and opts.verbosity is None
    assert not hasattr(opts, "source") and not hasattr(opts, "prepared_input")
    with pytest.raises(AttributeError):
        opts.max_sweeps = 4
    defaults = vm.DMRGOpts()
    assert defaults.sector.spin_twice is None and not hasattr(defaults.sector, "two_s")
    with pytest.raises(TypeError):
        vm.SU2Sector(two_s=0)
    assert defaults.execution.backend == vm.Backend.CPU and defaults.execution.gpu_devices == ()
    assert defaults.execution.cpu_threads == 0
    assert defaults.davidson_max_iterations == 1000 and defaults.davidson_tol == 1e-5
    assert defaults.discarded_weight_cutoff == 1e-10
    assert (
        vm.DMRGOpts(excited_method=vm.MultiRootMethod.STATE_AVG).excited_method
        == vm.MultiRootMethod.STATE_AVG
    )
    for retired in (
        "bond_dimensions",
        "min_sweeps",
        "energy_tolerance",
        "relative_svd_cutoff",
        "truncation_cutoff",
        "max_iterations",
        "eigensolver_tolerance",
        "seed",
        "progress_interval_matvecs",
        "rayleigh_consistency_tolerance",
        "checkpoint",
    ):
        with pytest.raises(TypeError):
            vm.DMRGOpts(**{retired: 1})
    for key, value in (
        ("max_sweeps", True),
        ("nroots", True),
        ("seed", True),
        ("energy_tol", True),
        ("weights", [1.0, True]),
        ("max_bond_dims", [4, True]),
        ("min_bond_dims", [4, True]),
        ("excited_method", "STATE_AVG"),
        ("backend", "gpu"),
        ("backend", 0),
        ("backend", True),
        ("gpu_devices", True),
        ("gpu_devices", [-1]),
        ("gpu_devices", [0, True]),
    ):
        with pytest.raises((TypeError, ValueError)):
            vm.DMRGOpts(**{key: value})


def test_from_toml_resolves_one_options_object_strictly(input_path: Path) -> None:
    opts = vm.DMRGOpts.from_toml(
        input_path,
        MappingProxyType(
            controls(
                **{
                    "dmrg.roots.count": 1,
                    "dmrg.roots.method": "state_avg",
                    "dmrg.execution.backend": "cuda",
                    "dmrg.execution.gpu_devices": [3],
                }
            )
        ),
    )
    assert opts.toml_path == str(input_path)
    assert opts.fcidump_path == str(input_path.with_name("tiny.fcidump"))
    assert opts.max_bond_dims == (4,) and opts.min_bond_dims == (1,) and opts.nroots == 1
    assert opts.excited_method == vm.MultiRootMethod.SEQUENTIAL
    assert opts.execution.backend == vm.Backend.CUDA and opts.execution.gpu_devices == (3,)
    assert opts.verbosity == "quiet"
    with pytest.raises(vm.ConfigurationError, match="unknown configuration override"):
        vm.DMRGOpts.from_toml(input_path, {"excited.number_of_roots": 2})
    for retired in (
        "dmrg.max_bond_dims",
        "dmrg.davidson_tol",
        "output.measurements",
        "output.meas",
        "dmrg.bond_dimensions",
        "dmrg.min_sweeps",
        "dmrg.energy_tolerance",
        "dmrg.relative_svd_cutoff",
        "dmrg.truncation_cutoff",
        "dmrg.max_iterations",
        "dmrg.eigensolver_tolerance",
        "dmrg.seed",
        "dmrg.progress_interval_matvecs",
        "dmrg.multi_root_method",
        "validation.rayleigh_tolerance",
    ):
        with pytest.raises(vm.ConfigurationError, match="unknown configuration override"):
            vm.DMRGOpts.from_toml(input_path, {retired: 1})
    with pytest.raises(vm.ConfigurationError, match="wrong value type"):
        vm.DMRGOpts.from_toml(input_path, {"dmrg.roots.count": True})
    assert vm.DMRGOpts.from_toml(input_path, {"dmrg.sweeps.stability_check": True}).stability_check
    noisy = vm.DMRGOpts.from_toml(
        input_path, controls(**{"dmrg.sweeps.noise": [1e-3, 5e-4], "dmrg.sweeps.max": 8})
    )
    assert noisy.noise == (1e-3, 5e-4)
    # Direct Python options default like the TOML frontend.
    toml_defaults, direct_defaults = vm.DMRGOpts.from_toml(input_path), vm.DMRGOpts()
    for name in (
        "max_bond_dims",
        "min_bond_dims",
        "max_sweeps",
        "energy_tol",
        "discarded_weight_cutoff",
        "davidson_max_iterations",
        "davidson_tol",
        "noise",
        "stability_check",
        "nroots",
    ):
        assert getattr(direct_defaults, name) == getattr(toml_defaults, name), name
    assert direct_defaults.execution.max_memory == toml_defaults.execution.max_memory
    # max_memory takes MB or a size as Slurm writes it.
    assert vm.Execution(max_memory="32GB").max_memory == 34359
    toml = vm.DMRGOpts.from_toml(input_path, {"dmrg.execution.max_memory": "32G"})
    assert toml.execution.max_memory == 34359
    with pytest.raises(ValueError, match="max_memory must be MB or a size"):
        vm.Execution(max_memory="32 GB")
    # One root resolves to sequential; several roots default to state averaging in both.
    two_roots = vm.DMRGOpts.from_toml(input_path, {"dmrg.roots.count": 2})
    assert (
        two_roots.excited_method
        == vm.DMRGOpts(nroots=2).excited_method
        == vm.MultiRootMethod.STATE_AVG
    )
    pairs = {"dmrg.roots.count": 2, "output.measure": "measurements.h5"}
    vm.DMRGOpts.from_toml(input_path, pairs | {"measure.trdm12": [(1, 0)]})
    for bad in ([[1, 2, 3]], [[True, 2]], [1, 2]):
        with pytest.raises(vm.ConfigurationError, match=r"only \[integer, integer\] pairs"):
            vm.DMRGOpts.from_toml(input_path, pairs | {"measure.trdm12": bad})
    with pytest.raises(TypeError, match="str, not bytes"):
        vm.DMRGOpts.from_toml(bytes(str(input_path), "utf-8"))


def test_toml_unified_measurement_selectors(input_path: Path) -> None:
    options = controls(
        **{
            "output.measure": "measurements.h5",
            "measure.orb_q_info": True,
            "measure.rdm3_fock": True,
            "measure.fock_diagonal": [-0.5, 0.5],
        }
    )
    result = vm.run(vm.DMRGOpts.from_toml(input_path, options))
    assert result.status == vm.Status.CONVERGED
    assert input_path.with_name("measurements.h5").read_bytes().startswith(b"\x89HDF\r\n\x1a\n")
    for old_key in (
        "output.rdm",
        "output.pt2",
        "measure.rdm",
        "measure.pt2",
        "measure.transitions",
    ):
        with pytest.raises(vm.ConfigurationError, match="unknown configuration override"):
            vm.DMRGOpts.from_toml(input_path, {old_key: "old.h5"})


def test_paths_use_fspath_instead_of_misleading_str(input_path: Path) -> None:
    source = input_path.with_name("tiny.fcidump")

    class CustomPath:
        def __init__(self, path: Path) -> None:
            self.path = path

        def __fspath__(self) -> str:
            return str(self.path)

        def __str__(self) -> str:
            return "not-the-input-path"

    assert vm.DMRGOpts.from_toml(CustomPath(input_path)).toml_path == str(input_path)
    result = vm.run(
        CustomPath(source),
        vm.DMRGOpts(max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False),
    )
    assert result.status == vm.Status.CONVERGED


def test_extrapolate_option_round_trips_and_reports_a_skipped_exact_state(
    input_path: Path,
) -> None:
    assert vm.DMRGOpts().extrapolate is None
    assert vm.DMRGOpts(extrapolate="auto").extrapolate == "auto"
    assert vm.DMRGOpts(extrapolate=[8, 4]).extrapolate == (8, 4)
    with pytest.raises(ValueError, match="extrapolate"):
        vm.DMRGOpts(extrapolate="yes")
    assert (
        vm.DMRGOpts.from_toml(input_path, {"dmrg.extrapolation.bond_dims": "auto"}).extrapolate
        == "auto"
    )
    result = vm.run(
        vm.DMRGOpts.from_toml(input_path, controls(**{"dmrg.extrapolation.bond_dims": "auto"}))
    )
    assert result.status == vm.Status.CONVERGED
    extrapolation = result.roots[0].extrapolation
    assert isinstance(extrapolation, vm.Extrapolation) and extrapolation.skipped
    assert extrapolation.energy == result.roots[0].energy and extrapolation.error == 0.0
    assert len(extrapolation.points) == 1
    assert isinstance(extrapolation.points[0], vm.ExtrapolationPoint)
    assert not any(sweep.extrapolation for sweep in result.roots[0].sweeps)


def test_direct_and_toml_run_return_one_result_with_retained_wf(input_path: Path) -> None:
    source = input_path.with_name("tiny.fcidump")
    direct = vm.run(
        source,
        vm.DMRGOpts(max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False),
    )
    resolved = vm.run(vm.DMRGOpts.from_toml(input_path, controls()))
    for result in (direct, resolved):
        assert isinstance(result, vm.DMRGResult)
        assert result.status == vm.Status.CONVERGED
        assert result.excited_method == vm.MultiRootMethod.SEQUENTIAL
        assert isinstance(result.roots, tuple) and len(result.roots) == 1
        root = result.roots[0]
        assert isinstance(root, vm.RootResult)
        assert root.energy is not None and isinstance(root.wf, vm.WF) and root.wf.valid
        assert isinstance(root.updates, tuple) and isinstance(root.sweeps, tuple)
        assert root.initial_requested_bond_dimension is not None
    assert direct.roots[0].energy == pytest.approx(resolved.roots[0].energy)
    su2_one, su2_two = vm.rdm12(direct.roots[0].wf)

    np.testing.assert_array_equal(vm.rdm1(direct), su2_one)
    np.testing.assert_array_equal(vm.rdm2(direct), su2_two)


def test_run_without_opts_uses_the_defaults(input_path: Path) -> None:
    fcidump = input_path.with_name("tiny.fcidump")
    bare = vm.run(fcidump)
    explicit = vm.run(fcidump, vm.DMRGOpts())
    assert bare.status == vm.Status.CONVERGED
    schedule = [sweep.requested_bond_dimension for sweep in bare.roots[0].sweeps]
    assert schedule == [sweep.requested_bond_dimension for sweep in explicit.roots[0].sweeps]
    assert bare.roots[0].energy == pytest.approx(explicit.roots[0].energy, abs=1e-10)


def test_scratch_dir_is_opt_in(input_path: Path, tmp_path: Path) -> None:
    fcidump = input_path.with_name("tiny.fcidump")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert vm.Execution().scratch_dir is None
    assert vm.Execution(scratch_dir=scratch).scratch_dir == str(scratch)
    tight = vm.DMRGOpts(execution=vm.Execution(max_memory=0))
    with pytest.raises(vm.RunError, match="dmrg.execution.scratch_dir") as error:
        vm.run(fcidump, tight)
    assert "dmrg.execution.max_memory" in str(error.value)
    spilled = vm.DMRGOpts(execution=vm.Execution(max_memory=0, scratch_dir=scratch))
    assert vm.run(fcidump, spilled).status == vm.Status.CONVERGED
    assert list(scratch.iterdir()) == []  # spill files are removed with the run


def test_run_rejects_mixed_and_ambiguous_shapes(input_path: Path) -> None:
    direct = vm.DMRGOpts(max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False)
    resolved = vm.DMRGOpts.from_toml(input_path, controls())
    with pytest.raises(TypeError, match="direct DMRGOpts requires"):
        vm.run(direct)
    with pytest.raises(TypeError, match="must be omitted"):
        vm.run(resolved, direct)
    with pytest.raises(TypeError, match="cannot be combined"):
        vm.run(input_path.with_name("tiny.fcidump"), resolved)
    with pytest.raises(TypeError, match="opts must be DMRGOpts for a direct source"):
        vm.run(input_path.with_name("tiny.fcidump"), object())
    with pytest.raises(TypeError, match="exactly bool"):
        vm.run(resolved, raise_on_failure=1)


def test_multiroot_sequential_and_state_avg_share_result(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "data/frontend/tiny_c1_four_roots.fcidump"
    for method, weights in (
        (vm.MultiRootMethod.SEQUENTIAL, None),
        (vm.MultiRootMethod.STATE_AVG, [1.0, 2.0, 1.0]),
    ):
        opts = vm.DMRGOpts(
            max_bond_dims=(4,),
            max_sweeps=4,
            noise=(),
            stability_check=False,
            davidson_max_iterations=32,
            davidson_tol=1e-12,
            nroots=3,
            excited_method=method,
            weights=weights,
        )
        result = vm.run(source, opts)
        assert result.status == vm.Status.CONVERGED
        assert result.excited_method == method and len(result.roots) == 3
        assert not hasattr(result, "multi_root_method")
        assert all(root.energy is not None and root.wf is not None for root in result.roots)
        assert result.weights == (
            () if method == vm.MultiRootMethod.SEQUENTIAL else (0.25, 0.5, 0.25)
        )
        one = vm.rdm1(result)
        two = vm.rdm2(result)
        both = vm.rdm12(result)
        assert one.shape == (3, 3) and two.shape == (3, 3, 3, 3)
        np.testing.assert_array_equal(one, both[0])
        np.testing.assert_array_equal(two, both[1])
        weighted = vm.rdm12(result, [1.0, 2.0, 3.0])
        assert weighted[0].shape == one.shape and weighted[1].shape == two.shape


def test_invalid_controls_fail_closed_without_wfs(input_path: Path) -> None:
    source = input_path.with_name("tiny.fcidump")
    for opts, match in (
        (vm.DMRGOpts(nroots=0), "nroots"),
        (
            vm.DMRGOpts(nroots=2, excited_method=vm.MultiRootMethod.SEQUENTIAL, weights=[1, 1]),
            "only for StateAvg",
        ),
        (
            vm.DMRGOpts(nroots=2, excited_method=vm.MultiRootMethod.STATE_AVG, weights=[1]),
            "weight count",
        ),
        (vm.DMRGOpts(nroots=1, weights=[1]), "nroots is one"),
    ):
        result = vm.run(source, opts, raise_on_failure=False)
        assert result.status == vm.Status.VALIDATION_FAILED
        assert match in result.message
        assert all(root.wf is None for root in result.roots)
    with pytest.raises(vm.ValidationFailedError) as caught:
        vm.run(source, vm.DMRGOpts(nroots=0))
    assert caught.value.result.status == vm.Status.VALIDATION_FAILED
    with pytest.raises(vm.ValidationFailedError, match="not available") as caught:
        vm.run(source, vm.DMRGOpts(execution=vm.Execution(backend=vm.Backend.CUDA)))
    assert caught.value.result.status == vm.Status.VALIDATION_FAILED
    assert all(root.wf is None for root in caught.value.result.roots)


def test_progress_callback_exception_gil_release_and_busy(input_path: Path) -> None:
    opts = vm.DMRGOpts.from_toml(input_path, controls())
    raw_events: list[str] = []
    result = vm.run(opts, progress=raw_events.append)
    events = [json.loads(event) for event in raw_events]
    stages = [event["stage"] for event in events]
    # Preflight runs beside the setup's boundary steps; it is reported before any update.
    assert stages.index("preflight_complete") < stages.index("update_complete")
    assert events[-1]["stage"] == "dmrg_end"
    updates = [event for event in events if event["stage"] == "update_complete"]
    sweeps = [event for event in events if event["stage"] == "sweep_complete"]
    trace = result.roots[0]
    assert not hasattr(trace, "root")
    assert len(updates) == len(trace.updates)
    assert len(sweeps) == len(trace.sweeps)
    assert not any(
        hasattr(trace.updates[0], name) for name in ("root", "sweep", "bond", "site", "matvec")
    )
    assert not any(hasattr(trace.sweeps[0], name) for name in ("root", "sweep"))
    for event, update in zip(updates, trace.updates, strict=True):
        assert update.capacity_discarded_weight >= 0.0
        assert (event["sweep_index"], event["bond_index"]) == (
            update.sweep_index,
            update.bond_index,
        )
        assert event["energy"] == pytest.approx(update.energy, abs=1e-6)
        assert event["independent_residual_norm"] == pytest.approx(
            update.independent_residual_norm, abs=1e-6
        )
    for event, sweep in zip(sweeps, trace.sweeps, strict=True):
        assert event["sweep_index"] == sweep.sweep_index
        assert event["energy"] == pytest.approx(sweep.energy, abs=1e-6)
        assert event["converged"] == sweep.converged
        update_indices = [
            index
            for index, candidate in enumerate(events)
            if candidate["stage"] == "update_complete"
            and candidate["sweep_index"] == sweep.sweep_index
        ]
        sweep_index = events.index(event)
        assert update_indices and max(update_indices) < sweep_index

    nested: list[vm.DMRGResult] = []
    raised: list[type[BaseException]] = []

    def callback(_: str) -> None:
        if not nested:
            nested.append(vm.run(opts, raise_on_failure=False))
            with pytest.raises(vm.ConcurrentExecutionError) as caught:
                vm.run(opts)
            raised.append(type(caught.value))

    assert vm.run(opts, progress=callback).status == vm.Status.CONVERGED
    assert nested[0].status == vm.Status.BUSY
    assert raised == [vm.ConcurrentExecutionError]

    original = LookupError("callback boom")

    def fail(event: str) -> None:
        if json.loads(event)["stage"] == "update_complete":
            raise original

    with pytest.raises(vm.ProgressCallbackError) as caught:
        vm.run(opts, progress=fail)
    assert caught.value.__cause__ is original
    assert isinstance(caught.value.result, vm.DMRGResult)
    assert caught.value.result.status == vm.Status.RUNTIME_FAILED
    assert caught.value.result.roots
    assert all(root.wf is None for root in caught.value.result.roots)
    assert vm.run(opts).status == vm.Status.CONVERGED

    stop = threading.Event()
    ready = threading.Event()
    counter = 0

    def heartbeat() -> None:
        nonlocal counter
        ready.set()
        while not stop.is_set():
            counter += 1

    thread = threading.Thread(target=heartbeat)
    thread.start()
    assert ready.wait(2)
    previous_interval = sys.getswitchinterval()
    try:
        # Ordinary interpreter time-slicing cannot satisfy this assertion.
        sys.setswitchinterval(1.0)
        before = counter
        released = vm.run(opts)
        after = counter
    finally:
        sys.setswitchinterval(previous_interval)
        stop.set()
        thread.join()
    assert released.status == vm.Status.CONVERGED
    assert after > before


def test_chkp_load_and_measurement_use_wf(input_path: Path, tmp_path: Path) -> None:
    chkp = tmp_path / "state.vmchk"
    result = vm.run(
        vm.DMRGOpts.from_toml(
            input_path,
            controls(**{"output.chkp": str(chkp)}),
        )
    )
    wf = result.roots[0].wf
    assert wf is not None and chkp.is_file()
    loaded = vm.load_wf(chkp)
    assert isinstance(loaded, vm.WF) and loaded.valid and loaded.symmetry == wf.symmetry
    np.testing.assert_array_equal(vm.rdm1(loaded), vm.rdm1(wf))
    owner = vm.rdm1(wf)
    del result, wf
    gc.collect()
    assert not owner.flags.writeable
    with pytest.raises(vm.FrontendIOError, match="cannot read checkpoint"):
        vm.load_wf(tmp_path / "missing.vmchk")


def test_measurement_validation_and_gpu_home_independent_buffers(input_path: Path) -> None:
    source = input_path.with_name("tiny.fcidump")
    retained: list[tuple[list[np.ndarray], list[np.ndarray]]] = []
    for sector, symmetry, convention in (
        (vm.SU2Sector(0), vm.Sym.SU2, vm.OrbQInfoConvention.SU2_MULTIPLET_AVERAGE),
    ):
        result = vm.run(
            source,
            vm.DMRGOpts(
                sector=sector, max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False
            ),
        )
        wf = result.roots[0].wf
        one, two = vm.rdm12(wf)
        information = vm.orb_q_info(wf)
        assert information.valid
        assert information.symmetry == symmetry and information.convention == convention
        arrays = [
            one,
            two,
            information.s1,
            information.s2,
            information.mutual_info,
        ]
        assert all(isinstance(array, np.ndarray) and array.dtype == np.float64 for array in arrays)
        assert all(not array.flags.writeable and not array.flags.owndata for array in arrays)
        expected = [array.copy() for array in arrays]
        del result, wf, one, two, information
        gc.collect()
        for array, copied in zip(arrays, expected, strict=True):
            np.testing.assert_array_equal(array, copied)
        retained.append((arrays, expected))

    for arrays, expected in retained:
        for array, copied in zip(arrays, expected, strict=True):
            np.testing.assert_array_equal(array, copied)

    result = vm.run(
        source,
        vm.DMRGOpts(max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False),
    )
    wf = result.roots[0].wf
    with pytest.raises(ValueError, match="orbital index is out of range"):
        vm.selected_rdms(wf, [(2, 0, 0, 0, 0, 0)])
    assert vm.selected_rdms(wf, []) == ()
    with pytest.raises(ValueError, match="weight"):
        vm.rdm1(result, [1.0, 1.0])
    for measure in (vm.rdm1, vm.rdm2, vm.rdm12):
        with pytest.raises(TypeError, match="only valid"):
            measure(wf, [1.0])
        with pytest.raises(TypeError, match="WF or DMRGResult"):
            measure(object())
    with pytest.raises(TypeError):
        vm.orb_q_info(object())
    for measure in (
        lambda **kwargs: vm.rdm1(wf, **kwargs),
        lambda **kwargs: vm.rdm2(wf, **kwargs),
        lambda **kwargs: vm.rdm12(wf, **kwargs),
        lambda **kwargs: vm.orb_q_info(wf, **kwargs),
    ):
        with pytest.raises(TypeError):
            measure(raise_on_failure=1)
        with pytest.raises(TypeError):
            measure(cpu_threads=1)  # host lanes are part of the Execution
        for bad in (1, "cpu", vm.Backend.CPU):
            with pytest.raises(TypeError, match="Execution"):
                measure(execution=bad)
        with pytest.raises(TypeError):
            vm.Execution(cpu_threads=True)
        with pytest.raises(ValueError, match="nonnegative"):
            vm.Execution(cpu_threads=-1)


def _parallel_rdms(
    wavefunctions: tuple[vm.WF, vm.WF],
) -> tuple[list[tuple[np.ndarray, np.ndarray] | BaseException], list[tuple[float, float]]]:
    barrier = threading.Barrier(3)
    results: list[tuple[np.ndarray, np.ndarray] | BaseException] = []
    intervals: list[tuple[float, float]] = []
    lock = threading.Lock()

    def measure(wavefunction: vm.WF) -> None:
        barrier.wait()
        started = time.perf_counter()
        try:
            result: tuple[np.ndarray, np.ndarray] | BaseException = vm.rdm12(wavefunction)
        except BaseException as error:
            result = error
        finished = time.perf_counter()
        with lock:
            results.append(result)
            intervals.append((started, finished))

    threads = [
        threading.Thread(target=measure, args=(wavefunction,)) for wavefunction in wavefunctions
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()
    return results, intervals


def test_measurement_busy_overlap_and_gil_release(tmp_path: Path) -> None:
    # Use a larger measurement so both callers can attempt the lease under scheduler load.
    norb = 10
    source = tmp_path / "long.fcidump"
    source.write_text(
        f"&FCI NORB={norb}, NELEC=2, MS2=0, ORBSYM={','.join(['1'] * norb)}, ISYM=1 &END\n"
        + "".join(f" {-1.0 + 0.1 * i} {i} {i} 0 0\n" for i in range(1, norb + 1))
        + "".join(f" 0.05 {i + 1} {i} 0 0\n" for i in range(1, norb))
        + " 0.0 0 0 0 0\n"
    )
    opts = vm.DMRGOpts(max_bond_dims=(4,), max_sweeps=4, noise=(), stability_check=False)
    wavefunctions = tuple(vm.run(source, opts).roots[0].wf for _ in range(2))
    assert all(isinstance(wf, vm.WF) for wf in wavefunctions)

    same, _ = _parallel_rdms((wavefunctions[0], wavefunctions[0]))
    assert sum(isinstance(measured, tuple) for measured in same) == 1
    assert sum(isinstance(measured, RuntimeError) for measured in same) == 1
    different, intervals = _parallel_rdms(wavefunctions)
    assert all(isinstance(measured, tuple) for measured in different)
    overlap = min(finish for _, finish in intervals) - max(start for start, _ in intervals)
    assert overlap > 0

    stop = threading.Event()
    ready = threading.Event()
    counter = 0

    def heartbeat() -> None:
        nonlocal counter
        ready.set()
        while not stop.is_set():
            counter += 1

    thread = threading.Thread(target=heartbeat)
    thread.start()
    assert ready.wait(2)
    previous_interval = sys.getswitchinterval()
    try:
        sys.setswitchinterval(1.0)
        before = counter
        measured = vm.rdm12(wavefunctions[0])
        after = counter
    finally:
        sys.setswitchinterval(previous_interval)
        stop.set()
        thread.join()
    assert measured[0].shape == (norb, norb) and measured[1].shape == (norb,) * 4
    assert after > before


def test_packed_rdm3_and_fock_contracted_rdm4() -> None:
    source = Path(__file__).resolve().parents[1] / "data/c2-ccpvdz-cas44.fcidump"
    result = vm.run(source, vm.DMRGOpts(max_bond_dims=(64,), max_sweeps=12, energy_tol=1e-11))
    wf = result.roots[0].wf
    norb, electrons = 4, 4
    g3 = vm.rdm3(wf)
    assert isinstance(g3, vm.PackedRDM3) and g3.valid and g3.norbitals == norb
    values = g3.values
    assert values.dtype == np.float64 and values.ndim == 1 and not values.flags.writeable
    assert values.size == (norb * norb) * (norb * norb + 1) * (norb * norb + 2) // 6
    dense = np.asarray(g3.to_dense())
    assert dense.shape == (norb,) * 6
    assert g3[1, 0, 2, 3, 3, 1] == dense[1, 0, 2, 3, 3, 1]
    # Pair transpositions and Hermiticity.
    np.testing.assert_allclose(dense, dense.transpose(2, 3, 0, 1, 4, 5), atol=1e-12)
    np.testing.assert_allclose(dense, dense.transpose(4, 5, 2, 3, 0, 1), atol=1e-12)
    np.testing.assert_allclose(dense, dense.transpose(1, 0, 3, 2, 5, 4), atol=1e-10)
    _, two = vm.rdm12(wf)
    np.testing.assert_allclose(
        np.einsum("tuvxyy->tuvx", dense), (electrons - 2) * np.asarray(two), atol=1e-9
    )
    energies = [-0.7, -0.3, 0.2, 0.9]
    g3_again, f3 = vm.rdm3_fock(wf, energies, execution=vm.Execution(cpu_threads=2))
    np.testing.assert_allclose(g3_again.values, values, atol=1e-12)
    probes = [(0, 1, 2, 3, 1, 0), (2, 2, 3, 3, 0, 0), (1, 3, 0, 2, 3, 1)]
    rank4 = vm.selected_rdms(wf, [p + (w, w) for p in probes for w in range(norb)])
    for i, probe in enumerate(probes):
        expected = sum(e * rank4[i * norb + w] for w, e in enumerate(energies))
        assert f3[probe] == pytest.approx(expected, abs=1e-9)
    _, unit = vm.rdm3_fock(wf, [1.0] * norb)
    np.testing.assert_allclose(unit.values, (electrons - 3) * values, atol=1e-9)
    with pytest.raises(ValueError, match="one energy per orbital"):
        vm.rdm3_fock(wf, [0.0])
    expected = values.copy()
    del result, wf, g3, g3_again
    gc.collect()
    np.testing.assert_array_equal(values, expected)
    with pytest.raises(TypeError):
        vm.rdm3(object())
    with pytest.raises(TypeError, match="six orbitals"):
        _ = f3[0, 0]


def test_compress_preserves_input_and_measures_a_truncated_state(input_path: Path) -> None:
    result = vm.run(
        input_path.with_name("tiny.fcidump"),
        vm.DMRGOpts(max_bond_dims=(4,), noise=()),
    )
    ket = result.roots[0].wf
    before = vm.rdm1(ket)
    compressed = vm.compress(ket, bond_dim=1)
    assert isinstance(compressed, vm.WF) and compressed is not ket
    assert compressed.norbitals == ket.norbitals
    # A truncated copy is a new state: no recorded energy or convergence carries over.
    assert ket.energy is not None and ket.converged is True
    assert compressed.energy is None and compressed.converged is None
    one, two = vm.rdm12(compressed)
    assert np.trace(one) == pytest.approx(2.0)
    np.testing.assert_allclose(np.einsum("pqrr->pq", two), one, atol=1e-12)
    np.testing.assert_array_equal(vm.rdm1(ket), before)
    lossless = vm.compress(ket, bond_dim=4, execution=vm.Execution(cpu_threads=1))
    # Measuring a run's result reuses that run's execution unless one is given.
    seen = []
    measure = vm._core._result_rdm12

    def record(source, weights, execution):
        seen.append(execution)
        return measure(source, weights, execution)

    vm._core._result_rdm12, original = record, measure
    try:
        threaded = vm.run(
            input_path.with_name("tiny.fcidump"),
            vm.DMRGOpts(max_bond_dims=(4,), noise=(), execution=vm.Execution(cpu_threads=1)),
        )
        vm.rdm12(threaded)
        vm.rdm12(threaded, execution=vm.Execution(cpu_threads=2))
    finally:
        vm._core._result_rdm12 = original
    assert [e.cpu_threads for e in seen] == [1, 2]
    np.testing.assert_allclose(vm.rdm1(lossless), before, atol=1e-12)
    for cap in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            vm.compress(ket, cap)
    for cap in (True, 1.5):
        with pytest.raises(TypeError, match="integer"):
            vm.compress(ket, cap)
    with pytest.raises(TypeError):
        vm.compress(ket, None)
    with pytest.raises(ValueError, match="nonnegative"):
        vm.compress(ket, 1, execution=vm.Execution(cpu_threads=-1))


def test_overlap_of_retained_wavefunctions(input_path: Path) -> None:
    source = input_path.with_name("tiny.fcidump")
    opts = vm.DMRGOpts(
        max_bond_dims=(4,),
        max_sweeps=4,
        noise=(),
        nroots=2,
        excited_method=vm.MultiRootMethod.SEQUENTIAL,
        execution=vm.Execution(cpu_threads=1),
    )
    result = vm.run(source, opts)
    a, b = (root.wf for root in result.roots)
    assert vm.overlap(a, a) == pytest.approx(1.0, abs=1e-12, rel=0)
    cross = vm.overlap(a, b, execution=vm.Execution(cpu_threads=2))
    assert isinstance(cross, float)
    assert cross == pytest.approx(vm.overlap(b, a), abs=1e-12, rel=0)
    reported = result.roots[1].absolute_normalized_overlaps
    assert len(reported) == 1
    assert abs(cross) == pytest.approx(reported[0], abs=1e-10, rel=0)
    compressed = vm.compress(a, bond_dim=1)
    truncated = vm.overlap(a, compressed)
    assert 0.0 < truncated < 1.0
    assert truncated == pytest.approx(vm.overlap(compressed, a), abs=1e-12, rel=0)
    assert vm.overlap(compressed, compressed) == pytest.approx(1.0, abs=1e-12, rel=0)
    reordered = vm.run(source, vm.DMRGOpts(max_bond_dims=(4,), orbital_order=(1, 0)))
    triplet = vm.run(source, vm.DMRGOpts(max_bond_dims=(4,), sector=vm.SU2Sector(2)))
    for incompatible in (reordered.roots[0].wf, triplet.roots[0].wf):
        for measure in (vm.overlap, vm.trdm12):
            with pytest.raises(ValueError, match="differ"):
                measure(a, incompatible)
    with pytest.raises(TypeError):
        vm.overlap(a, object())
    with pytest.raises(ValueError, match="nonnegative"):
        vm.overlap(a, b, execution=vm.Execution(cpu_threads=-1))


def test_transition_rdms_between_state_averaged_roots() -> None:
    source = Path(__file__).resolve().parents[1] / "data/c2-ccpvdz-cas66.fcidump"
    result = vm.run(
        source,
        vm.DMRGOpts(
            max_bond_dims=(64,),
            max_sweeps=16,
            energy_tol=1e-11,
            nroots=2,
            excited_method=vm.MultiRootMethod.STATE_AVG,
        ),
    )
    a, b = (root.wf for root in result.roots)
    one, two = vm.trdm12(a, b, execution=vm.Execution(cpu_threads=2))
    one_t, _ = vm.trdm12(b, a)
    assert one.shape == (6, 6) and two.shape == (6,) * 4 and not one.flags.writeable
    np.testing.assert_allclose(one, one_t.T, atol=1e-12)
    assert abs(np.trace(one)) < 1e-9 and np.max(np.abs(one)) > 1e-3
    np.testing.assert_allclose(np.einsum("psrr->ps", two), 5 * one, atol=1e-9)
    diagonal_one, _ = vm.trdm12(a, a)
    np.testing.assert_allclose(diagonal_one, vm.rdm1(a), atol=1e-10)
    g3 = vm.trdm3(a, b)
    g3_again, f3 = vm.trdm3_fock(a, b, [1.0] * 6)
    np.testing.assert_allclose(g3_again.values, g3.values, atol=1e-12)
    np.testing.assert_allclose(f3.values, 3 * g3.values, atol=1e-9)
    dense = np.asarray(g3.to_dense())
    reversed_dense = np.asarray(vm.trdm3(b, a).to_dense())
    np.testing.assert_allclose(dense, reversed_dense.transpose(1, 0, 3, 2, 5, 4), atol=1e-10)
    np.testing.assert_allclose(np.einsum("tuvxyy->tuvx", dense), 4 * two, atol=1e-9)
    triplet = vm.run(
        source,
        vm.DMRGOpts(sector=vm.SU2Sector(2), max_bond_dims=(16,), max_sweeps=20, energy_tol=1e-6),
    )
    with pytest.raises(ValueError, match="differ"):
        vm.trdm12(a, triplet.roots[0].wf)


def test_warmup_options_selection_and_restart(input_path: Path, tmp_path: Path) -> None:
    defaults = vm.DMRGOpts(max_bond_dims=(4, 8))
    assert (defaults.warmup_roots, defaults.warmup_sweeps, defaults.warmup_bond_dim) == (1, 4, 4)
    checkpoint = tmp_path / "warmup.h5"
    opts = vm.DMRGOpts(
        max_bond_dims=(4,),
        max_sweeps=4,
        execution=vm.Execution(cpu_threads=1),
        warmup_roots=2,
        warmup_sweeps=1,
        warmup_bond_dim=4,
        chkp=checkpoint,
    )
    result = vm.run(input_path.with_name("tiny.fcidump"), opts)
    assert result.warmup is not None
    assert len(result.warmup.sweeps) == 1
    energies = result.warmup.sweeps[-1].energies
    assert result.warmup.selected_root == min(range(len(energies)), key=energies.__getitem__)
    assert result.roots[0].sweeps[0].energy <= min(energies) + 1e-8
    restarted = vm.run(
        input_path.with_name("tiny.fcidump"),
        vm.DMRGOpts(
            max_bond_dims=(4,),
            max_sweeps=4,
            execution=vm.Execution(cpu_threads=1),
            warmup_roots=2,
            restart=checkpoint,
        ),
    )
    assert restarted.warmup.sweeps[0].energies == energies
    resolved = vm.DMRGOpts.from_toml(
        input_path,
        controls(
            **{
                "dmrg.init.warmup.roots": 2,
                "dmrg.init.warmup.sweeps": 1,
                "dmrg.init.warmup.bond_dim": 4,
            }
        ),
    )
    assert (resolved.warmup_roots, resolved.warmup_sweeps, resolved.warmup_bond_dim) == (2, 1, 4)


@pytest.mark.parametrize("key", ["warmup_roots", "warmup_sweeps", "warmup_bond_dim"])
@pytest.mark.parametrize("value", [True, 1.5, -1, "2"])
def test_warmup_rejects_invalid_python_integers(key: str, value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        vm.DMRGOpts(**{key: value})


def test_direct_run_takes_ms2_spin_and_fiedler_order(tmp_path: Path) -> None:
    fcidump = tmp_path / "doublet.fcidump"
    fcidump.write_text(
        "&FCI NORB=3, NELEC=3, MS2=1 &END\n 0.5 1 1 1 1\n 0.5 2 2 2 2\n 0.5 3 3 3 3\n"
        " 0.2 1 1 2 2\n 0.1 2 2 3 3\n 0.05 1 2 1 2\n -1.0 1 1 0 0\n -0.8 2 2 0 0\n"
        " -0.5 3 3 0 0\n 0.2 3 1 0 0\n 0.1 2 1 0 0\n 0.0 0 0 0 0\n"
    )
    opts = vm.DMRGOpts(orbital_order="fiedler", fiedler_bond_dim=4, max_bond_dims=(8,))
    assert opts.sector.spin_twice is None and opts.fiedler_bond_dim == 4
    result = vm.run(fcidump, opts)
    assert sorted(result.input.orbital_order) == [0, 1, 2]
    with pytest.raises(ValueError, match="fiedler_bond_dim requires"):
        vm.DMRGOpts(fiedler_bond_dim=4)
    # A CI-DEAS pilot size needs no orbital order: the run keeps the input order.
    assert vm.DMRGOpts(init_method="ci_deas", fiedler_bond_dim=4).fiedler_bond_dim == 4
    # One root of a multi-root checkpoint loads as a wavefunction.
    roots = vm.run(fcidump, vm.DMRGOpts(nroots=2, max_bond_dims=(8,), chkp=tmp_path / "r.h5"))
    for root in (0, 1):
        loaded = vm.rdm1(vm.load_wf(tmp_path / "r.h5", root=root))
        assert np.allclose(loaded, vm.rdm1(roots.roots[root].wf), atol=1e-10)
    with pytest.raises(ValueError, match="choose a root"):
        vm.load_wf(tmp_path / "r.h5")
    # A loaded state carries its root's energy and convergence; an unconverged one warns.
    stopped = vm.run(
        fcidump,
        vm.DMRGOpts(max_bond_dims=(8,), max_sweeps=2, chkp=tmp_path / "s.h5"),
        raise_on_failure=False,
    )
    with pytest.warns(RuntimeWarning, match="had not converged"):
        loaded = vm.load_wf(tmp_path / "s.h5")
    assert loaded.converged is False and loaded.root == 0
    assert loaded.energy == stopped.roots[0].energy == stopped.roots[0].wf.energy
    assert loaded.orbital_order == (0, 1, 2)
    # Run warnings (the CLI's "! Warn:" lines) come back as Python warnings.
    sequential = vm.DMRGOpts(nroots=2, excited_method="sequential", max_bond_dims=(8,))
    with pytest.warns(RuntimeWarning, match='"sequential" is experimental'):
        vm.run(fcidump, sequential)


def test_operation_timing_covers_public_python_calls(input_path: Path) -> None:
    def check(timing: vm.OperationTiming) -> None:
        assert timing.snapshot_boundary == "api_return"
        assert timing.wall_seconds > 0
        assert all(seconds >= 0 for seconds in timing.seconds.values())
        assert sum(timing.seconds.values()) == pytest.approx(timing.wall_seconds, abs=1e-9)
        details = timing.detail_seconds
        assert all(value >= 0 for value in details.values())
        assert sum(
            value for key, value in details.items() if key.startswith("cleanup_")
        ) == pytest.approx(timing.seconds["cleanup"], abs=1e-9)
        assert sum(
            value
            for key, value in details.items()
            if key.startswith("checkpoint_") and not key.startswith("checkpoint_norm_")
        ) == pytest.approx(timing.seconds["checkpoint_load_validate"], abs=1e-9)
        assert timing.seconds["unaccounted"] == 0

    def progress(_: str) -> None:
        time.sleep(0.001)

    result = vm.run(
        input_path.with_name("tiny.fcidump"),
        vm.DMRGOpts(max_bond_dims=(4,), noise=()),
        progress=progress,
    )
    check(result.operation)
    assert result.operation.seconds["input"] > 0
    assert result.operation.seconds["progress_output"] >= 0.001
    check(vm.last_operation_timing())
    compressed = vm.compress(result.roots[0].wf, 1)
    check(vm.last_operation_timing())
    assert vm.last_operation_timing().seconds["compression"] > 0
    vm.rdm12(compressed)
    check(vm.last_operation_timing())
    assert vm.last_operation_timing().seconds["measurements"] > 0


def test_init_occ_from_toml_and_direct_run(tmp_path: Path) -> None:
    source = tmp_path / "tiny.fcidump"
    source.write_text(FCIDUMP)
    path = tmp_path / "input.toml"
    path.write_text('[input]\nfcidump="tiny.fcidump"\n[dmrg.init]\nmethod="occ"\nocc=[1.8,0.2]\n')
    opts = vm.DMRGOpts.from_toml(path)
    assert opts.init_occ == (1.8, 0.2)
    direct = vm.run(
        source,
        vm.DMRGOpts(init_method="occ", init_occ=(1.8, 0.2), max_bond_dims=(3,)),
    )
    resolved = vm.run(opts)
    assert direct.status == resolved.status == vm.Status.CONVERGED
    assert direct.roots[0].energy == pytest.approx(resolved.roots[0].energy, abs=1e-10)
    for occupations in ((1.0,), (1.0, 0.9), (-0.1, 2.1)):
        result = vm.run(
            source,
            vm.DMRGOpts(init_method="occ", init_occ=occupations),
            raise_on_failure=False,
        )
        assert result.status == vm.Status.VALIDATION_FAILED
        assert "dmrg.init.occ" in result.message


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"init_method": "invalid"}, "init_method must be random, occ, ci_deas or chkp"),
        ({"init_ci_deas_excitation_level": 2}, "requires init_method=ci_deas"),
        (
            {"init_method": "occ", "init_occ": (1.8, 0.2), "init_ci_deas_excitation_level": 2},
            "requires init_method=ci_deas",
        ),
        ({"init_method": "ci_deas", "init_occ": (1.8, 0.2)}, "init_occ requires"),
        ({"init_method": "ci_deas", "init_ci_deas_excitation_level": -1}, "must be nonnegative"),
        (
            {"init_method": "ci_deas", "init_ci_deas_excitation_level": 2**40},
            "exceeds the int range",
        ),
        ({"init_method": "ci_deas", "nroots": 2}, "fresh single-root"),
        ({"init_method": "ci_deas", "warmup_roots": 2}, "fresh single-root"),
        ({"init_method": "ci_deas", "weights": (1.0,)}, "fresh single-root"),
        ({"init_method": "ci_deas", "restart": "unused.vmchk"}, "restart requires"),
        ({"init_method": "occ"}, "init_occ is required"),
        (
            {"init_method": "occ", "init_occ": ()},
            "init_occ must not be empty",
        ),
        ({"init_occ": (1.8, 0.2)}, "init_occ requires"),
        ({"init_occ": ()}, "init_occ requires"),
        (
            {
                "init_method": "occ",
                "init_occ": (1.8, 0.2),
                "restart": "unused.vmchk",
            },
            "restart requires",
        ),
    ],
)
def test_init_method_validation(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        vm.DMRGOpts(**kwargs)


def test_initialization_defaults_and_removed_keyword() -> None:
    opts = vm.DMRGOpts()
    assert opts.init_method == "random" and opts.init_occ == ()
    assert opts.init_ci_deas_excitation_level == 2
    assert vm.DMRGOpts(init_method="ci_deas").init_ci_deas_excitation_level == 2
    for removed in ({"initialization": "ci_deas"}, {"ci_deas_excitation_level": 2}):
        with pytest.raises(TypeError):
            vm.DMRGOpts(**removed)
    with pytest.raises(TypeError):
        vm.DMRGOpts(initial_occupations=(1.8, 0.2))


def test_ci_deas_options_and_result_yaml(input_path: Path, tmp_path: Path) -> None:
    import yaml

    opts = vm.DMRGOpts(init_method="ci_deas", init_ci_deas_excitation_level=1)
    assert opts.init_method == "ci_deas"
    assert opts.init_ci_deas_excitation_level == 1
    yaml_path = tmp_path / "ci-deas.yaml"
    result = vm.run(
        vm.DMRGOpts.from_toml(
            input_path,
            controls(
                **{
                    "dmrg.init.method": "ci_deas",
                    "dmrg.init.ci_deas_excitation_level": 1,
                    "dmrg.sweeps.max": 2,
                    "output.result_yaml": str(yaml_path),
                }
            ),
        ),
        raise_on_failure=False,
    )
    assert result.roots[0].energy == pytest.approx(-2.0)
    record = yaml.safe_load(yaml_path.read_text())
    assert record["timing"]["preparation"]["ci_deas_pilot_wall_seconds"] > 0
    updates = record["timing"]["update_phases"]
    assert len(updates) == 2
    for update in updates:
        ranks = update["rank_telemetry"]
        assert ranks["phase.split"] == [update["phase_wall_seconds"]["split_wall_seconds"]]
        assert ranks["split.largest_block_rows"][0] > 0
        assert ranks["split.largest_block_seconds"][0] > 0
    assert updates[0]["ci_deas"]["environment_size"] == 1
    assert updates[0]["ci_deas"]["candidate_capacity"] > 0
    assert updates[0]["ci_deas"]["guess"] == "random"
    assert updates[0]["ci_deas"]["projected_guess_norm"] == 0
    assert "ci_deas" not in updates[1]
    with pytest.raises(vm.ConfigurationError):
        vm.DMRGOpts.from_toml(
            input_path, controls(**{"dmrg.init.method": "ci_deas", "dmrg.roots.count": 2})
        )


@pytest.mark.parametrize("level", [True, 1.5, "2"])
def test_ci_deas_excitation_level_requires_integer(level: object) -> None:
    with pytest.raises(TypeError):
        vm.DMRGOpts(init_method="ci_deas", init_ci_deas_excitation_level=level)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"init_method": "chkp"}, "init.chkp is required"),
        ({"init_chkp": "unused.h5"}, "require init_method=chkp"),
        ({"init_chkp_root": 0}, "require init_method=chkp"),
        (
            {"init_method": "chkp", "init_chkp": "unused.h5", "restart": "unused.h5"},
            "restart requires",
        ),
        ({"init_method": "chkp", "init_chkp": "unused.h5", "warmup_roots": 2}, "warmup.roots > 1"),
        ({"init_method": "chkp", "init_chkp": "unused.h5", "init_chkp_root": -1}, "nonnegative"),
        (
            {"init_method": "chkp", "init_chkp": "unused.h5", "init_chkp_root": 0, "nroots": 2},
            "single-root",
        ),
        (
            {
                "init_method": "chkp",
                "init_chkp": "unused.h5",
                "nroots": 2,
                "excited_method": vm.MultiRootMethod.SEQUENTIAL,
            },
            "sequential multi-root",
        ),
    ],
)
def test_checkpoint_initialization_validation(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        vm.DMRGOpts(**kwargs)


def test_checkpoint_start_and_strict_resume(input_path: Path, tmp_path: Path) -> None:
    source = input_path.with_name("tiny.fcidump")
    checkpoint = tmp_path / "initial.h5"
    controls = dict(
        max_bond_dims=(4,), noise=(), stability_check=False, execution=vm.Execution(cpu_threads=1)
    )
    initial = vm.run(source, vm.DMRGOpts(chkp=checkpoint, **controls))
    resumed = vm.run(source, vm.DMRGOpts(restart=checkpoint, **controls))
    assert resumed.restart is vm.RestartKind.CONTINUED
    assert not resumed.roots[0].sweeps
    opts = vm.DMRGOpts(init_method="chkp", init_chkp=checkpoint, init_chkp_root=0, **controls)
    assert opts.init_chkp == str(checkpoint) and opts.init_chkp_root == 0
    assert opts.restart is None
    started = vm.run(source, opts)
    assert started.restart is vm.RestartKind.STARTED
    assert started.roots[0].sweeps[0].sweep_index == 0
    assert started.roots[0].energy == pytest.approx(initial.roots[0].energy, abs=1e-10)
    resolved = vm.DMRGOpts.from_toml(
        input_path,
        {"dmrg.init.method": "chkp", "dmrg.init.chkp": str(checkpoint), "dmrg.init.chkp_root": 0},
    )
    assert resolved.init_method == "chkp" and resolved.init_chkp == str(checkpoint)
    assert resolved.init_chkp_root == 0
    changed = tmp_path / "shifted.fcidump"
    changed.write_text(source.read_text().replace("0.0 0 0 0 0", "0.5 0 0 0 0"))
    with pytest.raises(vm.ValidationFailedError, match='dmrg.init.method = "chkp"'):
        vm.run(changed, vm.DMRGOpts(restart=checkpoint, **controls))
    shifted = vm.run(changed, vm.DMRGOpts(init_method="chkp", init_chkp=checkpoint, **controls))
    assert shifted.restart is vm.RestartKind.STARTED
    assert shifted.roots[0].energy == pytest.approx(initial.roots[0].energy + 0.5, abs=1e-10)


def test_bond_spectra_use_full_spin_weights_and_preserve_wf(input_path: Path) -> None:
    result = vm.run(vm.DMRGOpts.from_toml(input_path, controls()))
    wf = result.roots[0].wf
    before = vm.rdm1(wf).copy()
    dims = wf.bond_dims
    assert isinstance(dims, tuple) and len(dims) == wf.norbitals - 1
    spectra = vm.schmidt_spectrum(wf, execution=vm.Execution(cpu_threads=1))
    assert isinstance(spectra, tuple)
    assert len(spectra) == len(dims)
    for dim, cut in zip(dims, spectra, strict=True):
        assert isinstance(dim, int) and dim <= 4 and dim == cut.reduced_dim
        assert cut.reduced_dim == sum(len(s.weights) for s in cut.sectors)
        assert cut.full_dim == sum((s.spin_twice + 1) * len(s.weights) for s in cut.sectors)
        assert sum((s.spin_twice + 1) * s.weights.sum() for s in cut.sectors) == pytest.approx(
            1.0, abs=1e-12
        )
        for sector in cut.sectors:
            assert sector.irrep == 1  # This fixture is C1: FCIDUMP ORBSYM 1.
            assert isinstance(sector.weights, np.ndarray)
            assert sector.weights.dtype == np.float64 and not sector.weights.flags.writeable
            assert np.all(sector.weights >= 0) and np.all(np.diff(sector.weights) <= 0)
    s1 = vm.orb_q_info(wf).s1
    assert spectra[0].entropy == pytest.approx(s1[wf.orbital_order[0]], abs=1e-10)
    assert spectra[-1].entropy == pytest.approx(s1[wf.orbital_order[-1]], abs=1e-10)
    np.testing.assert_array_equal(vm.rdm1(wf), before)
    assert wf.bond_dims == dims
    with pytest.raises(TypeError):
        vm.schmidt_spectrum(object())
    with pytest.raises(TypeError, match="Execution"):
        vm.schmidt_spectrum(wf, execution="cpu")
    del result, wf
    gc.collect()
    assert spectra[0].sectors[0].weights.size > 0


def test_bond_spectra_closed_shell_product_has_zero_entropy(input_path: Path) -> None:
    source = input_path.with_name("product.fcidump")
    source.write_text(
        "&FCI NORB=3, NELEC=2, MS2=0, ORBSYM=1,1,1, ISYM=1 &END\n"
        " -2.0 1 1 0 0\n 1.0 2 2 0 0\n 2.0 3 3 0 0\n 0.0 0 0 0 0\n"
    )
    wf = (
        vm.run(
            source,
            vm.DMRGOpts(max_bond_dims=(1,), max_sweeps=4, noise=(), stability_check=False),
        )
        .roots[0]
        .wf
    )
    assert wf.bond_dims == (1, 1)
    assert all(abs(cut.entropy) < 1e-12 for cut in vm.schmidt_spectrum(wf))

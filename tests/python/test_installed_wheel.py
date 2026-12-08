from __future__ import annotations

import importlib.metadata
import subprocess
from pathlib import Path

import pytest
import vibemaquis


def test_import_is_from_installed_wheel_not_source_tree() -> None:
    module_path = Path(vibemaquis.__file__).resolve()
    assert "site-packages" in module_path.parts
    assert not module_path.is_relative_to(Path(__file__).resolve().parents[2] / "python")


def test_wheel_contains_extension_and_cli() -> None:
    distribution = importlib.metadata.distribution("vibemaquis")
    names = [str(path) for path in distribution.files or ()]
    payload = [
        name for name in names if name.startswith("vibemaquis/") and "/__pycache__/" not in name
    ]
    extensions = [name for name in payload if name.endswith(".so") or ".so." in name]
    assert len(extensions) == 1
    assert not any(name.endswith((".a", ".h", ".hpp")) for name in names)
    scripts = [name for name in names if Path(name).name == "vibemaquis"]
    assert len(scripts) == 1
    assert sorted(Path(name).name for name in payload) == sorted(
        ["__init__.py", "_core.pyi", "pyscf.py", "py.typed", Path(extensions[0]).name]
    )

    cli_path = Path(distribution.locate_file(scripts[0]))
    help_text = subprocess.run(
        [cli_path, "--help"], check=True, text=True, capture_output=True
    ).stdout
    assert "vibemaquis INPUT.toml [OPTIONS]" in help_text

    requirements = [requirement.lower() for requirement in distribution.requires or ()]
    numpy = [requirement for requirement in requirements if requirement.startswith("numpy")]
    assert len(numpy) == 1 and ">=1.23" in numpy[0]
    pyscf = [requirement for requirement in requirements if requirement.startswith("pyscf")]
    assert len(pyscf) == 1
    assert ">=2.13.1" in pyscf[0] and "<" not in pyscf[0]
    assert "extra == 'pyscf'" in pyscf[0] or 'extra == "pyscf"' in pyscf[0]


def test_released_cpu_wheel_rejects_cuda_selection(tmp_path: Path) -> None:
    source = tmp_path / "tiny.fcidump"
    source.write_text(
        "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n -1.0 2 1 0 0\n 0.0 0 0 0 0\n"
    )
    assert vibemaquis.DMRGOpts().execution.backend == vibemaquis.Backend.CPU
    with pytest.raises(vibemaquis.ValidationFailedError) as caught:
        vibemaquis.run(
            source,
            vibemaquis.DMRGOpts(execution=vibemaquis.Execution(backend=vibemaquis.Backend.CUDA)),
        )
    assert caught.value.result.status == vibemaquis.Status.VALIDATION_FAILED


def test_version_comes_from_one_place() -> None:
    # CMakeLists.txt project(VERSION) feeds the wheel metadata, the extension and the CLI.
    version = importlib.metadata.version("vibemaquis")
    assert vibemaquis.__version__ == version
    distribution = importlib.metadata.distribution("vibemaquis")
    script = next(name for name in distribution.files or () if Path(name).name == "vibemaquis")
    cli = Path(distribution.locate_file(script))
    output = subprocess.run([cli, "--version"], check=True, text=True, capture_output=True)
    assert output.stdout == f"vibemaquis {version}\n"

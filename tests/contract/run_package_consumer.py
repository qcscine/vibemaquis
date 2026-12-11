#!/usr/bin/env python3
"""Configure, build, and run an installed vibemaquis consumer."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(*command: str) -> None:
    subprocess.run(command, check=True)


def installed_payload_contract(
    prefix: Path,
    *,
    linkage: str,
    provider: str,
    separate_lapacke: bool,
    bindir: Path,
    libdir: Path,
    includedir: Path,
    datadir: Path,
    package_dir: Path,
) -> Path:
    shared = linkage == "shared"
    headers = sorted(
        str(path.relative_to(prefix)) for path in (prefix / includedir).rglob("*") if path.is_file()
    )
    public = ("dmrg.hpp", "progress.hpp", "version.hpp")
    expected_headers = sorted(str(includedir / "vibemaquis" / name) for name in public)
    if headers != expected_headers:
        raise RuntimeError(f"installed header contract failed: {headers}")

    library_root = prefix / libdir
    product_libraries = sorted(
        path.name
        for path in library_root.glob("libvibemaquis.*")
        if path.is_file() or path.is_symlink()
    )
    expected_libraries = [
        "libvibemaquis.dylib"
        if shared and sys.platform == "darwin"
        else "libvibemaquis.so"
        if shared
        else "libvibemaquis.a"
    ]
    if product_libraries != expected_libraries:
        raise RuntimeError(f"installed library contract failed: {product_libraries}")

    foreign_libraries = sorted(
        path.name
        for path in library_root.glob("lib*")
        if (path.is_file() or path.is_symlink()) and not path.name.startswith("libvibemaquis.")
    )
    if foreign_libraries:
        raise RuntimeError(f"unexpected installed libraries: {foreign_libraries}")

    package_files = sorted(path.name for path in package_dir.glob("*") if path.is_file())
    fixed_package_files = {
        "vibemaquisConfig.cmake",
        "vibemaquisConfigVersion.cmake",
        "vibemaquisTargets.cmake",
    }
    if not shared and provider == "mkl":
        fixed_package_files.add("FindMKL.cmake")
    elif not shared and separate_lapacke:
        fixed_package_files.add("FindLAPACKE.cmake")
    configuration_exports = [
        name
        for name in package_files
        if name.startswith("vibemaquisTargets-") and name.endswith(".cmake")
    ]
    if (
        set(package_files) != fixed_package_files | set(configuration_exports)
        or len(configuration_exports) != 1
    ):
        raise RuntimeError(f"installed CMake package payload failed: {package_files}")

    expected_data = sorted(
        [
            str(datadir / "vibemaquis" / "LICENSE"),
            str(datadir / "vibemaquis" / "THIRD_PARTY_NOTICES.md"),
            *(
                str(datadir / "vibemaquis" / "licenses" / path.name)
                for path in (ROOT / "LICENSES").glob("*.txt")
            ),
        ]
    )
    actual_data = sorted(
        str(path.relative_to(prefix)) for path in (prefix / datadir).rglob("*") if path.is_file()
    )
    if actual_data != expected_data:
        raise RuntimeError(f"installed data payload contract failed: {actual_data}")

    cli = prefix / bindir / "vibemaquis"
    if not cli.is_file():
        raise RuntimeError("installed vibemaquis CLI is missing")
    return cli


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--linkage", choices=("static", "shared"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--bindir", type=Path, required=True)
    parser.add_argument("--libdir", type=Path, required=True)
    parser.add_argument("--includedir", type=Path, required=True)
    parser.add_argument("--datadir", type=Path, required=True)
    parser.add_argument("--minimal-toml", type=Path, required=True)
    parser.add_argument("--tiny-fcidump", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument(
        "--blas-provider", choices=("accelerate", "mkl", "openblas", "generic"), required=True
    )
    parser.add_argument("--separate-lapacke", choices=("TRUE", "FALSE"), required=True)
    args = parser.parse_args()

    args.source = args.source.resolve()
    args.build = args.build.resolve()
    args.package_dir = args.package_dir.resolve()
    args.minimal_toml = args.minimal_toml.resolve()
    args.tiny_fcidump = args.tiny_fcidump.resolve()
    args.prefix = args.prefix.resolve()

    shutil.rmtree(args.build, ignore_errors=True)
    shared = args.linkage == "shared"
    separate_lapacke = args.separate_lapacke == "TRUE"
    try:
        args.package_dir.relative_to(args.prefix)
    except ValueError as error:
        raise RuntimeError("installed package directory must be below the prefix") from error
    cli = installed_payload_contract(
        args.prefix,
        linkage=args.linkage,
        provider=args.blas_provider,
        separate_lapacke=separate_lapacke,
        bindir=args.bindir,
        libdir=args.libdir,
        includedir=args.includedir,
        datadir=args.datadir,
        package_dir=args.package_dir,
    )
    forbidden = (str(ROOT), str(args.prefix))
    for cmake_file in args.package_dir.glob("*.cmake"):
        text = cmake_file.read_text(encoding="utf-8")
        leaked = [value for value in forbidden if value and value in text]
        if leaked:
            raise RuntimeError(
                f"installed CMake package leaks producer paths: {cmake_file}: {leaked}"
            )

    staging_prefix = args.build.with_name(args.build.name + "-relocation-original")
    relocated_prefix = args.build.with_name(args.build.name + "-relocated-prefix")
    shutil.rmtree(staging_prefix, ignore_errors=True)
    shutil.rmtree(relocated_prefix, ignore_errors=True)
    shutil.copytree(args.prefix, staging_prefix, symlinks=True)
    shutil.copytree(staging_prefix, relocated_prefix, symlinks=True)
    shutil.rmtree(staging_prefix)
    effective_package_dir = relocated_prefix / args.package_dir.relative_to(args.prefix)
    smoke = args.build / "cli-smoke"
    smoke.mkdir(parents=True)
    shutil.copy2(args.tiny_fcidump, smoke / "tiny_c1.fcidump")
    shutil.copy2(args.minimal_toml, smoke / "minimal.toml")
    run(str(cli), str(smoke / "minimal.toml"))

    run(
        "cmake",
        "-S",
        str(args.source),
        "-B",
        str(args.build),
        f"-Dvibemaquis_DIR={effective_package_dir}",
        f"-DVM_EXPECT_SHARED={'ON' if shared else 'OFF'}",
        f"-DVM_EXPECT_BLAS_PROVIDER={args.blas_provider}",
        f"-DVM_EXPECT_SEPARATE_LAPACKE={'ON' if separate_lapacke else 'OFF'}",
    )
    interface_report = args.build / "imported-target-interface.txt"
    if not interface_report.is_file():
        raise RuntimeError("consumer did not report the imported target link interface")
    run("cmake", "--build", str(args.build), "--target", "vibemaquis_package_consumer")
    consumer = args.build / "vibemaquis_package_consumer"
    if not consumer.is_file():  # multi-config generators build into <config>/
        consumer = next(args.build.glob("*/vibemaquis_package_consumer"))
    subprocess.run([str(consumer)], check=True, cwd=args.build)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

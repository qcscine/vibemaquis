"""Exercise configure failures without requiring GPU hardware or downloading sources."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The fixtures provide their own headers (hdf5.h, mkl.h). Compilers search CPATH and -I flags
# from CFLAGS before the fixtures' -isystem directories, so an HPC module's real headers would
# shadow them. The fixtures also expect single-configuration build paths, which a
# CMAKE_GENERATOR such as "Ninja Multi-Config" moves into per-configuration directories.
FIXTURE_UNSET = {
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "CFLAGS",
    "CXXFLAGS",
    "CMAKE_GENERATOR",
}
FIXTURE_ENV = {key: value for key, value in os.environ.items() if key not in FIXTURE_UNSET}


def configure(source: Path, build: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["cmake", "-S", str(source), "-B", str(build), *options],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        env=FIXTURE_ENV,
    )


class ConfigureContracts(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "MKL runtime paths require a Unix loader")
    def test_mkl_runtime_directory_survives_implicit_compiler_search_paths(self):
        with tempfile.TemporaryDirectory(prefix="vm-mkl-runtime-") as temporary:
            source = Path(temporary)
            (source / "mkl.h").write_text("/* MKL discovery fixture */\n", encoding="utf-8")
            (source / "runtime.c").write_text(
                "int vm_runtime_value(void) { return 42; }\n", encoding="utf-8"
            )
            (source / "main.c").write_text(
                "extern int vm_runtime_value(void);\n"
                "int main(void) { return vm_runtime_value() != 42; }\n",
                encoding="utf-8",
            )
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(mkl_runtime LANGUAGES C)\n"
                "add_library(mkl_rt SHARED runtime.c)\n",
                encoding="utf-8",
            )
            library_build = source / "library-build"
            result = configure(source, library_build)
            self.assertEqual(result.returncode, 0, result.stdout)
            subprocess.run(
                ["cmake", "--build", str(library_build)],
                check=True,
                capture_output=True,
                env=FIXTURE_ENV,
            )
            runtime = next(library_build.glob("libmkl_rt.*"))
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(mkl_runtime LANGUAGES C)\n"
                f'list(APPEND CMAKE_MODULE_PATH "{ROOT}/cmake")\n'
                f'set(MKL_INCLUDE_DIR "{source}")\n'
                f'set(MKL_RT_LIBRARY "{runtime}")\n'
                "find_package(MKL REQUIRED)\n"
                f'list(APPEND CMAKE_C_IMPLICIT_LINK_DIRECTORIES "{library_build}")\n'
                "add_executable(consumer main.c)\n"
                "target_link_libraries(consumer PRIVATE MKL::MKL)\n",
                encoding="utf-8",
            )
            build = source / "consumer-build"
            result = configure(source, build)
            self.assertEqual(result.returncode, 0, result.stdout)
            subprocess.run(
                ["cmake", "--build", str(build)], check=True, capture_output=True, env=FIXTURE_ENV
            )
            environment = os.environ.copy()
            environment.pop("LD_LIBRARY_PATH", None)
            environment.pop("DYLD_LIBRARY_PATH", None)
            subprocess.run([str(build / "consumer")], check=True, env=environment)

    def test_cuda_input_errors_precede_dependency_discovery(self):
        with tempfile.TemporaryDirectory(prefix="vm-cuda-configure-") as temporary:
            source = Path(temporary)
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\n"
                "project(cuda_contract LANGUAGES NONE)\n"
                f'include("{ROOT}/cmake/cuda.cmake")\n',
                encoding="utf-8",
            )
            cases = [
                ("-DCMAKE_CUDA_ARCHITECTURES=75", "compute capability 8.0 or newer"),
                ("-DCMAKE_CUDA_ARCHITECTURES=90;70-real", "compute capability 8.0 or newer"),
                ("-DVM_SANITIZE=address", "does not yet support VM_SANITIZE"),
            ]
            for index, (option, expected) in enumerate(cases):
                with self.subTest(option=option):
                    result = configure(
                        source,
                        source / f"build-{index}",
                        "-DVM_ENABLE_CUDA=ON",
                        "-DCMAKE_CUDA_ARCHITECTURES=80",
                        option,
                    )
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn(expected, result.stdout)
            result = configure(source, source / "cpu", "-DVM_ENABLE_CUDA=OFF")
            self.assertEqual(result.returncode, 0, result.stdout)

    def test_catch_skip_does_not_hide_four_failed_assertions(self):
        with tempfile.TemporaryDirectory(prefix="vm-catch-skip-") as temporary:
            source = Path(temporary)
            (source / "result.py").write_text(
                "import sys\nprint('test cases: 1 | 1 ' + sys.argv[1])\nsys.exit(4)\n",
                encoding="utf-8",
            )
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(catch_skip LANGUAGES NONE)\n"
                "enable_testing()\n"
                f'add_test(NAME skipped COMMAND "{sys.executable}" "{source}/result.py" skipped)\n'
                f'add_test(NAME failed COMMAND "{sys.executable}" "{source}/result.py" failed)\n'
                'set(vm_vibemaquis_ordinary_tests "skipped;failed")\n'
                f'include("{ROOT}/tests/unit/CatchLabels.cmake")\n',
                encoding="utf-8",
            )
            build = source / "build"
            result = configure(source, build)
            self.assertEqual(result.returncode, 0, result.stdout)
            for name, succeeds in [("skipped", True), ("failed", False)]:
                result = subprocess.run(
                    ["ctest", "--test-dir", str(build), "-R", f"^{name}$"],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                self.assertEqual(result.returncode == 0, succeeds, result.stdout)
                self.assertIn("Skipped" if succeeds else "Failed", result.stdout)

    @unittest.skipUnless(shutil.which("ninja"), "Ninja Multi-Config needs optional Ninja")
    def test_install_fixture_uses_selected_configuration(self):
        with tempfile.TemporaryDirectory(prefix="vm-install-config-") as temporary:
            source = Path(temporary)
            (source / "payload").write_text("Debug fixture\n", encoding="utf-8")
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(install_fixture LANGUAGES NONE)\n"
                "install(FILES payload DESTINATION . CONFIGURATIONS Debug)\n",
                encoding="utf-8",
            )
            build = source / "build"
            result = subprocess.run(
                ["cmake", "-S", str(source), "-B", str(build), "-G", "Ninja Multi-Config"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            prefix = source / "install"
            subprocess.run(
                [
                    "cmake",
                    f"-DVM_BUILD_DIR={build}",
                    f"-DVM_INSTALL_PREFIX={prefix}",
                    "-DVM_INSTALL_CONFIG=Debug",
                    "-P",
                    str(ROOT / "tests/contract/install_package_fixture.cmake"),
                ],
                check=True,
                capture_output=True,
            )
            self.assertTrue((prefix / "payload").is_file())

    def test_hdf5_missing_runtime_is_checked_again_after_reconfigure(self):
        with tempfile.TemporaryDirectory(prefix="vm-hdf5-link-") as temporary:
            source = Path(temporary)
            libraries = source / "libraries"
            libraries.mkdir()
            (libraries / "hdf5.h").write_text(
                "typedef long hid_t;\n#define H5F_ACC_TRUNC 2\n#define H5P_DEFAULT 0\n"
                "hid_t H5Fcreate(const char*, unsigned, hid_t, hid_t);\n"
                "int H5Fclose(hid_t);\nint H5close(void);\n",
                encoding="utf-8",
            )
            (libraries / "hdf5.c").write_text(
                '#include "hdf5.h"\nextern int vm_vendor_runtime(void);\n'
                "hid_t H5Fcreate(const char* p, unsigned f, hid_t a, hid_t b) {\n"
                "(void)p; (void)f; (void)a; (void)b; return vm_vendor_runtime(); }\n"
                "int H5Fclose(hid_t f) { (void)f; return 0; }\nint H5close(void) { return 0; }\n",
                encoding="utf-8",
            )
            (libraries / "runtime.c").write_text(
                "int vm_vendor_runtime(void) { return 1; }\n", encoding="utf-8"
            )
            (libraries / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(hdf5_fixture LANGUAGES C)\n"
                "add_library(hdf5 STATIC hdf5.c)\nadd_library(runtime STATIC runtime.c)\n",
                encoding="utf-8",
            )
            library_build = source / "library-build"
            result = configure(libraries, library_build)
            self.assertEqual(result.returncode, 0, result.stdout)
            subprocess.run(
                ["cmake", "--build", str(library_build)],
                check=True,
                capture_output=True,
                env=FIXTURE_ENV,
            )
            package = source / "package"
            package.mkdir()
            (package / "HDF5Config.cmake").write_text(
                "set(HDF5_FOUND TRUE)\nadd_library(HDF5::HDF5 STATIC IMPORTED)\n"
                "set_target_properties(HDF5::HDF5 PROPERTIES\n"
                f'IMPORTED_LOCATION "{library_build}/libhdf5.a"\n'
                f'INTERFACE_INCLUDE_DIRECTORIES "{libraries}")\n'
                "if(VM_TEST_CLOSE_RUNTIME)\n"
                "set_property(TARGET HDF5::HDF5 PROPERTY INTERFACE_LINK_LIBRARIES\n"
                f'"{library_build}/libruntime.a")\nendif()\n',
                encoding="utf-8",
            )
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(hdf5_contract LANGUAGES C)\n"
                "set(CMAKE_FIND_PACKAGE_PREFER_CONFIG TRUE)\n"
                "set(VM_ENABLE_CUDA ON)\n"
                # Verify the dependency check still links when a toolchain
                # normally disables linking in try_compile.
                "set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)\n"
                f'include("{ROOT}/cmake/hdf5.cmake")\n',
                encoding="utf-8",
            )
            build = source / "build"
            result = configure(source, build, f"-DHDF5_DIR={package}")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("HDF5 C dependency link check failed", result.stdout)
            self.assertIn("vm_vendor_runtime", result.stdout)
            self.assertIn("HDF5_USE_STATIC_LIBRARIES=OFF", result.stdout)
            result = configure(source, build, "-DVM_TEST_CLOSE_RUNTIME=ON")
            self.assertEqual(result.returncode, 0, result.stdout)
            result = configure(source, build, "-DVM_TEST_CLOSE_RUNTIME=OFF")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("vm_vendor_runtime", result.stdout)


if __name__ == "__main__":
    unittest.main()

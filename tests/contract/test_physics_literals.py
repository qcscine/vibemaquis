#!/usr/bin/env python3
"""Accept/reject tests for scripts/check_physics_literals.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "scripts" / "check_physics_literals.py"
SPEC = importlib.util.spec_from_file_location("check_physics_literals", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CHECKER
SPEC.loader.exec_module(CHECKER)


def failures(snippet: str) -> list[str]:
    return CHECKER.check_text("snippet.cpp", snippet)


class PhysicsLiteralTests(unittest.TestCase):
    def test_repository_scope_is_clean(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(CHECKER.main(), 0)

    def test_extra_su2_sources_are_in_scope(self) -> None:
        scoped = CHECKER.scoped_files()
        for path in (
            "src/dmrg/tensor/reduced_tensor.cpp",
            "src/dmrg/tensor/su2_two_site_tiles.cpp",
            "src/dmrg/symmetry/wigner_adapter.cpp",
        ):
            self.assertIn(path, scoped)

    def test_untracked_unignored_sources_are_in_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "src/dmrg/symmetry").mkdir(parents=True)
            (root / "src/dmrg/other").mkdir(parents=True)
            for name in ("tracked.cpp", "untracked.hpp", "ignored.cpp"):
                (root / "src/dmrg/symmetry" / name).write_text("int x;\n")
            (root / "src/dmrg/other/untracked.cpp").write_text("int x;\n")
            (root / ".gitignore").write_text("ignored.cpp\n")
            subprocess.run(
                ["git", "-C", str(root), "add", "src/dmrg/symmetry/tracked.cpp"], check=True
            )
            self.assertEqual(
                CHECKER.scoped_files(root),
                ["src/dmrg/symmetry/tracked.cpp", "src/dmrg/symmetry/untracked.hpp"],
            )

    # Each bypass from the independent audit: rejected bare, accepted with a
    # comment annotation, still rejected when the annotation text is only in a string.
    BYPASSES = (
        ("double x = 0.5'0;{note}", "unannotated floating literal: 0.5'0", "numeric"),
        ("double x = std::sqrt(2U);{note}", "square root of a numeric literal", "physics"),
        ("double x = -{note}\n           1.0;", "unannotated sign literal: -1.0", "numeric"),
        (
            'const char* url = "https://example"; double x = 0.5;{note}',
            "unannotated floating literal: 0.5",
            "numeric",
        ),
        (
            'double x = 0.5; const char* s = "https://physics-literal: arbitrary";{note}',
            "unannotated floating literal: 0.5",
            "numeric",
        ),
    )

    def test_audit_bypasses_are_closed(self) -> None:
        for template, message, kind in self.BYPASSES:
            bare = template.format(note="")
            with self.subTest(snippet=bare):
                found = failures(bare)
                self.assertEqual(len(found), 1, found)
                self.assertIn(message, found[0])
                comment = f" // {kind}-literal: audited reason"
                self.assertEqual(failures(template.format(note=comment)), [])
                self.assertEqual(failures(f"// {kind}-literal: audited reason\n{bare}"), [])
                in_string = f' const char* t = "// {kind}-literal: arbitrary";'
                self.assertEqual(len(failures(bare + in_string)), 1)

    def test_numeric_literal_spellings(self) -> None:
        for snippet, literal in (
            ("x = 1'000.0;", "1'000.0"),
            ("x = 0x1.8p1;", "0x1.8p1"),
            ("x = 0x1'8p-4f;", "0x1'8p-4f"),
            ("x = 1e+3;", "1e+3"),
            ("x = 2.5E-3L;", "2.5E-3L"),
            ("x = 0.5f32;", "0.5f32"),
            ("x = 3.f;", "3.f"),
            ("x = .25e1;", ".25e1"),
        ):
            with self.subTest(snippet=snippet):
                found = failures(snippet)
                self.assertEqual(len(found), 1, found)
                self.assertIn(f"unannotated floating literal: {literal}", found[0])
        for snippet in (
            "auto n = 0x1'0000u + 0b1010'1010ULL + 017 + 1'000'000ll + 42z;",
            "auto e = 0x1.0p0 + 0x0p0 + 1'0e-1 + 0.0'0f;",
            "char c = '0'; char d = '\\''; auto w = L'.';",
            'auto s = u8"0.5" U"2.5";',
            "x = a.b + v.size();",
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual(failures(snippet), [])

    def test_comments_and_strings_are_lexed(self) -> None:
        rejected = (
            'auto r = R"(// " still a string)"; x = 0.5;',
            'auto r = R"xy(a)" )xy"; x = 0.5;',
            'auto r = R"(\n// physics-literal: inside raw string\n)";\nx = 0.5;',
            'auto s = "esc \\" // still string"; x = 0.5;',
            "char c = '/'; char d = '/'; x = 0.5;",
            "/* comment */ x = 0.5; /* numeric-literal",
            '// numeric-literal: ok\nauto s = "x";\nx = 0.5;',
        )
        for snippet in rejected:
            with self.subTest(snippet=snippet):
                self.assertEqual(len(failures(snippet)), 1, failures(snippet))
        accepted = (
            "x = 0.5; /* numeric-literal: block comment reason */",
            "/* physics-literal: a\n   multi-line block */\nx = std::sqrt(2.0);",
            'auto r = R"(x = 0.5;)";',
            "// x = 0.5; \\\n   continued comment 0.5",
        )
        for snippet in accepted:
            with self.subTest(snippet=snippet):
                self.assertEqual(failures(snippet), [])

    def test_unary_minus_across_whitespace_and_comments(self) -> None:
        for snippet in (
            "x = - /* sign */ 1.0;",
            "x = - // sign\n    1.0;",
            "x = (\n    -\n    1.0F);",
            "return\n    -1.0;",
            "v = {a, -0x1p0};",
            "y = x * - 1.0L;",
            "y = (double)-1.0;",
            "y = (long double) - 1.0L;",
            "y = -(1.0);",
            "y = x * -((1.0));",
        ):
            with self.subTest(snippet=snippet):
                found = failures(snippet)
                self.assertEqual(len(found), 1, found)
                self.assertIn("unannotated sign literal", found[0])
        for snippet in (
            "y = x /* c */ - 1.0;",
            "y = f(x)\n    - 1.0;",
            "y = a[i] - // c\n 1.0;",
            "y = 2 - 1.0;",
            "y = x-- - 1.0;",
            "y = x -= 1.0;",
            "y = f(x) - (1.0);",
            "y = -(1.0 + x);",
            "x = - // numeric-literal: sign of the residual\n    1.0;",
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual(failures(snippet), [])

    def test_square_roots_of_literal_expressions(self) -> None:
        for snippet in (
            "x = std::sqrt(2U);",
            "x = sqrtf(2);",
            "x = sqrtl( 3 );",
            "x = std::sqrt(2'0ULL);",
            "x = std::sqrt(-2);",
            "x = std::sqrt(0x2p0);",
            "x = std::sqrt(3.0 / 4.0);",
            "x = std::sqrt(3 / 4);",
            "x = std::sqrt((1 + 2));",
            "x = std::sqrt(\n    2 /* two */);",
        ):
            with self.subTest(snippet=snippet):
                found = failures(snippet)
                self.assertTrue(any("square root of a numeric literal" in f for f in found), found)
                self.assertTrue(failures(f"{snippet} // numeric-literal: tolerance"))
                self.assertEqual(failures(f"{snippet} // physics-literal: generated test"), [])
                self.assertEqual(failures(f"// physics-literal: generated test\n{snippet}"), [])
        for snippet in (
            "x = std::sqrt(x);",
            "x = std::sqrt(2 * n);",
            "x = std::sqrt(static_cast<double>(n));",
            "x = sqrt_table[2];",
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual(failures(snippet), [])

    def test_zero_one_and_binary_minus_are_accepted(self) -> None:
        for snippet in (
            "double x = 1.0;",
            "float y = 0.0F, z = 0.f;",
            "long double w = 1.0L + 1.;",
            "gemm(1.0, a, b, 0.0, c);",
            "if (std::abs(norm - 1.0) > tol)",
            "auto v = f(x) - 1.0;",
            "auto u = values[i] -1.0;",
            'auto s = "0.5"; // 0.5 in a comment',
            "/* 0.5 */ int k = 2 * n;",
            "constexpr int two = 2;",
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual(failures(snippet), [])

    def test_other_floating_literals_are_rejected(self) -> None:
        for snippet, literal in (
            ("x = 0.5;", "0.5"),
            ("x = .5;", ".5"),
            ("x = 5e-1;", "5e-1"),
            ("x = 2.;", "2."),
            ("x = 0.5f;", "0.5f"),
            ("x = 0.25L;", "0.25L"),
            ("x = 0x1p-1;", "0x1p-1"),
            ("x = 1e-12 * y;", "1e-12"),
            ("x = 10.0;", "10.0"),
        ):
            with self.subTest(snippet=snippet):
                found = failures(snippet)
                self.assertEqual(len(found), 1)
                self.assertIn(f"unannotated floating literal: {literal}", found[0])

    def test_unary_minus_one_is_rejected(self) -> None:
        for snippet in (
            "x = -1.0;",
            "phase = odd ? -1.0 : 1.0;",
            "phase = even ? 1.0 : -1.0f;",
            "y = x * -1.0L;",
            "return -1.0;",
            "f(a, - 1.0);",
        ):
            with self.subTest(snippet=snippet):
                found = failures(snippet)
                self.assertEqual(len(found), 1)
                self.assertIn("unannotated sign literal", found[0])

    def test_annotations_accept_a_line_or_the_next_code_line(self) -> None:
        for snippet in (
            "x = 0.5 * w; // numeric-literal: midpoint",
            "x = -1.0; // physics-literal: (2.6') phase test",
            "// numeric-literal: damping heuristic\nx = 0.5 * y;",
            "// physics-literal: Racah (-1)^k\n// continued explanation\ns += k ? -1.0 : 1.0;",
        ):
            with self.subTest(snippet=snippet):
                self.assertEqual(failures(snippet), [])

    def test_annotations_need_a_reason_and_do_not_carry_past_blank_lines(self) -> None:
        self.assertEqual(len(failures("x = 0.5; // numeric-literal:")), 1)
        self.assertEqual(len(failures("// numeric-literal: bound\n\nx = 0.5;")), 1)
        self.assertEqual(len(failures("// numeric-literal: bound\ny = 1;\nx = 0.5;")), 1)

    def test_irrational_and_high_precision_need_a_physics_annotation(self) -> None:
        for snippet in (
            "x = std::sqrt(2.0);",
            "x = M_SQRT1_2;",
            "x = std::numbers::sqrt2;",
            "x = 0.7071067811865476;",
        ):
            with self.subTest(snippet=snippet):
                self.assertTrue(failures(snippet))
                self.assertTrue(failures(f"{snippet} // numeric-literal: tolerance"))
                self.assertEqual(failures(f"{snippet} // physics-literal: generated test"), [])


if __name__ == "__main__":
    unittest.main()

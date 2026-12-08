#!/usr/bin/env python3
"""Keep maintained frontend sources behind the private DMRG API facade."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "src" / "frontend"
FORBIDDEN = re.compile(
    r"dmrg/(?:run|runtime)/|\b(?:Su2PreparedDMRG|RunContext|"
    r"validate_common_request_controls|validate_particle_sector)\b"
)


def violations(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if FORBIDDEN.search(line)]


class FrontendSourceBoundaryTests(unittest.TestCase):
    def test_frontend_uses_only_the_api_facade(self) -> None:
        findings: list[str] = []
        for path in sorted(FRONTEND.iterdir()):
            if path.suffix not in {".cpp", ".hpp"}:
                continue
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if FORBIDDEN.search(line):
                    findings.append(f"{path.relative_to(ROOT)}:{line_number}: {line.strip()}")
        self.assertEqual(findings, [])

    def test_rejects_direct_headers_types_and_operations(self) -> None:
        samples = (
            '#include "dmrg/run/input_policy.hpp"',
            '#include "dmrg/runtime/execution_guard.hpp"',
            "dmrg_detail::Su2PreparedDMRG prepared;",
            "dmrg_detail::RunContext context;",
            "dmrg_detail::validate_common_request_controls(request);",
            "dmrg_detail::validate_particle_sector(sector, integrals);",
        )
        for sample in samples:
            with self.subTest(sample=sample):
                self.assertEqual(violations(sample), [sample])


if __name__ == "__main__":
    unittest.main()

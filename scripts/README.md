# Scripts

Helper scripts for development. They run from the repository root and mostly need only the
Python standard library.

- `check_portability.py`, `check_physics_literals.py`, `linalg_boundary_check.py`: source checks
  run by the lint hooks and tests.
- `regenerate_doc_outputs.py`: regenerate or `--check` the documented CPU CLI output.
- `generate_toml_docs.py`: the TOML parameter reference in the docs.
- `generate_fcidumps.py`: rebuilds the test FCIDUMPs with PySCF.
- `generate_multi_root_oracles.py`, `run_root_rdm_validation.py`,
  `run_sequential_orthogonal_check.py`: reference data and drivers for the excited-state and RDM
  tests (need PySCF and NumPy).
- `verify_su2_rdm_artifacts.py`: checks the digests of the generated SU(2) RDM tables.
- `run_clang_tidy.py`, `report_coverage.py`: used by `make tidy` and `make coverage`.

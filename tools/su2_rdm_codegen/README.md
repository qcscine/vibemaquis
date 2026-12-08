# Bounded generic SU(2) RDM algebra generator

This development-only package derives the finite spin algebra needed for private
particle ranks one through four.  Production builds consume checked-in generated
artifacts and never import Python or SymPy.

## Reproducible environment

The recorded generator interpreter is CPython 3.12.3.  Create an isolated
environment and install the hash-locked wheels:

```sh
python3 -m venv /tmp/vm-su2-rdm-codegen
/tmp/vm-su2-rdm-codegen/bin/python -m pip install --require-hashes \
  -r tools/su2_rdm_codegen/requirements.lock
```

The only dependencies are SymPy 1.14.0 and its mpmath 1.3.0 dependency.  Neither
is a runtime, build, wheel, or sdist dependency of vibemaquis.

## Authority and permitted SymPy surface

The fermion authority is the project-owned integer-bitstring action in
`fock4.py`; `local_reduction.py` exactly projects every reachable same-site
word/path, with and without its source-parity carrier, into the finite local
irreducible families. Written products act right-to-left with sign
`(-1)^popcount(lower occupied modes)`.  SymPy fermion classes and
`sympy.physics.secondquant` are prohibited.

SymPy is used only for exact `Rational`/radical arithmetic, matrices,
`clebsch_gordan`, `wigner_6j`, `wigner_9j`, simplification, and deterministic
printing.  Generation requires no network access after the environment is
installed.

The mathematical convention is defined in
`tools/su2_rdm_codegen/GENERIC_SU2_RDM_CONVENTIONS.md`. Numerical coefficients and
algebra are independently derived from explicit magnetic components and
standard angular-momentum identities.  No third-party code or formula table,
diagram, or case catalogue is copied or mechanically translated.

`runtime_local.py` takes the 23 runtime `LocalAlgebra` operators (definitions
adopted from BSD-3-Clause QCMaquis `59635575`, values derived by
`tools/su2_local_oracle/local_operator_table.py`) as its input and derives from it the
exact family→`LocalOperatorKind` adapter (kind and scale) that the evaluator
consumes.  The runtime table never feeds the generated RDM algebra.  A C++ test
compares the emitted runtime table with the live `LocalAlgebra` bit-for-bit.
Emitted doubles are proven correctly rounded from the exact values.

## Commands

```sh
python -m tools.su2_rdm_codegen.generate
python -m tools.su2_rdm_codegen.generate --check
python -m pytest -q tests/oracle/test_su2_rdm_codegen.py
```

`--check` regenerates both artifacts in a temporary directory and compares
their bytes. The semantic JSON is deliberately minified to preserve the bounded
support-LOC budget; it retains the complete manifest and is parsed semantically in
tests. Artifacts contain no timestamps or absolute paths and must be identical
under different `PYTHONHASHSEED` values.

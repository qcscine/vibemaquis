# Tests

- [`unit/`](unit/): C++ unit tests (Catch2), organized by subsystem.
- [`contract/`](contract/): checks of the public API, the build and install layout, the CLI and
  the documentation.
- [`runners/`](runners/): small programs that run complete calculations (C₂ CAS(4,4) to
  CAS(8,8), excited states, RDMs) and compare them with reference energies.
- [`python/`](python/): tests of the Python package and the PySCF interface, run against an
  installed wheel.
- [`oracle/`](oracle/): independent symbolic checks of the generated SU(2) tables (needs SymPy;
  `make check-oracles`).
- [`data/`](data/), [`reference/`](reference/), [`support/`](support/): test inputs, reference
  results and shared helpers.

Run the C++ tests with `ctest --preset default` after building; see the
[development guide](../docs/developer/development.md) for the other suites.

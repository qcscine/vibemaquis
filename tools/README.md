# Tools

- [`su2_local_oracle/`](su2_local_oracle/), [`su2_rdm_codegen/`](su2_rdm_codegen/),
  [`su2_canonical_codegen/`](su2_canonical_codegen/): derive the SU(2) coupling tables in
  `src/` symbolically with SymPy. Builds use the checked-in tables and do not need SymPy;
  `make check-tables` regenerates them and checks that nothing changed.
- [`dryrun/`](dryrun/README.md): predicts the memory a run needs without running it.

TARGET ?=
CLANG_TIDY ?=
# Developer builds treat compiler warnings as errors; user builds with the same presets do not.
STRICT := -DVM_WARNINGS_AS_ERRORS=ON
configure = cmake --preset $(1) $(STRICT)

.PHONY: focus check check-shared check-cas44 check-tables check-oracles coverage coverage-cuda lint tidy final-sanitize docs docs-watch

tidy:
	@test -f build/clang-tidy/compile_commands.json || cmake --preset clang-tidy $(STRICT)
	python3 scripts/run_clang_tidy.py build/clang-tidy --clang-tidy "$(CLANG_TIDY)"

focus:
	@test -n "$(TEST)" || { echo "usage: make focus TEST='<ctest regex>' [TARGET=<executable>]"; exit 2; }
	$(call configure,default)
	cmake --build --preset default $(if $(TARGET),--target $(TARGET))
	ctest -j --test-dir build/default -R '$(TEST)' --output-on-failure

check:
	$(call configure,default)
	cmake --build --preset default
	ctest -j --preset default

check-shared:
	$(call configure,shared)
	cmake --build --preset shared
	ctest -j --preset shared

check-cas44:
	$(call configure,default)
	$(call configure,shared)
	cmake --build --preset default --target vibemaquis_consumer
	cmake --build --preset shared --target vibemaquis_consumer
	ctest -j --test-dir build/default -R '^vibemaquis_cas44(_reordered)?$$' --output-on-failure
	ctest -j --test-dir build/shared -R '^vibemaquis_cas44(_reordered)?$$' --output-on-failure

coverage:
	cmake --preset coverage $(STRICT)
	cmake --build --preset coverage
	rm -rf build/coverage/profiles
	mkdir -p build/coverage/profiles
	LLVM_PROFILE_FILE='$(CURDIR)/build/coverage/profiles/%m_%p.profraw' ctest -j --preset coverage
	python3 scripts/report_coverage.py build/coverage

# The CUDA build's coverage with gcov (GCC, also nvcc's host compiler); the GPU tests run one at a
# time. Device code is not covered. Needs gcovr.
coverage-cuda:
	cmake --preset cuda-coverage $(STRICT)
	cmake --build --preset cuda-coverage
	find build/cuda-coverage -name '*.gcda' -delete
	ctest --preset cuda-coverage
	python3 scripts/report_coverage.py build/cuda-coverage

lint: tidy
	pre-commit run --all-files
	pre-commit run --all-files --hook-stage pre-push

# Prefer clang-17 where it is installed, falling back to clang.
SANITIZER_CC ?= $(shell command -v clang-17 2>/dev/null || echo clang)
SANITIZER_CXX ?= $(shell command -v clang++-17 2>/dev/null || echo clang++)

final-sanitize: export CC := $(SANITIZER_CC)
final-sanitize: export CXX := $(SANITIZER_CXX)
final-sanitize: export OMP_NUM_THREADS := 1
final-sanitize: export OPENBLAS_NUM_THREADS := 1
final-sanitize: export MKL_NUM_THREADS := 1
final-sanitize: export BLIS_NUM_THREADS := 1
final-sanitize: export VECLIB_MAXIMUM_THREADS := 1
final-sanitize: export NUMEXPR_NUM_THREADS := 1
final-sanitize: export ASAN_OPTIONS := halt_on_error=1:strict_string_checks=1
final-sanitize: export LSAN_OPTIONS := suppressions=$(CURDIR)/.lsan_suppressions.txt
final-sanitize: export UBSAN_OPTIONS := print_stacktrace=1:halt_on_error=1
final-sanitize:
	cmake --preset sanitize $(STRICT)
	cmake --build --preset sanitize
	ctest -j --preset sanitize

# The documentation build, with its pinned tools in docs/.venv (created on
# first use and refreshed when docs/requirements.txt changes).
DOCS_VENV := docs/.venv
$(DOCS_VENV)/installed: docs/requirements.txt
	python3 -m venv $(DOCS_VENV)
	$(DOCS_VENV)/bin/python -m pip install --quiet --upgrade pip
	$(DOCS_VENV)/bin/python -m pip install --quiet -r docs/requirements.txt
	touch $@

docs: $(DOCS_VENV)/installed
	$(DOCS_VENV)/bin/sphinx-build -W -b html docs build/docs

docs-watch: $(DOCS_VENV)/installed
	$(DOCS_VENV)/bin/sphinx-autobuild -a -b html --open-browser --ignore '*/.venv/*' docs build/docs

# Every generated SU(2) table regenerated in memory and byte-compared with the checkout, then the
# RDM tables' provenance digests (needs tools/su2_rdm_codegen/requirements.lock installed).
check-tables:
	for module in generate_manifest generate_projection generate_transitions \
	    generate_recoupling generate_conventions generate_local_operator_table \
	    generate_lowering_table; do python3 -m tools.su2_local_oracle.$$module --check || exit 1; done
	python3 -m tools.su2_rdm_codegen.generate --check
	python3 -m tools.su2_rdm_codegen.generate_orb_q_info --check
	python3 scripts/verify_su2_rdm_artifacts.py

# The slow SymPy oracle suite (needs pytest and sympy==1.14.0).
check-oracles:
	python3 -m pytest -q tests/oracle/test_su2_canonical_codegen.py \
	    tests/oracle/test_su2_local_oracle.py tests/oracle/test_su2_translation.py \
	    tests/oracle/test_su2_conventions.py tests/oracle/test_su2_terminal_map.py \
	    tests/oracle/test_su2_right_suffix_map.py tests/oracle/test_su2_orb_q_info_codegen.py \
	    tests/oracle/test_su2_rdm_codegen.py tests/oracle/test_su2_hamiltonian_tables.py

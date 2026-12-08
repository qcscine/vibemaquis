from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyscf
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/data/multi_root/fixtures.json"
MANIFEST = ROOT / "tests/reference/multi_root_pyscf_2_13_1.json"
GENERATOR = ROOT / "scripts/generate_multi_root_oracles.py"
EXACT_ORACLE = ROOT / "tests/python/exact_determinant_oracle.py"
# The manifest was generated with PySCF 2.13.1; other releases may change the oracle digits.
requires_pinned_pyscf = pytest.mark.skipif(
    pyscf.__version__ != "2.13.1", reason="oracle manifest is pinned to PySCF 2.13.1"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_generator():
    return _load_module("multi_root_oracles", GENERATOR)


def test_oracle_comparator_is_strict_outside_machine_roundoff() -> None:
    compare = _load_generator().assert_oracle_equal
    expected = {"metadata": "exact", "values": [1.0, 1]}
    compare({"metadata": "exact", "values": [1.0 + 8 * sys.float_info.epsilon, 1]}, expected)
    with pytest.raises(AssertionError, match=r"\$: mapping keys differ"):
        compare({"metadata": "exact"}, expected)
    with pytest.raises(AssertionError, match=r"\$\['metadata'\]: values differ"):
        compare({"metadata": "changed", "values": [1.0, 1]}, expected)
    with pytest.raises(AssertionError, match=r"\$\['values'\]\[0\]: floats differ"):
        compare({"metadata": "exact", "values": [1.0 + 32 * sys.float_info.epsilon, 1]}, expected)
    with pytest.raises(AssertionError, match="nonfinite float"):
        compare({"metadata": "exact", "values": [float("nan"), 1]}, expected)


def _comparison_manifest(energy_split: float = 0.0, singleton: bool = False) -> dict:
    roots = [
        {
            "root": 0,
            "energy": -1.0,
            "spin_square": 0.5,
            "multiplicity": math.sqrt(3.0),
            "one_rdm": [[0.4]],
            "two_rdm": [[[[0.3]]]],
            "rdm_energy_reconstruction": -1.0,
            "particle_number": 2,
        },
        {
            "root": 1,
            "energy": -1.0 + energy_split,
            "spin_square": 1.5,
            "multiplicity": math.sqrt(7.0),
            "one_rdm": [[0.6]],
            "two_rdm": [[[[0.7]]]],
            "rdm_energy_reconstruction": -1.0,
            "particle_number": 2,
        },
    ]
    clusters = (
        [
            {
                "roots": [0],
                "energies": [-1.0],
                "phase_fixed_ci": [1.0, 0.0],
                "one_rdm_sum": [[0.4]],
                "two_rdm_sum": [[[[0.3]]]],
            },
            {
                "roots": [1],
                "energies": [-1.0 + energy_split],
                "phase_fixed_ci": [0.0, 1.0],
                "one_rdm_sum": [[0.6]],
                "two_rdm_sum": [[[[0.7]]]],
            },
        ]
        if singleton
        else [
            {
                "roots": [0, 1],
                "energies": [-1.0, -1.0 + energy_split],
                "determinant_projector": [[1.0, 0.0], [0.0, 1.0]],
                "one_rdm_sum": [[1.0]],
                "two_rdm_sum": [[[[1.0]]]],
            }
        ]
    )
    oracle = {
        "energies": [-1.0, -1.0 + energy_split],
        "clusters": clusters,
        "verified_roots": roots,
    }
    return {
        "metadata": "exact",
        "fixtures": [{"name": "synthetic", "su2": copy.deepcopy(oracle)}],
    }


def _rotate_member_payload(manifest: dict) -> None:
    for backend in ("su2",):
        roots = manifest["fixtures"][0][backend]["verified_roots"]
        roots[0].update(spin_square=0.75, multiplicity=2.0, one_rdm=[[0.2]], two_rdm=[[[[0.1]]]])
        roots[1].update(
            spin_square=1.25,
            multiplicity=math.sqrt(6.0),
            one_rdm=[[0.8]],
            two_rdm=[[[[0.9]]]],
        )


def test_manifest_comparator_allows_only_machine_degenerate_member_rotations() -> None:
    compare = _load_generator().assert_manifest_equal
    expected = _comparison_manifest()
    rotated = copy.deepcopy(expected)
    _rotate_member_payload(rotated)
    compare(rotated, expected)

    mutations: list[dict] = []
    for path in ("determinant_projector", "one_rdm_sum", "two_rdm_sum"):
        changed = copy.deepcopy(rotated)
        payload = changed["fixtures"][0]["su2"]["clusters"][0][path]
        while isinstance(payload[0], list):
            payload = payload[0]
        payload[0] += 0.25
        mutations.append(changed)
    for key, value in (("energy", -0.5), ("particle_number", 3)):
        changed = copy.deepcopy(rotated)
        changed["fixtures"][0]["su2"]["verified_roots"][0][key] = value
        mutations.append(changed)
    changed = copy.deepcopy(rotated)
    changed["fixtures"][0]["su2"]["clusters"][0]["roots"] = [0, 2]
    mutations.append(changed)
    changed = copy.deepcopy(rotated)
    changed["metadata"] = "changed"
    mutations.append(changed)
    changed = copy.deepcopy(rotated)
    changed["fixtures"][0]["su2"]["verified_roots"][0]["one_rdm"] = []
    mutations.append(changed)
    changed = copy.deepcopy(rotated)
    changed["fixtures"][0]["su2"]["verified_roots"][0]["two_rdm"][0][0][0][0] = float("nan")
    mutations.append(changed)
    changed = copy.deepcopy(rotated)
    changed["fixtures"][0]["su2"]["verified_roots"][0]["multiplicity"] = 2.1
    mutations.append(changed)
    for changed in mutations:
        with pytest.raises(AssertionError):
            compare(changed, expected)

    for protected in (_comparison_manifest(singleton=True), _comparison_manifest(5.0e-6)):
        changed = copy.deepcopy(protected)
        _rotate_member_payload(changed)
        with pytest.raises(AssertionError):
            compare(changed, protected)


@requires_pinned_pyscf
def test_multi_root_oracle_manifest_matches_pyscf_2_13_1() -> None:
    checked = json.loads(MANIFEST.read_text())
    assert checked["fixture_sha256"] == hashlib.sha256(FIXTURES.read_bytes()).hexdigest()

    generator = _load_generator()
    generated = generator.generate_manifest(FIXTURES)
    generator.assert_manifest_equal(generated, checked)
    fixture_inputs = {
        fixture["name"]: fixture for fixture in json.loads(FIXTURES.read_text())["fixtures"]
    }
    exact_oracle = _load_module("exact_determinant_oracle", EXACT_ORACLE)
    fixtures = {entry["name"]: entry for entry in generated["fixtures"]}
    coherent_mixture_differences: list[float] = []
    assert {
        "c1_three_root",
        "d2h_nontrivial_pg",
        "c1_near_degenerate",
        "c1_exact_degenerate",
    } == set(fixtures)

    for fixture in fixtures.values():
        sector = fixture["sector"]
        expected_s = 0.5 * sector["twoS"]
        expected_s2 = expected_s * (expected_s + 1.0)
        fixture_input = fixture_inputs[fixture["name"]]
        for backend in ("su2",):
            oracle = fixture[backend]
            assert len(oracle["energies"]) == 3
            assert np.all(np.isfinite(oracle["energies"]))
            assert all(
                root["particle_number"] == sector["nelec"]
                and root["ms2"] == sector["ms2"]
                and root["wfnsym"] == sector["isym"]
                for root in oracle["verified_roots"]
            )
            for root in oracle["verified_roots"][:3]:
                rdm1 = np.asarray(root["one_rdm"], dtype=float)
                rdm2 = np.asarray(root["two_rdm"], dtype=float)
                norb = sector["norb"]
                nelec = sector["nelec"]
                assert rdm1.shape == (norb, norb)
                assert rdm2.shape == (norb, norb, norb, norb)
                assert np.max(np.abs(rdm1 - rdm1.T)) < 2.0e-12
                assert abs(float(np.trace(rdm1)) - nelec) < 2.0e-10
                assert abs(float(np.einsum("ppqq", rdm2)) - nelec * (nelec - 1)) < 2.0e-9
                assert abs(root["rdm_energy_reconstruction"] - root["energy"]) < 2.0e-10
            exact = exact_oracle.solve_exact(fixture_input, backend)
            exact_energies = exact.energies[:3]
            energy_error = float(
                np.max(np.abs(exact_energies - np.asarray(oracle["energies"], dtype=float)))
            )
            assert energy_error < 2.0e-10, (
                f"{fixture['name']}/{backend}/roots=0..2: energy error={energy_error:.3e}, "
                "tolerance=2e-10"
            )
            exact_clusters = exact_oracle.clusters_covering_roots(
                exact.energies, 3, float(fixture["cluster_tolerance"])
            )
            assert [cluster["roots"] for cluster in oracle["clusters"]] == exact_clusters, (
                f"{fixture['name']}/{backend}: cluster membership mismatch; "
                f"pyscf={[cluster['roots'] for cluster in oracle['clusters']]}, "
                f"exact={exact_clusters}, tolerance={fixture['cluster_tolerance']}"
            )
            probe = oracle["incoherent_coherent_probe"]
            assert probe["roots"] == [0, 1]
            coherent_mixture_differences.append(
                max(
                    probe["maximum_one_rdm_difference"],
                    probe["maximum_two_rdm_difference"],
                )
            )
            for cluster in oracle["clusters"]:
                members = cluster["roots"]
                rdm1_sum = np.asarray(cluster["one_rdm_sum"], dtype=float)
                rdm2_sum = np.asarray(cluster["two_rdm_sum"], dtype=float)
                assert abs(float(np.trace(rdm1_sum)) - len(members) * sector["nelec"]) < 2.0e-9
                assert (
                    abs(
                        float(np.einsum("ppqq", rdm2_sum))
                        - len(members) * sector["nelec"] * (sector["nelec"] - 1)
                    )
                    < 2.0e-8
                )
                if all(root < 3 for root in members):
                    individual_one_sum = np.sum(
                        [
                            np.asarray(oracle["verified_roots"][root]["one_rdm"], dtype=float)
                            for root in members
                        ],
                        axis=0,
                    )
                    individual_two_sum = np.sum(
                        [
                            np.asarray(oracle["verified_roots"][root]["two_rdm"], dtype=float)
                            for root in members
                        ],
                        axis=0,
                    )
                    assert np.max(np.abs(rdm1_sum - individual_one_sum)) < 2.0e-12
                    assert np.max(np.abs(rdm2_sum - individual_two_sum)) < 2.0e-12
                if "phase_fixed_ci" in cluster:
                    reference = np.asarray(cluster["phase_fixed_ci"], dtype=float)
                    agreement = abs(float(reference @ exact.vectors[:, members[0]]))
                    assert 1.0 - agreement < 2.0e-9, (
                        f"{fixture['name']}/{backend}/root={members[0]}: "
                        f"CI overlap={agreement:.12g}, tolerance=2e-9"
                    )
                else:
                    reference = np.asarray(cluster["determinant_projector"], dtype=float)
                    vectors = exact.vectors[:, members]
                    projector = vectors @ vectors.T
                    projector_error = float(np.max(np.abs(reference - projector)))
                    assert projector_error < 3.0e-9, (
                        f"{fixture['name']}/{backend}/cluster={members}: "
                        f"projector error={projector_error:.3e}, tolerance=3e-9"
                    )
        assert all(
            abs(root["spin_square"] - expected_s2) < 2.0e-8
            for root in fixture["su2"]["verified_roots"][:3]
        )

    assert max(coherent_mixture_differences) > 1.0e-6

    exact = fixtures["c1_exact_degenerate"]
    assert any(
        "determinant_projector" in cluster and len(cluster["roots"]) >= 2
        for cluster in exact["su2"]["clusters"]
    )
    near = fixtures["c1_near_degenerate"]
    assert any(len(cluster["roots"]) >= 2 for cluster in near["su2"]["clusters"])


@requires_pinned_pyscf
def test_installed_multi_root_python_surface_matches_pyscf_2_13_1(tmp_path: Path) -> None:
    import vibemaquis as vm

    public_validator = _load_module(
        "root_rdm_validation",
        ROOT / "scripts/run_root_rdm_validation.py",
    )
    fixture_document = json.loads(FIXTURES.read_text())
    manifest = {entry["name"]: entry for entry in json.loads(MANIFEST.read_text())["fixtures"]}
    assert "site-packages" in Path(vm.__file__).resolve().parts

    for fixture in fixture_document["fixtures"]:
        fcidump = tmp_path / f"{fixture['name']}.fcidump"
        public_validator._write_fcidump(fixture, fcidump)
        oracle = manifest[fixture["name"]]["su2"]
        nroots = int(fixture["root_count"])
        for method in ("sequential", "state_avg"):
            optimizer_weights = (
                "\nroots.weights=[" + ",".join(str(i) for i in range(1, nroots + 1)) + "]"
                if method == "state_avg"
                else ""
            )
            toml = tmp_path / f"{fixture['name']}-{method}.toml"
            toml.write_text(
                f'[input]\nfcidump="{fcidump.name}"\n'
                f"[system]\nspin_twice={int(fixture['twoS'])}\n"
                "[dmrg]\nbond_dims.max=[16]\nsweeps.max=16\n"
                "sweeps.energy_tol=1e-10\nbond_dims.discarded_weight_cutoff=0.0\ndavidson.max_iterations=96\n"
                "davidson.tol=1e-11\nexecution.cpu_threads=1\n"
                f'roots.count={nroots}\nroots.method="{method}"{optimizer_weights}\n'
                '[output]\nverbosity="quiet"\n'
            )
            opts = vm.DMRGOpts.from_toml(toml)
            result = vm.run(opts)
            assert result.status == vm.Status.CONVERGED and len(result.roots) == nroots
            assert (
                np.max(
                    np.abs(
                        np.asarray([root.energy for root in result.roots])
                        - np.asarray(oracle["energies"][:nroots])
                    )
                )
                < 2.0e-8
            )

            measured_one: list[np.ndarray] = []
            measured_two: list[np.ndarray] = []
            for root in range(nroots):
                one, two = vm.rdm12(result.roots[root].wf)
                measured_one.append(one)
                measured_two.append(two)
                expected = oracle["verified_roots"][root]
                containing = [cluster for cluster in oracle["clusters"] if root in cluster["roots"]]
                assert len(containing) == 1
                if len(containing[0]["roots"]) == 1:
                    assert np.max(np.abs(one - np.asarray(expected["one_rdm"]))) < 2.0e-8
                    assert np.max(np.abs(two - np.asarray(expected["two_rdm"]))) < 2.0e-8
                reconstructed = public_validator._reconstruct_energy(
                    fixture, one.ravel().tolist(), two.ravel().tolist()
                )
                assert abs(reconstructed - result.roots[root].energy) < 3.0e-8

            for cluster in oracle["clusters"]:
                members = [int(root) for root in cluster["roots"]]
                if all(root < nroots for root in members):
                    assert (
                        np.max(
                            np.abs(
                                np.sum([measured_one[root] for root in members], axis=0)
                                - np.asarray(cluster["one_rdm_sum"])
                            )
                        )
                        < 3.0e-8
                    )
                    assert (
                        np.max(
                            np.abs(
                                np.sum([measured_two[root] for root in members], axis=0)
                                - np.asarray(cluster["two_rdm_sum"])
                            )
                        )
                        < 3.0e-8
                    )

            equal_one, equal_two = vm.rdm12(result)
            default_weights = np.asarray(
                result.weights or tuple(1.0 for _ in range(nroots)), dtype=float
            )
            default_weights /= default_weights.sum()
            assert (
                np.max(
                    np.abs(
                        equal_one
                        - np.sum(np.asarray(measured_one) * default_weights[:, None, None], axis=0)
                    )
                )
                < 2.0e-12
            )
            assert (
                np.max(
                    np.abs(
                        equal_two
                        - np.sum(
                            np.asarray(measured_two) * default_weights[:, None, None, None, None],
                            axis=0,
                        )
                    )
                )
                < 2.0e-12
            )
            expected_equal_one = np.sum(
                np.asarray([root["one_rdm"] for root in oracle["verified_roots"][:nroots]])
                * default_weights[:, None, None],
                axis=0,
            )
            expected_equal_two = np.sum(
                np.asarray([root["two_rdm"] for root in oracle["verified_roots"][:nroots]])
                * default_weights[:, None, None, None, None],
                axis=0,
            )
            # Unequal weights label individual roots and are not invariant under a
            # legal rotation inside an exactly degenerate state-averaged cluster.
            # Those clusters are checked above by their RDM sums (subspace oracle).
            if method != "state_avg" or all(
                len(cluster["roots"]) == 1 for cluster in oracle["clusters"]
            ):
                assert np.max(np.abs(equal_one - expected_equal_one)) < 3.0e-8
                assert np.max(np.abs(equal_two - expected_equal_two)) < 3.0e-8

            weights = np.arange(1, nroots + 1, dtype=float)
            weighted_one, weighted_two = vm.rdm12(result, weights.tolist())
            normalized = weights / weights.sum()
            assert (
                np.max(
                    np.abs(
                        weighted_one
                        - np.sum(np.asarray(measured_one) * normalized[:, None, None], axis=0)
                    )
                )
                < 2.0e-12
            )
            assert (
                np.max(
                    np.abs(
                        weighted_two
                        - np.sum(
                            np.asarray(measured_two) * normalized[:, None, None, None, None], axis=0
                        )
                    )
                )
                < 2.0e-12
            )
            reconstructed = public_validator._reconstruct_energy(
                fixture, weighted_one.ravel().tolist(), weighted_two.ravel().tolist()
            )
            assert (
                abs(
                    reconstructed
                    - float(normalized @ np.asarray([root.energy for root in result.roots]))
                )
                < 3e-8
            )

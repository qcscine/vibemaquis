"""Exact G2 projection tests; no numerical backend is imported."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from sympy import I, Integer, Matrix, Rational, conjugate, simplify, sqrt, symbols

from tools.su2_canonical_codegen.project import (
    ComponentKey,
    FamilyKey,
    ProjectionEdge,
    adjoint_family_key,
    contract_sources,
    cut_basis,
    fusion_paths,
    project_scalar_path,
    project_tagged_term,
    projection_domain,
    reconstruct,
    side_family,
    state_vector,
    tagged_elementary_operators,
    tagged_term_semantic_key,
    validate_unique_tagged_terms,
)

_FIXTURE = Path(__file__).with_name("su2_canonical_tagged_terms.json")


def tagged_terms():
    payload = json.loads(_FIXTURE.read_text())
    return payload["nsites"], [
        {**term, "nsites": payload["nsites"], "case": case["name"]}
        for case in payload["cases"]
        for term in case["terms"]
    ]


class CanonicalProjectionTest(unittest.TestCase):
    def test_every_bounded_local_path_reconstructs_at_every_cut(self):
        # Ranks are the already-CAR-reduced local factors proven by G1. They
        # cover bare spinors, scalar/vector coincident-site composites, and all
        # placements of one scalar local reduction among two spinors.
        rank_words = (
            (0,),
            (0, 0),
            (1, 1),
            (2, 2),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (1, 1, 1, 1),
        )
        checked = 0
        fanout = 0
        for ranks in rank_words:
            for path in fusion_paths(ranks):
                if path[-1] != 0:
                    continue
                source = state_vector(ranks, path)
                for cut in range(len(ranks) + 1):
                    basis, _ = cut_basis(ranks, cut)
                    self.assertEqual(simplify(basis.T * basis), Matrix.eye(basis.cols))
                    edges = project_scalar_path(ranks, path, cut)
                    self.assertEqual(reconstruct(ranks, cut, edges), source)
                    self.assertTrue(all(edge.weight.free_symbols == set() for edge in edges))
                    fanout += len(edges) > 1
                    checked += 1
        self.assertGreater(checked, 30)
        self.assertGreater(fanout, 0)

    def test_four_leg_to_three_leg_fanout_has_frozen_exact_weights(self):
        ranks = (1, 1, 1, 1)
        singlet_first = project_scalar_path(ranks, (1, 0, 1, 0), 1)
        triplet_first = project_scalar_path(ranks, (1, 2, 1, 0), 1)
        self.assertEqual(
            tuple((edge.component.right_path, edge.weight) for edge in singlet_first),
            (((1, 0, 1), -Rational(1, 2)), ((1, 2, 1), sqrt(3) / 2)),
        )
        self.assertEqual(
            tuple((edge.component.right_path, edge.weight) for edge in triplet_first),
            (((1, 0, 1), sqrt(3) / 2), ((1, 2, 1), Rational(1, 2))),
        )

    def test_factored_and_contracted_source_representations_are_identical(self):
        ranks = (1, 1, 1, 1)
        paths = tuple(path for path in fusion_paths(ranks) if path[-1] == 0)
        self.assertEqual(len(paths), 2)
        edges = tuple(project_scalar_path(ranks, path, 1) for path in paths)
        sources = (Rational(7, 11), -Rational(5, 13))
        contracted = contract_sources(sources, edges)

        basis, keys = cut_basis(ranks, 1)
        values = Matrix([contracted.get(key, Integer(0)) for key in keys])
        actual = (basis * values).applyfunc(simplify)
        expected = sum(
            (
                source * state_vector(ranks, path)
                for source, path in zip(sources, paths, strict=True)
            ),
            Matrix.zeros(16, 1),
        ).applyfunc(simplify)
        self.assertEqual(actual, expected)

        # Synthetic complex coefficients prove contraction owns conjugation;
        # coefficient-free projection edges remain unchanged.
        complex_sources = (sources[0] + I, sources[1] - 2 * I)
        complex_contracted = contract_sources(complex_sources, edges)
        adjoint = contract_sources(tuple(conjugate(value) for value in complex_sources), edges)
        self.assertEqual(
            adjoint,
            {key: simplify(conjugate(value)) for key, value in complex_contracted.items()},
        )

    def test_family_domains_follow_support_rank_and_flux(self):
        self.assertEqual(side_family(1, 1, 1), "creation")
        self.assertEqual(side_family(1, -1, 1), "annihilation")
        self.assertEqual(side_family(2, 2, 0), "creation_pair0")
        self.assertEqual(side_family(2, 2, 2), "creation_pair1")
        self.assertEqual(side_family(2, 0, 0), "neutral_pair0")
        self.assertEqual(side_family(2, 0, 2), "neutral_pair1")
        self.assertEqual(side_family(3, 1, 1), "single_complement")
        self.assertEqual(side_family(3, -1, 1), "single_complement_adjoint")
        self.assertEqual(projection_domain(1, 1, 1, -1, 1), "one_body")
        self.assertEqual(projection_domain(1, 1, 3, -1, 1), "upsilon")
        self.assertEqual(projection_domain(2, 2, 2, -2, 0), "lambda")
        self.assertEqual(projection_domain(2, 2, 2, -2, 2), "lambda")
        self.assertEqual(projection_domain(2, 0, 2, 0, 0), "xi")
        self.assertEqual(projection_domain(2, 0, 2, 0, 2), "xi")

    def test_actual_final_tagged_terms_project_exactly_at_every_cut(self):
        nsites, terms = tagged_terms()
        domains = set()
        topologies = set()
        fanout = 0
        for term in terms:
            topologies.add(term["topology"])
            operators = tagged_elementary_operators(term)
            self.assertEqual(len(operators), sum(index >= 0 for index in term["source_indices"]))
            ranks = tuple(factor["rank"] for factor in term["factors"])
            path = tuple(spin[0] for spin in term["bond_path"][1:])
            for cut in range(nsites + 1):
                edges = project_tagged_term(term, cut)
                factor_cut = sum(factor["site"] < cut for factor in term["factors"])
                abstract = tuple(
                    ProjectionEdge(
                        ComponentKey(
                            edge.component.two_rank,
                            edge.component.left_path,
                            edge.component.right_path,
                        ),
                        edge.weight,
                    )
                    for edge in edges
                )
                self.assertEqual(
                    reconstruct(ranks, factor_cut, abstract), state_vector(ranks, path)
                )
                self.assertTrue(all(edge.weight.free_symbols == set() for edge in edges))
                self.assertTrue(
                    all(
                        edge.component.left_family.coefficient_bearing
                        + edge.component.right_family.coefficient_bearing
                        == 1
                        for edge in edges
                    )
                )
                for edge in edges:
                    coefficient_family = (
                        edge.component.left_family
                        if edge.component.left_family.coefficient_bearing
                        else edge.component.right_family
                    )
                    self.assertIn(
                        coefficient_family.family,
                        {
                            "scalar_complement": {"scalar_complement"},
                            "one_body": {"creation"},
                            "lambda": {"creation_pair_complement"},
                            "xi": {"neutral_pair_complement"},
                            "upsilon": {"single_complement", "single_complement_adjoint"},
                        }[edge.component.domain],
                    )
                domains.update(edge.component.domain for edge in edges)
                fanout += len(edges) > 1
        self.assertEqual(
            topologies,
            {
                "core",
                "one_body_diagonal",
                "one_body_hopping",
                "two_body_iiii",
                "two_body_three_same",
                "two_body_density",
                "two_body_pair_hopping",
                "two_body_exchange",
                "two_body_three_index_pair",
                "two_body_three_index_mixed",
                "two_body_four_distinct",
            },
        )
        self.assertEqual(domains, {"scalar_complement", "lambda", "xi", "upsilon", "one_body"})
        self.assertGreater(fanout, 0)

    def test_actual_factored_and_contracted_lambda_xi_upsilon_agree(self):
        _, terms = tagged_terms()
        unique = []
        seen = set()
        for term in terms:
            key = tagged_term_semantic_key(term)
            if key not in seen:
                seen.add(key)
                unique.append(term)
        validate_unique_tagged_terms(unique)
        sources = symbols(f"c0:{len(unique)}")
        for cut in range(unique[0]["nsites"] + 1):
            edge_sets = tuple(project_tagged_term(term, cut) for term in unique)
            contracted = contract_sources(sources, edge_sets)
            expected = {}
            for source, edges in zip(sources, edge_sets, strict=True):
                for edge in edges:
                    expected[edge.component] = simplify(
                        expected.get(edge.component, Integer(0)) + source * edge.weight
                    )
            self.assertEqual(contracted, {key: value for key, value in sorted(expected.items())})
            self.assertTrue(
                all(
                    not edge.weight.free_symbols.intersection(sources)
                    for edges in edge_sets
                    for edge in edges
                )
            )

    def test_all_eight_eri_permutations_have_one_identical_projection(self):
        payload = json.loads(_FIXTURE.read_text())
        cases = [case for case in payload["cases"] if "four_distinct_perm" in case["name"]]
        self.assertEqual(len(cases), 8)
        projections = []
        for case in cases:
            terms = [{**term, "nsites": payload["nsites"]} for term in case["terms"]]
            validate_unique_tagged_terms(terms)
            projections.append(
                tuple(
                    (tagged_term_semantic_key(term), tuple(project_tagged_term(term, cut)))
                    for term in terms
                    for cut in range(payload["nsites"] + 1)
                )
            )
        self.assertTrue(all(projection == projections[0] for projection in projections[1:]))
        with self.assertRaisesRegex(ValueError, "final aggregated"):
            validate_unique_tagged_terms(
                [{**term, "nsites": payload["nsites"]} for case in cases for term in case["terms"]]
            )

    def test_generated_external_adjoint_keys_are_involutive(self):
        keys = (
            FamilyKey("creation", 1, -1, (3,)),
            FamilyKey("creation", 1, -1, (3,), True),
            FamilyKey("creation_pair", 0, -1, (1, 2)),
            FamilyKey("creation_pair", 2, -1, (1, 2)),
            FamilyKey("neutral_pair", 0, -1, (1, 2)),
            FamilyKey("neutral_pair", 2, -1, (1, 2)),
            FamilyKey("creation_pair_complement", 0, -1, (1, 2)),
            FamilyKey("neutral_pair_complement", 2, -1, (1, 2)),
            FamilyKey("single_complement", 1, 0, (3,)),
            FamilyKey("single_complement", 1, 2, (3,)),
            FamilyKey("single_complement_adjoint", 1, 0, (3,)),
            FamilyKey("scalar_complement", 0, -1, ()),
        )
        value = Rational(5, 7) + 3 * I
        for key in keys:
            first = adjoint_family_key(key)
            second = adjoint_family_key(first.key)
            self.assertEqual(second.key, key)
            self.assertEqual(first.phase * second.phase, -1 if key.two_rank == 1 else 1)
            transformed = first.phase * conjugate(value)
            self.assertEqual(
                second.phase * conjugate(transformed), (-1 if key.two_rank == 1 else 1) * value
            )
        b = adjoint_family_key(FamilyKey("neutral_pair", 2, -1, (1, 3)))
        self.assertEqual(b.key.orbitals, (3, 1))
        self.assertEqual(b.phase, -1)
        d = adjoint_family_key(FamilyKey("neutral_pair_complement", 2, -1, (1, 3)))
        self.assertEqual(d.key.orbitals, (1, 3))
        self.assertTrue(d.swap_internal_pair)
        self.assertEqual(
            adjoint_family_key(FamilyKey("single_complement", 1, 2, (3,))).key.family,
            "single_complement_adjoint",
        )

    def test_projection_is_deterministic_and_rejects_invalid_paths(self):
        ranks = (1, 1, 1, 1)
        path = (1, 0, 1, 0)
        self.assertEqual(project_scalar_path(ranks, path, 1), project_scalar_path(ranks, path, 1))
        with self.assertRaisesRegex(ValueError, "wrong root"):
            project_scalar_path((1,), (1,), 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            project_scalar_path((1, 1), (1, 0), 3)
        with self.assertRaisesRegex(ValueError, "no canonical family"):
            side_family(3, 3, 1)
        with self.assertRaisesRegex(ValueError, "zero total particle flux"):
            projection_domain(1, 1, 3, 1, 1)


if __name__ == "__main__":
    unittest.main()

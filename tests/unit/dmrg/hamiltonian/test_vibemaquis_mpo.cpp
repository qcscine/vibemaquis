#include "catch2/catch_message.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "generic_mpo_oracle.hpp"
#include "mpo.hpp"

#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "vibemaquis_dense_test_utils.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace api = vibemaquis;
namespace dense = vibemaquis_test;

namespace {

void require_same_mpo(const api::TaggedMpo& lhs, const api::TaggedMpo& rhs) {
    REQUIRE(lhs.nsites == rhs.nsites);
    REQUIRE(lhs.tensors.size() == rhs.tensors.size());
    for (std::size_t site = 0; site < lhs.tensors.size(); ++site) {
        const auto& a = lhs.tensors[site];
        const auto& b = rhs.tensors[site];
        REQUIRE(a.left_spins == b.left_spins);
        REQUIRE(a.right_spins == b.right_spins);
        REQUIRE(a.entries.size() == b.entries.size());
        for (std::size_t p = 0; p < a.entries.size(); ++p) {
            CHECK(a.entries[p].left == b.entries[p].left);
            CHECK(a.entries[p].right == b.entries[p].right);
            CHECK(a.entries[p].kind == b.entries[p].kind);
            CHECK(a.entries[p].coefficient == b.entries[p].coefficient);
        }
    }
}

std::size_t nsemantic_strings(std::size_t nsites, std::span<const api::TaggedTerm> terms) {
    std::set<std::vector<int>> strings;
    for (const auto& term : terms) {
        std::vector<int> key(nsites, static_cast<int>(api::LocalOperatorKind::identity));
        for (std::size_t site = 0U; site < nsites; ++site)
            key[site] = static_cast<int>(api::factor_at(term, site).kind);
        strings.insert(std::move(key));
    }
    return strings.size();
}

void require_independent_action(std::span<const vibemaquis::PG> irreps,
                                std::span<const api::IntegralRecord> records) {
    const auto terms = api::lower_integrals(irreps.size(), irreps, records);
    const auto expected = dense::dense_second_quantized(irreps.size(), records);
    const auto term_action = dense::dense_tagged_terms(irreps, terms);
    const auto mpo_action = dense::dense_mpo(irreps, api::build_mpo(irreps.size(), terms));
    CAPTURE(irreps.size(), records.size(), terms.size());
    REQUIRE(dense::max_difference(term_action, expected) <= 1.0e-12);
    REQUIRE(dense::max_difference(mpo_action, expected) <= 1.0e-12);
}

std::vector<vibemaquis::PG> permute_irreps(std::span<const vibemaquis::PG> irreps,
                                           std::span<const std::size_t> new_site_for_old) {
    std::vector<vibemaquis::PG> result(irreps.size());
    for (std::size_t old_site = 0; old_site < irreps.size(); ++old_site)
        result[new_site_for_old[old_site]] = irreps[old_site];
    return result;
}

std::vector<api::IntegralRecord> permute_integrals(std::span<const api::IntegralRecord> records,
                                                   std::span<const std::size_t> new_site_for_old) {
    std::vector<api::IntegralRecord> result(records.begin(), records.end());
    for (auto& record : result) {
        for (auto& index : record.indices) {
            if (index >= 0)
                index = static_cast<int>(new_site_for_old[static_cast<std::size_t>(index)]);
        }
    }
    return result;
}

} // namespace

TEST_CASE("vibemaquis sparse tagged MPO preserves every source topology action",
          "[vibemaquis][mpo][topology]") {
    const std::vector<vibemaquis::PG> irreps(4, vibemaquis::PG{0});
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                for (int l = 0; l < 4; ++l) {
                    const double value = ((i + j + k + l) & 1 ? -0.271 : 0.193);
                    const std::vector<api::IntegralRecord> records{{{i, j, k, l}, value}};
                    const auto terms = api::lower_integrals(4, irreps, records);
                    const auto mpo = api::build_mpo(4, terms);
                    CAPTURE(i, j, k, l, terms.size());
                    REQUIRE(mpo.tensors.size() == 4U);
                    REQUIRE(mpo.tensors.front().left_dimension() == 1U);
                    REQUIRE(mpo.tensors.back().right_dimension() == 1U);
                    REQUIRE(dense::max_difference(dense::dense_mpo(irreps, mpo),
                                                  dense::dense_tagged_terms(irreps, terms)) <=
                            1.0e-12);
                }
            }
        }
    }
}

TEST_CASE("vibemaquis automaton deterministically merges common prefixes and suffixes",
          "[vibemaquis][mpo][automaton]") {
    const std::vector<vibemaquis::PG> irreps(6, vibemaquis::PG{0});
    const std::vector<api::IntegralRecord> records{{{5, 0, -1, -1}, 0.31}, {{5, 1, -1, -1}, -0.27},
                                                   {{4, 0, -1, -1}, 0.19}, {{4, 1, -1, -1}, 0.43},
                                                   {{5, 4, 1, 0}, -0.17},  {{5, 3, 2, 0}, 0.29}};
    const auto terms = api::lower_integrals(6, irreps, records);
    const auto first = api::build_mpo(6, terms);
    const auto second = api::build_mpo(6, terms);
    require_same_mpo(first, second);

    const std::size_t strings = nsemantic_strings(6, terms);
    REQUIRE(strings > 2U);
    REQUIRE(first.tensors[0].right_dimension() < strings);
    REQUIRE(first.tensors[4].left_dimension() < strings);
    for (const auto& tensor : first.tensors) {
        REQUIRE(std::is_sorted(tensor.entries.begin(), tensor.entries.end(),
                               [](const auto& a, const auto& b) {
                                   return std::tuple{a.left, a.right, static_cast<int>(a.kind)} <
                                          std::tuple{b.left, b.right, static_cast<int>(b.kind)};
                               }));
        for (const auto& edge : tensor.entries) {
            REQUIRE(edge.left < tensor.left_dimension());
            REQUIRE(edge.right < tensor.right_dimension());
            const auto intrinsic = api::LocalAlgebra(vibemaquis::PG{0})[edge.kind].spin;
            REQUIRE(api::couple(tensor.left_spins[edge.left], intrinsic) ==
                    tensor.right_spins[edge.right]);
        }
    }
}

TEST_CASE("vibemaquis random Hermitian sums match independent Fock action",
          "[vibemaquis][mpo][random][hermitian]") {
    std::mt19937 generator(59635575U);
    std::uniform_real_distribution<double> coefficient(-0.9, 0.9);
    std::uniform_int_distribution<int> site(0, 3);
    const std::vector<vibemaquis::PG> irreps(4, vibemaquis::PG{0});

    for (int sample = 0; sample < 12; ++sample) {
        std::vector<api::IntegralRecord> records;
        records.push_back({{-1, -1, -1, -1}, coefficient(generator)});
        for (int row = 0; row < 5; ++row)
            records.push_back({{site(generator), site(generator), -1, -1}, coefficient(generator)});
        for (int row = 0; row < 8; ++row)
            records.push_back({{site(generator), site(generator), site(generator), site(generator)},
                               coefficient(generator)});

        const auto terms = api::lower_integrals(4, irreps, records);
        const auto mpo = api::build_mpo(4, terms);
        const auto semantic = dense::dense_tagged_terms(irreps, terms);
        const auto mpo_action = dense::dense_mpo(irreps, mpo);
        const auto independent = dense::dense_second_quantized(4, records);
        CAPTURE(sample, records.size(), terms.size());
        REQUIRE(dense::max_difference(semantic, independent) <= 1.0e-12);
        REQUIRE(dense::max_difference(mpo_action, semantic) <= 1.0e-12);
        REQUIRE(dense::hermiticity_error(semantic) <= 1.0e-12);
        REQUIRE(dense::hermiticity_error(mpo_action) <= 1.0e-12);
    }
}

TEST_CASE("vibemaquis MPO filters forbidden nontrivial point-group channels",
          "[vibemaquis][mpo][point-group][invalid]") {
    const std::vector<vibemaquis::PG> irreps{vibemaquis::PG{1}, vibemaquis::PG{2},
                                             vibemaquis::PG{1}, vibemaquis::PG{2}};
    const std::vector<api::IntegralRecord> records{{{2, 0, -1, -1}, -0.37}, {{3, 1, -1, -1}, 0.22},
                                                   {{3, 2, 1, 0}, 0.41},    {{2, 0, 2, 0}, -0.18},
                                                   {{0, 1, -1, -1}, 9.0},   {{0, 0, 0, 1}, -7.0}};
    const auto terms = api::lower_integrals(4, irreps, records);
    const auto action = dense::dense_mpo(irreps, api::build_mpo(4, terms));

    // The independent Hamiltonian receives only symmetry-allowed rows; the two
    // deliberately invalid channels above must contribute exactly zero.
    const std::vector<api::IntegralRecord> allowed(records.begin(), records.begin() + 4);
    const auto expected = dense::dense_second_quantized(4, allowed);
    REQUIRE(dense::max_difference(action, expected) <= 1.0e-12);
    REQUIRE(dense::hermiticity_error(action) <= 1.0e-12);
}

TEST_CASE("vibemaquis co-permuted D2h layouts match independent Fock action",
          "[vibemaquis][mpo][terms][point-group][permutation]") {
    struct PropertyCase {
        std::array<vibemaquis::PG, 4> irreps;
        std::array<std::size_t, 4> new_site_for_old;
        std::vector<api::IntegralRecord> records;
    };
    const std::array<PropertyCase, 2> cases{{
        {{{vibemaquis::PG{0}, vibemaquis::PG{1}, vibemaquis::PG{2}, vibemaquis::PG{3}}},
         {{2, 0, 3, 1}},
         {{{{-1, -1, -1, -1}}, 0.13},
          {{{0, 0, -1, -1}}, -0.29},
          {{{3, 2, 1, 0}}, 0.37},
          {{{2, 1, 2, 1}}, -0.23}}},
        {{{vibemaquis::PG{4}, vibemaquis::PG{5}, vibemaquis::PG{6}, vibemaquis::PG{7}}},
         {{1, 3, 0, 2}},
         {{{{-1, -1, -1, -1}}, -0.17},
          {{{3, 3, -1, -1}}, 0.31},
          {{{3, 2, 1, 0}}, -0.41},
          {{{3, 0, 3, 0}}, 0.19}}},
    }};

    std::array<bool, 8> seen_irrep{};
    bool seen_positive = false;
    bool seen_negative = false;
    for (const auto& property : cases) {
        for (const auto irrep : property.irreps)
            seen_irrep[static_cast<std::size_t>(irrep.irrep)] = true;
        for (const auto& record : property.records) {
            seen_positive = seen_positive || record.coefficient > 0.0;
            seen_negative = seen_negative || record.coefficient < 0.0;
        }

        require_independent_action(property.irreps, property.records);
        const auto permuted_irreps = permute_irreps(property.irreps, property.new_site_for_old);
        const auto permuted_records =
            permute_integrals(property.records, property.new_site_for_old);
        REQUIRE(permuted_irreps !=
                std::vector<vibemaquis::PG>(property.irreps.begin(), property.irreps.end()));
        require_independent_action(permuted_irreps, permuted_records);
    }
    REQUIRE(std::all_of(seen_irrep.begin(), seen_irrep.end(), [](bool seen) { return seen; }));
    REQUIRE(seen_positive);
    REQUIRE(seen_negative);
}

TEST_CASE("vibemaquis independent action covers small and odd lattice splits",
          "[vibemaquis][mpo][terms][size][parity]") {
    const std::array<vibemaquis::PG, 1> one_site{vibemaquis::PG{6}};
    const std::vector<api::IntegralRecord> one_site_records{
        {{-1, -1, -1, -1}, 0.11},
        {{0, 0, -1, -1}, -0.27},
        {{0, 0, 0, 0}, 0.39},
    };
    require_independent_action(one_site, one_site_records);

    const std::array<vibemaquis::PG, 2> two_sites{vibemaquis::PG{3}, vibemaquis::PG{3}};
    const std::vector<api::IntegralRecord> two_site_records{
        {{1, 0, -1, -1}, 0.43},
        {{1, 0, 1, 0}, -0.21},
    };
    require_independent_action(two_sites, two_site_records);

    const std::array<vibemaquis::PG, 3> three_sites{vibemaquis::PG{1}, vibemaquis::PG{6},
                                                    vibemaquis::PG{1}};
    const std::vector<api::IntegralRecord> three_site_records{
        {{2, 0, -1, -1}, -0.35},
        {{2, 1, 1, 0}, 0.26},
    };
    require_independent_action(three_sites, three_site_records);

    // Endpoint hopping forces Jordan-Wigner parity across all three interior
    // sites; the four-index rows also cross the unmatched center of an odd split.
    const std::array<vibemaquis::PG, 5> five_sites{vibemaquis::PG{7}, vibemaquis::PG{2},
                                                   vibemaquis::PG{4}, vibemaquis::PG{2},
                                                   vibemaquis::PG{7}};
    const std::vector<api::IntegralRecord> five_site_records{
        {{4, 0, -1, -1}, 0.47},
        {{4, 3, 1, 0}, -0.33},
        {{4, 2, 2, 0}, 0.18},
    };
    require_independent_action(five_sites, five_site_records);
}

TEST_CASE("vibemaquis explicit Jordan-Wigner carrier is applied exactly once",
          "[vibemaquis][mpo][jw][mutation]") {
    const std::vector<vibemaquis::PG> irreps(5, vibemaquis::PG{0});
    const std::vector<api::IntegralRecord> records{{{4, 0, -1, -1}, 0.47}};
    const auto terms = api::lower_integrals(5, irreps, records);
    const auto expected = dense::dense_second_quantized(5, records);
    REQUIRE(dense::max_difference(dense::dense_mpo(irreps, api::build_mpo(5, terms)), expected) <=
            1.0e-12);

    auto missing_parity = api::build_mpo(5, terms);
    std::size_t changed = 0;
    for (auto& tensor : missing_parity.tensors)
        for (auto& entry : tensor.entries)
            if (entry.kind == api::LocalOperatorKind::fill) {
                entry.kind = api::LocalOperatorKind::identity;
                ++changed;
            }
    REQUIRE(changed > 0U);
    REQUIRE(dense::max_difference(dense::dense_mpo(irreps, missing_parity), expected) > 1.0e-6);

    // A plausible endpoint bug toggles the filled/unfilled form at both ends.
    // Toggling both preserves a scalar full string while changing its parity
    // orientation, so this mutation reaches dense action rather than merely
    // exercising malformed rank metadata.
    auto wrong_endpoints = terms;
    changed = 0;
    for (auto& value : wrong_endpoints) {
        for (auto& factor : value.factors) {
            if (factor.explicit_carrier)
                continue;
            switch (factor.kind) {
            case api::LocalOperatorKind::create_fill:
                factor.kind = api::LocalOperatorKind::create;
                ++changed;
                break;
            case api::LocalOperatorKind::create:
                factor.kind = api::LocalOperatorKind::create_fill;
                ++changed;
                break;
            case api::LocalOperatorKind::destroy_fill:
                factor.kind = api::LocalOperatorKind::destroy;
                ++changed;
                break;
            case api::LocalOperatorKind::destroy:
                factor.kind = api::LocalOperatorKind::destroy_fill;
                ++changed;
                break;
            default:
                break;
            }
        }
        api::SpinDescriptor running{};
        for (std::size_t p = 0; p < value.factor_count; ++p) {
            running = api::couple(running,
                                  api::shared_local_algebra(api::PG{})[value.factors[p].kind].spin);
            value.bond_spins[p + 1U] = running;
        }
    }
    REQUIRE(changed > 0U);
    REQUIRE(dense::max_difference(dense::dense_mpo(irreps, api::build_mpo(5, wrong_endpoints)),
                                  expected) > 1.0e-6);
}

TEST_CASE("vibemaquis MPO rejects incompatible rank metadata", "[vibemaquis][mpo][invalid]") {
    const std::vector<vibemaquis::PG> irreps(2, vibemaquis::PG{0});
    auto terms = api::lower_one_body(2, irreps, 1, 0, 0.2);
    terms.front().bond_spins[1].two_rank = 7;
    REQUIRE_THROWS_AS(api::build_mpo(2, terms), std::invalid_argument);
    REQUIRE(api::build_mpo(2, {}).tensors.size() == 2U);
}

TEST_CASE("vibemaquis MPO validates semantic tagged terms", "[vibemaquis][mpo][invalid]") {
    using K = api::LocalOperatorKind;

    SECTION("empty lattice") {
        REQUIRE_THROWS_AS(api::build_mpo(0, {}), std::invalid_argument);
    }

    SECTION("non-scalar one-site string") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        term.factors = {{{0, K::create, false}}};
        term.factor_count = 1U;
        REQUIRE_THROWS_AS(api::build_mpo(1, std::span<const api::TaggedTerm>(&term, 1)),
                          std::invalid_argument);
    }

    SECTION("factor site out of range") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        term.factors = {{{2, K::count, false}}};
        term.factor_count = 1U;
        REQUIRE_THROWS_AS(api::build_mpo(2, std::span<const api::TaggedTerm>(&term, 1)),
                          std::out_of_range);
    }

    SECTION("duplicate factor sites") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        term.factors = {{{0, K::count, false}, {0, K::count, false}}};
        term.factor_count = 2U;
        REQUIRE_THROWS_AS(api::build_mpo(2, std::span<const api::TaggedTerm>(&term, 1)),
                          std::invalid_argument);
    }

    SECTION("decreasing factor sites") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        term.factors = {{{1, K::count, false}, {0, K::count, false}}};
        term.factor_count = 2U;
        REQUIRE_THROWS_AS(api::build_mpo(2, std::span<const api::TaggedTerm>(&term, 1)),
                          std::invalid_argument);
    }

    SECTION("nonzero term without factors") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        REQUIRE_THROWS_AS(api::build_mpo(1, std::span<const api::TaggedTerm>(&term, 1)),
                          std::invalid_argument);
    }

    SECTION("support exceeds inline capacity") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        term.factor_count = 5U;
        REQUIRE_THROWS_AS(api::build_mpo(1, std::span<const api::TaggedTerm>(&term, 1)),
                          std::out_of_range);
    }

    SECTION("non-scalar left boundary spin") {
        api::TaggedTerm term;
        term.coefficient = 1.0;
        term.factors = {{{0, K::count, false}}};
        term.factor_count = 1U;
        term.bond_spins = {{{1, 0}, {1, 0}}};
        REQUIRE_THROWS_AS(api::build_mpo(1, std::span<const api::TaggedTerm>(&term, 1)),
                          std::invalid_argument);
    }

    SECTION("malformed zero-coefficient term is ignored") {
        api::TaggedTerm term;
        term.factors = {{{2, K::create, false}, {0, K::destroy, false}}};
        term.factor_count = 2U;
        term.bond_spins = {{{1, 0}}};
        const auto zero = api::build_mpo(2, std::span<const api::TaggedTerm>(&term, 1));
        const api::SpinDescriptor scalar{0, 0};

        REQUIRE(zero.nsites == 2U);
        REQUIRE(zero.tensors.size() == 2U);
        for (const auto& tensor : zero.tensors) {
            REQUIRE(tensor.left_dimension() == 1U);
            REQUIRE(tensor.right_dimension() == 1U);
            REQUIRE(tensor.left_spins.front() == scalar);
            REQUIRE(tensor.right_spins.front() == scalar);
            REQUIRE(tensor.entries.empty());
        }
    }
}

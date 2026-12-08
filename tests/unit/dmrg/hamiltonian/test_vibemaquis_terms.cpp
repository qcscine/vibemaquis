#include "catch2/catch_message.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/hamiltonian/model.hpp"

#include "dmrg/symmetry/point_group.hpp"
#include "execution/task_executor.hpp"
#include "io/fcidump.hpp"
#include "linalg/dense_matrix.hpp"
#include "vibemaquis_dense_test_utils.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace api = vibemaquis;
namespace dense = vibemaquis_test;
namespace {

api::FcidumpData empty_fcidump(std::size_t nsites) {
    api::FcidumpData data;
    data.norb = nsites;
    data.one_body = api::DenseMatrix<double>(nsites, nsites);
    data.two_body.norb = nsites;
    data.two_body.data.assign(nsites * nsites * nsites * nsites, 0.0);
    return data;
}

} // namespace

TEST_CASE("vibemaquis source-backed core and one-body lowering is dense exact",
          "[vibemaquis][terms][one-body]") {
    const std::vector<vibemaquis::PG> irreps(4, vibemaquis::PG{0});
    const std::vector<api::IntegralRecord> core{{{-1, -1, -1, -1}, -0.317}};
    const auto core_terms = api::lower_integrals(4, irreps, core);
    REQUIRE(core_terms.size() == 1U);
    REQUIRE(core_terms.front().topology == api::IntegralTopology::core);
    REQUIRE(dense::max_difference(dense::dense_tagged_terms(irreps, core_terms),
                                  dense::dense_second_quantized(4, core)) <= 1.0e-12);

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const double value = ((i + 2 * j) & 1 ? -1.0 : 1.0) * (0.11 + 0.07 * i + 0.03 * j);
            const std::vector<api::IntegralRecord> records{{{i, j, -1, -1}, value}};
            const auto terms = api::lower_integrals(4, irreps, records);
            CAPTURE(i, j, value, terms.size());
            REQUIRE_FALSE(terms.empty());
            for (const auto& term : terms) {
                REQUIRE(term.bond_spins.front().two_rank == 0);
                REQUIRE(term.bond_spins[term.factor_count].two_rank == 0);
            }
            REQUIRE(dense::max_difference(dense::dense_tagged_terms(irreps, terms),
                                          dense::dense_second_quantized(4, records)) <= 1.0e-12);
        }
    }
}

TEST_CASE("vibemaquis every repeated and distinct two-electron source ordering is dense exact",
          "[vibemaquis][terms][two-body][topology]") {
    const std::vector<vibemaquis::PG> irreps(4, vibemaquis::PG{0});
    std::set<api::IntegralTopology> seen;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) {
                for (int l = 0; l < 4; ++l) {
                    const double value = ((i + 3 * j + 5 * k + 7 * l) & 1 ? -1.0 : 1.0) *
                                         (0.09 + 0.013 * i + 0.017 * j + 0.019 * k + 0.023 * l);
                    const std::vector<api::IntegralRecord> records{{{i, j, k, l}, value}};
                    const auto terms = api::lower_integrals(4, irreps, records);
                    CAPTURE(i, j, k, l, value, terms.size());
                    REQUIRE_FALSE(terms.empty());
                    for (const auto& term : terms) {
                        seen.insert(term.topology);
                        REQUIRE(term.bond_spins.front().two_rank == 0);
                        REQUIRE(term.bond_spins[term.factor_count].two_rank == 0);
                        for (std::size_t p = 1; p < term.active_factors().size(); ++p)
                            REQUIRE(term.factors[p].site > term.factors[p - 1].site);
                    }
                    const auto actual = dense::dense_tagged_terms(irreps, terms);
                    const auto expected = dense::dense_second_quantized(4, records);
                    REQUIRE(dense::max_difference(actual, expected) <= 1.0e-12);
                }
            }
        }
    }
    REQUIRE(seen.contains(api::IntegralTopology::two_body_iiii));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_three_same));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_density));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_pair_hopping));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_exchange));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_three_index_pair));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_three_index_mixed));
    REQUIRE(seen.contains(api::IntegralTopology::two_body_four_distinct));
}

TEST_CASE("vibemaquis host lowering rejects model and storage semantic gaps",
          "[vibemaquis][terms][host-contract]") {
    const std::vector<api::PG> irreps(2U, api::PG{0});
    const std::vector<api::IntegralRecord> no_records;
    const auto no_terms = api::lower_integrals(2U, irreps, no_records);
    REQUIRE(no_terms.empty());

    const std::vector<api::PG> no_irreps;
    REQUIRE_THROWS_AS(api::lower_core(0U, no_irreps, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(api::lower_core(2U, std::span(irreps).first(1U), 0.0), std::invalid_argument);

    auto bad_one_body = empty_fcidump(2U);
    bad_one_body.one_body = api::DenseMatrix<double>(1U, 2U);
    REQUIRE_THROWS_AS(api::lower_integrals(bad_one_body, irreps), std::invalid_argument);

    auto bad_two_body = empty_fcidump(2U);
    bad_two_body.two_body.data.pop_back();
    REQUIRE_THROWS_AS(api::lower_integrals(bad_two_body, irreps), std::invalid_argument);
}

TEST_CASE("vibemaquis point-group and invalid or zero channels fail closed",
          "[vibemaquis][terms][point-group][invalid]") {
    const std::vector<vibemaquis::PG> irreps{vibemaquis::PG{0}, vibemaquis::PG{1},
                                             vibemaquis::PG{2}, vibemaquis::PG{3}};
    REQUIRE(api::lower_one_body(4, irreps, 0, 1, 0.7).empty());
    REQUIRE(api::lower_two_body(4, irreps, 0, 0, 0, 1, -0.4).empty());
    REQUIRE(api::lower_one_body(4, irreps, 2, 2, -0.25).size() == 1U);
    REQUIRE_FALSE(api::lower_two_body(4, irreps, 0, 1, 2, 3, 0.31).empty());
    REQUIRE(api::lower_core(4, irreps, 0.0).empty());
    REQUIRE(api::lower_two_body(4, irreps, 0, 1, 2, 3, 0.0).empty());
    REQUIRE_THROWS_AS(api::lower_one_body(4, irreps, -1, 2, 1.0), std::out_of_range);
    REQUIRE_THROWS_AS(api::lower_two_body(4, irreps, 0, 1, 2, 4, 1.0), std::out_of_range);
    const std::vector<api::IntegralRecord> malformed{{{0, 1, -1, 2}, 1.0}};
    REQUIRE_THROWS_AS(api::lower_integrals(4, irreps, malformed), std::invalid_argument);
}

TEST_CASE("lowering drops cancellation residue but preserves a tiny genuine coefficient",
          "[vibemaquis][terms][lowering]") {
    const std::vector<api::PG> irreps(3U, api::PG{0});
    // Density and exchange contribute 0.1 + 0.2 - 0.6/2 to the same count-count key.
    const std::vector<api::IntegralRecord> records{
        {{1, 1, 0, 0}, 0.1}, {{1, 1, 0, 0}, 0.2}, {{1, 0, 1, 0}, 0.6}, {{2, 2, -1, -1}, 1.0e-14}};
    const std::vector<api::TaggedFactor> cancelled_key{{0U, api::LocalOperatorKind::count},
                                                       {1U, api::LocalOperatorKind::count}};
    const std::vector<api::TaggedFactor> tiny_key{{2U, api::LocalOperatorKind::count}};
    vm::execution::TaskExecutor lanes(2U);
    for (auto* executor : {static_cast<vm::execution::TaskExecutor*>(nullptr), &lanes}) {
        CAPTURE(executor != nullptr);
        const auto terms = api::lower_integrals(3U, irreps, records, executor);
        CHECK(std::none_of(terms.begin(), terms.end(), [&](const auto& term) {
            return std::ranges::equal(term.active_factors(), cancelled_key);
        }));
        const auto tiny = std::find_if(terms.begin(), terms.end(), [&](const auto& term) {
            return std::ranges::equal(term.active_factors(), tiny_key);
        });
        REQUIRE(tiny != terms.end());
        REQUIRE(tiny->coefficient == 1.0e-14);
    }
}

TEST_CASE("lowering integrals over host lanes gives the same terms bit for bit",
          "[vibemaquis][terms][lowering]") {
    namespace api = vibemaquis;
    // Coronene CAS(24,24): every term appears from many records, so the lanes' pieces and the
    // bucketed aggregation must keep the serial summation order.
    const auto parsed = api::dmrg_detail::parse_fcidump_file(
        std::filesystem::path(VM_TEST_SOURCE_DIR) /
        "tests/data/coronene-cas24-24-pm-fiedler-8fold.fcidump");
    const std::vector<api::PG> irreps(parsed.integrals.norb, api::PG{});
    const auto serial = api::lower_integrals(parsed.integrals, irreps);
    vm::execution::TaskExecutor lanes(4U);
    const auto concurrent = api::lower_integrals(parsed.integrals, irreps, &lanes);
    REQUIRE(serial.size() > 100000U);
    REQUIRE(concurrent.size() == serial.size());
    for (std::size_t index = 0U; index < serial.size(); ++index) {
        const auto& a = serial[index];
        const auto& b = concurrent[index];
        CAPTURE(index);
        REQUIRE(a.coefficient == b.coefficient);
        REQUIRE(a.topology == b.topology);
        REQUIRE(a.source_indices == b.source_indices);
        REQUIRE(a.factors == b.factors);
        REQUIRE(a.bond_spins == b.bond_spins);
    }
}

TEST_CASE("inline terms derive gap parity and sort active physical factors",
          "[vibemaquis][terms][lowering]") {
    STATIC_REQUIRE(std::is_trivially_copyable_v<api::TaggedTerm>);
    const std::vector<api::PG> irreps(8U);
    const std::array records{
        api::IntegralRecord{{7, 0, -1, -1}, 0.3}, api::IntegralRecord{{7, 7, 0, 0}, 0.2},
        api::IntegralRecord{{7, 5, 2, 0}, 0.1}, api::IntegralRecord{{7, 2, 5, 0}, 0.15},
        api::IntegralRecord{{7, 0, 5, 2}, 0.16}};
    const auto terms = api::lower_integrals(8U, irreps, records);
    std::set<api::LocalOperatorKind> carriers;
    for (const auto& term : terms) {
        REQUIRE(term.factor_count <= 4U);
        const auto active = term.active_factors();
        REQUIRE(api::factor_at(term, 8U).kind == api::LocalOperatorKind::identity);
        for (auto site = active.front().site; site <= active.back().site; ++site) {
            const auto factor = api::factor_at(term, site);
            if (factor.explicit_carrier)
                carriers.insert(factor.kind);
        }
    }
    REQUIRE(carriers == std::set{api::LocalOperatorKind::identity,
                                 api::LocalOperatorKind::identity_full,
                                 api::LocalOperatorKind::fill});
    REQUIRE(std::is_sorted(terms.begin(), terms.end(), [](const auto& a, const auto& b) {
        return api::active_factors_less(a.active_factors(), b.active_factors());
    }));
    const std::array near{api::TaggedFactor{0U, api::LocalOperatorKind::create_fill},
                          api::TaggedFactor{2U, api::LocalOperatorKind::destroy}};
    const std::array far{api::TaggedFactor{0U, api::LocalOperatorKind::create_fill},
                         api::TaggedFactor{7U, api::LocalOperatorKind::destroy}};
    REQUIRE(api::active_factors_less(near, far));
    REQUIRE_FALSE(api::active_factors_less(far, near));
    auto same = terms.front();
    for (auto& factor : same.factors)
        factor.explicit_carrier = !factor.explicit_carrier;
    REQUIRE_FALSE(api::active_factors_less(terms.front().active_factors(), same.active_factors()));
    REQUIRE_FALSE(api::active_factors_less(same.active_factors(), terms.front().active_factors()));
}

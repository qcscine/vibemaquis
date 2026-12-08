#include "dense_overlap.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace {
namespace api = vibemaquis;

api::WF paired_state() {
    // sqrt(0.8)|2,2,0,0> + sqrt(0.2)|0,0,2,2>, with noncanonical gauges.
    constexpr std::array<std::array<int, 5U>, 2U> particles{{{0, 2, 4, 4, 4}, {0, 0, 0, 2, 4}}};
    constexpr std::array<std::array<double, 5U>, 2U> gauges{
        {{1.0, 2.3, 0.4, 5.0, 1.0}, {1.0, 0.7, 3.1, 0.2, 1.0}}};
    const auto charge = [&](std::size_t branch, std::size_t cut) {
        return api::ReducedCharge{0, particles[branch][cut], {}};
    };
    std::array<api::ReducedIndex, 5U> bonds;
    for (std::size_t cut = 0U; cut < bonds.size(); ++cut) {
        bonds[cut].insert(charge(0U, cut), 1U);
        if (charge(1U, cut) != charge(0U, cut))
            bonds[cut].insert(charge(1U, cut), 1U);
    }
    api::dmrg_detail::Su2RetainedState state;
    state.irreps.resize(4U);
    state.target = charge(0U, 4U);
    const auto physical = api::LocalAlgebra{{}}.physical_index();
    for (std::size_t site = 0U; site < 4U; ++site) {
        state.sites.emplace_back(physical, bonds[site], bonds[site + 1U]);
        for (std::size_t branch = 0U; branch < 2U; ++branch) {
            const api::ReducedCharge occupation{
                0, particles[branch][site + 1U] - particles[branch][site], {}};
            state.sites.back().element(occupation, charge(branch, site), charge(branch, site + 1U),
                                       0U, 0U, 0U) =
                (site == 0U ? std::sqrt(branch == 0U ? 0.8 : 0.2) : 1.0) *
                gauges[branch][site + 1U] / gauges[branch][site];
        }
    }
    const std::array<std::size_t, 4U> order{2U, 0U, 3U, 1U};
    auto metadata =
        api::dmrg_detail::make_wavefunction_metadata(api::Sym::su2, order, state.irreps, 1.0);
    return api::detail::WFAccess::make({std::move(metadata), std::move(state)});
}

const api::dmrg_detail::Su2RetainedState& state(const api::detail::WFAccess::Snapshot& snapshot) {
    return std::get<api::dmrg_detail::Su2RetainedState>(snapshot.state());
}

double dense_wf_overlap(const api::WF& bra, const api::WF& ket) {
    const auto left = api::detail::WFAccess::snapshot(bra);
    const auto right = api::detail::WFAccess::snapshot(ket);
    std::vector<api::LocalAlgebra> algebra;
    for (const auto irrep : state(left).irreps)
        algebra.emplace_back(irrep);
    return api::dense_overlap(state(left).sites, state(right).sites, algebra);
}
} // namespace

TEST_CASE("compression selects Schmidt weights and preserves its input and orbital order",
          "[vibemaquis][compression][science]") {
    const auto original = paired_state();
    const auto before = api::rdm1(original, {.cpu_threads = 1U});
    REQUIRE(dense_wf_overlap(original, original) == Catch::Approx(1.0));
    for (const auto threads : {0U, 1U, 2U}) {
        const auto compressed = api::compress(original, 1U, {.cpu_threads = threads});
        const auto snapshot = api::detail::WFAccess::snapshot(compressed);
        CHECK(snapshot.metadata().internal_to_original ==
              api::detail::WFAccess::snapshot(original).metadata().internal_to_original);
        CHECK(snapshot.metadata().norm_squared == 1.0);
        CHECK(dense_wf_overlap(compressed, compressed) == Catch::Approx(1.0));
        CHECK(std::pow(dense_wf_overlap(original, compressed), 2) == Catch::Approx(0.8));
        for (const auto& site : state(snapshot).sites)
            CHECK(api::reduced_bond_dimension(site.right_index()) <= 1U);
        const auto one = api::rdm1(compressed, {.cpu_threads = 1U});
        const std::array<double, 4U> occupations{2.0, 0.0, 2.0, 0.0};
        for (std::size_t p = 0U; p < 4U; ++p)
            for (std::size_t q = 0U; q < 4U; ++q)
                CHECK(one.values()[p * 4U + q] ==
                      Catch::Approx(p == q ? occupations[p] : 0.0).margin(1e-12));
    }
    const auto after = api::rdm1(original, {.cpu_threads = 1U});
    REQUIRE(std::equal(before.values().begin(), before.values().end(), after.values().begin()));
    const auto lossless = api::compress(original, 2U);
    CHECK(std::abs(dense_wf_overlap(original, lossless)) == Catch::Approx(1.0));
}

TEST_CASE("compression normalizes singlet and non-singlet states without changing uncapped states",
          "[vibemaquis][compression][science]") {
    for (const auto target : {api::ReducedCharge{0, 4, {}}, api::ReducedCharge{1, 3, {}},
                              api::ReducedCharge{2, 2, {}}}) {
        const std::vector<api::PG> irreps(4U);
        std::vector<api::ReducedIndex> physical(4U, api::LocalAlgebra{{}}.physical_index());
        for (const auto center : {0U, 3U}) {
            auto sites = api::initialize_canonical_mps(physical, target, 16U, center, 19U);
            std::vector<api::MpsTensor> unscaled_sites;
            for (const auto& site : sites)
                unscaled_sites.push_back(site.clone());
            sites[center].scale(3.7);
            std::vector<api::LocalAlgebra> algebra;
            for (const auto irrep : irreps)
                algebra.emplace_back(irrep);
            const double norm_squared = api::dense_overlap(sites, sites, algebra);
            auto metadata = api::dmrg_detail::make_wavefunction_metadata(api::Sym::su2, {}, irreps,
                                                                         norm_squared);
            auto unscaled_metadata = metadata;
            unscaled_metadata.norm_squared =
                api::dense_overlap(unscaled_sites, unscaled_sites, algebra);
            const auto unscaled = api::detail::WFAccess::make(
                {std::move(unscaled_metadata),
                 api::dmrg_detail::Su2RetainedState{std::move(unscaled_sites), irreps, target}});
            const auto original = api::detail::WFAccess::make(
                {std::move(metadata),
                 api::dmrg_detail::Su2RetainedState{std::move(sites), irreps, target}});
            CHECK(api::overlap(original, original) == Catch::Approx(1.0).epsilon(0).margin(1e-12));
            CHECK(api::overlap(original, unscaled) == Catch::Approx(1.0).epsilon(0).margin(1e-12));
            for (const auto cap : {1U, 2U, 16U}) {
                const auto compressed = api::compress(original, cap);
                CHECK(dense_wf_overlap(compressed, compressed) == Catch::Approx(1.0));
                const auto snapshot = api::detail::WFAccess::snapshot(compressed);
                for (const auto& site : state(snapshot).sites)
                    CHECK(api::reduced_bond_dimension(site.right_index()) <= cap);
                if (cap == 16U)
                    CHECK(std::abs(dense_wf_overlap(original, compressed)) ==
                          Catch::Approx(std::sqrt(norm_squared)));
            }
        }
    }
}

TEST_CASE("compression rejects invalid states and respects wavefunction leases",
          "[vibemaquis][compression][validation]") {
    const auto wf = paired_state();
    REQUIRE_THROWS_AS(api::compress(wf, 0U), std::invalid_argument);
    REQUIRE_THROWS_AS(api::compress(api::detail::WFAccess::make({}), 1U), std::invalid_argument);
    {
        const auto snapshot = api::detail::WFAccess::snapshot(wf);
        const api::dmrg_detail::MeasurementLease lease(snapshot.measurement_mutex());
        REQUIRE(lease.acquired());
        REQUIRE_THROWS_AS(api::compress(wf, 1U), std::runtime_error);
    }
    {
        const api::dmrg_detail::CallbackScope callback;
        REQUIRE_THROWS_AS(api::compress(wf, 1U), std::runtime_error);
    }
    for (const auto scale : {0.0, std::numeric_limits<double>::infinity()}) {
        auto snapshot = api::detail::WFAccess::snapshot(wf);
        const auto& original = state(snapshot);
        api::dmrg_detail::Su2RetainedState bad{{}, original.irreps, original.target};
        for (const auto& site : original.sites)
            bad.sites.push_back(site.clone());
        bad.sites[0].scale(scale);
        const auto invalid = api::detail::WFAccess::make({snapshot.metadata(), std::move(bad)});
        REQUIRE_THROWS_AS(api::compress(invalid, 1U), std::runtime_error);
    }
}

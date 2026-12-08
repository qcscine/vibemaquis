#include "catch2/catch_message.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "host_engine.hpp"
#include "vibemaquis/dmrg.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace api = vibemaquis;

api::dmrg_detail::StateCapture make_su2_capture() {
    constexpr std::array<std::size_t, 2U> order{0U, 1U};
    const std::array<api::PG, 2U> irreps{};
    const api::ReducedCharge vacuum{};
    const api::ReducedCharge target{1, 1, {}};

    api::ReducedIndex left;
    api::ReducedIndex middle;
    api::ReducedIndex right;
    left.insert(vacuum, 1U);
    middle.insert(target, 1U);
    right.insert(target, 1U);

    const auto physical = api::LocalAlgebra{api::PG{}}.physical_index();
    api::MpsTensor first(physical, left, middle);
    api::MpsTensor second(physical, middle, right);
    first.element(target, vacuum, target, 0U, 0U, 0U) = 1.0;
    second.element(vacuum, target, target, 0U, 0U, 0U) = 1.0;

    std::vector<api::MpsTensor> sites;
    sites.push_back(std::move(first));
    sites.push_back(std::move(second));

    api::dmrg_detail::StateCapture capture;
    capture.metadata =
        api::dmrg_detail::make_wavefunction_metadata(api::Sym::su2, order, irreps, 1.0);
    capture.state = api::dmrg_detail::Su2RetainedState{std::move(sites), {{}, {}}, target};
    return capture;
}

} // namespace

TEST_CASE("vibemaquis retained wavefunction rejects malformed structure",
          "[vibemaquis][wf-state]") {
    REQUIRE(api::dmrg_detail::valid_state_capture(make_su2_capture()));

    const auto reject_su2 = [](std::string_view reason, auto mutate) {
        INFO(reason);
        auto capture = make_su2_capture();
        mutate(capture);
        CHECK_FALSE(api::dmrg_detail::valid_state_capture(capture));
    };

    reject_su2("zero norbitals", [](auto& capture) { capture.metadata.norbitals = 0U; });
    reject_su2("nonfinite norm", [](auto& capture) {
        capture.metadata.norm_squared = std::numeric_limits<double>::infinity();
    });
    reject_su2("NaN norm", [](auto& capture) {
        capture.metadata.norm_squared = std::numeric_limits<double>::quiet_NaN();
    });
    reject_su2("nonpositive norm", [](auto& capture) { capture.metadata.norm_squared = 0.0; });
    reject_su2("internal-to-original extent",
               [](auto& capture) { capture.metadata.internal_to_original.pop_back(); });
    reject_su2("original-to-internal extent",
               [](auto& capture) { capture.metadata.original_to_internal.pop_back(); });
    reject_su2("internal-irrep extent",
               [](auto& capture) { capture.metadata.internal_irreps.pop_back(); });
    reject_su2("out-of-range internal-to-original permutation",
               [](auto& capture) { capture.metadata.internal_to_original[0] = 2U; });
    reject_su2("out-of-range original-to-internal permutation",
               [](auto& capture) { capture.metadata.original_to_internal[0] = 2U; });
    reject_su2("inconsistent inverse permutations", [](auto& capture) {
        std::swap(capture.metadata.internal_to_original[0],
                  capture.metadata.internal_to_original[1]);
    });

    reject_su2("SU2 site count", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).sites.pop_back();
    });
    reject_su2("SU2 irrep count", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).irreps.pop_back();
    });
    reject_su2("SU2 irrep mismatch", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).irreps[0] = api::PG{1U};
    });

    reject_su2("default SU2 tensor", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).sites[0] = api::MpsTensor{};
    });

    reject_su2("SU2 adjacent bond mismatch", [](auto& capture) {
        auto& sites = std::get<api::dmrg_detail::Su2RetainedState>(capture.state).sites;
        api::ReducedIndex wrong_left;
        wrong_left.insert({}, 1U);
        sites[1] = api::MpsTensor(sites[1].physical_index(), wrong_left, sites[1].right_index());
    });

    reject_su2("negative SU2 population", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).target.particle_number = -1;
    });
    reject_su2("excess SU2 population", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).target.particle_number = 5;
    });
    reject_su2("negative SU2 spin", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).target.spin_twice = -1;
    });
    reject_su2("excess SU2 spin", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).target.spin_twice = 2;
    });
    reject_su2("SU2 spin-population parity", [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).target.spin_twice = 0;
    });

    reject_su2("monostate", [](auto& capture) { capture.state = std::monostate{}; });
    auto invalid = api::detail::WFAccess::make({});
    CHECK_FALSE(invalid.valid());

    auto source = api::detail::WFAccess::make(make_su2_capture());
    REQUIRE(source.valid());
    invalid = std::move(source);
    CHECK(invalid.valid());
    CHECK(invalid.norbitals() == 2U);
    CHECK(invalid.symmetry() == api::Sym::su2);
}

TEST_CASE("vibemaquis retained wavefunction preserves sectors without local fusion routes",
          "[vibemaquis][wf-state]") {
    const api::ReducedCharge vacuum{};
    const api::ReducedCharge pair{0, 2, {}};
    const api::ReducedCharge target{0, 4, {}};
    const std::array<api::PG, 4U> irreps{};
    const std::array<api::LocalAlgebra, 4U> algebra{api::LocalAlgebra{{}}, api::LocalAlgebra{{}},
                                                    api::LocalAlgebra{{}}, api::LocalAlgebra{{}}};
    const auto& physical = algebra.front().physical_index();
    std::array<api::ReducedIndex, 5U> bonds;
    bonds[0].insert(vacuum, 1U);
    bonds[1].insert(vacuum, 1U);
    bonds[1].insert(pair, 1U);
    bonds[2].insert(vacuum, 1U);
    bonds[2].insert(target, 1U);
    bonds[3].insert(pair, 1U);
    bonds[3].insert(target, 1U);
    bonds[4].insert(target, 1U);

    // |0,0,2,2> + |2,2,0,0>, with spin-zero pairs on four spatial orbitals.
    std::vector<api::MpsTensor> sites;
    for (std::size_t site = 0U; site < irreps.size(); ++site)
        sites.emplace_back(physical, bonds[site], bonds[site + 1U]);
    sites[0].element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 1.0;
    sites[0].element(pair, vacuum, pair, 0U, 0U, 0U) = 1.0;
    sites[1].element(vacuum, vacuum, vacuum, 0U, 0U, 0U) = 1.0;
    sites[1].element(pair, pair, target, 0U, 0U, 0U) = 1.0;
    sites[2].element(pair, vacuum, pair, 0U, 0U, 0U) = 1.0;
    sites[2].element(vacuum, target, target, 0U, 0U, 0U) = 1.0;
    sites[3].element(pair, pair, target, 0U, 0U, 0U) = 1.0;
    sites[3].element(vacuum, target, target, 0U, 0U, 0U) = 1.0;
    REQUIRE(api::dmrg_detail::overlap(host_engine(), sites, sites, algebra) == 2.0);

    // Truncating cut 1 removes |2,2,0,0>. Absorption must preserve cut 2 for
    // the neighboring tensor, although site 1 can no longer fuse into N=4.
    api::ReducedBlockMatrix gauge;
    gauge.insert_block(vacuum, vacuum, 1U, 1U)(0U, 0U) = 1.0;
    sites[0].absorb_right_gauge(gauge);
    sites[1].absorb_left_gauge(gauge);
    REQUIRE(sites[1].right_index().find(target) != nullptr);
    REQUIRE(sites[2].left_index().find(target) != nullptr);
    REQUIRE(sites[1].left_product_basis().index().find(target) == nullptr);
    REQUIRE(sites[1].data().find_block(target, target) == nullptr);
    REQUIRE(sites[1].right_index().size() == 2U);
    REQUIRE(sites[1].data().size() == 1U);
    REQUIRE(api::dmrg_detail::overlap(host_engine(), sites, sites, algebra) == 1.0);

    api::dmrg_detail::StateCapture capture;
    capture.metadata = api::dmrg_detail::make_wavefunction_metadata(api::Sym::su2, {}, irreps, 1.0);
    capture.state = api::dmrg_detail::Su2RetainedState{
        std::move(sites), std::vector<api::PG>(irreps.begin(), irreps.end()), target};
    if (const auto defect = api::dmrg_detail::state_capture_defect(capture)) {
        INFO(*defect);
        REQUIRE(api::dmrg_detail::valid_state_capture(capture));
    }
    REQUIRE(api::dmrg_detail::valid_state_capture(capture));

    SECTION("a missing charge-legal block is still rejected") {
        auto& tensor = std::get<api::dmrg_detail::Su2RetainedState>(capture.state).sites[2];
        api::ReducedBlockMatrix incomplete;
        incomplete.insert_block(pair, pair, 1U, 1U)(0U, 0U) = 1.0;
        tensor.data() = std::move(incomplete);
        REQUIRE_FALSE(api::dmrg_detail::valid_state_capture(capture));
        REQUIRE(api::dmrg_detail::state_capture_defect(capture).value_or("") ==
                "retained tensor blocks do not match local fusion routes");
    }
    SECTION("a stored block without a local fusion route is still rejected") {
        auto& tensor = std::get<api::dmrg_detail::Su2RetainedState>(capture.state).sites[1];
        tensor.data().insert_block(target, target, 1U, 1U);
        REQUIRE_FALSE(api::dmrg_detail::valid_state_capture(capture));
        REQUIRE(api::dmrg_detail::state_capture_defect(capture).value_or("") ==
                "retained tensor block is malformed");
    }
}

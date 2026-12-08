#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace vibemaquis;

namespace {
std::vector<ReducedIndex> orbital_indices(std::initializer_list<unsigned> irreps) {
    std::vector<ReducedIndex> physical;
    for (const auto irrep : irreps)
        physical.push_back(LocalAlgebra(PG{irrep}).physical_index());
    return physical;
}

std::size_t dimension(const ReducedIndex& index, ReducedCharge charge) {
    const auto* sector = index.find(charge);
    return sector == nullptr ? 0U : sector->reduced_dimension;
}
} // namespace

TEST_CASE("shared SU2 capacities take the directional union before the minimum",
          "[vibemaquis][capacity]") {
    const auto physical = orbital_indices({0, 0, 0, 0});
    const ReducedCharge target{0, 2, PG{}};
    const auto single = make_su2_legal_bond_capacities(physical, target, 1U).prefix;
    const auto shared = make_su2_legal_bond_capacities(physical, target, 2U);
    const auto& prefix = shared.prefix;
    const auto& suffix = shared.suffix;
    // P=1,S=6 at cut 1; P=6,S=1 at cut 3. Twice min(P,S) is too loose on one side.
    REQUIRE(dimension(single[1], ReducedCharge{}) == 1U);
    REQUIRE(dimension(prefix[1], ReducedCharge{}) == 1U);
    REQUIRE(dimension(suffix[1], ReducedCharge{}) == 2U);
    REQUIRE(dimension(single[3], target) == 1U);
    REQUIRE(dimension(prefix[3], target) == 2U);
    REQUIRE(dimension(suffix[3], target) == 1U);
    const auto ones = make_su2_legal_bond_capacities(physical, target, 1U);
    REQUIRE(ones.suffix.empty());
    const auto wide_tables =
        make_su2_legal_bond_capacities(physical, target, std::numeric_limits<std::size_t>::max());
    for (const auto rightward : {true, false}) {
        const auto& one = ones.prefix;
        for (std::size_t cut = 0U; cut < one.size(); ++cut) {
            REQUIRE(one[cut].size() == single[cut].size());
            for (const auto& sector : one[cut].sectors())
                REQUIRE(sector.reduced_dimension == dimension(single[cut], sector.charge));
            REQUIRE(one[cut].find({0, -2, PG{}}) == nullptr);
            REQUIRE(one[cut].find({0, 4, PG{}}) == nullptr);
        }
        const auto& wide = rightward ? wide_tables.prefix : wide_tables.suffix;
        REQUIRE(dimension(wide[rightward ? 3U : 1U], rightward ? target : ReducedCharge{}) == 6U);
    }
    REQUIRE_THROWS_AS(make_su2_legal_bond_capacities(physical, target, 0U), std::invalid_argument);
}

TEST_CASE("occupation prior two-orbital analytic singlet and triplet", "[occupations]") {
    const auto physical = orbital_indices({0, 0});
    const std::array occupations{1.0, 1.0};
    // Singlet cut weights are 1:1:1, not 1:2:1. The maximum-product path ties
    // and reserves the empty sector; the remaining tie chooses the pair charge.
    const auto singlet = dmrg_detail::allocate_initial_bond_sectors(
        physical, ReducedCharge{0, 2, PG{}}, 2U, occupations);
    REQUIRE(dimension(singlet[1], ReducedCharge{}) == 1U);
    REQUIRE(dimension(singlet[1], ReducedCharge{0, 2, PG{}}) == 1U);
    REQUIRE(dimension(singlet[1], ReducedCharge{1, 1, PG{}}) == 0U);
    const auto triplet =
        make_charge_legal_bonds(physical, ReducedCharge{2, 2, PG{}}, 2U, occupations);
    REQUIRE(triplet[1].size() == 1U);
    REQUIRE(dimension(triplet[1], ReducedCharge{1, 1, PG{}}) == 1U);
}

TEST_CASE("occupation prior three-orbital analytic weights and irreps", "[occupations]") {
    const auto physical = orbital_indices({0, 0, 0});
    const std::array occupations{1.0, 0.5, 0.5};
    // Singlet weights at cut 1 (empty,single,pair) are 1:2:3, at cut 2
    // 1:4:13. Reserve the pair path, then give the other state to the single.
    const auto bonds = dmrg_detail::allocate_initial_bond_sectors(
        physical, ReducedCharge{0, 2, PG{}}, 2U, occupations);
    for (const auto cut : {1U, 2U}) {
        REQUIRE(dimension(bonds[cut], ReducedCharge{}) == 0U);
        REQUIRE(dimension(bonds[cut], ReducedCharge{0, 2, PG{}}) == 1U);
        REQUIRE(dimension(bonds[cut], ReducedCharge{1, 1, PG{}}) == 1U);
    }
    // Triplet projection eliminates pairs: cut 1 weights empty:single = 1:6.
    const auto triplet = dmrg_detail::allocate_initial_bond_sectors(
        physical, ReducedCharge{2, 2, PG{}}, 1U, occupations);
    REQUIRE(dimension(triplet[1], ReducedCharge{1, 1, PG{}}) == 1U);
    REQUIRE(dimension(triplet[2], ReducedCharge{1, 1, PG{}}) == 1U);

    const auto symmetric = orbital_indices({1, 2, 3});
    const std::array integer{1.0, 1.0, 0.0};
    for (const auto spin : {0, 2}) {
        const auto irreps =
            make_charge_legal_bonds(symmetric, ReducedCharge{spin, 2, PG{3}}, 8U, integer);
        REQUIRE(irreps[1].size() == 1U);
        REQUIRE(dimension(irreps[1], ReducedCharge{1, 1, PG{1}}) == 1U);
        REQUIRE(dimension(irreps[2], ReducedCharge{spin, 2, PG{3}}) == 1U);
    }
}

TEST_CASE("occupation prior integer occupations exclude zero-weight sectors", "[occupations]") {
    const auto physical = orbital_indices({1, 2, 3});
    const std::array occupations{2.0, 0.0, 2.0};
    const auto bonds =
        make_charge_legal_bonds(physical, ReducedCharge{0, 4, PG{}}, 64U, occupations);
    REQUIRE(bonds.size() == 4U);
    for (const auto& bond : bonds)
        REQUIRE(bond.size() == 1U);
    REQUIRE(dimension(bonds[1], ReducedCharge{0, 2, PG{}}) == 1U);
    REQUIRE(dimension(bonds[2], ReducedCharge{0, 2, PG{}}) == 1U);
}

TEST_CASE("occupation prior rounding preserves a complete MPS path", "[occupations]") {
    const auto physical = orbital_indices({1, 2, 3, 1, 2, 3});
    const std::array occupations{1.9, 0.1, 1.0, 1.0, 0.1, 1.9};
    const ReducedCharge target{0, 6, PG{}};
    const auto capacities = make_su2_legal_bond_capacities(physical, target, 1U).prefix;
    for (std::size_t cap = 1U; cap <= 16U; ++cap) {
        const auto allocated =
            dmrg_detail::allocate_initial_bond_sectors(physical, target, cap, occupations);
        const auto bonds = make_charge_legal_bonds(physical, target, cap, occupations);
        for (std::size_t cut = 0U; cut < bonds.size(); ++cut) {
            std::size_t total = 0U;
            for (const auto& sector : allocated[cut].sectors()) {
                total += sector.reduced_dimension;
                REQUIRE(sector.reduced_dimension <= dimension(capacities[cut], sector.charge));
            }
            REQUIRE(total == std::min(cap, reduced_bond_dimension(capacities[cut])));
            REQUIRE(bonds[cut].size() > 0U);
        }
        const auto sites = initialize_canonical_mps(physical, target, cap, 0U, 123U, occupations);
        REQUIRE(std::isfinite(sites.front().norm()));
        REQUIRE(sites.front().norm() > 0);
    }
}

TEST_CASE("occupation prior validates values and nonzero target support", "[occupations]") {
    using dmrg_detail::validate_init_occ;
    REQUIRE_THROWS_WITH(
        validate_init_occ(std::array{2.0}, 2U, 2),
        Catch::Matchers::StartsWith("dmrg.init.occ length must equal FCIDUMP NORB"));
    REQUIRE_THROWS_WITH(
        validate_init_occ({}, 2U, 2),
        Catch::Matchers::StartsWith("dmrg.init.occ length must equal FCIDUMP NORB"));
    for (const auto value : {-0.1, 2.1, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()})
        REQUIRE_THROWS_WITH(
            validate_init_occ(std::array{value, 0.0}, 2U, 2),
            Catch::Matchers::StartsWith("dmrg.init.occ values must be finite and in [0,2]"));
    REQUIRE_THROWS_WITH(
        validate_init_occ(std::array{1.0, 0.9}, 2U, 2),
        Catch::Matchers::StartsWith("dmrg.init.occ sum must equal the electron count "
                                    "within 1e-8 * max(1,N)"));
    REQUIRE_NOTHROW(validate_init_occ(std::array{1.0, 1.0 - 1e-8}, 2U, 2));
    REQUIRE_THROWS(validate_init_occ(std::array{1.0, 1.0 - 3e-8}, 2U, 2));
    const auto physical = orbital_indices({1, 2});
    const std::array occupations{2.0, 0.0};
    REQUIRE_THROWS_WITH(
        make_charge_legal_bonds(physical, ReducedCharge{2, 2, PG{3}}, 8U, occupations),
        Catch::Matchers::StartsWith("dmrg.init.occ target sector has zero weight"));
    REQUIRE_THROWS_WITH(
        make_charge_legal_bonds(physical, ReducedCharge{0, 2, PG{3}}, 8U, occupations),
        Catch::Matchers::StartsWith("dmrg.init.occ target sector has zero weight"));
    // A tiny positive local probability must not become zero support.
    const std::array tiny{2.0, std::numeric_limits<double>::denorm_min()};
    REQUIRE_NOTHROW(make_charge_legal_bonds(physical, ReducedCharge{0, 2, PG{}}, 8U, tiny));
}

TEST_CASE("absent occupations preserve the full-space allocation exactly", "[occupations]") {
    const auto physical = orbital_indices({1, 2, 3, 1});
    const ReducedCharge target{0, 4, PG{}};
    const auto capacities = make_su2_legal_bond_capacities(physical, target, 1U).prefix;
    for (const auto cap : {1U, 3U, 8U, 32U}) {
        const auto bonds = dmrg_detail::allocate_initial_bond_sectors(physical, target, cap);
        for (std::size_t cut = 0; cut < bonds.size(); ++cut) {
            std::vector<dmrg_detail::WideCount> bounds;
            std::size_t total = 0U;
            for (const auto& sector : capacities[cut].sectors()) {
                bounds.push_back({0U, sector.reduced_dimension});
                total += sector.reduced_dimension;
            }
            const auto expected = dmrg_detail::allocate_cut_dimensions(bounds, {0U, total}, cap);
            for (std::size_t q = 0; q < expected.size(); ++q)
                REQUIRE(bonds[cut].sectors()[q].reduced_dimension == expected[q]);
        }
        const auto plain = make_charge_legal_bonds(physical, target, cap);
        const auto absent = make_charge_legal_bonds(physical, target, cap, {});
        for (std::size_t cut = 0; cut < plain.size(); ++cut) {
            REQUIRE(plain[cut].size() == absent[cut].size());
            for (std::size_t q = 0; q < plain[cut].size(); ++q) {
                REQUIRE(plain[cut].sectors()[q].charge == absent[cut].sectors()[q].charge);
                REQUIRE(plain[cut].sectors()[q].reduced_dimension ==
                        absent[cut].sectors()[q].reduced_dimension);
            }
        }
    }
}

TEST_CASE("occupation prior preserves positive support below floating product range",
          "[occupations]") {
    std::vector<ReducedIndex> physical(32U, LocalAlgebra(PG{}).physical_index());
    std::vector<double> occupations(32U, std::numeric_limits<double>::denorm_min());
    for (std::size_t i = 16U; i < occupations.size(); ++i)
        occupations[i] = std::nextafter(2.0, 0.0);
    // The fully polarized target requires a single electron at every site. Its
    // product weight underflows even extended precision, but remains positive.
    const auto bonds =
        make_charge_legal_bonds(physical, ReducedCharge{32, 32, PG{}}, 1U, occupations);
    for (std::size_t cut = 0U; cut < bonds.size(); ++cut)
        REQUIRE(dimension(bonds[cut],
                          ReducedCharge{static_cast<int>(cut), static_cast<int>(cut), PG{}}) == 1U);
}

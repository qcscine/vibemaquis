#include "dmrg/tensor/mps_mpo_operations.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

TEST_CASE("generic MPS/MPO traversal preserves sweep order", "[vibemaquis][mps-mpo-operations]") {
    SECTION("bond traversal visits each bond once in the requested direction") {
        std::vector<std::size_t> bonds;
        vibemaquis::for_each_bond(true, 4U, [&](std::size_t bond) { bonds.push_back(bond); });
        REQUIRE(bonds == std::vector<std::size_t>{0U, 1U, 2U});

        bonds.clear();
        vibemaquis::for_each_bond(false, 4U, [&](std::size_t bond) { bonds.push_back(bond); });
        REQUIRE(bonds == std::vector<std::size_t>{2U, 1U, 0U});
    }

    SECTION("empty and one-site states have no bonds") {
        std::size_t callbacks = 0U;
        const auto count = [&](std::size_t) { ++callbacks; };

        vibemaquis::for_each_bond(true, 0U, count);
        vibemaquis::for_each_bond(false, 0U, count);
        vibemaquis::for_each_bond(true, 1U, count);
        vibemaquis::for_each_bond(false, 1U, count);

        REQUIRE(callbacks == 0U);
    }
}

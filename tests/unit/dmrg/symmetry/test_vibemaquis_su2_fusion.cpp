#include "dmrg/measurement/su2/fusion.hpp"

#include "vibemaquis_su2_test_oracles.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace sr = vibemaquis::su2_rdm;
namespace oracle = vibemaquis::su2_test;

TEST_CASE("generic SU2 fusion runtime consumes every bounded generated channel",
          "[vibemaquis][generic-su2][fusion]") {
    const std::array<std::size_t, 5> expected{0, 1, 2, 5, 14};
    for (std::uint8_t rank = 1; rank <= 4; ++rank) {
        REQUIRE(sr::nscalar_channels(rank) == expected[rank]);
        const auto physical = sr::physical_spin_trace(rank);
        REQUIRE(physical.size == expected[rank]);
        for (std::uint8_t channel = 0; channel < physical.size; ++channel) {
            const auto tree = sr::scalar_tree(rank, channel);
            REQUIRE(sr::valid(tree));
            REQUIRE(tree.nleaves == 2U * rank);
            const auto basis = oracle::basis_channel(rank, channel);
            REQUIRE(basis.coefficient[channel] == 1.0);
        }
    }
    REQUIRE(oracle::generated_local_ncomponents() == 20U);
    for (std::size_t row = 0; row < oracle::generated_local_ncomponents(); ++row) {
        const auto component = oracle::generated_local_component(row);
        REQUIRE_FALSE(component.family.empty());
        REQUIRE(component.two_rank >= 0);
        for (double value : component.matrix)
            REQUIRE(std::isfinite(value));
    }
    REQUIRE(oracle::generated_local_nblocks() == 39U);
    for (std::size_t row = 0; row < oracle::generated_local_nblocks(); ++row) {
        const auto block = oracle::generated_local_block(row);
        REQUIRE_FALSE(block.family.empty());
        REQUIRE(std::isfinite(block.reduced_matrix_element));
        REQUIRE(block.two_rank >= 0);
    }
}

TEST_CASE("generic SU2 adjacent braids are involutions and preserve norms",
          "[vibemaquis][generic-su2][fusion]") {
    for (std::uint8_t rank = 1; rank <= 4; ++rank) {
        for (std::uint8_t channel = 0; channel < sr::nscalar_channels(rank); ++channel) {
            for (std::size_t position = 0; position + 1U < std::size_t{2} * rank; ++position) {
                auto tree = sr::scalar_tree(rank, channel);
                const auto original_tree = tree;
                auto expansion = oracle::basis_channel(rank, channel);
                sr::apply_adjacent_braid(tree, expansion, position);
                double norm = 0.0;
                for (std::size_t index = 0; index < expansion.size; ++index)
                    norm += expansion.coefficient[index] * expansion.coefficient[index];
                REQUIRE(norm == Catch::Approx(1.0).margin(4e-15));
                sr::apply_adjacent_braid(tree, expansion, position);
                for (std::size_t index = 0; index < expansion.size; ++index)
                    REQUIRE(expansion.coefficient[index] ==
                            Catch::Approx(index == channel ? 1.0 : 0.0).margin(2e-15));
                REQUIRE(tree.leaf_order == original_tree.leaf_order);
                REQUIRE(tree.grades == original_tree.grades);
            }
        }
    }
}

TEST_CASE("generic SU2 adjacent braid applies the mixed-grade Koszul sign",
          "[vibemaquis][generic-su2][fusion]") {
    auto odd_tree = sr::scalar_tree(2, 0);
    auto mixed_tree = odd_tree;
    mixed_tree.grades[1] = 0U;
    auto odd_expansion = oracle::basis_channel(2, 0);
    auto mixed_expansion = odd_expansion;

    sr::apply_adjacent_braid(odd_tree, odd_expansion, 1);
    sr::apply_adjacent_braid(mixed_tree, mixed_expansion, 1);

    for (std::size_t channel = 0; channel < odd_expansion.size; ++channel)
        REQUIRE(mixed_expansion.coefficient[channel] ==
                Catch::Approx(-odd_expansion.coefficient[channel]).margin(2e-15));
}

TEST_CASE("generic SU2 F and R adapters match independent low-spin anchors",
          "[vibemaquis][generic-su2][fusion]") {
    REQUIRE(oracle::graded_exchange_phase(1, 1, 0, 1, 1) == +1);
    REQUIRE(oracle::graded_exchange_phase(1, 1, 2, 1, 1) == -1);
    REQUIRE(oracle::graded_exchange_phase(1, 1, 0, 0, 1) == -1);
    REQUIRE_THROWS(oracle::graded_exchange_phase(1, 1, 0, 2, 1));

    const double f00 = oracle::elementary_f(1, 1, 1, 1, 0, 0);
    const double f02 = oracle::elementary_f(1, 1, 1, 1, 0, 2);
    const double f20 = oracle::elementary_f(1, 1, 1, 1, 2, 0);
    const double f22 = oracle::elementary_f(1, 1, 1, 1, 2, 2);
    REQUIRE(f00 == Catch::Approx(-0.5).margin(2e-15));
    REQUIRE(std::abs(f02) == Catch::Approx(std::sqrt(3.0) / 2.0).margin(2e-15));
    REQUIRE(std::abs(f20) == Catch::Approx(std::sqrt(3.0) / 2.0).margin(2e-15));
    REQUIRE(std::abs(f22) == Catch::Approx(0.5).margin(2e-15));
    REQUIRE(f00 * f00 + f02 * f02 == Catch::Approx(1.0).margin(3e-15));
    REQUIRE(f20 * f20 + f22 * f22 == Catch::Approx(1.0).margin(3e-15));

    REQUIRE(
        sr::triangle_allowed(std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), 0));
    REQUIRE(oracle::su2_exchange_phase(std::numeric_limits<int>::max(),
                                       std::numeric_limits<int>::max(), 0) == -1);
    REQUIRE_FALSE(sr::triangle_allowed(std::numeric_limits<int>::max(), 0,
                                       std::numeric_limits<int>::max() - 1));
    REQUIRE(oracle::elementary_f(std::numeric_limits<int>::max(), 0, 0, 0,
                                 std::numeric_limits<int>::max(), 0) == 0.0);
}

TEST_CASE("generic SU2 fusion validity rejects malformed tree fields",
          "[vibemaquis][generic-su2][fusion]") {
    auto tree = sr::scalar_tree(2, 0);

    SECTION("rank") {
        tree.particle_rank = 0;
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("leaf count") {
        tree.nleaves = 3;
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("vertex count") {
        tree.nvertices = 2;
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("channel") {
        tree.channel = 2;
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("leaf ordinal") {
        tree.leaf_order[0] = tree.nleaves;
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("duplicate leaf") {
        tree.leaf_order[1] = tree.leaf_order[0];
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("grade") {
        tree.grades[0] = 2;
        REQUIRE_FALSE(sr::valid(tree));
    }
    SECTION("non-scalar root") {
        tree.internal[tree.nvertices - 1U] = 2;
        REQUIRE_FALSE(sr::valid(tree));
    }
}

TEST_CASE("generic SU2 fusion rejects malformed bounded objects",
          "[vibemaquis][generic-su2][fusion]") {
    REQUIRE(sr::nscalar_channels(0) == 0U);
    REQUIRE(sr::nscalar_channels(5) == 0U);
    REQUIRE_THROWS(sr::scalar_tree(0, 0));
    REQUIRE_THROWS(sr::scalar_tree(4, 14));
    auto tree = sr::scalar_tree(2, 0);
    tree.internal[0] = 7;
    REQUIRE_FALSE(sr::valid(tree));
    auto expansion = oracle::basis_channel(2, 0);
    REQUIRE_THROWS(sr::apply_adjacent_braid(tree, expansion, 0));

    // Every mutation is already in stable order, so rejection cannot depend on
    // reaching apply_adjacent_braid during insertion sorting.
    const std::array<std::size_t, 4> sorted_sites{0, 1, 2, 3};
    REQUIRE_THROWS(sr::stable_site_order(tree, expansion, sorted_sites));
    tree = sr::scalar_tree(2, 0);
    expansion.particle_rank = 1;
    REQUIRE_THROWS(sr::stable_site_order(tree, expansion, sorted_sites));
    expansion = oracle::basis_channel(2, 0);
    expansion.size = 1;
    REQUIRE_THROWS(sr::stable_site_order(tree, expansion, sorted_sites));
    expansion = oracle::basis_channel(2, 0);
    expansion.coefficient[0] = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS(sr::apply_adjacent_braid(tree, expansion, 0));
    REQUIRE_THROWS(sr::stable_site_order(tree, expansion, sorted_sites));
    expansion = oracle::basis_channel(2, 0);
    REQUIRE_THROWS(sr::stable_site_order(tree, expansion,
                                         std::span<const std::size_t>(sorted_sites.data(), 3)));

    REQUIRE_THROWS(oracle::generated_local_component(oracle::generated_local_ncomponents()));
    REQUIRE_THROWS(oracle::generated_local_block(oracle::generated_local_nblocks()));
}

TEST_CASE("generic SU2 local reduction rejects malformed and absent keys",
          "[vibemaquis][generic-su2][fusion]") {
    const std::array<std::int8_t, 1> action{1};
    const std::array<std::int8_t, 1> path{1};
    const std::array<std::int8_t, 2> long_path{1, 0};
    const std::array<std::int8_t, 5> too_many_actions{1, 1, 1, 1, 1};
    const std::array<std::int8_t, 5> too_long_path{1, 0, 1, 0, 1};
    const std::array<std::int8_t, 1> invalid_action{0};
    const std::array<std::int8_t, 1> absent_path{0};

    REQUIRE_THROWS(sr::generated_local_reduction({}, 0, {}, false));
    REQUIRE_THROWS(sr::generated_local_reduction(too_many_actions, 0, too_long_path, false));
    REQUIRE_THROWS(sr::generated_local_reduction(action, 0, long_path, false));
    REQUIRE_THROWS(sr::generated_local_reduction(invalid_action, 0, path, false));
    REQUIRE_THROWS(sr::generated_local_reduction(action, 0, absent_path, false));
}

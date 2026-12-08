#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/wavefunction_noise.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "io/result_record.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

using namespace vibemaquis;
using namespace vibemaquis::dmrg_detail;

TEST_CASE("wavefunction noise follows the preceding discarded weight scaling", "[noise]") {
    CHECK(relative_noise_size(0.05) == 0.025);
    CHECK(relative_noise_size(0.05, 0.02) == 0.0005);
    CHECK(relative_noise_size(0.05, 0.0) == 0.0);
    CHECK(relative_noise_size(0.0, 1.0) == 0.0);
    CHECK_THROWS_AS(relative_noise_size(-1.0), std::invalid_argument);
    CHECK_THROWS_AS(relative_noise_size(1.0, -1.0), std::invalid_argument);
    CHECK_THROWS_AS(relative_noise_size(std::numeric_limits<double>::infinity()),
                    std::invalid_argument);
    const auto key = noise_key(117U, 2U, 3U, 0U);
    for (std::size_t i = 0U; i < 10000U; ++i) {
        const auto value = noise_value(key, i);
        REQUIRE(value >= -1.0);
        REQUIRE(value < 1.0);
    }
    CHECK(noise_value(key, 10U) != noise_value(noise_key(117U, 2U, 3U, 1U), 10U));
    CHECK(noise_value(key, 10U) != noise_value(noise_key(117U, 3U, 3U, 0U), 10U));
    CHECK(noise_value(key, 10U) != noise_value(noise_key(117U, 2U, 4U, 0U), 10U));
}

TEST_CASE("counter noise is identical over lanes and simulated device shards", "[noise]") {
    std::vector<double> original(20003U, 0.0);
    original.front() = 1.0;
    const auto key = noise_key(117U, 2U, 3U, 0U);
    auto serial = original;
    perturb_wavefunction(serial, key, 0.001, nullptr);
    CHECK(std::abs(std::inner_product(serial.begin(), serial.end(), serial.begin(), 0.0) - 1.0) <
          1e-12);
    for (const auto lanes : {1U, 2U, 4U}) {
        vm::execution::TaskExecutor executor(lanes);
        auto parallel = original;
        perturb_wavefunction(parallel, key, 0.001, &executor);
        CHECK(parallel == serial);
    }
    for (const auto devices : {1U, 2U, 4U, 8U}) {
        std::vector<double> sharded(original.size());
        for (std::size_t rank = 0U; rank < devices; ++rank)
            for (auto i = original.size() * rank / devices;
                 i < original.size() * (rank + 1U) / devices; ++i)
                sharded[i] = noise_value(key, i);
        const double random_norm =
            std::sqrt(std::inner_product(sharded.begin(), sharded.end(), sharded.begin(), 0.0));
        for (std::size_t i = 0U; i < sharded.size(); ++i)
            sharded[i] = original[i] + 0.001 * sharded[i] / random_norm;
        const double norm =
            std::sqrt(std::inner_product(sharded.begin(), sharded.end(), sharded.begin(), 0.0));
        for (std::size_t i = 0U; i < sharded.size(); ++i)
            REQUIRE(std::abs(sharded[i] / norm - serial[i]) < 1e-14);
    }
    auto disabled = original;
    perturb_wavefunction(disabled, key, 0.0, nullptr);
    CHECK(disabled == original);
}

TEST_CASE("wavefunction noise fills every legal pair tile without adding symmetry blocks",
          "[noise]") {
    const std::vector<ReducedIndex> physical(4U, LocalAlgebra(PG{}).physical_index());
    const auto sites = initialize_canonical_mps(physical, ReducedCharge{0, 4, PG{}}, 8U, 1U, 117U);
    const auto shape = TwoSiteTensor(sites[1], sites[2]);
    const Su2PairCoupledBasis basis(shape);
    std::vector<double> vector(basis.scalar_size(), 0.0);
    vector.front() = 1.0;
    perturb_wavefunction(vector, noise_key(117U, 0U, 1U, 0U), 0.025, nullptr);
    for (const auto& tile : basis.tiles()) {
        bool populated = false;
        for (std::size_t i = 0U; i < std::size_t(tile.rows) * tile.columns; ++i)
            populated |= vector[tile.arena_offset + i] != 0.0;
        CHECK(populated);
    }
    auto noisy = shape.zero_like();
    basis.to_sequential(vector, noisy);
    CHECK(basis.matches_shape(noisy));
    CHECK(noisy.data().size() == shape.data().size());
    CHECK(std::abs(frobenius_inner_product(noisy.data(), noisy.data()) - 1.0) < 1e-12);
}

TEST_CASE("adaptive noise restores each root's previous discarded weight from a checkpoint record",
          "[noise][chkp]") {
    const auto weights =
        vm::io::previous_root_discarded_weights(vm::io::parse_result_history(R"({"roots":[
        {"root_index":1,"sweeps":[{"maximum_discarded_weight":0.2},
                                 {"maximum_discarded_weight":0.03}]},
        {"root_index":0,"sweeps":[{"maximum_discarded_weight":0.01}]}]})"));
    REQUIRE(weights.size() == 2U);
    CHECK(weights[0] == 0.01);
    CHECK(weights[1] == 0.03);
    CHECK_THROWS(vm::io::previous_root_discarded_weights(vm::io::parse_result_history(
        R"({"roots":[{"root_index":0,"sweeps":[{"maximum_discarded_weight":-0.1}]}]})")));
}

TEST_CASE("relative noise size is independent of vector dimension and input scale", "[noise]") {
    constexpr double relative_size = 0.125;
    const auto key = noise_key(117U, 0U, 1U, 0U);
    for (const auto elements : {3U, 97U, 4097U, 20003U}) {
        std::vector<double> original(elements, 0.0);
        // An exactly orthogonal direction makes the final angle an independent norm oracle.
        original[0] = noise_value(key, 1U);
        original[1] = -noise_value(key, 0U);
        const double original_norm = std::hypot(original[0], original[1]);
        for (auto& value : original)
            value /= original_norm;
        auto noisy = original;
        perturb_wavefunction(noisy, key, relative_size, nullptr);
        const double overlap =
            std::inner_product(original.begin(), original.end(), noisy.begin(), 0.0);
        CHECK(std::abs(overlap - 1.0 / std::sqrt(1.0 + relative_size * relative_size)) < 1e-13);
        for (const double input_scale : {0.001, 7.0, 1000.0}) {
            auto scaled = original;
            for (auto& value : scaled)
                value *= input_scale;
            perturb_wavefunction(scaled, key, relative_size, nullptr);
            for (std::size_t i = 0U; i < elements; ++i)
                REQUIRE(std::abs(scaled[i] - noisy[i]) < 1e-13);
        }
    }
    std::vector<double> zero(3U, 0.0);
    CHECK_THROWS(perturb_wavefunction(zero, key, relative_size, nullptr));
}

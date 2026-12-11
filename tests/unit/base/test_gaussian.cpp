#include "base/gaussian.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <random>

TEST_CASE("standard normal values are the same on every platform", "[base][random]") {
    // Seeded starts and stability probes depend on these exact values.
    std::mt19937_64 engine(2026U);
    for (const double expected : std::array{-0.49420784518984262, 0.066503354746636448,
                                            -0.27452842738406324, 0.73830187442499229})
        CHECK_THAT(vm::base::standard_normal(engine), Catch::Matchers::WithinRel(expected, 1e-14));
}

TEST_CASE("standard normal values have zero mean and unit variance", "[base][random]") {
    std::mt19937_64 engine(7U);
    constexpr int samples = 200000;
    double sum = 0.0, squares = 0.0;
    for (int n = 0; n < samples; ++n) {
        const double value = vm::base::standard_normal(engine);
        sum += value;
        squares += value * value;
    }
    const double mean = sum / samples;
    CHECK_THAT(mean, Catch::Matchers::WithinAbs(0.0, 0.01));
    CHECK_THAT(squares / samples - mean * mean, Catch::Matchers::WithinAbs(1.0, 0.01));
}

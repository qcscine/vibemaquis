#include "dmrg/support/weights.hpp"

#include <catch2/catch_test_macros.hpp>

#include <limits>
#include <vector>

namespace weights = vibemaquis::dmrg_detail;

namespace {

weights::WeightFailure failure_of(const std::vector<double>& values, std::size_t count,
                                  weights::WeightSupport support) {
    try {
        (void)weights::normalize_weights(values, count, support);
    } catch (const weights::WeightError& error) {
        return error.failure();
    }
    FAIL("weights were accepted");
    return weights::WeightFailure::count;
}

} // namespace

TEST_CASE("root weights normalize once under either support policy", "[vibemaquis][weights]") {
    using weights::WeightFailure;
    using weights::WeightSupport;
    constexpr auto positive = WeightSupport::positive;
    constexpr auto nonnegative = WeightSupport::nonnegative;

    REQUIRE(weights::normalize_weights({}, 4U, positive) == std::vector<double>(4U, 0.25));
    REQUIRE(weights::normalize_weights(std::vector<double>{1.0, 2.0, 3.0, 4.0}, 4U, positive) ==
            std::vector<double>{0.1, 0.2, 0.3, 0.4});
    // Scaling by the maximum first keeps the largest representable weights finite.
    const double maximum = std::numeric_limits<double>::max();
    REQUIRE(weights::normalize_weights(std::vector<double>{maximum, maximum}, 2U, positive) ==
            std::vector<double>{0.5, 0.5});
    REQUIRE(weights::normalize_weights(std::vector<double>{0.0, 3.0}, 2U, nonnegative) ==
            std::vector<double>{0.0, 1.0});

    REQUIRE(failure_of({}, 0U, positive) == WeightFailure::count);
    REQUIRE(failure_of({1.0}, 2U, positive) == WeightFailure::count);
    REQUIRE(failure_of({1.0, 0.0}, 2U, positive) == WeightFailure::value);
    REQUIRE(failure_of({1.0, -1.0}, 2U, nonnegative) == WeightFailure::value);
    REQUIRE(failure_of({1.0, std::numeric_limits<double>::quiet_NaN()}, 2U, nonnegative) ==
            WeightFailure::value);
    REQUIRE(failure_of({1.0, std::numeric_limits<double>::infinity()}, 2U, positive) ==
            WeightFailure::value);
    REQUIRE(failure_of({0.0, 0.0}, 2U, nonnegative) == WeightFailure::support);
    // A weight that carries some share may not normalize to none.
    REQUIRE(failure_of({maximum, std::numeric_limits<double>::denorm_min()}, 2U, positive) ==
            WeightFailure::underflow);
    REQUIRE(failure_of({maximum, std::numeric_limits<double>::denorm_min()}, 2U, nonnegative) ==
            WeightFailure::underflow);
}

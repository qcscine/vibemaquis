#include "catch2/matchers/catch_matchers.hpp"
#include "solver/davidson.hpp"
#include "solver/local_linear_algebra.hpp"
#include "solver/vector_projection.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace {

// out[i] = ops.dot(*vectors[i], x): Davidson's batched overlaps from the ops' own dot.
template <class Ops, class V>
void dots_by_dot(const Ops& ops, std::span<const V* const> vectors, const V& x,
                 std::span<double> out) {
    for (std::size_t i = 0; i < vectors.size(); ++i)
        out[i] = ops.dot(*vectors[i], x);
}

struct BlockedVector {
    std::array<double, 2> values{};
};

struct ApplyOnlyOps {
    BlockedVector clone(const BlockedVector& x) const { return x; }
    BlockedVector zero_like(const BlockedVector&) const { return {}; }
    double dot(const BlockedVector& x, const BlockedVector& y) const {
        return x.values[0] * y.values[0] + x.values[1] * y.values[1];
    }
    void scale(double a, BlockedVector& x) const {
        x.values[0] *= a;
        x.values[1] *= a;
    }
    void axpy(double a, const BlockedVector& x, BlockedVector& y) const {
        y.values[0] += a * x.values[0];
        y.values[1] += a * x.values[1];
    }
    void dots(std::span<const BlockedVector* const> vectors, const BlockedVector& x,
              std::span<double> out) const {
        dots_by_dot(*this, vectors, x, out);
    }
};

struct ApplyOnlyOperator {
    void apply(const BlockedVector& x, BlockedVector& y) const {
        y.values = {2.0 * x.values[0], 3.0 * x.values[1]};
    }
};

struct DavidsonOps : ApplyOnlyOps {
    std::size_t storage_bytes(const BlockedVector&) const noexcept { return 2U * sizeof(double); }
    BlockedVector jacobi_correction(const BlockedVector& residual, const BlockedVector& diagonal,
                                    double theta, double absolute_floor,
                                    double relative_floor) const {
        return BlockedVector{
            {vibemaquis::solver::jacobi_correction_value(residual.values[0], diagonal.values[0],
                                                         theta, absolute_floor, relative_floor),
             vibemaquis::solver::jacobi_correction_value(residual.values[1], diagonal.values[1],
                                                         theta, absolute_floor, relative_floor)}};
    }
};

struct DavidsonOperator : ApplyOnlyOperator {
    BlockedVector diagonal() const { return BlockedVector{{2.0, 3.0}}; }
};

struct MissingPreconditioner {};
struct ExplicitPreconditioner {
    BlockedVector operator()(const BlockedVector& residual, double) const { return residual; }
};
struct ExplicitRitzAwarePreconditioner {
    BlockedVector operator()(const BlockedVector& residual, double, const BlockedVector&) const {
        return residual;
    }
};
struct NonfiniteDotOps : DavidsonOps {
    double dot(const BlockedVector&, const BlockedVector&) const {
        return std::numeric_limits<double>::quiet_NaN();
    }
    void dots(std::span<const BlockedVector* const> vectors, const BlockedVector& x,
              std::span<double> out) const {
        dots_by_dot(*this, vectors, x, out);
    }
};

struct OverflowOlsenOps : DavidsonOps {
    BlockedVector jacobi_correction(const BlockedVector& value, const BlockedVector&, double,
                                    double, double) const {
        return value.values[0] == 2.0 ? BlockedVector{{std::numeric_limits<double>::max(), 0.0}}
                                      : BlockedVector{{1.0e-13, 0.0}};
    }
};

static_assert(vibemaquis::solver::LocalVectorOps<ApplyOnlyOps, BlockedVector>);
static_assert(!vibemaquis::solver::DavidsonVectorOps<ApplyOnlyOps, BlockedVector>);
static_assert(vibemaquis::solver::DavidsonVectorOps<DavidsonOps, BlockedVector>);
static_assert(vibemaquis::solver::EffectiveOperator<ApplyOnlyOperator, BlockedVector>);
static_assert(!vibemaquis::solver::Preconditioner<MissingPreconditioner, BlockedVector>);
static_assert(vibemaquis::solver::ResidualPreconditioner<ExplicitPreconditioner, BlockedVector>);
static_assert(
    vibemaquis::solver::RitzAwarePreconditioner<ExplicitRitzAwarePreconditioner, BlockedVector>);
static_assert(vibemaquis::solver::Preconditioner<ExplicitPreconditioner, BlockedVector>);
static_assert(vibemaquis::solver::Preconditioner<ExplicitRitzAwarePreconditioner, BlockedVector>);
using PreparedOlsen = vibemaquis::solver::DiagonalOlsenPreconditioner<BlockedVector, DavidsonOps>;
static_assert(
    std::is_constructible_v<PreparedOlsen, BlockedVector, const DavidsonOps&, double, double>);
static_assert(
    !std::is_constructible_v<PreparedOlsen, BlockedVector, DavidsonOps&&, double, double>);
static_assert(
    !std::is_constructible_v<PreparedOlsen, BlockedVector, const DavidsonOps&&, double, double>);

} // namespace

TEST_CASE("Davidson accepts an explicit compatible preconditioner", "[local-linear][davidson]") {
    const BlockedVector initial{{1.0, 1.0}};
    const DavidsonOperator op;
    const auto apply = [&](const BlockedVector& x, BlockedVector& y) { op.apply(x, y); };
    vibemaquis::solver::DavidsonParams parameters;
    parameters.max_iterations = 2;
    parameters.tolerance = 1.0e-14;

    const vibemaquis::solver::IdentityProjection<BlockedVector> identity;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const BlockedVector>(&initial, 1U), apply, ExplicitPreconditioner{},
        DavidsonOps{}, parameters, identity);
    REQUIRE(result.converged());
    REQUIRE_THAT(result.eigenvalues.front(), Catch::Matchers::WithinAbs(2.0, 1.0e-13));
}

TEST_CASE("diagonal Olsen correction is Ritz-orthogonal and reuses Jacobi floors",
          "[local-linear][davidson][olsen]") {
    const DavidsonOps ops;
    const BlockedVector diagonal{{1.0, 3.25}};
    const BlockedVector residual{{2.0, 2.0}};
    const BlockedVector ritz{{0.6, 0.8}};
    const PreparedOlsen olsen(diagonal, ops, 0.5, 1.0e-10);
    const auto correction = olsen(residual, 3.0, ritz);

    const BlockedVector inverse_residual{{1.0, -4.0}};
    const BlockedVector inverse_ritz{{0.3, -1.6}};
    const double coefficient = ops.dot(ritz, inverse_residual) / ops.dot(ritz, inverse_ritz);
    REQUIRE_THAT(correction.values[0],
                 Catch::Matchers::WithinAbs(
                     inverse_residual.values[0] - coefficient * inverse_ritz.values[0], 1.0e-14));
    REQUIRE_THAT(correction.values[1],
                 Catch::Matchers::WithinAbs(
                     inverse_residual.values[1] - coefficient * inverse_ritz.values[1], 1.0e-14));
    REQUIRE_THAT(ops.dot(ritz, correction), Catch::Matchers::WithinAbs(0.0, 1.0e-14));
}

TEST_CASE("diagonal Olsen constructor rejects invalid denominator floors",
          "[local-linear][davidson][olsen][validation]") {
    const DavidsonOps ops;
    const auto construct = [&](double absolute_floor, double relative_floor) {
        return PreparedOlsen(BlockedVector{{1.0, 3.0}}, ops, absolute_floor, relative_floor);
    };
    const std::array invalid_floors{0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity()};

    for (const double invalid_floor : invalid_floors) {
        REQUIRE_THROWS_MATCHES(construct(invalid_floor, 1.0e-10), std::invalid_argument,
                               Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(
                                   "Davidson preconditioner controls are invalid")));
        REQUIRE_THROWS_MATCHES(construct(1.0e-12, invalid_floor), std::invalid_argument,
                               Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(
                                   "Davidson preconditioner controls are invalid")));
    }
}

TEST_CASE("diagonal Olsen correction falls back to Jacobi on a collapsed denominator and rejects "
          "nonfinite inner products",
          "[local-linear][davidson][olsen][validation]") {
    const DavidsonOps ops;
    const BlockedVector diagonal{{1.0, 3.0}};
    const BlockedVector residual{{1.0, 1.0}};
    const auto jacobi = ops.jacobi_correction(residual, diagonal, 2.0, 1.0e-12, 1.0e-10);
    const PreparedOlsen exact_cancellation(diagonal, ops, 1.0e-12, 1.0e-10);
    REQUIRE(exact_cancellation(residual, 2.0, BlockedVector{{1.0, 1.0}}).values == jacobi.values);
    const double nearly_balanced = 1.0 - 4.0 * std::numeric_limits<double>::epsilon();
    REQUIRE(exact_cancellation(residual, 2.0, BlockedVector{{1.0, nearly_balanced}}).values ==
            jacobi.values);

    const NonfiniteDotOps nonfinite_ops;
    const vibemaquis::solver::DiagonalOlsenPreconditioner<BlockedVector, NonfiniteDotOps> nonfinite(
        BlockedVector{{1.0, 3.0}}, nonfinite_ops, 1.0e-12, 1.0e-10);
    REQUIRE_THROWS_WITH(
        nonfinite(BlockedVector{{1.0, 1.0}}, 2.0, BlockedVector{{1.0, 0.5}}),
        Catch::Matchers::StartsWith("Olsen preconditioner inner product is invalid"));
}

TEST_CASE("diagonal Olsen correction rejects a finite-inner-product coefficient overflow",
          "[local-linear][davidson][olsen][overflow]") {
    const OverflowOlsenOps ops;
    const vibemaquis::solver::DiagonalOlsenPreconditioner<BlockedVector, OverflowOlsenOps> olsen(
        BlockedVector{}, ops, 1.0e-12, 1.0e-10);
    REQUIRE_THROWS_WITH(olsen(BlockedVector{{2.0, 0.0}}, 0.0, BlockedVector{{1.0, 0.0}}),
                        Catch::Matchers::StartsWith("Olsen preconditioner coefficient is invalid"));
}

TEST_CASE("shared Jacobi scalar rule preserves clipping signs and rejects nonfinite data",
          "[local-linear][davidson]") {
    using vibemaquis::solver::jacobi_correction_value;
    REQUIRE(jacobi_correction_value(2.0, 1.0, 3.0, 1.0e-12, 1.0e-10) == 1.0);
    REQUIRE(jacobi_correction_value(2.0, 3.0, 3.0, 0.5, 1.0e-10) == 4.0);
    REQUIRE(jacobi_correction_value(2.0, 3.25, 3.0, 0.5, 1.0e-10) == -4.0);
    REQUIRE_THROWS(jacobi_correction_value(1.0, 2.0, 3.0, 0.0, 1.0e-10));
}

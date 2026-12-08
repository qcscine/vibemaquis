#include "solver/davidson.hpp"
#include "solver/eigensolver.hpp"
#include "solver/vector_projection.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using Catch::Approx;
using vibemaquis::solver::ConstraintComplementExhausted;
using vibemaquis::solver::IdentityProjection;
using vibemaquis::solver::OrthonormalConstraintProjector;
using vibemaquis::solver::ProjectedVectorCollapsed;

struct VectorOps {
    std::vector<double> zero_like(const std::vector<double>& value) const {
        return std::vector<double>(value.size(), 0.0);
    }
    std::vector<double> clone(const std::vector<double>& value) const { return value; }
    double dot(const std::vector<double>& lhs, const std::vector<double>& rhs) const {
        if (lhs.size() != rhs.size())
            throw std::invalid_argument("shape mismatch");
        double result = 0.0;
        for (std::size_t i = 0U; i < lhs.size(); ++i)
            result += lhs[i] * rhs[i];
        return result;
    }
    void axpy(double alpha, const std::vector<double>& input, std::vector<double>& output) const {
        if (input.size() != output.size())
            throw std::invalid_argument("shape mismatch");
        for (std::size_t i = 0U; i < input.size(); ++i)
            output[i] += alpha * input[i];
    }
    void scale(double alpha, std::vector<double>& value) const {
        for (auto& element : value)
            element *= alpha;
    }
    std::size_t storage_bytes(const std::vector<double>& value) const noexcept {
        return value.size() * sizeof(double);
    }
    std::size_t scalar_size(const std::vector<double>& value) const noexcept {
        return value.size();
    }
    bool same_layout(const std::vector<double>& lhs,
                     const std::vector<double>& rhs) const noexcept {
        return lhs.size() == rhs.size();
    }
    void dots(std::span<const std::vector<double>* const> vectors, const std::vector<double>& x,
              std::span<double> out) const {
        for (std::size_t i = 0U; i < vectors.size(); ++i)
            out[i] = dot(*vectors[i], x);
    }
};

using DenseProjector = OrthonormalConstraintProjector<std::vector<double>, VectorOps>;

struct MalformedStorageOps : VectorOps {
    std::size_t storage_bytes(const std::vector<double>& value) const noexcept {
        return VectorOps::storage_bytes(value) - 1U;
    }
};

struct TaggedVector {
    std::vector<double> values;
    int layout = 0;
};

struct TaggedOps {
    TaggedVector zero_like(const TaggedVector& value) const {
        return {std::vector<double>(value.values.size(), 0.0), value.layout};
    }
    TaggedVector clone(const TaggedVector& value) const { return value; }
    double dot(const TaggedVector& lhs, const TaggedVector& rhs) const {
        if (lhs.layout != rhs.layout || lhs.values.size() != rhs.values.size())
            throw std::invalid_argument("tagged layout mismatch");
        return std::inner_product(lhs.values.begin(), lhs.values.end(), rhs.values.begin(), 0.0);
    }
    void axpy(double alpha, const TaggedVector& input, TaggedVector& output) const {
        (void)dot(input, output);
        for (std::size_t i = 0U; i < input.values.size(); ++i)
            output.values[i] += alpha * input.values[i];
    }
    void scale(double alpha, TaggedVector& value) const {
        for (auto& element : value.values)
            element *= alpha;
    }
    std::size_t storage_bytes(const TaggedVector& value) const noexcept {
        return value.values.size() * sizeof(double);
    }
    std::size_t scalar_size(const TaggedVector& value) const noexcept {
        return value.values.size();
    }
    bool same_layout(const TaggedVector& lhs, const TaggedVector& rhs) const noexcept {
        return lhs.layout == rhs.layout && lhs.values.size() == rhs.values.size();
    }
};

std::vector<double> unit(std::size_t size, std::size_t coordinate, double scale = 1.0) {
    std::vector<double> value(size, 0.0);
    value.at(coordinate) = scale;
    return value;
}

std::vector<double> multiply(const std::vector<double>& matrix, std::size_t n,
                             const std::vector<double>& input) {
    std::vector<double> result(n, 0.0);
    for (std::size_t column = 0U; column < n; ++column)
        for (std::size_t row = 0U; row < n; ++row)
            result[row] += matrix[row + column * n] * input[column];
    return result;
}

double dense_lowest(std::vector<double> matrix, std::size_t n) {
    for (std::size_t sweep = 0U; sweep < 128U * n * n; ++sweep) {
        std::size_t p = 0U;
        std::size_t q = n > 1U ? 1U : 0U;
        double largest = 0.0;
        for (std::size_t column = 1U; column < n; ++column)
            for (std::size_t row = 0U; row < column; ++row)
                if (std::abs(matrix[row + column * n]) > largest) {
                    largest = std::abs(matrix[row + column * n]);
                    p = row;
                    q = column;
                }
        if (largest <= 1.0e-15)
            break;
        const double app = matrix[p + p * n];
        const double aqq = matrix[q + q * n];
        const double apq = matrix[p + q * n];
        const double tau = (aqq - app) / (2.0 * apq);
        const double tangent =
            std::copysign(1.0, tau) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double cosine = 1.0 / std::sqrt(1.0 + tangent * tangent);
        const double sine = tangent * cosine;
        for (std::size_t k = 0U; k < n; ++k) {
            if (k == p || k == q)
                continue;
            const double akp = matrix[k + p * n];
            const double akq = matrix[k + q * n];
            matrix[k + p * n] = matrix[p + k * n] = cosine * akp - sine * akq;
            matrix[k + q * n] = matrix[q + k * n] = sine * akp + cosine * akq;
        }
        matrix[p + p * n] = app - tangent * apq;
        matrix[q + q * n] = aqq + tangent * apq;
        matrix[p + q * n] = matrix[q + p * n] = 0.0;
    }
    double result = matrix.front();
    for (std::size_t i = 1U; i < n; ++i)
        result = std::min(result, matrix[i + i * n]);
    return result;
}

vibemaquis::solver::DavidsonParams params(int niterations, std::size_t) {
    vibemaquis::solver::DavidsonParams result;
    result.max_iterations = niterations;
    result.tolerance = 1.0e-11;
    return result;
}

} // namespace

TEST_CASE("constraint rank uses the frozen strict singular-value comparator",
          "[vector-projection][rank][threshold][mutation]") {
    constexpr double threshold = 0.25;
    REQUIRE_FALSE(vibemaquis::solver::constraint_singular_value_retained(
        std::nextafter(threshold, 0.0), threshold));
    REQUIRE_FALSE(vibemaquis::solver::constraint_singular_value_retained(threshold, threshold));
    REQUIRE(vibemaquis::solver::constraint_singular_value_retained(
        std::nextafter(threshold, std::numeric_limits<double>::infinity()), threshold));
}

TEST_CASE("constraint projection checked sizes preserve overflow messages",
          "[vector-projection][overflow][validation]") {
    const auto maximum = std::numeric_limits<std::size_t>::max();
    REQUIRE_THROWS_WITH(vibemaquis::solver::projection_detail::checked_multiply(
                            maximum, 2U, "product overflow sentinel"),
                        Catch::Matchers::StartsWith("product overflow sentinel"));
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::projection_detail::checked_add(maximum, 1U, "sum overflow sentinel"),
        Catch::Matchers::StartsWith("sum overflow sentinel"));
}

TEST_CASE("empty shape-less and identity projections preserve vectors and validate leakage",
          "[vector-projection][empty][identity][nonfinite]") {
    VectorOps ops;
    const std::array<std::vector<double>, 0U> constraints{};
    const DenseProjector projector(constraints, ops);
    REQUIRE(projector.rank() == 0U);
    REQUIRE(projector.allowed_dimension() == std::numeric_limits<std::size_t>::max());

    std::vector<double> value{1.0, -2.0};
    const auto original = value;
    projector.project(value);
    REQUIRE(value == original);
    REQUIRE(projector.maximum_leakage(value) == 0.0);

    IdentityProjection<std::vector<double>> identity;
    identity.project(value);
    REQUIRE(value == original);
    REQUIRE(identity.maximum_leakage(value) == 0.0);

    value[0U] = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_WITH(projector.maximum_leakage(value),
                        Catch::Matchers::StartsWith("constraint leakage norm is nonfinite"));
}

TEST_CASE("shape-less nonempty constraint projectors infer and enforce the ambient layout",
          "[vector-projection][layout][shape-less][validation]") {
    const TaggedOps ops;
    const std::array constraints{TaggedVector{{1.0, 0.0, 0.0}, 7}};
    const OrthonormalConstraintProjector<TaggedVector, TaggedOps> projector(constraints, ops);
    REQUIRE(projector.ambient_dimension() == 3U);
    REQUIRE(projector.rank() == 1U);
    REQUIRE(projector.allowed_dimension() == 2U);

    TaggedVector compatible{{2.0, 3.0, 4.0}, 7};
    projector.project(compatible);
    REQUIRE(compatible.values == std::vector<double>{0.0, 3.0, 4.0});

    TaggedVector incompatible{{2.0, 3.0, 4.0}, 9};
    REQUIRE_THROWS_WITH(projector.project(incompatible),
                        Catch::Matchers::StartsWith("constraint projector vector layout mismatch"));

    const std::array mixed{constraints.front(), incompatible};
    REQUIRE_THROWS_WITH((OrthonormalConstraintProjector<TaggedVector, TaggedOps>(mixed, ops)),
                        Catch::Matchers::StartsWith("constraint projector vector layout mismatch"));
}

TEST_CASE("constraint projector rejects constructible malformed storage and NaN shape norms",
          "[vector-projection][storage][nonfinite][validation]") {
    const std::array<std::vector<double>, 0U> constraints{};
    const std::vector<double> shape{0.0};
    const MalformedStorageOps malformed_ops;
    REQUIRE_THROWS_WITH(
        (OrthonormalConstraintProjector<std::vector<double>, MalformedStorageOps>(
            shape, constraints, malformed_ops)),
        Catch::Matchers::StartsWith("constraint projector has invalid structured scalar storage"));

    const VectorOps ops;
    const std::vector<double> nan_shape{std::numeric_limits<double>::quiet_NaN()};
    REQUIRE_THROWS_WITH(
        (DenseProjector(nan_shape, constraints, ops)),
        Catch::Matchers::StartsWith("constraint projector shape norm is nonfinite"));
}

TEST_CASE("MGS2 small-R SVD projector handles zero dependent and exhausted sets",
          "[vector-projection][rank][mgs2][svd][exhaustion][storage]") {
    VectorOps ops;
    const std::vector<double> shape(4U, 0.0);

    const std::array<std::vector<double>, 0U> empty{};
    const DenseProjector empty_projector(shape, empty, ops);
    REQUIRE(empty_projector.rank() == 0U);
    REQUIRE(empty_projector.allowed_dimension() == 4U);

    const double floor = vibemaquis::solver::constraint_absolute_tolerance;
    const std::array zero_and_boundary{std::vector<double>(4U, 0.0), unit(4U, 0U, floor)};
    const DenseProjector zero_projector(shape, zero_and_boundary, ops);
    REQUIRE(zero_projector.rank() == 0U);
    REQUIRE(zero_projector.diagnostics().absolute_zero_indices == std::vector<std::size_t>{0U, 1U});
    const std::array just_above{
        unit(4U, 0U, std::nextafter(floor, std::numeric_limits<double>::infinity()))};
    const DenseProjector above_floor(shape, just_above, ops);
    REQUIRE(above_floor.rank() == 1U);

    const std::array constraints{unit(4U, 0U), unit(4U, 0U, -3.0), unit(4U, 1U),
                                 std::vector<double>{2.0, -5.0, 0.0, 0.0}};
    const DenseProjector projector(shape, constraints, ops);
    REQUIRE(projector.rank() == 2U);
    REQUIRE(projector.allowed_dimension() == 2U);
    REQUIRE(projector.storage_bytes() == 2U * ops.storage_bytes(shape));
    REQUIRE(projector.diagnostics().maximum_orthonormality_error <= 1.0e-13);

    std::vector<double> value{1.0, -2.0, 3.0, -4.0};
    projector.project(value);
    REQUIRE(std::abs(value[0U]) <= 2.0e-13);
    REQUIRE(std::abs(value[1U]) <= 2.0e-13);
    REQUIRE(value[2U] == Approx(3.0));
    REQUIRE(value[3U] == Approx(-4.0));
    REQUIRE(projector.maximum_leakage(value) <= 2.0e-13);
    const auto once = value;
    projector.project(value);
    for (std::size_t i = 0U; i < value.size(); ++i)
        REQUIRE(value[i] == Approx(once[i]).margin(2.0e-13));

    const std::array full_rank{unit(4U, 0U), unit(4U, 1U), unit(4U, 2U), unit(4U, 3U),
                               std::vector<double>{1.0, 1.0, 1.0, 1.0}};
    const DenseProjector exhausted(shape, full_rank, ops);
    REQUIRE(exhausted.rank() == 4U);
    REQUIRE(exhausted.exhausted());
    REQUIRE(exhausted.allowed_dimension() == 0U);
}

TEST_CASE("column equilibration and max ambient dimension control near-rank decisions",
          "[vector-projection][rank][equilibration][dimension][mutation]") {
    VectorOps ops;
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double delta = std::sqrt(2.0) * 100.0 * epsilon;
    const auto make_constraints = [&](std::size_t n, double first_scale, double second_scale) {
        auto first = unit(n, 0U, first_scale);
        std::vector<double> second(n, 0.0);
        second[0U] = second_scale;
        second[1U] = second_scale * delta;
        return std::array{std::move(first), std::move(second)};
    };

    const std::vector<double> shape32(32U, 0.0);
    const auto ordinary = make_constraints(32U, 1.0, 1.0);
    const DenseProjector projector32(shape32, ordinary, ops);
    REQUIRE(projector32.rank() == 2U);

    const auto scaled = make_constraints(32U, -std::ldexp(1.0, 40), std::ldexp(1.0, -20));
    const DenseProjector scaled_projector(shape32, scaled, ops);
    REQUIRE(scaled_projector.rank() == projector32.rank());
    const std::array permuted{ordinary[1U], ordinary[0U]};
    const DenseProjector permuted_projector(shape32, permuted, ops);
    auto ordinary_action = std::vector<double>(32U, 0.25);
    auto scaled_action = ordinary_action;
    auto permuted_action = ordinary_action;
    projector32.project(ordinary_action);
    scaled_projector.project(scaled_action);
    permuted_projector.project(permuted_action);
    for (std::size_t i = 0U; i < ordinary_action.size(); ++i) {
        REQUIRE(scaled_action[i] == Approx(ordinary_action[i]).margin(5.0e-13));
        REQUIRE(permuted_action[i] == Approx(ordinary_action[i]).margin(5.0e-13));
    }

    // The MGS remainder is above the raw 64ε floor, but σ_min is below the
    // independent absolute SVD threshold while still above the relative-only
    // threshold. Removing max(τ_abs, ...) would incorrectly retain rank two.
    const std::vector<double> shape4(4U, 0.0);
    const double absolute_sensitive_delta = std::sqrt(2.0) * 50.0 * epsilon;
    std::array absolute_sensitive{unit(4U, 0U), unit(4U, 0U)};
    absolute_sensitive[1U][1U] = absolute_sensitive_delta;
    const DenseProjector absolute_projector(shape4, absolute_sensitive, ops);
    REQUIRE(absolute_projector.diagnostics().nequilibrated == 2U);
    REQUIRE(absolute_projector.diagnostics().singular_values.size() == 2U);
    REQUIRE(absolute_projector.diagnostics().singular_values[1U] >
            absolute_projector.diagnostics().relative_tolerance *
                absolute_projector.diagnostics().singular_values[0U]);
    REQUIRE(absolute_projector.diagnostics().singular_values[1U] <=
            vibemaquis::solver::constraint_absolute_tolerance);
    REQUIRE(absolute_projector.rank() == 1U);

    const std::vector<double> shape128(128U, 0.0);
    const auto dimension_sensitive = make_constraints(128U, 1.0, 1.0);
    const DenseProjector projector128(shape128, dimension_sensitive, ops);
    REQUIRE(projector128.rank() == 1U);
    REQUIRE(projector128.diagnostics().relative_tolerance == Approx(128.0 * epsilon));
    REQUIRE(projector128.diagnostics().singular_values.size() == 2U);

    // This classic nearly parallel triple loses O(1e-8) orthogonality under
    // one-pass MGS but returns to roundoff with the required second pass.
    constexpr double mgs_delta = 1.0e-8;
    const std::vector<double> shape3(3U, 0.0);
    const std::array mgs_sensitive{std::vector<double>{1.0, mgs_delta, mgs_delta},
                                   std::vector<double>{1.0, mgs_delta, -mgs_delta},
                                   std::vector<double>{1.0, -mgs_delta, mgs_delta}};
    const DenseProjector mgs2_projector(shape3, mgs_sensitive, ops);
    REQUIRE(mgs2_projector.rank() == 3U);
    REQUIRE(mgs2_projector.diagnostics().maximum_orthonormality_error <= 1.0e-13);
}

TEST_CASE("constraint projector rejects layout and nonfinite data",
          "[vector-projection][layout][nonfinite][cancellation][atomicity]") {
    VectorOps ops;
    const std::vector<double> shape(4U, 0.0);
    const std::array constraint{unit(4U, 0U)};
    const DenseProjector projector(shape, constraint, ops);
    auto malformed = unit(3U, 0U);
    REQUIRE_THROWS_AS(projector.project(malformed), std::invalid_argument);

    const TaggedOps tagged_ops;
    const TaggedVector tagged_shape{{0.0, 0.0, 0.0, 0.0}, 7};
    const std::array tagged_zero{TaggedVector{{0.0, 0.0, 0.0, 0.0}, 7}};
    const OrthonormalConstraintProjector<TaggedVector, TaggedOps> tagged_projector(
        tagged_shape, tagged_zero, tagged_ops);
    REQUIRE(tagged_projector.rank() == 0U);
    TaggedVector incompatible{{1.0, 0.0, 0.0, 0.0}, 9};
    REQUIRE_THROWS_AS(tagged_projector.project(incompatible), std::invalid_argument);

    auto nonfinite = unit(4U, 0U);
    nonfinite[1U] = std::numeric_limits<double>::quiet_NaN();
    const std::array nonfinite_constraints{nonfinite};
    REQUIRE_THROWS(DenseProjector(shape, nonfinite_constraints, ops));
}

TEST_CASE("projection-aware Ritz-aware Davidson contains forbidden components through restart and "
          "fallback",
          "[davidson][vector-projection][restart][fallback][residual][mutation][olsen]") {
    constexpr std::size_t n = 7U;
    VectorOps ops;
    const std::vector<double> shape(n, 0.0);
    const std::array constraints{unit(n, 0U)};
    const DenseProjector projector(shape, constraints, ops);

    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> allowed_matrix((n - 1U) * (n - 1U), 0.0);
    for (std::size_t i = 1U; i < n; ++i) {
        matrix[i + i * n] = 1.0 + 0.3 * static_cast<double>(i - 1U);
        allowed_matrix[(i - 1U) + (i - 1U) * (n - 1U)] = matrix[i + i * n];
        if (i + 1U < n) {
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -0.19;
            allowed_matrix[(i - 1U) + i * (n - 1U)] = -0.19;
            allowed_matrix[i + (i - 1U) * (n - 1U)] = -0.19;
        }
    }
    const std::vector<double> initial{9.0, 0.3, -0.7, 0.2, 0.9, -0.4, 0.6};
    auto controls = params(96, 3U);
    controls.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(3U, 1U, ops.storage_bytes(initial));
    std::size_t napplies = 0U;
    double maximum_apply_input_leakage = 0.0;
    double maximum_supplied_ritz_leakage = 0.0;
    double maximum_supplied_residual_leakage = 0.0;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            maximum_apply_input_leakage =
                std::max(maximum_apply_input_leakage, projector.maximum_leakage(input));
            output = multiply(matrix, n, input);
            output[0U] = 1000.0 + 7.0 * input[1U];
        },
        [&](const auto& residual, double, const auto& ritz) {
            maximum_supplied_ritz_leakage =
                std::max(maximum_supplied_ritz_leakage, projector.maximum_leakage(ritz));
            maximum_supplied_residual_leakage =
                std::max(maximum_supplied_residual_leakage, projector.maximum_leakage(residual));
            auto correction = residual;
            correction[0U] = 1.0e12;
            return correction;
        },
        ops, controls, projector);
    REQUIRE(result.converged());
    REQUIRE(result.niterations == static_cast<int>(napplies));
    REQUIRE(result.niterations > 3);
    REQUIRE(maximum_apply_input_leakage <= 2.0e-13);
    REQUIRE(maximum_supplied_ritz_leakage <= 2.0e-13);
    REQUIRE(maximum_supplied_residual_leakage <= 2.0e-13);
    REQUIRE(projector.maximum_leakage(result.eigenvectors.front()) <= 2.0e-13);
    REQUIRE(result.eigenvalues.front() ==
            Approx(dense_lowest(allowed_matrix, n - 1U)).margin(2.0e-10));

    std::size_t independent_napplies = 0U;
    const double independent = vibemaquis::solver::projected_independent_residual_norm(
        result.eigenvectors.front(), result.eigenvalues.front(),
        [&](const auto& input, auto& output) {
            ++independent_napplies;
            output = multiply(matrix, n, input);
            output[0U] = -1234.0;
        },
        ops, projector);
    REQUIRE(independent_napplies == 1U);
    REQUIRE(independent <= 2.0e-10);

    auto fallback_controls = params(static_cast<int>(n - 1U), n - 1U);
    double maximum_fallback_input_leakage = 0.0;
    const auto fallback = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            maximum_fallback_input_leakage =
                std::max(maximum_fallback_input_leakage, projector.maximum_leakage(input));
            output = multiply(matrix, n, input);
            output[0U] = -999.0;
        },
        [](const auto& residual, double) { return std::vector<double>(residual.size(), 0.0); }, ops,
        fallback_controls, projector);
    REQUIRE(fallback.converged());
    REQUIRE(maximum_fallback_input_leakage <= 2.0e-13);
    REQUIRE(projector.maximum_leakage(fallback.eigenvectors.front()) <= 2.0e-13);
}

TEST_CASE("projected Davidson distinguishes exhaustion collapse and one-dimensional complement",
          "[davidson][vector-projection][exhaustion][collapse][one-dimensional]") {
    VectorOps ops;
    const std::vector<double> shape(4U, 0.0);
    std::size_t napplies = 0U;
    const auto apply = [&](const auto& input, auto& output) {
        ++napplies;
        output = input;
    };

    const std::array exhausted_constraints{unit(4U, 0U), unit(4U, 1U), unit(4U, 2U), unit(4U, 3U)};
    const DenseProjector exhausted(shape, exhausted_constraints, ops);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(std::array{unit(4U, 0U)}), apply,
                          [](const auto& residual, double) { return residual; }, ops, params(4, 4U),
                          exhausted),
                      ConstraintComplementExhausted);
    REQUIRE(napplies == 0U);

    const std::array one_constraint{unit(4U, 0U)};
    const DenseProjector active(shape, one_constraint, ops);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(std::array{unit(4U, 0U)}), apply,
                          [](const auto& residual, double) { return residual; }, ops, params(4, 4U),
                          active),
                      ProjectedVectorCollapsed);
    REQUIRE(napplies == 0U);

    auto boundary = unit(4U, 0U);
    boundary[1U] = vibemaquis::solver::constraint_absolute_tolerance;
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(std::array{boundary}), apply,
                          [](const auto& residual, double) { return residual; }, ops, params(4, 4U),
                          active),
                      ProjectedVectorCollapsed);
    REQUIRE(napplies == 0U);
    boundary[1U] = std::nextafter(vibemaquis::solver::constraint_absolute_tolerance,
                                  std::numeric_limits<double>::infinity());
    const auto above_boundary = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{boundary}), apply,
        [](const auto& residual, double) { return residual; }, ops, params(4, 4U), active);
    REQUIRE(above_boundary.converged());
    REQUIRE(napplies == 1U);

    auto exact_budget = params(2, 2U);
    exact_budget.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(2U, 1U, ops.storage_bytes(shape));
    const auto budgeted = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{unit(4U, 1U)}), apply,
        [](const auto& residual, double) { return residual; }, ops, exact_budget, active);
    REQUIRE(budgeted.converged());
    const auto applies_before_rejection = napplies;
    --*exact_budget.workspace_bytes;
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(std::array{unit(4U, 1U)}), apply,
                          [](const auto& residual, double) { return residual; }, ops, exact_budget,
                          active),
                      std::invalid_argument);
    REQUIRE(napplies == applies_before_rejection);

    const std::array three_constraints{unit(4U, 0U), unit(4U, 1U), unit(4U, 2U)};
    const DenseProjector one_dimensional(shape, three_constraints, ops);
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 2.0, 3.0, 4.0}}),
        apply, [](const auto& residual, double) { return residual; }, ops, params(8, 8U),
        one_dimensional);
    REQUIRE(result.converged());
    REQUIRE(result.niterations == 1);
    REQUIRE(result.eigenvectors.front()[3U] == Approx(1.0));
}

TEST_CASE("block Davidson projects every root through restarts and batched dots",
          "[davidson][multi-root][vector-projection][restart][residual]") {
    struct BatchedOps : VectorOps {
        void dots(std::span<const std::vector<double>* const> vectors,
                  const std::vector<double>& input, std::span<double> output) const {
            REQUIRE(output.size() == vectors.size());
            ++batches;
            for (std::size_t i = 0U; i < vectors.size(); ++i)
                output[i] = dot(*vectors[i], input);
        }
        mutable std::size_t batches = 0U;
    };
    constexpr std::size_t n = 6U;
    const BatchedOps ops;
    const std::vector<double> shape(n, 0.0);
    const std::array constraints{unit(n, 0U), unit(n, 5U)};
    const OrthonormalConstraintProjector<std::vector<double>, BatchedOps> projector(
        shape, constraints, ops);
    const std::vector<double> diagonal{-10.0, 1.0, 2.0, 3.0, 4.0, -20.0};
    const std::array initial{std::vector<double>{7.0, 1.0, 2.0, 3.0, 4.0, -8.0},
                             std::vector<double>{-4.0, 2.0, -1.0, 1.0, 3.0, 9.0}};
    vibemaquis::solver::DavidsonParams controls;
    controls.max_iterations = 1000;
    controls.tolerance = 1.0e-11;
    controls.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(3U, initial.size(), n * sizeof(double));
    std::size_t napplies = 0U;
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            REQUIRE(projector.maximum_leakage(input) <= 1.0e-13);
            ++napplies;
            for (std::size_t i = 0U; i < n; ++i)
                output[i] = diagonal[i] * input[i];
            // H can map allowed directions outside the complement.
            output[0U] += input[1U];
            output[5U] += input[2U];
        },
        [](const auto& residual, double, const auto&) {
            auto correction = residual;
            correction[0U] = 11.0;
            correction[5U] = -13.0;
            return correction;
        },
        ops, controls, projector);
    REQUIRE(solved.converged());
    REQUIRE(solved.nrestarts > 0U);
    REQUIRE(solved.niterations == static_cast<int>(napplies));
    REQUIRE(ops.batches > 0U);
    REQUIRE(solved.eigenvalues[0U] == Approx(1.0).margin(1.0e-12));
    REQUIRE(solved.eigenvalues[1U] == Approx(2.0).margin(1.0e-12));
    for (std::size_t root = 0U; root < initial.size(); ++root) {
        REQUIRE(projector.maximum_leakage(solved.eigenvectors[root]) <= 1.0e-13);
        REQUIRE(solved.residuals[root] <= controls.tolerance);
        REQUIRE(ops.dot(solved.eigenvectors[root], solved.eigenvectors[root]) ==
                Approx(1.0).margin(1.0e-13));
    }
    REQUIRE(std::abs(ops.dot(solved.eigenvectors[0U], solved.eigenvectors[1U])) <= 1.0e-13);
}

TEST_CASE("projectors accept redundant constraints at and above the vector dimension",
          "[projection]") {
    const VectorOps ops;
    for (const std::size_t count : {2U, 3U}) {
        const std::vector<std::vector<double>> constraints(count, {1.0, 0.0});
        const DenseProjector projector(constraints, ops);
        REQUIRE(projector.rank() == 1U);
        REQUIRE(projector.allowed_dimension() == 1U);
    }
}

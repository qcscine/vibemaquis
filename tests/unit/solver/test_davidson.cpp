#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"
#include "solver/davidson.hpp"
#include "solver/eigensolver.hpp"
#include "solver/vector_projection.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// out[i] = ops.dot(*vectors[i], x): Davidson's batched overlaps from the ops' own dot.
template <class Ops, class V>
void dots_by_dot(const Ops& ops, std::span<const V* const> vectors, const V& x,
                 std::span<double> out) {
    for (std::size_t i = 0; i < vectors.size(); ++i)
        out[i] = ops.dot(*vectors[i], x);
}

const vibemaquis::solver::IdentityProjection<std::vector<double>> identity_projection;

struct VectorOps {
    std::vector<double> zero_like(const std::vector<double>& value) const {
        return std::vector<double>(value.size(), 0.0);
    }
    std::vector<double> clone(const std::vector<double>& value) const { return value; }
    double dot(const std::vector<double>& lhs, const std::vector<double>& rhs) const {
        if (lhs.size() != rhs.size())
            throw std::invalid_argument("shape mismatch");
        ++dot_calls;
        double result = 0.0;
        for (std::size_t i = 0; i < lhs.size(); ++i)
            result += lhs[i] * rhs[i];
        return result;
    }
    void axpy(double alpha, const std::vector<double>& input, std::vector<double>& output) const {
        for (std::size_t i = 0; i < input.size(); ++i)
            output[i] += alpha * input[i];
    }
    void scale(double alpha, std::vector<double>& value) const {
        for (auto& element : value)
            element *= alpha;
    }
    std::size_t storage_bytes(const std::vector<double>& value) const noexcept {
        return value.size() * sizeof(double);
    }
    void dots(std::span<const std::vector<double>* const> vectors, const std::vector<double>& x,
              std::span<double> out) const {
        dots_by_dot(*this, vectors, x, out);
    }
    mutable std::size_t dot_calls = 0U;
};

struct RitzGramBiasedOps : VectorOps {
    explicit RitzGramBiasedOps(double bias = 1.0e-10) : off_diagonal_bias(bias) {}

    static std::optional<std::size_t> unit_axis(const std::vector<double>& value) {
        std::optional<std::size_t> axis;
        for (std::size_t i = 0U; i < value.size(); ++i) {
            if (std::abs(value[i]) > 1.0e-12) {
                if (axis || std::abs(std::abs(value[i]) - 1.0) > 1.0e-12)
                    return std::nullopt;
                axis = i;
            }
        }
        return axis;
    }

    void dots(std::span<const std::vector<double>* const> vectors, const std::vector<double>& x,
              std::span<double> out) const {
        dots_by_dot(*this, vectors, x, out);
    }
    double dot(const std::vector<double>& lhs, const std::vector<double>& rhs) const {
        const double exact = VectorOps::dot(lhs, rhs);
        const auto lhs_axis = unit_axis(lhs);
        const auto rhs_axis = unit_axis(rhs);
        return exact + (lhs_axis && rhs_axis && lhs_axis != rhs_axis ? off_diagonal_bias : 0.0);
    }

    double off_diagonal_bias;
};

struct MalformedStorageOps : VectorOps {
    std::size_t storage_bytes(const std::vector<double>& value) const noexcept {
        return value.size() * sizeof(double) - 1U;
    }
};

std::vector<double> multiply(const std::vector<double>& matrix, std::size_t n,
                             const std::vector<double>& input) {
    std::vector<double> result(n, 0.0);
    for (std::size_t column = 0U; column < n; ++column)
        for (std::size_t row = 0U; row < n; ++row)
            result[row] += matrix[row + column * n] * input[column];
    return result;
}

struct DenseEigensystem {
    std::vector<double> values;
    std::vector<double> vectors;
};

DenseEigensystem dense_eigensystem(std::vector<double> matrix, std::size_t n) {
    std::vector<double> vectors(n * n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        vectors[i + i * n] = 1.0;
    for (std::size_t sweep = 0; sweep < 256U * n * n; ++sweep) {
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
            if (k != p && k != q) {
                const double akp = matrix[k + p * n];
                const double akq = matrix[k + q * n];
                matrix[k + p * n] = matrix[p + k * n] = cosine * akp - sine * akq;
                matrix[k + q * n] = matrix[q + k * n] = sine * akp + cosine * akq;
            }
            const double vkp = vectors[k + p * n];
            const double vkq = vectors[k + q * n];
            vectors[k + p * n] = cosine * vkp - sine * vkq;
            vectors[k + q * n] = sine * vkp + cosine * vkq;
        }
        matrix[p + p * n] = app - tangent * apq;
        matrix[q + q * n] = aqq + tangent * apq;
        matrix[p + q * n] = matrix[q + p * n] = 0.0;
    }
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0U; i < n; ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
        return matrix[lhs + lhs * n] < matrix[rhs + rhs * n];
    });
    DenseEigensystem result;
    result.values.resize(n);
    result.vectors.resize(n * n);
    for (std::size_t column = 0U; column < n; ++column) {
        result.values[column] = matrix[order[column] + order[column] * n];
        for (std::size_t row = 0U; row < n; ++row)
            result.vectors[row + column * n] = vectors[row + order[column] * n];
    }
    return result;
}

double dense_lowest(std::vector<double> matrix, std::size_t n) {
    return dense_eigensystem(std::move(matrix), n).values.front();
}

auto preconditioner(const std::vector<double>& diagonal, double absolute_floor = 1.0e-12,
                    double relative_floor = 1.0e-10) {
    return [=](const std::vector<double>& residual, double theta) {
        if (residual.size() != diagonal.size())
            throw std::invalid_argument("diagonal shape mismatch");
        std::vector<double> correction(residual.size(), 0.0);
        for (std::size_t i = 0; i < residual.size(); ++i) {
            if (!std::isfinite(diagonal[i]))
                throw std::runtime_error("non-finite diagonal");
            const double floor =
                std::max(absolute_floor,
                         relative_floor * std::max({1.0, std::abs(theta), std::abs(diagonal[i])}));
            double denominator = theta - diagonal[i];
            if (std::abs(denominator) < floor)
                denominator = std::copysign(floor, denominator == 0.0 ? 1.0 : denominator);
            correction[i] = residual[i] / denominator;
        }
        return correction;
    };
}

vibemaquis::solver::DavidsonParams davidson_params(int niterations) {
    vibemaquis::solver::DavidsonParams params;
    params.max_iterations = niterations;
    params.tolerance = 1.0e-12;
    return params;
}

} // namespace

TEST_CASE("Davidson returns the deterministic lowest orthonormal Ritz block",
          "[davidson][multi-root][solver]") {
    constexpr std::size_t n = 6U;
    constexpr std::size_t nroots = 3U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        matrix[i + i * n] = diagonal[i] = static_cast<double>(i + 1U);
    std::vector<std::vector<double>> initial{
        {1.0, 0.2, -0.1, 0.3, 0.4, -0.2},
        {-0.2, 1.0, 0.3, 0.1, -0.4, 0.2},
        {0.1, -0.3, 1.0, 0.2, 0.1, 0.5},
    };
    VectorOps ops;
    std::size_t napplies = 0U;
    auto params = davidson_params(static_cast<int>(n));
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params);
    // Immutable basis/image projected products are cached between block appends.
    REQUIRE(ops.dot_calls <= 144U);
    REQUIRE(solved.converged());
    REQUIRE(solved.niterations == static_cast<int>(napplies));
    REQUIRE(solved.eigenvalues.size() == nroots);
    for (std::size_t root = 0U; root < nroots; ++root) {
        REQUIRE_THAT(solved.eigenvalues[root],
                     Catch::Matchers::WithinAbs(static_cast<double>(root + 1U), 1.0e-11));
        REQUIRE(solved.residuals[root] <= 1.0e-11);
        for (std::size_t other = 0U; other <= root; ++other)
            REQUIRE_THAT(ops.dot(solved.eigenvectors[root], solved.eigenvectors[other]),
                         Catch::Matchers::WithinAbs(root == other ? 1.0 : 0.0, 1.0e-11));
    }
}

TEST_CASE("Davidson dispatches each root through its Ritz-aware policy",
          "[davidson][multi-root][solver][olsen][telemetry]") {
    constexpr std::size_t n = 4U;
    const std::vector<double> matrix{1.0, 0.2, 0.0, 0.0, 0.2, 2.0, 0.1, 0.0,
                                     0.0, 0.1, 3.0, 0.2, 0.0, 0.0, 0.2, 4.0};
    const std::vector<std::vector<double>> initial{{1.0, 0.2, 0.1, -0.1}, {-0.2, 1.0, 0.3, 0.2}};
    VectorOps ops;
    std::size_t napplies = 0U;
    std::size_t npreconditions = 0U;
    std::vector<double> preconditioned_values;
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        [&](const auto& residual, double value, const auto& ritz) {
            ++npreconditions;
            preconditioned_values.push_back(value);
            REQUIRE_THAT(ops.dot(ritz, ritz), Catch::Matchers::WithinAbs(1.0, 1.0e-12));
            const auto image = multiply(matrix, n, ritz);
            REQUIRE_THAT(ops.dot(ritz, image), Catch::Matchers::WithinAbs(value, 1.0e-12));
            auto expected_residual = image;
            ops.axpy(-value, ritz, expected_residual);
            for (std::size_t i = 0U; i < n; ++i)
                REQUIRE_THAT(residual[i],
                             Catch::Matchers::WithinAbs(expected_residual[i], 1.0e-12));
            return residual;
        },
        ops, davidson_params(8));
    REQUIRE(solved.converged());
    REQUIRE(npreconditions > 1U);
    REQUIRE(preconditioned_values[0] != preconditioned_values[1]);
    REQUIRE(solved.niterations == static_cast<int>(napplies));
    REQUIRE(solved.max_nwork_vectors == 9U);
}

TEST_CASE("default Davidson restarts at the bounded live basis",
          "[davidson][multi-root][solver][restart][iteration-limit]") {
    constexpr std::size_t n = 110U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 2.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = 2.0;
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -1.0;
    }
    std::vector<std::vector<double>> initial(1U, std::vector<double>(n));
    for (std::size_t i = 0U; i < n; ++i)
        initial.front()[i] = 0.2 + 0.03 * static_cast<double>((7U * i + 3U) % 13U);
    auto params = davidson_params(100);
    params.tolerance = 1.0e-30;
    VectorOps ops;
    std::size_t napplies = 0U;
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params);
    REQUIRE(solved.niterations == 100);
    REQUIRE(napplies == 100U);
    REQUIRE(solved.nrestarts > 0U);
    REQUIRE(solved.max_nbasis_vectors == vibemaquis::solver::davidson_default_basis_capacity);
}

TEST_CASE("Davidson rejects asymmetric projections and nonfinite corrections",
          "[davidson][multi-root][solver][validation][nonfinite]") {
    const std::vector<std::vector<double>> initial{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    VectorOps ops;
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(initial),
            [](const auto& input, auto& output) {
                output = input[0U] == 1.0 ? std::vector<double>{1.0, 0.0, 0.0}
                                          : std::vector<double>{1.0, 2.0, 0.0};
            },
            [](const auto& residual, double) { return residual; }, ops, davidson_params(3)),
        Catch::Matchers::StartsWith("Davidson projected matrix is materially asymmetric"));

    const std::vector<double> symmetric{1.0, 0.0, 0.2, 0.0, 2.0, 0.3, 0.2, 0.3, 3.0};
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(initial),
            [&](const auto& input, auto& output) { output = multiply(symmetric, 3U, input); },
            [](const auto& residual, double) {
                return std::vector<double>(residual.size(),
                                           std::numeric_limits<double>::quiet_NaN());
            },
            ops, davidson_params(3)),
        Catch::Matchers::StartsWith("Davidson correction norm is invalid"));
}

TEST_CASE("Davidson reports breakdown when the space leaves no room to expand",
          "[davidson][solver][breakdown]") {
    // Two roots of a two-dimensional problem fill the basis; a tolerance below rounding cannot
    // be met, and there is no direction left to add.
    const std::vector<double> matrix{1.0, 0.3, 0.3, 2.0};
    const std::vector<std::vector<double>> initial{{1.0, 0.2}, {-0.2, 1.0}};
    VectorOps ops;
    auto params = davidson_params(8);
    params.tolerance = 1.0e-300;
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) { output = multiply(matrix, 2U, input); },
        [](const auto& residual, double) { return residual; }, ops, params);
    REQUIRE(solved.status == vibemaquis::solver::SolveStatus::breakdown);
    REQUIRE_FALSE(solved.converged());
    // The Ritz pairs are still the exact eigenpairs of the full space.
    const double centre = 1.5, half = std::sqrt(0.25 + 0.09);
    REQUIRE_THAT(solved.eigenvalues[0], Catch::Matchers::WithinAbs(centre - half, 1.0e-14));
    REQUIRE_THAT(solved.eigenvalues[1], Catch::Matchers::WithinAbs(centre + half, 1.0e-14));
}

TEST_CASE("Davidson rejects an operator that returns nonfinite values",
          "[davidson][solver][validation][nonfinite]") {
    const std::vector<std::vector<double>> initial{{1.0, 0.0, 0.0}};
    VectorOps ops;
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(initial),
            [](const auto& input, auto& output) {
                output =
                    std::vector<double>(input.size(), std::numeric_limits<double>::quiet_NaN());
            },
            [](const auto& residual, double) { return residual; }, ops, davidson_params(3)),
        Catch::Matchers::StartsWith("Davidson projected matrix is non-finite"));
}

TEST_CASE("Davidson rejects an insufficient exact workspace before apply",
          "[davidson][multi-root][solver][resources][budget]") {
    constexpr std::size_t nroots = 2U;
    const std::vector<std::vector<double>> initial{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}};
    auto params = davidson_params(4);
    params.workspace_bytes = vibemaquis::solver::davidson_workspace_bytes(
        nroots + 1U, nroots, initial.front().size() * sizeof(double));
    --*params.workspace_bytes;
    VectorOps ops;
    std::size_t napplies = 0U;
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(initial),
                          [&](const auto&, auto&) { ++napplies; },
                          [](const auto& residual, double) { return residual; }, ops, params),
                      std::invalid_argument);
    REQUIRE(napplies == 0U);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_workspace_bytes(
                          std::numeric_limits<std::size_t>::max(), 1U, sizeof(double)),
                      std::overflow_error);
}

TEST_CASE("Davidson cluster canonicalization uses the shared Householder basis",
          "[davidson][solver][canonical]") {
    constexpr std::size_t n = 4U;
    const std::array spectrum{1.0, 1.0, 2.0, 3.0};
    for (const double angle : {0.37, -0.37}) {
        std::vector<double> vectors(n * n);
        vectors[0U] = vectors[2U + 2U * n] = std::cos(angle);
        vectors[2U] = -std::sin(angle);
        vectors[2U * n] = std::sin(angle);
        vectors[1U + n] = 1.0;
        vectors[3U + 3U * n] = -1.0;
        // The unit axis e1 pivots first; the remaining cluster direction is (cos, 0, -sin, 0).
        const std::array expected{
            std::array{0.0, 1.0, 0.0, 0.0}, std::array{std::cos(angle), 0.0, -std::sin(angle), 0.0},
            std::array{std::sin(angle), 0.0, std::cos(angle), 0.0}, std::array{0.0, 0.0, 0.0, 1.0}};
        vibemaquis::solver::davidson_detail::canonicalize_clusters(spectrum, vectors, n);
        for (std::size_t column = 0U; column < n; ++column)
            for (std::size_t row = 0U; row < n; ++row)
                REQUIRE_THAT(vectors[row + column * n],
                             Catch::Matchers::WithinAbs(expected[column][row], 1.0e-14));
        for (std::size_t a = 0U; a < n; ++a)
            for (std::size_t b = 0U; b < n; ++b) {
                double dot = 0.0;
                for (std::size_t row = 0U; row < n; ++row)
                    dot += vectors[row + a * n] * vectors[row + b * n];
                REQUIRE_THAT(dot, Catch::Matchers::WithinAbs(double(a == b), 1.0e-14));
            }
    }
}

TEST_CASE("Davidson cluster rank loss retains projected problem context",
          "[davidson][solver][canonical]") {
    const std::array spectrum{0.0, 1.0, 1.0, 3.0};
    std::vector<double> vectors(16U, 0.0);
    vectors[1U + 4U] = vectors[1U + 8U] = 1.0;
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::davidson_detail::canonicalize_clusters(spectrum, vectors, 4U),
        Catch::Matchers::ContainsSubstring("Davidson projected problem, cluster offset=1") &&
            Catch::Matchers::ContainsSubstring("cluster size=2, extent=4"));
}

TEST_CASE("Davidson deterministically resolves an exact lowest cluster",
          "[davidson][multi-root][solver][degenerate]") {
    constexpr std::size_t n = 4U;
    std::vector<double> matrix(n * n, 0.0);
    const std::vector<double> diagonal{1.0, 1.0, 2.0, 3.0};
    for (std::size_t i = 0U; i < n; ++i)
        matrix[i + i * n] = diagonal[i];
    const std::vector<std::vector<double>> initial{{1.0, 0.3, 0.2, 0.1}, {-0.2, 1.0, 0.1, 0.4}};
    VectorOps ops;
    const auto solve = [&] {
        return vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(initial),
            [&](const auto& input, auto& output) { output = multiply(matrix, n, input); },
            preconditioner(diagonal), ops, davidson_params(16));
    };
    const auto first = solve();
    const auto repeated = solve();
    REQUIRE(first.converged());
    REQUIRE(repeated.converged());
    REQUIRE(first.eigenvectors == repeated.eigenvectors);
    for (std::size_t root = 0U; root < 2U; ++root) {
        REQUIRE_THAT(first.eigenvalues[root], Catch::Matchers::WithinAbs(1.0, 1.0e-12));
        REQUIRE_THAT(first.eigenvectors[root][2], Catch::Matchers::WithinAbs(0.0, 1.0e-12));
        REQUIRE_THAT(first.eigenvectors[root][3], Catch::Matchers::WithinAbs(0.0, 1.0e-12));
    }
}

TEST_CASE("Davidson canonically orders mixed lowest clusters",
          "[davidson][multi-root][solver][clustered][determinism]") {
    constexpr std::size_t n = 4U;
    constexpr std::size_t nroots = 3U;
    const std::vector<std::vector<double>> initial{
        {1.0, 0.3, 0.2, 0.1}, {-0.2, 1.0, 0.1, 0.4}, {0.2, -0.1, 1.0, 0.3}};
    struct Case {
        const char* name;
        std::array<double, n> diagonal;
        std::size_t clustered_roots;
    };
    constexpr std::array cases{
        Case{"partially degenerate", {1.0, 1.0, 2.0, 4.0}, 2U},
        Case{"near-degenerate", {1.0, 1.0 + 8.0e-15, 2.0, 4.0}, 2U},
        Case{"nondegenerate", {1.0, 1.25, 2.0, 4.0}, 1U},
    };

    for (const auto& test : cases) {
        DYNAMIC_SECTION(test.name) {
            std::vector<double> matrix(n * n, 0.0);
            for (std::size_t i = 0U; i < n; ++i)
                matrix[i + i * n] = test.diagonal[i];
            const std::vector<double> diagonal(test.diagonal.begin(), test.diagonal.end());
            VectorOps ops;
            const auto solve = [&] {
                return vibemaquis::solver::davidson_lowest(
                    std::span<const std::vector<double>>(initial),
                    [&](const auto& input, auto& output) { output = multiply(matrix, n, input); },
                    preconditioner(diagonal), ops, davidson_params(12));
            };
            const auto first = solve();
            const auto repeated = solve();

            REQUIRE(first.converged());
            REQUIRE(repeated.converged());
            REQUIRE(first.eigenvalues == repeated.eigenvalues);
            REQUIRE(first.eigenvectors == repeated.eigenvectors);
            REQUIRE(first.residuals == repeated.residuals);
            for (std::size_t root = 0U; root < nroots; ++root) {
                REQUIRE_THAT(first.eigenvalues[root],
                             Catch::Matchers::WithinAbs(test.diagonal[root], 2.0e-12));
                if (root != 0U)
                    REQUIRE(first.eigenvalues[root - 1U] <= first.eigenvalues[root]);
                REQUIRE(first.residuals[root] <= 2.0e-12);
                auto residual = multiply(matrix, n, first.eigenvectors[root]);
                ops.axpy(-first.eigenvalues[root], first.eigenvectors[root], residual);
                REQUIRE(std::sqrt(ops.dot(residual, residual)) <= 2.0e-12);
                for (std::size_t other = 0U; other <= root; ++other)
                    REQUIRE_THAT(ops.dot(first.eigenvectors[root], first.eigenvectors[other]),
                                 Catch::Matchers::WithinAbs(root == other ? 1.0 : 0.0, 2.0e-12));
            }

            for (std::size_t axis = 0U; axis < test.clustered_roots; ++axis)
                for (std::size_t coordinate = 0U; coordinate < n; ++coordinate) {
                    double projector = 0.0;
                    for (std::size_t root = 0U; root < test.clustered_roots; ++root)
                        projector +=
                            first.eigenvectors[root][axis] * first.eigenvectors[root][coordinate];
                    REQUIRE_THAT(projector, Catch::Matchers::WithinAbs(
                                                axis == coordinate ? 1.0 : 0.0, 2.0e-12));
                }
        }
    }
}

TEST_CASE("Davidson observes all five Ritz Gram-repair work blocks",
          "[davidson][multi-root][solver][resources]") {
    constexpr std::size_t n = 4U;
    constexpr std::size_t nroots = 2U;
    const std::vector<double> diagonal{1.0, 2.0, 3.0, 4.0};
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        matrix[i + i * n] = diagonal[i];
    const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
    const std::vector<std::vector<double>> initial{{inverse_sqrt_two, inverse_sqrt_two, 0.0, 0.0},
                                                   {inverse_sqrt_two, -inverse_sqrt_two, 0.0, 0.0}};
    auto params = davidson_params(8);
    params.tolerance = 1.0e-8;
    RitzGramBiasedOps ops;
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) { output = multiply(matrix, n, input); },
        preconditioner(diagonal), ops, params);
    REQUIRE(solved.converged());
    REQUIRE(solved.max_nwork_vectors == 5U * nroots);
}

TEST_CASE("Davidson never skips a nonmultiple cumulative apply cap",
          "[davidson][multi-root][solver][iterations]") {
    constexpr std::size_t n = 8U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 2.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = 2.0;
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -0.5;
    }
    std::vector<std::vector<double>> initial(3U, std::vector<double>(n, 0.0));
    for (std::size_t root = 0U; root < initial.size(); ++root)
        for (std::size_t i = 0U; i < n; ++i)
            initial[root][i] = std::pow(static_cast<double>(i + 1U), static_cast<double>(root));
    auto params = davidson_params(5);
    params.tolerance = 1.0e-30;
    VectorOps ops;
    std::size_t napplies = 0U;
    const auto solved = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params);
    REQUIRE(solved.status == vibemaquis::solver::SolveStatus::max_iterations);
    REQUIRE(solved.niterations == 5);
    REQUIRE(napplies == 5U);
}

TEST_CASE("forced-restart Davidson matches dense lowest-k subspaces",
          "[davidson][multi-root][solver][restart][dense]") {
    const auto verify = [](const std::vector<double>& matrix, std::size_t n, std::size_t nroots,
                           std::size_t maximum_basis) {
        std::vector<double> diagonal(n, 0.0);
        for (std::size_t i = 0U; i < n; ++i)
            diagonal[i] = matrix[i + i * n];
        std::vector<std::vector<double>> initial(nroots, std::vector<double>(n, 0.0));
        for (std::size_t root = 0U; root < nroots; ++root)
            for (std::size_t i = 0U; i < n; ++i)
                initial[root][i] =
                    0.3 + static_cast<double>(((root + 2U) * (i + 1U) + 3U * root) % 11U);
        auto params = davidson_params(256);
        params.workspace_bytes =
            vibemaquis::solver::davidson_workspace_bytes(maximum_basis, nroots, n * sizeof(double));
        params.tolerance = 2.0e-10;
        VectorOps ops;
        std::size_t napplies = 0U;
        const auto solved = vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(initial),
            [&](const auto& input, auto& output) {
                ++napplies;
                output = multiply(matrix, n, input);
            },
            preconditioner(diagonal), ops, params);
        const auto dense = dense_eigensystem(matrix, n);
        REQUIRE(solved.converged());
        REQUIRE(solved.nrestarts >= 2U);
        REQUIRE(solved.niterations == static_cast<int>(napplies));
        REQUIRE(solved.max_nbasis_vectors == maximum_basis);
        REQUIRE(solved.max_nwork_vectors ==
                std::max(4U * nroots + 1U,
                         3U * nroots + 2U * vibemaquis::solver::davidson_retained_count(
                                                maximum_basis, nroots)));
        for (std::size_t root = 0U; root < nroots; ++root) {
            REQUIRE_THAT(solved.eigenvalues[root],
                         Catch::Matchers::WithinAbs(dense.values[root], 3.0e-9));
            double contained = 0.0;
            for (std::size_t oracle = 0U; oracle < nroots; ++oracle) {
                double overlap = 0.0;
                for (std::size_t i = 0U; i < n; ++i)
                    overlap += solved.eigenvectors[root][i] * dense.vectors[i + oracle * n];
                contained = std::fma(overlap, overlap, contained);
            }
            REQUIRE_THAT(contained, Catch::Matchers::WithinAbs(1.0, 2.0e-8));
        }
    };

    constexpr std::size_t n = 12U;
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = 1.0 + 0.17 * static_cast<double>(i);
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -0.23;
        if (i + 2U < n)
            matrix[i + (i + 2U) * n] = matrix[i + 2U + i * n] = 0.04;
    }
    DYNAMIC_SECTION("R=1 compatibility") {
        verify(matrix, n, 1U, 3U);
    }
    DYNAMIC_SECTION("R=4 lowest subspace") {
        verify(matrix, n, 4U, 6U);
    }

    constexpr std::size_t degenerate_n = 10U;
    std::vector<double> orthogonal(degenerate_n * degenerate_n, 0.0);
    const double factor = std::sqrt(2.0 / static_cast<double>(degenerate_n + 1U));
    for (std::size_t column = 0U; column < degenerate_n; ++column)
        for (std::size_t row = 0U; row < degenerate_n; ++row)
            orthogonal[row + column * degenerate_n] =
                factor * std::sin(static_cast<double>((row + 1U) * (column + 1U)) *
                                  std::acos(-1.0) / static_cast<double>(degenerate_n + 1U));
    const std::array<double, degenerate_n> spectrum{1.0, 1.0, 1.6, 2.1, 2.8,
                                                    3.4, 4.2, 5.1, 6.1, 7.2};
    auto scaled_orthogonal = orthogonal;
    for (std::size_t column = 0U; column < degenerate_n; ++column)
        REQUIRE_NOTHROW(vm::linalg::scale(
            spectrum[column], vm::linalg::VectorView<double>{
                                  scaled_orthogonal.data() + column * degenerate_n, degenerate_n}));
    std::vector<double> degenerate(degenerate_n * degenerate_n, 0.0);
    REQUIRE_NOTHROW(vm::linalg::gemm(
        1.0, vm::linalg::column_major_view(scaled_orthogonal.data(), degenerate_n, degenerate_n),
        vm::linalg::transpose(
            vm::linalg::column_major_view(orthogonal.data(), degenerate_n, degenerate_n)),
        0.0, vm::linalg::column_major_view(degenerate.data(), degenerate_n, degenerate_n)));
    DYNAMIC_SECTION("exactly degenerate lowest subspace") {
        verify(degenerate, degenerate_n, 2U, 4U);
    }
}

TEST_CASE("Davidson dispatches Ritz-aware policies without extra operator applies",
          "[davidson][solver][olsen][telemetry]") {
    constexpr std::size_t n = 3U;
    const std::vector<double> matrix{1.0, 0.2, 0.0, 0.2, 2.0, -0.1, 0.0, -0.1, 3.0};
    VectorOps ops;
    std::size_t napplies = 0U;
    std::size_t npreconditions = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{0.7, -0.2, 0.4}}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        [&](const auto& residual, double, const auto& ritz) {
            ++npreconditions;
            REQUIRE_THAT(ops.dot(ritz, ritz), Catch::Matchers::WithinAbs(1.0, 1.0e-12));
            return residual;
        },
        ops, davidson_params(static_cast<int>(n)), identity_projection);
    REQUIRE(result.converged());
    REQUIRE(npreconditions == napplies - 1U);
    REQUIRE(result.niterations == static_cast<int>(napplies));
    REQUIRE_THAT(result.eigenvalues.front(),
                 Catch::Matchers::WithinAbs(dense_lowest(matrix, n), 1.0e-12));
}

TEST_CASE("Davidson agrees with analytic and test-owned dense roots", "[davidson][dense][solver]") {
    constexpr std::size_t n = 10U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 2.0);
    for (std::size_t i = 0; i < n; ++i) {
        matrix[i + i * n] = 2.0;
        if (i + 1U < n) {
            matrix[i + (i + 1U) * n] = -1.0;
            matrix[i + 1U + i * n] = -1.0;
        }
    }
    std::vector<double> initial(n);
    for (std::size_t i = 0; i < n; ++i)
        initial[i] = 1.0 + 0.3 * static_cast<double>(i) - 0.07 * static_cast<double>(i * i);
    VectorOps ops;
    std::size_t davidson_napplies = 0U;
    const auto davidson = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++davidson_napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, davidson_params(static_cast<int>(n)), identity_projection);
    const double analytic = 2.0 - 2.0 * std::cos(std::acos(-1.0) / static_cast<double>(n + 1U));
    const double dense = dense_lowest(matrix, n);
    REQUIRE_THAT(dense, Catch::Matchers::WithinAbs(analytic, 2.0e-14));
    REQUIRE(davidson.converged());
    REQUIRE(davidson.niterations == static_cast<int>(davidson_napplies));
    REQUIRE_THAT(davidson.eigenvalues.front(), Catch::Matchers::WithinAbs(analytic, 1.0e-10));
    auto checked = multiply(matrix, n, davidson.eigenvectors.front());
    ops.axpy(-davidson.eigenvalues.front(), davidson.eigenvectors.front(), checked);
    REQUIRE(std::sqrt(ops.dot(checked, checked)) <= 1.0e-10);
}

TEST_CASE("Ritz-aware Davidson supplies the retained Ritz through forced restarts",
          "[davidson][solver][restart][olsen][determinism][telemetry]") {
    constexpr std::size_t n = 6U;
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = 1.0 + 0.2 * static_cast<double>(i);
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -0.17;
    }
    const std::vector<double> initial{0.7, -0.2, 0.4, 0.1, -0.5, 0.3};
    VectorOps ops;
    auto controls = davidson_params(7);
    controls.tolerance = 1.0e-30;
    controls.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(2U, 1U, ops.storage_bytes(initial));
    std::array<std::vector<std::vector<double>>, 2U> traces;
    std::array<std::size_t, 2U> npreconditions{};
    std::array<vibemaquis::solver::EigensolverResult<std::vector<double>>, 2U> results;
    for (std::size_t repetition = 0U; repetition < results.size(); ++repetition)
        results[repetition] = vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(std::array{initial}),
            [&](const auto& input, auto& output) {
                traces[repetition].push_back(input);
                output = multiply(matrix, n, input);
            },
            [&](const auto& residual, double, const auto& ritz) {
                ++npreconditions[repetition];
                REQUIRE(ritz.size() == n);
                REQUIRE_THAT(ops.dot(ritz, ritz), Catch::Matchers::WithinAbs(1.0, 1.0e-12));
                return residual;
            },
            ops, controls, identity_projection);
    REQUIRE(results[0].status == vibemaquis::solver::SolveStatus::max_iterations);
    REQUIRE(results[1].status == results[0].status);
    REQUIRE(results[0].niterations == controls.max_iterations);
    REQUIRE(npreconditions[0] == static_cast<std::size_t>(controls.max_iterations - 1));
    REQUIRE(npreconditions == std::array<std::size_t, 2U>{6U, 6U});
    REQUIRE(traces[0] == traces[1]);
    REQUIRE(results[0].eigenvalues.front() == results[1].eigenvalues.front());
    REQUIRE(results[0].residuals.front() == results[1].residuals.front());
}

TEST_CASE("thick-restarted Davidson converges against the dense oracle",
          "[davidson][solver][restart][dense]") {
    constexpr std::size_t n = 12U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        diagonal[i] = 1.0 + 0.17 * static_cast<double>(i);
        matrix[i + i * n] = diagonal[i];
        if (i + 1U < n) {
            matrix[i + (i + 1U) * n] = -0.23;
            matrix[i + 1U + i * n] = -0.23;
        }
        if (i + 2U < n) {
            matrix[i + (i + 2U) * n] = 0.04;
            matrix[i + 2U + i * n] = 0.04;
        }
    }
    std::vector<double> initial(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        initial[i] = 0.2 + 0.11 * static_cast<double>((3U * i + 1U) % 7U);
    VectorOps ops;
    auto params = davidson_params(64);
    params.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(4U, 1U, ops.storage_bytes(initial));
    params.tolerance = 1.0e-11;
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(result.converged());
    REQUIRE(result.niterations == static_cast<int>(napplies));
    REQUIRE(result.niterations > 4);
    REQUIRE_THAT(result.eigenvalues.front(),
                 Catch::Matchers::WithinAbs(dense_lowest(matrix, n), 2.0e-10));
    auto checked = multiply(matrix, n, result.eigenvectors.front());
    ops.axpy(-result.eigenvalues.front(), result.eigenvectors.front(), checked);
    REQUIRE(std::sqrt(ops.dot(checked, checked)) <= 2.0e-10);
}

TEST_CASE("thick-restarted Davidson repeats its exact apply trace",
          "[davidson][solver][restart][determinism][telemetry]") {
    constexpr std::size_t n = 8U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        diagonal[i] = 0.8 + 0.3 * static_cast<double>(i);
        matrix[i + i * n] = diagonal[i];
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -0.19;
    }
    const std::vector<double> initial{0.4, -0.7, 0.2, 0.9, -0.3, 0.6, 0.1, -0.5};
    VectorOps ops;
    auto params = davidson_params(48);
    params.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(3U, 1U, ops.storage_bytes(initial));
    params.tolerance = 1.0e-11;
    std::array<std::vector<std::vector<double>>, 2U> traces;
    std::array<vibemaquis::solver::EigensolverResult<std::vector<double>>, 2U> results;
    for (std::size_t repetition = 0U; repetition < results.size(); ++repetition)
        results[repetition] = vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(std::array{initial}),
            [&](const auto& input, auto& output) {
                traces[repetition].push_back(input);
                output = multiply(matrix, n, input);
            },
            preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(results[0].converged());
    REQUIRE(results[1].converged());
    REQUIRE(results[0].niterations > 3);
    REQUIRE(traces[0] == traces[1]);
    REQUIRE(results[0].niterations == results[1].niterations);
    REQUIRE(results[0].eigenvalues.front() == results[1].eigenvalues.front());
    REQUIRE(results[0].residuals.front() == results[1].residuals.front());
    REQUIRE(results[0].eigenvectors.front() == results[1].eigenvectors.front());
}

TEST_CASE("Davidson counts the maximum iteration cap across restarts",
          "[davidson][solver][restart][iteration-limit][telemetry]") {
    constexpr std::size_t n = 6U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        diagonal[i] = 1.0 + static_cast<double>(i);
        matrix[i + i * n] = diagonal[i];
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = 0.2;
    }
    VectorOps ops;
    auto params = davidson_params(7);
    params.workspace_bytes = vibemaquis::solver::davidson_workspace_bytes(
        2U, 1U, ops.storage_bytes(std::vector<double>{0.3, 0.5, -0.7, 0.2, 0.9, -0.4}));
    params.tolerance = 1.0e-30;
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(
            std::array{std::vector<double>{0.3, 0.5, -0.7, 0.2, 0.9, -0.4}}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::max_iterations);
    REQUIRE(result.niterations == params.max_iterations);
    REQUIRE(napplies == static_cast<std::size_t>(params.max_iterations));
    REQUIRE(result.niterations > 2);
}

TEST_CASE("default thick-restarted Davidson accepts more than 256 cumulative applications",
          "[davidson][solver][restart][iteration-limit][telemetry]") {
    REQUIRE(vibemaquis::solver::DavidsonParams{}.max_iterations ==
            vibemaquis::solver::davidson_default_max_iterations);
    REQUIRE(vibemaquis::solver::EigensolverConfiguration{}.max_iterations ==
            vibemaquis::solver::davidson_default_max_iterations);
    REQUIRE(vibemaquis::solver::davidson_default_max_iterations == 1000);
    REQUIRE(vibemaquis::solver::davidson_default_basis_capacity == 50U);
    constexpr std::size_t n = 300U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 2.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = diagonal[i];
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = -1.0;
    }
    std::vector<double> initial(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        initial[i] = 0.2 + 0.03 * static_cast<double>((7U * i + 3U) % 13U);
    VectorOps ops;
    REQUIRE(vibemaquis::solver::davidson_basis_capacity(257U, n, 1U, ops.storage_bytes(initial)) ==
            vibemaquis::solver::davidson_default_basis_capacity);
    auto params = davidson_params(257);
    params.tolerance = 1.0e-30;
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::max_iterations);
    REQUIRE(result.niterations == 257);
    REQUIRE(napplies == 257U);
    REQUIRE(result.niterations > 256);
}

TEST_CASE("Davidson honors the capacity-four thick-restart live-budget boundary",
          "[davidson][solver][restart][storage][budget]") {
    constexpr std::size_t n = 5U;
    const std::vector<double> initial{0.3, 0.5, -0.7, 0.2, 0.9};
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = diagonal[i] = 1.0 + static_cast<double>(i);
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = 0.2;
    }
    VectorOps ops;
    auto params = davidson_params(5);
    params.tolerance = 1.0e-30;
    params.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(4U, 1U, ops.storage_bytes(initial));
    REQUIRE(*params.workspace_bytes == 1176U + vm::linalg::pivoted_qr_workspace_bytes(4U, 4U));
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::max_iterations);
    REQUIRE(result.niterations == params.max_iterations);
    REQUIRE(napplies == 5U);
}

TEST_CASE("Davidson workspace helpers reject invalid and overflowing dimensions",
          "[davidson][multi-root][solver][storage][validation]") {
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::checked_davidson_add(std::numeric_limits<std::size_t>::max(), 1U),
        Catch::Matchers::StartsWith("Davidson workspace size overflows"));
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_projected_host_bytes(0U, 1U),
                        Catch::Matchers::StartsWith("Davidson workspace dimensions are invalid"));
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_workspace_bytes(0U, 1U, 1U),
                        Catch::Matchers::StartsWith("Davidson workspace dimensions are invalid"));
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_workspace_bytes(1U, 0U, 1U),
                        Catch::Matchers::StartsWith("Davidson workspace dimensions are invalid"));
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_workspace_bytes(1U, 1U, 0U),
                        Catch::Matchers::StartsWith("Davidson workspace dimensions are invalid"));
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_workspace_bytes(1U, 2U, 1U),
                        Catch::Matchers::StartsWith("Davidson workspace dimensions are invalid"));
}

TEST_CASE("Davidson projected cache preserves values across growth and clears",
          "[davidson][solver][storage][cache][validation]") {
    vibemaquis::solver::DynamicProjectedCache cache;
    cache.grow(2U);
    cache(0U, 0U) = 1.25;
    cache(1U, 0U) = -2.5;
    cache(0U, 1U) = 3.75;
    cache(1U, 1U) = -4.0;

    const auto& const_cache = cache;
    REQUIRE(const_cache(0U, 0U) == 1.25);
    REQUIRE(const_cache(1U, 0U) == -2.5);
    REQUIRE(const_cache(0U, 1U) == 3.75);
    REQUIRE(const_cache(1U, 1U) == -4.0);

    cache.grow(3U);
    REQUIRE(const_cache(0U, 0U) == 1.25);
    REQUIRE(const_cache(1U, 0U) == -2.5);
    REQUIRE(const_cache(0U, 1U) == 3.75);
    REQUIRE(const_cache(1U, 1U) == -4.0);
    REQUIRE(const_cache(2U, 0U) == 0.0);
    REQUIRE(const_cache(0U, 2U) == 0.0);
    REQUIRE(const_cache(2U, 2U) == 0.0);
    REQUIRE_THROWS_WITH(cache.grow(3U),
                        Catch::Matchers::StartsWith("Davidson projected cache dimension mismatch"));
    REQUIRE_THROWS_WITH(cache.grow(2U),
                        Catch::Matchers::StartsWith("Davidson projected cache dimension mismatch"));

    cache.clear();
    cache.grow(1U);
    REQUIRE(const_cache(0U, 0U) == 0.0);

    const auto max_count = std::vector<double>{}.max_size();
    auto oversized_dimension =
        static_cast<std::size_t>(std::sqrt(static_cast<long double>(max_count))) + 1U;
    while (oversized_dimension <= max_count / oversized_dimension)
        ++oversized_dimension;
    REQUIRE(oversized_dimension <= std::numeric_limits<std::size_t>::max() / oversized_dimension);
    REQUIRE_THROWS_WITH(
        cache.grow(oversized_dimension),
        Catch::Matchers::StartsWith("Davidson projected cache exceeds container capacity"));
}

TEST_CASE("Davidson sizing helpers provide checked admission upper bounds",
          "[davidson][multi-root][solver][storage][budget][validation][restart]") {
    constexpr std::size_t vector_bytes = 4U * sizeof(double);
    REQUIRE(vibemaquis::solver::davidson_retained_count(2U, 1U) == 1U);
    REQUIRE(vibemaquis::solver::davidson_workspace_full_vector_allowance(2U, 1U) == 9U);
    REQUIRE(vibemaquis::solver::davidson_workspace_full_vector_allowance(2U, 1U) == 9U);
    REQUIRE(vibemaquis::solver::davidson_projected_host_bytes(2U, 1U) ==
            160U + vm::linalg::pivoted_qr_workspace_bytes(2U, 2U));
    REQUIRE(vibemaquis::solver::davidson_workspace_bytes(2U, 1U, vector_bytes) ==
            448U + vm::linalg::pivoted_qr_workspace_bytes(2U, 2U));

    REQUIRE(vibemaquis::solver::davidson_retained_count(4U, 2U) == 3U);
    REQUIRE(vibemaquis::solver::davidson_workspace_full_vector_allowance(4U, 2U) == 20U);
    REQUIRE(vibemaquis::solver::davidson_workspace_full_vector_allowance(4U, 2U) == 20U);
    REQUIRE(vibemaquis::solver::davidson_projected_host_bytes(4U, 2U) ==
            576U + vm::linalg::pivoted_qr_workspace_bytes(4U, 4U));
    REQUIRE(vibemaquis::solver::davidson_workspace_bytes(4U, 2U, vector_bytes) ==
            1216U + vm::linalg::pivoted_qr_workspace_bytes(4U, 4U));
    // Including LAPACK's workspace makes canonicalization dominate this Gram-repair case.
    REQUIRE(vibemaquis::solver::davidson_projected_host_bytes(2U, 2U) ==
            160U + vm::linalg::pivoted_qr_workspace_bytes(2U, 2U));
    REQUIRE(vibemaquis::solver::davidson_basis_capacity(4U, 8U, 2U, vector_bytes) == 4U);
    REQUIRE(vibemaquis::solver::davidson_basis_capacity(
                8U, 8U, 2U, vector_bytes,
                vibemaquis::solver::davidson_workspace_bytes(4U, 2U, vector_bytes)) == 4U);
    REQUIRE(vibemaquis::solver::davidson_basis_capacity(
                8U, 8U, 2U, vector_bytes,
                vibemaquis::solver::davidson_workspace_bytes(4U, 2U, vector_bytes) - 1U) == 3U);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_basis_capacity(
                          8U, 8U, 2U, vector_bytes,
                          vibemaquis::solver::davidson_workspace_bytes(3U, 2U, vector_bytes) - 1U),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_workspace_full_vector_allowance(1U, 2U),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_projected_host_bytes(
                          std::numeric_limits<std::size_t>::max(), 1U),
                      std::overflow_error);

    REQUIRE(vibemaquis::solver::orthonormal_constraint_projector_maximum_rank(8U, 3U) == 3U);
    REQUIRE(vibemaquis::solver::orthonormal_constraint_projector_construction_live_slots(8U, 3U) ==
            10U);
    REQUIRE(vibemaquis::solver::orthonormal_constraint_projector_persistent_live_slots(8U, 3U) ==
            3U);
    REQUIRE(vibemaquis::solver::orthonormal_constraint_projector_construction_live_slots(8U, 0U) ==
            1U);
    REQUIRE(vibemaquis::solver::orthonormal_constraint_projector_persistent_live_slots(8U, 0U) ==
            1U);
    REQUIRE_THROWS_AS(
        vibemaquis::solver::orthonormal_constraint_projector_construction_live_slots(0U, 1U),
        std::invalid_argument);
    REQUIRE_THROWS_AS(vibemaquis::solver::orthonormal_constraint_projector_construction_live_slots(
                          1U, std::numeric_limits<std::size_t>::max()),
                      std::overflow_error);
}

TEST_CASE("Davidson host budget covers every cluster through the largest full cluster",
          "[davidson][solver][storage][budget][canonical]") {
    for (const std::size_t capacity : {2U, 4U, 50U})
        for (const std::size_t roots : {std::size_t{1U}, capacity}) {
            const auto budget = vibemaquis::solver::davidson_projected_host_bytes(capacity, roots);
            const auto persistent = (2U * capacity * capacity + capacity) * sizeof(double);
            for (std::size_t cluster = 2U; cluster <= capacity; ++cluster) {
                const auto buffers = (2U * capacity * cluster + cluster) * sizeof(double);
                const auto workspace = vm::linalg::pivoted_qr_workspace_bytes(cluster, capacity);
                INFO(capacity << " " << roots << " " << cluster);
                REQUIRE(budget >= persistent + buffers + workspace);
            }
        }
    REQUIRE(vm::linalg::pivoted_qr_workspace_bytes(0U, 3U) == 0U);
    REQUIRE_THROWS_AS(
        vm::linalg::pivoted_qr_workspace_bytes(std::numeric_limits<std::size_t>::max(), 1U),
        std::invalid_argument);
}

TEST_CASE("Davidson workspace byte boundaries cover capacity-one and one-root Olsen work",
          "[davidson][multi-root][solver][storage][budget][validation][olsen]") {
    constexpr std::size_t vector_bytes = 4U * sizeof(double);
    REQUIRE(vibemaquis::solver::davidson_workspace_bytes(1U, 1U, vector_bytes) == 280U);
    VectorOps ops;
    auto scalar_controls = davidson_params(1);
    scalar_controls.workspace_bytes = 280U;
    std::size_t scalar_napplies = 0U;
    const auto scalar = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 0.0, 0.0, 0.0}}),
        [&](const auto& input, auto& output) {
            ++scalar_napplies;
            output = input;
        },
        [](const auto& residual, double, const auto&) { return residual; }, ops, scalar_controls,
        identity_projection);
    REQUIRE(scalar.converged());
    REQUIRE(scalar_napplies == 1U);
    scalar_controls.workspace_bytes = 279U;
    scalar_napplies = 0U;
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(
                              std::array{std::vector<double>{1.0, 0.0, 0.0, 0.0}}),
                          [&](const auto&, auto&) { ++scalar_napplies; },
                          [](const auto& residual, double, const auto&) { return residual; }, ops,
                          scalar_controls, identity_projection),
                      std::invalid_argument);
    REQUIRE(scalar_napplies == 0U);

    REQUIRE(vibemaquis::solver::davidson_workspace_bytes(2U, 1U, vector_bytes) ==
            448U + vm::linalg::pivoted_qr_workspace_bytes(2U, 2U));
    const std::vector<std::vector<double>> initial{{0.7, -0.2, 0.4, 0.1}};
    const std::vector<double> matrix{1.0, 0.2,  0.0, 0.0, 0.2, 2.0, -0.1, 0.0,
                                     0.0, -0.1, 3.0, 0.3, 0.0, 0.0, 0.3,  4.0};
    auto multi_controls = davidson_params(2);
    multi_controls.tolerance = 1.0e-30;
    multi_controls.workspace_bytes = 448U + vm::linalg::pivoted_qr_workspace_bytes(2U, 2U);
    std::size_t multi_napplies = 0U;
    const auto multi = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            ++multi_napplies;
            output = multiply(matrix, 4U, input);
        },
        [](const auto& residual, double, const auto&) { return residual; }, ops, multi_controls);
    REQUIRE(multi.niterations == 2);
    REQUIRE(multi_napplies == 2U);
    --*multi_controls.workspace_bytes;
    multi_napplies = 0U;
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(initial),
                          [&](const auto&, auto&) { ++multi_napplies; },
                          [](const auto& residual, double, const auto&) { return residual; }, ops,
                          multi_controls),
                      std::invalid_argument);
    REQUIRE(multi_napplies == 0U);
}

TEST_CASE("Davidson derives restart capacity from the exact workspace budget",
          "[davidson][solver][restart][storage][budget][validation]") {
    const std::vector<double> initial{0.3, 0.5, -0.7, 0.2};
    const std::vector<double> matrix{1.0, 0.2,  0.0, 0.0, 0.2, 2.0, -0.1, 0.0,
                                     0.0, -0.1, 3.0, 0.3, 0.0, 0.0, 0.3,  4.0};
    VectorOps ops;
    const auto vector_bytes = ops.storage_bytes(initial);
    auto params = davidson_params(5);
    params.tolerance = 1.0e-30;
    params.workspace_bytes = vibemaquis::solver::davidson_workspace_bytes(2U, 1U, vector_bytes);
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, 4U, input);
        },
        preconditioner({1.0, 2.0, 3.0, 4.0}), ops, params, identity_projection);
    REQUIRE(result.niterations == params.max_iterations);
    REQUIRE(napplies == static_cast<std::size_t>(params.max_iterations));

    --*params.workspace_bytes;
    napplies = 0U;
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_lowest(
                          std::span<const std::vector<double>>(std::array{initial}),
                          [&](const auto& input, auto& output) {
                              ++napplies;
                              output = multiply(matrix, 4U, input);
                          },
                          preconditioner({1.0, 2.0, 3.0, 4.0}), ops, params, identity_projection),
                      std::invalid_argument);
    REQUIRE(napplies == 0U);

    params.max_iterations = 1;
    params.workspace_bytes = vibemaquis::solver::davidson_workspace_bytes(1U, 1U, vector_bytes);
    const auto one_apply = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, 4U, input);
        },
        preconditioner({1.0, 2.0, 3.0, 4.0}), ops, params, identity_projection);
    REQUIRE(one_apply.niterations == 1);
    REQUIRE(napplies == 1U);
}

TEST_CASE("thick restart preserves the lowest near-degenerate Ritz root",
          "[davidson][solver][restart][near-degenerate][residual]") {
    constexpr std::size_t n = 8U;
    std::vector<double> matrix(n * n, 0.0);
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        diagonal[i] =
            i < 2U ? 1.0 + 2.0e-12 * static_cast<double>(i) : 2.0 + 0.4 * static_cast<double>(i);
        matrix[i + i * n] = diagonal[i];
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = 1.0e-12;
    }
    VectorOps ops;
    auto params = davidson_params(64);
    params.workspace_bytes = vibemaquis::solver::davidson_workspace_bytes(
        4U, 1U, ops.storage_bytes(std::vector<double>(n)));
    params.tolerance = 1.0e-14;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(
            std::array{std::vector<double>{0.4, 0.7, -0.2, 0.5, 0.1, -0.4, 0.8, -0.3}}),
        [&](const auto& input, auto& output) { output = multiply(matrix, n, input); },
        preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(result.converged());
    REQUIRE(result.niterations > 4);
    REQUIRE_THAT(result.eigenvalues.front(),
                 Catch::Matchers::WithinAbs(dense_lowest(matrix, n), 2.0e-13));
    auto checked = multiply(matrix, n, result.eigenvectors.front());
    ops.axpy(-result.eigenvalues.front(), result.eigenvectors.front(), checked);
    REQUIRE(std::sqrt(ops.dot(checked, checked)) <= 2.0e-13);
}

TEST_CASE("thick retention resolves a clustered lowest eigenspace",
          "[davidson][solver][restart][thick][clustered]") {
    constexpr std::size_t n = 16U;
    std::vector<double> transform(n * n, 0.0);
    const double scale = std::sqrt(2.0 / static_cast<double>(n));
    for (std::size_t column = 0U; column < n; ++column)
        for (std::size_t row = 0U; row < n; ++row) {
            transform[row + column * n] =
                scale * std::cos(std::acos(-1.0) * (static_cast<double>(row) + 0.5) *
                                 static_cast<double>(column) / static_cast<double>(n));
            if (column == 0U)
                transform[row] /= std::sqrt(2.0);
        }
    std::vector<double> spectrum(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        spectrum[i] =
            i < 3U ? 1.0 + 0.01 * static_cast<double>(i) : 2.0 + 0.2 * static_cast<double>(i - 3U);
    auto scaled_transform = transform;
    for (std::size_t column = 0U; column < n; ++column)
        REQUIRE_NOTHROW(vm::linalg::scale(
            spectrum[column],
            vm::linalg::VectorView<double>{scaled_transform.data() + column * n, n}));
    std::vector<double> matrix(n * n, 0.0);
    REQUIRE_NOTHROW(vm::linalg::gemm(
        1.0, vm::linalg::column_major_view(scaled_transform.data(), n, n),
        vm::linalg::transpose(vm::linalg::column_major_view(transform.data(), n, n)), 0.0,
        vm::linalg::column_major_view(matrix.data(), n, n)));
    std::vector<double> diagonal(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        diagonal[i] = matrix[i + i * n];
    std::vector<double> initial(n, 0.0);
    for (std::size_t i = 0U; i < n; ++i)
        initial[i] = 0.2 + 0.03 * static_cast<double>((7U * i + 3U) % 13U);

    VectorOps ops;
    auto params = davidson_params(96);
    params.workspace_bytes =
        vibemaquis::solver::davidson_workspace_bytes(6U, 1U, ops.storage_bytes(initial));
    params.tolerance = 1.0e-10;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) { output = multiply(matrix, n, input); },
        preconditioner(diagonal), ops, params, identity_projection);
    REQUIRE(result.converged());
    REQUIRE(result.niterations > 6);
    REQUIRE_THAT(result.eigenvalues.front(), Catch::Matchers::WithinAbs(1.0, 2.0e-10));
    auto checked = multiply(matrix, n, result.eigenvectors.front());
    ops.axpy(-result.eigenvalues.front(), result.eigenvectors.front(), checked);
    REQUIRE(std::sqrt(ops.dot(checked, checked)) <= 2.0e-10);
}

TEST_CASE("no-restart Davidson is bitwise identical across generous budgets",
          "[davidson][solver][restart][no-restart][determinism]") {
    constexpr std::size_t n = 6U;
    const std::vector<double> diagonal{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t i = 0U; i < n; ++i) {
        matrix[i + i * n] = diagonal[i];
        if (i + 1U < n)
            matrix[i + (i + 1U) * n] = matrix[i + 1U + i * n] = 0.17;
    }
    const std::vector<double> initial{0.7, -0.2, 0.4, 0.1, -0.5, 0.3};
    VectorOps ops;
    std::array<vibemaquis::solver::EigensolverResult<std::vector<double>>, 2U> results;
    std::array<std::size_t, 2U> napplies{};
    std::array<std::size_t, 2U> dot_counts{};
    for (std::size_t repetition = 0U; repetition < results.size(); ++repetition) {
        auto params = davidson_params(static_cast<int>(n));
        ops.dot_calls = 0U;
        params.workspace_bytes = vibemaquis::solver::davidson_workspace_bytes(
            repetition == 0U ? n : 200U, 1U, ops.storage_bytes(initial));
        results[repetition] = vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(std::array{initial}),
            [&](const auto& input, auto& output) {
                ++napplies[repetition];
                output = multiply(matrix, n, input);
            },
            preconditioner(diagonal), ops, params, identity_projection);
        dot_counts[repetition] = ops.dot_calls;
    }
    REQUIRE(results[0].converged());
    REQUIRE(results[1].converged());
    REQUIRE(napplies[0] <= n);
    REQUIRE(napplies[0] == napplies[1]);
    REQUIRE(results[0].niterations == results[1].niterations);
    REQUIRE(results[0].eigenvalues.front() == results[1].eigenvalues.front());
    REQUIRE(results[0].residuals.front() == results[1].residuals.front());
    REQUIRE(results[0].eigenvectors.front() == results[1].eigenvectors.front());
    REQUIRE(dot_counts[0] == dot_counts[1]);
}

TEST_CASE("Davidson safeguards collapsed Jacobi corrections on a diagonal matrix",
          "[davidson][solver][safeguard][diagonal][telemetry]") {
    constexpr std::size_t n = 4U;
    const std::vector<double> diagonal{1.0, 2.0, 4.0, 8.0};
    std::vector<double> matrix(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        matrix[i + i * n] = diagonal[i];
    const std::vector<double> initial{0.7, -0.2, 0.4, 1.1};
    VectorOps ops;
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner(diagonal), ops, davidson_params(static_cast<int>(n)), identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::converged);
    REQUIRE(result.niterations == static_cast<int>(n));
    REQUIRE(napplies == n);
    REQUIRE(result.niterations == static_cast<int>(napplies));
    REQUIRE_THAT(result.eigenvalues.front(), Catch::Matchers::WithinAbs(1.0, 1.0e-12));
    REQUIRE(result.residuals.front() <= 1.0e-12);
}

TEST_CASE("Davidson repeats deterministic vectors and apply telemetry",
          "[davidson][solver][determinism][telemetry]") {
    const std::vector<double> matrix{1.0, 0.2, 0.0, 0.2, 2.0, -0.1, 0.0, -0.1, 3.0};
    const std::vector<double> diagonal{1.0, 2.0, 3.0};
    VectorOps ops;
    std::array<std::size_t, 2> napplies{};
    std::array<vibemaquis::solver::EigensolverResult<std::vector<double>>, 2> result{
        {vibemaquis::solver::davidson_lowest(
             std::span<const std::vector<double>>(std::array{std::vector<double>{0.7, -0.2, 0.4}}),
             [&](const auto& input, auto& output) {
                 ++napplies[0];
                 output = multiply(matrix, 3U, input);
             },
             preconditioner(diagonal), ops, davidson_params(3), identity_projection),
         vibemaquis::solver::davidson_lowest(
             std::span<const std::vector<double>>(std::array{std::vector<double>{0.7, -0.2, 0.4}}),
             [&](const auto& input, auto& output) {
                 ++napplies[1];
                 output = multiply(matrix, 3U, input);
             },
             preconditioner(diagonal), ops, davidson_params(3), identity_projection)}};
    REQUIRE(result[0].converged());
    REQUIRE(result[1].converged());
    REQUIRE(napplies[0] == napplies[1]);
    REQUIRE(result[0].niterations == static_cast<int>(napplies[0]));
    REQUIRE(result[0].niterations == result[1].niterations);
    REQUIRE(result[0].eigenvalues.front() == result[1].eigenvalues.front());
    REQUIRE(result[0].residuals.front() == result[1].residuals.front());
    REQUIRE(result[0].eigenvectors.front() == result[1].eigenvectors.front());
}

TEST_CASE("Davidson converges an exact initial root with one apply",
          "[davidson][solver][exact-root]") {
    VectorOps ops;
    std::size_t napplies = 0U;
    auto params = davidson_params(2);
    params.tolerance = 1.0e-14;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 0.0}}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = input;
        },
        preconditioner({1.0, 1.0}), ops, params, identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::converged);
    REQUIRE(result.niterations == 1);
    REQUIRE(result.residuals.front() == 0.0);
    REQUIRE(napplies == 1U);
}

TEST_CASE("Davidson reports its exact maximum iteration cap",
          "[davidson][solver][iteration-limit]") {
    const std::vector<double> matrix{1.0, 0.2, 0.2, 2.0};
    VectorOps ops;
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 0.3}}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, 2U, input);
        },
        preconditioner({1.0, 2.0}), ops, davidson_params(1), identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::max_iterations);
    REQUIRE_FALSE(result.converged());
    REQUIRE(result.niterations == 1);
    REQUIRE(napplies == 1U);
    REQUIRE(result.residuals.front() > 1.0e-6);
}

TEST_CASE("Davidson residual acceptance is absolute and shift invariant",
          "[davidson][solver][absolute][shift][residual]") {
    constexpr double tolerance = 0.1;
    constexpr double shift = 1.0e6;

    SECTION("single root") {
        const auto solve = [&](double diagonal_shift) {
            VectorOps ops;
            std::size_t napplies = 0U;
            auto params = davidson_params(1);
            params.tolerance = tolerance;
            const auto result = vibemaquis::solver::davidson_lowest(
                std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 1.0}}),
                [&](const auto& input, auto& output) {
                    ++napplies;
                    output = {diagonal_shift * input[0], (diagonal_shift + 1.0) * input[1]};
                },
                preconditioner({diagonal_shift, diagonal_shift + 1.0}), ops, params,
                identity_projection);
            return std::pair{result, napplies};
        };
        const auto [unshifted, unshifted_applies] = solve(0.0);
        const auto [shifted, shifted_applies] = solve(shift);
        REQUIRE(unshifted.status == vibemaquis::solver::SolveStatus::max_iterations);
        REQUIRE(shifted.status == unshifted.status);
        REQUIRE(unshifted.residuals.front() > tolerance);
        REQUIRE(shifted.residuals.front() > tolerance);
        REQUIRE(shifted_applies == unshifted_applies);
        REQUIRE(shifted.eigenvectors.front() == unshifted.eigenvectors.front());
    }

    SECTION("multi-root initial Ritz convergence and correction selection") {
        const auto solve = [&](double diagonal_shift, int max_iterations) {
            const std::vector<double> diagonal{diagonal_shift, diagonal_shift + 1.0,
                                               diagonal_shift + 2.0};
            std::vector<double> matrix(9U, 0.0);
            for (std::size_t i = 0U; i < diagonal.size(); ++i)
                matrix[i + i * diagonal.size()] = diagonal[i];
            const std::vector<std::vector<double>> initial{{1.0, 0.0, 0.0}, {0.0, 1.0, 1.0}};
            VectorOps ops;
            std::size_t napplies = 0U;
            std::size_t npreconditions = 0U;
            auto params = davidson_params(max_iterations);
            params.tolerance = tolerance;
            const auto result = vibemaquis::solver::davidson_lowest(
                std::span<const std::vector<double>>(initial),
                [&](const auto& input, auto& output) {
                    ++napplies;
                    output = multiply(matrix, diagonal.size(), input);
                },
                [&](const auto& residual, double) {
                    ++npreconditions;
                    return residual;
                },
                ops, params);
            return std::tuple{result, napplies, npreconditions};
        };
        const auto [initial, initial_applies, initial_preconditions] = solve(0.0, 2);
        const auto [shifted_initial, shifted_initial_applies, shifted_initial_preconditions] =
            solve(shift, 2);
        REQUIRE(initial.status == vibemaquis::solver::SolveStatus::max_iterations);
        REQUIRE(shifted_initial.status == initial.status);
        REQUIRE(initial.residuals[1] > tolerance);
        REQUIRE(shifted_initial.residuals[1] > tolerance);
        REQUIRE(shifted_initial_applies == initial_applies);
        REQUIRE(shifted_initial_preconditions == initial_preconditions);
        for (std::size_t root = 0U; root < initial.eigenvectors.size(); ++root)
            for (std::size_t element = 0U; element < initial.eigenvectors[root].size(); ++element)
                REQUIRE_THAT(
                    shifted_initial.eigenvectors[root][element],
                    Catch::Matchers::WithinAbs(initial.eigenvectors[root][element], 1.0e-8));

        const auto [corrected, corrected_applies, corrected_preconditions] = solve(0.0, 3);
        const auto [shifted_corrected, shifted_corrected_applies, shifted_corrected_preconditions] =
            solve(shift, 3);
        REQUIRE(corrected.converged());
        REQUIRE(shifted_corrected.status == corrected.status);
        REQUIRE(corrected_preconditions == 1U);
        REQUIRE(shifted_corrected_preconditions == corrected_preconditions);
        REQUIRE(shifted_corrected_applies == corrected_applies);
        for (std::size_t root = 0U; root < corrected.eigenvectors.size(); ++root)
            for (std::size_t element = 0U; element < corrected.eigenvectors[root].size(); ++element)
                REQUIRE_THAT(
                    shifted_corrected.eigenvectors[root][element],
                    Catch::Matchers::WithinAbs(corrected.eigenvectors[root][element], 1.0e-8));
        REQUIRE(corrected.residuals[0] <= tolerance);
        REQUIRE(corrected.residuals[1] <= tolerance);
    }

    SECTION("multi-root repaired Ritz convergence") {
        const auto solve = [&](double diagonal_shift) {
            const std::vector<double> diagonal{diagonal_shift + 1.0, diagonal_shift + 2.0,
                                               diagonal_shift + 3.0, diagonal_shift + 4.0};
            std::vector<double> matrix(16U, 0.0);
            for (std::size_t i = 0U; i < diagonal.size(); ++i)
                matrix[i + i * diagonal.size()] = diagonal[i];
            const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
            const std::vector<std::vector<double>> initial{
                {inverse_sqrt_two, inverse_sqrt_two, 0.0, 0.0},
                {inverse_sqrt_two, -inverse_sqrt_two, 0.0, 0.0}};
            RitzGramBiasedOps ops;
            std::size_t napplies = 0U;
            auto params = davidson_params(2);
            params.tolerance = 1.0e-12;
            const auto result = vibemaquis::solver::davidson_lowest(
                std::span<const std::vector<double>>(initial),
                [&](const auto& input, auto& output) {
                    ++napplies;
                    output = multiply(matrix, diagonal.size(), input);
                },
                preconditioner(diagonal), ops, params);
            return std::pair{result, napplies};
        };
        const auto [unshifted, unshifted_applies] = solve(0.0);
        const auto [shifted, shifted_applies] = solve(shift);
        REQUIRE(unshifted.max_nwork_vectors == 10U);
        REQUIRE(shifted.max_nwork_vectors == unshifted.max_nwork_vectors);
        REQUIRE(unshifted.status == vibemaquis::solver::SolveStatus::max_iterations);
        REQUIRE(shifted.status == unshifted.status);
        REQUIRE(unshifted.residuals[0] > 1.0e-12);
        REQUIRE(shifted.residuals[0] > 1.0e-12);
        REQUIRE(shifted_applies == unshifted_applies);
        REQUIRE(shifted.eigenvectors == unshifted.eigenvectors);
    }
}

TEST_CASE("Davidson uses the Ritz residual after preconditioner collapse",
          "[davidson][solver][safeguard][preconditioner][telemetry]") {
    constexpr std::size_t n = 3U;
    const std::vector<double> matrix{1.0, 0.2, 0.0, 0.2, 2.0, -0.1, 0.0, -0.1, 3.0};
    VectorOps ops;
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{0.7, -0.2, 0.4}}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        [](const auto& residual, double) { return std::vector<double>(residual.size(), 0.0); }, ops,
        davidson_params(static_cast<int>(n)), identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::converged);
    REQUIRE(result.niterations == static_cast<int>(n));
    REQUIRE(napplies == n);
    REQUIRE(result.niterations == static_cast<int>(napplies));
    REQUIRE_THAT(result.eigenvalues.front(),
                 Catch::Matchers::WithinAbs(dense_lowest(matrix, n), 1.0e-12));
    REQUIRE(result.residuals.front() <= 1.0e-12);
}

TEST_CASE("Davidson reports breakdown only after correction and residual collapse",
          "[davidson][solver][breakdown][safeguard][telemetry]") {
    const std::vector<double> matrix{1.0, 0.0, 0.0, 2.0};
    VectorOps ops;
    std::size_t napplies = 0U;
    auto params = davidson_params(2);
    params.tolerance = 1.0e-12;
    params.breakdown_tolerance = 1.0e-7;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 1.0e-8}}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, 2U, input);
        },
        [](const auto& residual, double) { return std::vector<double>(residual.size(), 0.0); }, ops,
        params, identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::breakdown);
    REQUIRE_FALSE(result.converged());
    REQUIRE(result.niterations == 1);
    REQUIRE(napplies == 1U);
    REQUIRE(result.residuals.front() > params.tolerance);
    REQUIRE(result.residuals.front() < params.breakdown_tolerance);
}

TEST_CASE("Davidson reports breakdown when every correction and residual fallback "
          "collapses",
          "[davidson][multi-root][solver][breakdown][safeguard][telemetry]") {
    constexpr std::size_t n = 4U;
    const std::vector<double> matrix{1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0,
                                     0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0};
    const std::vector<std::vector<double>> initial{{1.0, 0.0, 1.0e-8, 0.0},
                                                   {0.0, 1.0, 0.0, 1.0e-8}};
    VectorOps ops;
    std::size_t napplies = 0U;
    auto params = davidson_params(4);
    params.tolerance = 1.0e-12;
    params.breakdown_tolerance = 1.0e-7;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(initial),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = multiply(matrix, n, input);
        },
        preconditioner({1.0, 2.0, 3.0, 4.0}), ops, params);

    REQUIRE(result.status == vibemaquis::solver::SolveStatus::breakdown);
    REQUIRE_FALSE(result.converged());
    REQUIRE(result.niterations == 2);
    REQUIRE(napplies == 2U);
    REQUIRE(result.residuals.size() == initial.size());
    for (const double residual : result.residuals) {
        REQUIRE(residual > params.tolerance);
        REQUIRE(residual < params.breakdown_tolerance);
    }
}

TEST_CASE("Davidson Jacobi callback clips near-zero denominators with sign",
          "[davidson][solver][preconditioner][denominator]") {
    const auto corrected = preconditioner({1.0, 1.0 + 1.0e-14})(std::vector<double>{1.0, 2.0}, 1.0);
    REQUIRE_THAT(corrected[0], Catch::Matchers::WithinRel(1.0e10, 1.0e-14));
    REQUIRE_THAT(corrected[1], Catch::Matchers::WithinRel(-2.0e10, 1.0e-14));
    REQUIRE(std::isfinite(corrected[0]));
    REQUIRE(std::isfinite(corrected[1]));
}

TEST_CASE("Davidson rejects invalid initial vector storage and norms before apply",
          "[davidson][solver][validation]") {
    VectorOps ops;
    MalformedStorageOps malformed_storage_ops;
    std::size_t napplies = 0U;
    const auto apply = [&](const auto& input, auto& output) {
        ++napplies;
        output = input;
    };
    const auto solve = [&](const auto& initial, const auto& test_ops, const char* message) {
        REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_lowest(
                                std::span<const std::vector<double>>(std::array{initial}), apply,
                                [](const auto& residual, double) { return residual; }, test_ops,
                                davidson_params(2), identity_projection),
                            Catch::Matchers::StartsWith(message));
        REQUIRE(napplies == 0U);
    };

    solve(std::vector<double>{}, ops, "Davidson vector storage is invalid");
    solve(std::vector<double>{1.0}, malformed_storage_ops, "Davidson vector storage is invalid");
    solve(std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 1.0}, ops,
          "Davidson initial vector has invalid norm");
    solve(std::vector<double>{0.0, 0.0}, ops, "Davidson initial vector has invalid norm");
}

TEST_CASE("public Davidson rejects invalid inputs before avoidable applies",
          "[davidson][multi-root][solver][validation]") {
    VectorOps ops;
    MalformedStorageOps malformed_storage_ops;
    const std::vector<std::vector<double>> valid{{1.0, 0.0}, {0.0, 1.0}};

    const auto expect_invalid = [&](const auto& initial, const auto& test_ops,
                                    vibemaquis::solver::DavidsonParams params,
                                    const char* message) {
        std::size_t napplies = 0U;
        REQUIRE_THROWS_MATCHES(
            vibemaquis::solver::davidson_lowest(
                std::span<const std::vector<double>>(initial),
                [&](const auto&, auto&) { ++napplies; },
                [](const auto& residual, double) { return residual; }, test_ops, params),
            std::invalid_argument,
            Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(message)));
        REQUIRE(napplies == 0U);
    };

    auto params = davidson_params(2);
    expect_invalid(std::vector<std::vector<double>>{}, ops, params,
                   "Davidson controls are invalid");
    params.max_iterations = 0;
    expect_invalid(valid, ops, params, "Davidson controls are invalid");
    params = davidson_params(2);
    params.tolerance = std::numeric_limits<double>::quiet_NaN();
    expect_invalid(valid, ops, params, "Davidson controls are invalid");
    params = davidson_params(2);
    params.breakdown_tolerance = 0.0;
    expect_invalid(valid, ops, params, "Davidson controls are invalid");
    params = davidson_params(2);
    params.workspace_bytes = 0U;
    expect_invalid(valid, ops, params, "Davidson controls are invalid");

    expect_invalid(valid, ops, davidson_params(1),
                   "Davidson capacity is smaller than the root count");
    expect_invalid(std::vector<std::vector<double>>{{1.0}}, malformed_storage_ops,
                   davidson_params(2), "Davidson vector storage is invalid");
    expect_invalid(std::vector<std::vector<double>>{{1.0, 0.0}, {0.0, 1.0, 0.0}}, ops,
                   davidson_params(2), "Davidson initial layouts differ");
    expect_invalid(std::vector<std::vector<double>>{{1.0}, {1.0}}, ops, davidson_params(2),
                   "Davidson root count exceeds the vector dimension");
    expect_invalid(
        std::vector<std::vector<double>>{{std::numeric_limits<double>::quiet_NaN(), 1.0}}, ops,
        davidson_params(2), "Davidson initial vector has invalid norm");
    expect_invalid(std::vector<std::vector<double>>{{0.0, 0.0}}, ops, davidson_params(2),
                   "Davidson initial vector has invalid norm");

    std::size_t napplies = 0U;
    const std::vector<std::vector<double>> dependent{{1.0, 0.0}, {2.0, 0.0}};
    REQUIRE_THROWS_MATCHES(vibemaquis::solver::davidson_lowest(
                               std::span<const std::vector<double>>(dependent),
                               [&](const auto& input, auto& output) {
                                   ++napplies;
                                   output = input;
                               },
                               [](const auto& residual, double) { return residual; }, ops,
                               davidson_params(2)),
                           vibemaquis::solver::ProjectedVectorCollapsed,
                           Catch::Matchers::MessageMatches(
                               Catch::Matchers::StartsWith("Davidson initial block collapsed")));
    REQUIRE(napplies == 1U);
}

TEST_CASE("independent projected residual rejects invalid inputs and operator output",
          "[davidson][solver][residual][validation]") {
    VectorOps ops;
    std::size_t napplies = 0U;
    const auto apply = [&](const auto& input, auto& output) {
        ++napplies;
        output = input;
    };

    REQUIRE_THROWS_WITH(vibemaquis::solver::projected_independent_residual_norm(
                            std::vector<double>{1.0, 0.0}, std::numeric_limits<double>::quiet_NaN(),
                            apply, ops, identity_projection),
                        Catch::Matchers::StartsWith("projected residual eigenvalue is nonfinite"));
    REQUIRE(napplies == 0U);
    REQUIRE_THROWS_WITH(vibemaquis::solver::projected_independent_residual_norm(
                            std::vector<double>{0.0, 0.0}, 1.0, apply, ops, identity_projection),
                        Catch::Matchers::StartsWith("projected residual Ritz norm is invalid"));
    REQUIRE(napplies == 0U);
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::projected_independent_residual_norm(
            std::vector<double>{1.0, 0.0}, 1.0,
            [&](const auto&, auto& output) {
                ++napplies;
                output = {std::numeric_limits<double>::quiet_NaN(), 0.0};
            },
            ops, identity_projection),
        Catch::Matchers::StartsWith("projected independent residual norm is invalid"));
    REQUIRE(napplies == 1U);

    napplies = 0U;
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::projected_independent_residual_norm(
            std::vector<double>{1.0e-160}, 0.0,
            [&](const auto&, auto& output) {
                ++napplies;
                output = {1.0};
            },
            ops, identity_projection),
        Catch::Matchers::StartsWith("projected independent residual norm is invalid"));
    REQUIRE(napplies == 1U);
}

TEST_CASE("Davidson rejects malformed and nonfinite controls before apply",
          "[davidson][solver][validation]") {
    VectorOps ops;
    const auto solve = [&](auto params) {
        std::size_t napplies = 0U;
        REQUIRE_THROWS_AS(
            vibemaquis::solver::davidson_lowest(
                std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 1.0}}),
                [&](const auto& in, auto& out) {
                    ++napplies;
                    out = in;
                },
                preconditioner({1.0, 1.0}), ops, params, identity_projection),
            std::invalid_argument);
        REQUIRE(napplies == 0U);
    };
    auto params = davidson_params(2);
    params.max_iterations = 0;
    solve(params);
    params = davidson_params(2);
    params.tolerance = std::numeric_limits<double>::quiet_NaN();
    solve(params);
    params = davidson_params(2);
    params.breakdown_tolerance = std::numeric_limits<double>::infinity();
    solve(params);
    params = davidson_params(2);
    params.workspace_bytes = 1U;
    solve(params);
    REQUIRE_THROWS_AS(vibemaquis::solver::davidson_workspace_bytes(
                          std::numeric_limits<std::size_t>::max(), 1U, sizeof(double)),
                      std::overflow_error);
}

TEST_CASE("Davidson retains two-sided projected-matrix symmetry validation",
          "[davidson][solver][symmetry][validation]") {
    const std::vector<double> nonsymmetric{1.0, 0.0, 2.0, 3.0};
    VectorOps ops;
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 0.3}}),
            [&](const auto& input, auto& output) { output = multiply(nonsymmetric, 2U, input); },
            preconditioner({1.0, 3.0}), ops, davidson_params(2), identity_projection),
        Catch::Matchers::StartsWith("Davidson projected matrix is materially asymmetric"));
}

TEST_CASE("Davidson rejects nonfinite operator and correction data",
          "[davidson][solver][nonfinite]") {
    const std::vector<double> diagonal_matrix{1.0, 0.0, 0.0, 2.0};
    const auto apply = [&](const auto& input, auto& output) {
        output = multiply(diagonal_matrix, 2U, input);
    };
    const auto initial = std::vector<double>{1.0, 1.0};
    auto params = davidson_params(2);

    VectorOps ops;
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_lowest(
                            std::span<const std::vector<double>>(std::array{initial}),
                            [](const auto&, auto& output) {
                                output = {std::numeric_limits<double>::quiet_NaN(), 1.0};
                            },
                            preconditioner({1.0, 2.0}), ops, params, identity_projection),
                        Catch::Matchers::StartsWith("Davidson projected matrix is non-finite"));
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_lowest(
                            std::span<const std::vector<double>>(std::array{initial}), apply,
                            [](const auto& residual, double) {
                                auto correction = residual;
                                correction.front() = std::numeric_limits<double>::quiet_NaN();
                                return correction;
                            },
                            ops, params, identity_projection),
                        Catch::Matchers::StartsWith("Davidson correction norm is invalid"));
}

TEST_CASE("Davidson reports semantic projected and Gram failures",
          "[davidson][multi-root][solver][nonfinite][gram]") {
    const double inverse_sqrt_two = 1.0 / std::sqrt(2.0);
    const std::vector<std::vector<double>> initial{{inverse_sqrt_two, inverse_sqrt_two},
                                                   {inverse_sqrt_two, -inverse_sqrt_two}};
    const std::vector<double> diagonal_matrix{1.0, 0.0, 0.0, 2.0};
    auto params = davidson_params(2);

    VectorOps ops;
    REQUIRE_THROWS_WITH(vibemaquis::solver::davidson_lowest(
                            std::span<const std::vector<double>>(initial),
                            [](const auto&, auto& output) {
                                output = {std::numeric_limits<double>::quiet_NaN(), 1.0};
                            },
                            [](const auto& residual, double) { return residual; }, ops, params),
                        Catch::Matchers::StartsWith("Davidson projected matrix is non-finite"));

    RitzGramBiasedOps singular_gram(1.0);
    REQUIRE_THROWS_WITH(
        vibemaquis::solver::davidson_lowest(
            std::span<const std::vector<double>>(initial),
            [&](const auto& input, auto& output) { output = multiply(diagonal_matrix, 2U, input); },
            [](const auto& residual, double) { return residual; }, singular_gram, params),
        Catch::Matchers::StartsWith("Davidson Ritz Gram repair failed"));
}

TEST_CASE("Davidson keeps the actual lowest near-degenerate Ritz vector",
          "[davidson][solver][near-degenerate][residual]") {
    const std::vector<double> matrix{1.0 + 5.0e-15, 5.0e-15, 5.0e-15, 1.0 + 5.0e-15};
    VectorOps ops;
    auto params = davidson_params(2);
    params.tolerance = 5.0e-16;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{std::vector<double>{1.0, 0.3}}),
        [&](const auto& input, auto& output) { output = multiply(matrix, 2U, input); },
        preconditioner({matrix[0], matrix[3]}), ops, params, identity_projection);
    REQUIRE(result.status == vibemaquis::solver::SolveStatus::converged);
    REQUIRE(result.niterations == 2);
    REQUIRE(result.residuals.front() <= params.tolerance);
    REQUIRE_THAT(result.eigenvalues.front(), Catch::Matchers::WithinAbs(1.0, 6.0e-16));
}

TEST_CASE("Davidson budgets only reachable basis and image vectors",
          "[davidson][solver][storage][budget]") {
    VectorOps ops;
    auto params = davidson_params(2);
    const std::vector<double> initial(100U, 1.0);
    std::size_t napplies = 0U;
    const auto result = vibemaquis::solver::davidson_lowest(
        std::span<const std::vector<double>>(std::array{initial}),
        [&](const auto& input, auto& output) {
            ++napplies;
            output = input;
        },
        preconditioner(std::vector<double>(initial.size(), 1.0)), ops, params, identity_projection);
    REQUIRE(result.converged());
    REQUIRE(result.niterations == 1);
    REQUIRE(napplies == 1U);
}

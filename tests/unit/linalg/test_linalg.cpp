#include "catch2/matchers/catch_matchers.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/dense_matrix.hpp"
#include "linalg/host.hpp"
#include "linalg/orientation.hpp"
#include "linalg/view.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using Catch::Matchers::WithinAbs;
using vm::linalg::MatrixView;
using vm::linalg::VectorView;

static_assert(std::is_convertible_v<MatrixView<double>, MatrixView<const double>>);
static_assert(!std::is_convertible_v<MatrixView<const double>, MatrixView<double>>);
static_assert(
    std::is_convertible_v<vm::linalg::VectorView<double>, vm::linalg::VectorView<const double>>);
static_assert(
    !std::is_convertible_v<vm::linalg::VectorView<const double>, vm::linalg::VectorView<double>>);
static_assert(std::is_trivially_copyable_v<MatrixView<double>>);

double element(MatrixView<const double> matrix, std::size_t row, std::size_t column) {
    return matrix.data()[row * matrix.row_stride() + column * matrix.col_stride()];
}

} // namespace

TEST_CASE("Level-one BLAS chunks cover sizes beyond LP64 without narrowing", "[linalg][norm]") {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    CHECK(vm::linalg::level_one_blas_chunk_size(0U) == 0U);
    std::size_t remaining = 2U * limit + 7U;
    for (const auto expected : {limit, limit, std::size_t{7U}}) {
        const auto chunk = vm::linalg::level_one_blas_chunk_size(remaining);
        REQUIRE(chunk == expected);
        remaining -= chunk;
    }
    CHECK(remaining == 0U);
}

TEST_CASE("host Cholesky validates LP64 layouts and reports the nonpositive pivot",
          "[linalg][cholesky]") {
    using vm::linalg::cholesky_factor_lower;
    CHECK(cholesky_factor_lower({}) == 0);
    std::array<double, 6> a{4.0, 2.0, -99.0, -99.0, 2.0, -99.0};
    CHECK(cholesky_factor_lower({a.data(), 2U, 2U, 1U, 3U}) == 0);
    CHECK(a[0] == 2.0);
    CHECK(a[1] == 1.0);
    CHECK(a[4] == 1.0);
    CHECK(a[3] == -99.0);
    a[0] = 1.0;
    a[1] = 2.0;
    a[4] = 1.0;
    CHECK(cholesky_factor_lower({a.data(), 2U, 2U, 1U, 3U}) == 2);
    CHECK_THROWS_AS(cholesky_factor_lower({a.data(), 2U, 3U, 1U, 2U}), std::invalid_argument);
    CHECK_THROWS_AS(cholesky_factor_lower({a.data(), 2U, 2U, 2U, 1U}), std::invalid_argument);
    CHECK_THROWS_AS(cholesky_factor_lower({nullptr, 2U, 2U, 1U, 2U}), std::invalid_argument);
    const auto oversized = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    CHECK_THROWS_AS(cholesky_factor_lower({a.data(), oversized, oversized, 1U, oversized}),
                    std::invalid_argument);
}

TEST_CASE("DenseMatrix rejects impossible storage sizes before allocation", "[linalg][matrix]") {
    const auto maximum = std::numeric_limits<std::size_t>::max();
    REQUIRE_THROWS_AS((vibemaquis::DenseMatrix<double>(maximum, 2U)), std::length_error);

    const auto container_maximum = std::vector<double>{}.max_size();
    REQUIRE(container_maximum < maximum);
    REQUIRE_THROWS_AS((vibemaquis::DenseMatrix<double>(container_maximum + 1U, 1U)),
                      std::length_error);
}

TEST_CASE("dense factorizations reject empty rectangular matrices", "[linalg][svd][qr]") {
    REQUIRE_THROWS_AS(vibemaquis::dense_qr(vibemaquis::DenseMatrix<double>(0U, 1U)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vibemaquis::dense_qr(vibemaquis::DenseMatrix<double>(1U, 0U)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vibemaquis::dense_svd(vibemaquis::DenseMatrix<double>(0U, 1U)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(vibemaquis::dense_svd(vibemaquis::DenseMatrix<double>(1U, 0U)),
                      std::invalid_argument);
}

TEST_CASE("canonical eigenspaces keep cross-cluster orthogonality at large extent",
          "[linalg][qr][canonical]") {
    constexpr std::size_t n = 512U, k = 12U;
    vibemaquis::DenseMatrix<double> full(n, n);
    const double scale = 1.0 / std::sqrt(static_cast<double>(n));
    for (std::size_t column = 0U; column < n; ++column)
        for (std::size_t row = 0U; row < n; ++row)
            full(row, column) = (std::popcount(row & column) % 2 == 0 ? scale : -scale);
    for (std::size_t column = 0U; column < n; ++column) {
        const double a = full(0U, column), b = full(16U, column);
        const double angle = std::acos(-1.0) / 4.0 + 1.0e-10;
        full(0U, column) = std::cos(angle) * a + std::sin(angle) * b;
        full(16U, column) = -std::sin(angle) * a + std::cos(angle) * b;
    }
    const auto cluster = vm::linalg::submatrix(vm::linalg::view(full), 0U, 0U, n, k);
    const auto canonical = vibemaquis::canonical_eigenspace(cluster, "test", 0U);
    for (std::size_t column = 0U; column < k; ++column)
        std::copy_n(canonical.data() + column * n, n, full.data() + column * n);
    vibemaquis::DenseMatrix<double> gram(n, n);
    vm::linalg::gemm(1.0, vm::linalg::transpose(vm::linalg::view(full)), vm::linalg::view(full),
                     0.0, vm::linalg::view(gram));
    double error = 0.0;
    for (std::size_t column = 0U; column < n; ++column)
        for (std::size_t row = 0U; row < n; ++row)
            error = std::max(error, std::abs(gram(row, column) - double(row == column)));
    REQUIRE(error < 1.0e-13);
}

TEST_CASE("canonical eigenspaces reject invalid bases and rank loss", "[linalg][qr][canonical]") {
    using vibemaquis::canonical_eigenspace;
    REQUIRE_THROWS_AS(canonical_eigenspace(MatrixView<const double>{}, "test", 0U),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(canonical_eigenspace({nullptr, 3U, 2U, 1U, 3U}, "test", 0U),
                      std::invalid_argument);
    vibemaquis::DenseMatrix<double> basis(4U, 2U);
    basis(0U, 0U) = basis(0U, 1U) = 1.0;
    REQUIRE_THROWS_WITH(canonical_eigenspace(vm::linalg::view(basis), "test", 3U),
                        Catch::Matchers::ContainsSubstring("test, cluster offset=3") &&
                            Catch::Matchers::ContainsSubstring("canonicalization lost rank") &&
                            Catch::Matchers::ContainsSubstring("cluster size=2, extent=4"));
    basis(0U, 0U) = std::numeric_limits<double>::infinity();
    REQUIRE_THROWS_AS(canonical_eigenspace(vm::linalg::view(basis), "test", 3U),
                      std::invalid_argument);
}

TEST_CASE("pivoted QR keeps its permutation and rejects mismatched storage", "[linalg][qr]") {
    vibemaquis::DenseMatrix<double> matrix(2U, 3U);
    matrix(0U, 0U) = 1.0;
    matrix(1U, 1U) = 4.0;
    matrix(0U, 2U) = 2.0;
    vibemaquis::DenseMatrix<double> without_pivots(2U, 3U);
    std::copy_n(matrix.data(), matrix.size(), without_pivots.data());
    std::array<double, 2U> tau{};
    std::array<double, 2U> without_pivot_tau{};
    std::array<std::size_t, 3U> pivots{};
    REQUIRE_THROWS_AS(vm::linalg::qr_factor_pivoted(vm::linalg::view(matrix),
                                                    VectorView<double>{tau.data(), tau.size()},
                                                    std::span(pivots).first(2U)),
                      std::invalid_argument);
    vm::linalg::qr_factor_pivoted(vm::linalg::view(matrix),
                                  VectorView<double>{tau.data(), tau.size()}, pivots);
    REQUIRE(pivots == std::array<std::size_t, 3U>{1U, 2U, 0U});
    REQUIRE_THAT(std::abs(matrix(0U, 0U)), WithinAbs(4.0, 1.0e-14));
    REQUIRE_THAT(std::abs(matrix(1U, 1U)), WithinAbs(2.0, 1.0e-14));
    vm::linalg::qr_factor_pivoted(
        vm::linalg::view(without_pivots),
        VectorView<double>{without_pivot_tau.data(), without_pivot_tau.size()});
    REQUIRE(std::equal(matrix.data(), matrix.data() + matrix.size(), without_pivots.data()));
    REQUIRE(tau == without_pivot_tau);
}

TEST_CASE("empty pivoted QR writes the identity permutation", "[linalg][qr]") {
    std::array<std::size_t, 3U> pivots{9U, 9U, 9U};
    vm::linalg::qr_factor_pivoted({nullptr, 0U, 3U, 1U, 1U}, {}, pivots);
    REQUIRE(pivots == std::array<std::size_t, 3U>{0U, 1U, 2U});
    REQUIRE_NOTHROW(vm::linalg::qr_factor_pivoted({}, {}, {}));
}

TEST_CASE("singleton signs share the strided orientation rule", "[linalg][canonical]") {
    std::array values{1.0, 9.0, -2.0, 8.0, 2.0};
    REQUIRE(vm::linalg::orient_positive(VectorView<double>{values.data(), 3U, 2U}));
    REQUIRE(values == std::array{-1.0, 9.0, 2.0, 8.0, -2.0});
    REQUIRE_FALSE(vm::linalg::orient_positive(VectorView<double>{values.data(), 3U, 2U}));
    std::array contiguous{1.0, -2.0, 2.0};
    REQUIRE(vm::linalg::orient_positive(std::span<double>(contiguous)));
    REQUIRE(contiguous == std::array{-1.0, 2.0, -2.0});
}

#if !defined(__APPLE__)
TEST_CASE("failed LAPACK calls report the info code, shape and call site", "[linalg][svd]") {
    vibemaquis::DenseMatrix<double> matrix(2U, 3U);
    matrix(0U, 0U) = std::numeric_limits<double>::quiet_NaN();
    // LAPACKE's NaN check rejects the matrix argument (info -5).
    REQUIRE_THROWS_WITH(
        vibemaquis::dense_svd(matrix),
        Catch::Matchers::ContainsSubstring("dgesdd failed on a 2x3 matrix (info -5)") &&
            Catch::Matchers::ContainsSubstring(" at src/linalg/host_backend.cpp:"));
}
#endif

TEST_CASE("linalg views preserve padded and nested storage without copying", "[linalg][view]") {
    std::array<double, 48> storage{};
    MatrixView<double> padded(storage.data(), 6U, 5U, 1U, 8U);
    for (std::size_t column = 0; column < padded.cols(); ++column)
        for (std::size_t row = 0; row < padded.rows(); ++row)
            storage[row + column * 8U] = static_cast<double>(100U * column + row);

    auto first = vm::linalg::submatrix(padded, 1U, 1U, 4U, 3U);
    auto nested = vm::linalg::submatrix(first, 1U, 1U, 2U, 2U);
    REQUIRE(nested.data() == storage.data() + 2U + std::size_t{2} * 8U);
    REQUIRE(nested.row_stride() == 1U);
    REQUIRE(nested.col_stride() == 8U);
    nested.data()[nested.col_stride()] = -7.0;
    REQUIRE(storage[2U + std::size_t{3} * 8U] == -7.0);

    const auto transposed = vm::linalg::transpose(nested);
    REQUIRE(transposed.rows() == 2U);
    REQUIRE(transposed.cols() == 2U);
    REQUIRE(transposed.row_stride() == 8U);
    REQUIRE(transposed.col_stride() == 1U);
    const auto restored = vm::linalg::transpose(transposed);
    REQUIRE(restored.data() == nested.data());
    REQUIRE(restored.row_stride() == nested.row_stride());
    REQUIRE(restored.col_stride() == nested.col_stride());
}

TEST_CASE("linalg views define empty, bounds, and overflow behavior", "[linalg][view]") {
    MatrixView<double> empty(nullptr, 0U, 5U, 1U, 0U);
    const auto slice = vm::linalg::submatrix(empty, 0U, 2U, 0U, 2U);
    REQUIRE(slice.data() == nullptr);
    REQUIRE(slice.empty());
    REQUIRE_THROWS_AS(vm::linalg::submatrix(empty, 1U, 0U, 0U, 0U), std::invalid_argument);

    double value = 0.0;
    MatrixView<double> bounded(&value, 2U, 2U, 1U, 2U);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(bounded, 1U, 0U, 2U, 1U), std::invalid_argument);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(bounded, 0U, 3U, 1U, 1U), std::invalid_argument);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(bounded, 0U, 1U, 1U, 2U), std::invalid_argument);

    const MatrixView<const double> null_nonempty = MatrixView<double>(nullptr, 1U, 1U, 1U, 1U);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(null_nonempty, 0U, 0U, 1U, 1U), std::invalid_argument);

    const auto maximum = std::numeric_limits<std::size_t>::max();
    MatrixView<double> product_enormous(&value, 3U, 1U, maximum / 2U + 1U, 1U);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(product_enormous, 2U, 0U, 1U, 1U),
                      std::invalid_argument);
    MatrixView<double> enormous(&value, 2U, 2U, maximum, maximum);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(enormous, 1U, 1U, 1U, 1U), std::invalid_argument);
    MatrixView<double> byte_enormous(&value, 2U, 1U, maximum / 2U, 1U);
    REQUIRE_THROWS_AS(vm::linalg::submatrix(byte_enormous, 1U, 0U, 1U, 1U), std::invalid_argument);
    const auto address = reinterpret_cast<std::uintptr_t>(&value);
    const auto address_overflow_stride = static_cast<std::size_t>(
        (std::numeric_limits<std::uintptr_t>::max() - address) / sizeof(double) + 1U);
    MatrixView<double> address_enormous(&value, 2U, 1U, address_overflow_stride, 1U);
    REQUIRE_THROWS_WITH(vm::linalg::submatrix(address_enormous, 1U, 0U, 1U, 1U),
                        Catch::Matchers::StartsWith("linalg view address overflow"));
    std::array<double, 5> too_small{};
    REQUIRE_THROWS_AS(vm::linalg::column_major_view(std::span<double>(too_small), 3U, 2U),
                      std::invalid_argument);
}

TEST_CASE("linalg BLAS-1 operations validate views and honor positive strides",
          "[linalg][blas-1]") {
    std::array<double, 5> x{1.0, 99.0, -2.0, 99.0, 3.0};
    std::array<double, 5> y{4.0, 99.0, 5.0, 99.0, -6.0};
    VectorView<double> x_view{x.data(), 3U, 2U};
    VectorView<double> y_view{y.data(), 3U, 2U};
    double result = 7.0;

    REQUIRE_NOTHROW(result = vm::linalg::dot(x_view, y_view));
    REQUIRE_THAT(result, WithinAbs(-24.0, 1.0e-14));
    REQUIRE_NOTHROW(result = vm::linalg::norm(x_view));
    REQUIRE_THAT(result, WithinAbs(std::sqrt(14.0), 1.0e-14));
    REQUIRE_NOTHROW(vm::linalg::axpy(0.5, x_view, y_view));
    REQUIRE(y[0U] == 4.5);
    REQUIRE(y[2U] == 4.0);
    REQUIRE(y[4U] == -4.5);
    REQUIRE_NOTHROW(vm::linalg::scale(-2.0, x_view));
    REQUIRE(x[0U] == -2.0);
    REQUIRE(x[2U] == 4.0);
    REQUIRE(x[4U] == -6.0);

    const std::array<double, 2> large{3.0e200, 4.0e200};
    REQUIRE_NOTHROW(result =
                        vm::linalg::norm(VectorView<const double>{large.data(), large.size()}));
    REQUIRE_THAT(result, WithinAbs(5.0e200, 1.0e187));
    const VectorView<const double> empty_input{nullptr, 0U};
    const VectorView<double> empty_output{nullptr, 0U};
    REQUIRE_NOTHROW(result = vm::linalg::dot(empty_input, empty_input));
    REQUIRE(result == 0.0);
    REQUIRE_NOTHROW(result = vm::linalg::norm(empty_input));
    REQUIRE(result == 0.0);
    REQUIRE_NOTHROW(vm::linalg::axpy(1.0, empty_input, empty_output));
    REQUIRE_NOTHROW(vm::linalg::scale(1.0, empty_output));

    const VectorView<const double> null_input{nullptr, 1U};
    const VectorView<double> null_output{nullptr, 1U};
    REQUIRE_THROWS_AS((vm::linalg::dot(null_input, y_view)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::dot(null_input, VectorView<const double>{y.data(), 1U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::dot(VectorView<const double>{x.data(), 1U}, null_input)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::norm(null_input)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::axpy(1.0, VectorView<const double>{x.data(), 1U}, null_output)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::axpy(1.0, VectorView<const double>{x.data(), 2U},
                                        VectorView<double>{y.data(), 1U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::scale(1.0, null_output)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::norm(VectorView<const double>{x.data(), 1U, 0U})),
                      std::invalid_argument);
    const std::size_t too_large = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    const VectorView<const double> huge_input{x.data(), too_large};
    const VectorView<double> huge_output{y.data(), too_large};
    REQUIRE_THROWS_AS((vm::linalg::dot(huge_input, huge_input)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::norm(huge_input)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::axpy(1.0, huge_input, huge_output)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::scale(1.0, huge_output)), std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::scale(1.0, VectorView<double>{x.data(), 1U, too_large})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::norm(VectorView<const double>{x.data(), 1U, too_large})),
                      std::invalid_argument);
}

TEST_CASE("linalg GEMM infers NN TN and NT layouts including beta", "[linalg][gemm]") {

    std::array<double, 18> a_storage{};
    std::array<double, 20> b_storage{};
    std::array<double, 24> c_storage{};
    MatrixView<double> a(a_storage.data(), 2U, 3U, 1U, 5U);
    MatrixView<double> b(b_storage.data(), 3U, 2U, 1U, 6U);
    MatrixView<double> c(c_storage.data(), 2U, 2U, 1U, 7U);
    const std::array<double, 6> a_values{1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
    const std::array<double, 6> b_values{7.0, 9.0, 11.0, 8.0, 10.0, 12.0};
    for (std::size_t column = 0; column < 3U; ++column)
        for (std::size_t row = 0; row < 2U; ++row)
            a.data()[row + column * a.col_stride()] = a_values[row + column * 2U];
    for (std::size_t column = 0; column < 2U; ++column)
        for (std::size_t row = 0; row < 3U; ++row)
            b.data()[row + column * b.col_stride()] = b_values[row + column * 3U];
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, a, b, 0.0, c));
    REQUIRE_THAT(c.data()[0U], WithinAbs(58.0, 1.0e-13));
    REQUIRE_THAT(c.data()[1U], WithinAbs(139.0, 1.0e-13));
    REQUIRE_THAT(c.data()[c.col_stride()], WithinAbs(64.0, 1.0e-13));
    REQUIRE_THAT(c.data()[1U + c.col_stride()], WithinAbs(154.0, 1.0e-13));
    REQUIRE_NOTHROW(vm::linalg::gemm(0.5, a, b, 1.0, c));
    REQUIRE_THAT(c.data()[0U], WithinAbs(87.0, 1.0e-13));
    c.data()[0U] = 8.0;
    c.data()[1U] = 6.0;
    c.data()[c.col_stride()] = 4.0;
    c.data()[1U + c.col_stride()] = 2.0;
    const MatrixView<const double> empty_a(nullptr, 2U, 0U, 1U, 2U);
    const MatrixView<const double> empty_b(nullptr, 0U, 2U, 1U, 0U);
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, empty_a, empty_b, 0.5, c));
    REQUIRE_THAT(c.data()[0U], WithinAbs(4.0, 1.0e-13));
    const MatrixView<const double> zero_row_a(nullptr, 0U, 1U, 1U, 0U);
    const MatrixView<const double> inaccessible_b(nullptr, 1U, 1U, 1U, 1U);
    const MatrixView<double> zero_row_output(nullptr, 0U, 1U, 1U, 0U);
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, zero_row_a, inaccessible_b, 0.0, zero_row_output));
    REQUIRE_THAT(c.data()[1U + c.col_stride()], WithinAbs(1.0, 1.0e-13));
    c.data()[0U] = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, empty_a, empty_b, 0.0, c));
    REQUIRE(c.data()[0U] == 0.0);

    std::array<double, 16> tn_storage{};
    MatrixView<double> tn(tn_storage.data(), 2U, 2U, 1U, 6U);
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, vm::linalg::transpose(b), b, 0.0, tn));
    for (std::size_t row = 0; row < 2U; ++row)
        for (std::size_t column = 0; column < 2U; ++column) {
            double expected = 0.0;
            for (std::size_t inner = 0; inner < 3U; ++inner)
                expected += element(b, inner, row) * element(b, inner, column);
            REQUIRE_THAT(element(tn, row, column), WithinAbs(expected, 1.0e-13));
        }

    std::array<double, 12> nt_storage{};
    MatrixView<double> nt(nt_storage.data(), 2U, 2U, 1U, 4U);
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, a, vm::linalg::transpose(a), 0.0, nt));
    REQUIRE_THAT(nt.data()[0U], WithinAbs(14.0, 1.0e-13));
    REQUIRE_THAT(nt.data()[1U], WithinAbs(32.0, 1.0e-13));
    REQUIRE_THAT(nt.data()[nt.col_stride()], WithinAbs(32.0, 1.0e-13));
    REQUIRE_THAT(nt.data()[1U + nt.col_stride()], WithinAbs(77.0, 1.0e-13));

    std::array<double, 20> sliced_a_storage{};
    std::array<double, 20> sliced_b_storage{};
    std::array<double, 20> sliced_c_storage{};
    MatrixView<double> sliced_a_owner(sliced_a_storage.data(), 5U, 3U, 1U, 6U);
    MatrixView<double> sliced_b_owner(sliced_b_storage.data(), 4U, 3U, 1U, 6U);
    MatrixView<double> sliced_c_owner(sliced_c_storage.data(), 5U, 2U, 1U, 7U);
    auto sliced_a = vm::linalg::submatrix(sliced_a_owner, 1U, 0U, 2U, 3U);
    auto sliced_b = vm::linalg::submatrix(sliced_b_owner, 1U, 0U, 3U, 2U);
    auto sliced_c = vm::linalg::submatrix(sliced_c_owner, 2U, 0U, 2U, 2U);
    for (std::size_t column = 0; column < sliced_a.cols(); ++column)
        for (std::size_t row = 0; row < sliced_a.rows(); ++row)
            sliced_a.data()[row + column * sliced_a.col_stride()] = a_values[row + column * 2U];
    for (std::size_t column = 0; column < sliced_b.cols(); ++column)
        for (std::size_t row = 0; row < sliced_b.rows(); ++row)
            sliced_b.data()[row + column * sliced_b.col_stride()] = b_values[row + column * 3U];
    REQUIRE_NOTHROW(vm::linalg::gemm(-1.0, sliced_a, sliced_b, 0.0, sliced_c));
    REQUIRE_THAT(element(sliced_c, 0U, 0U), WithinAbs(-58.0, 1.0e-13));
    REQUIRE_THAT(element(sliced_c, 1U, 1U), WithinAbs(-154.0, 1.0e-13));

    std::array<double, 3> row_values{1.0, 2.0, 3.0};
    std::array<double, 3> column_values{2.0, 3.0, 4.0};
    std::array<double, 9> outer_values{};
    double dot_value = 0.0;
    double scalar_value = 0.0;
    auto row = vm::linalg::column_major_view(row_values.data(), 1U, 3U);
    auto column = vm::linalg::column_major_view(column_values.data(), 3U, 1U);
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, vm::linalg::transpose(row), row, 0.0,
                                     vm::linalg::column_major_view(outer_values.data(), 3U, 3U)));
    REQUIRE_THAT(outer_values[8U], WithinAbs(9.0, 1.0e-13));
    REQUIRE_NOTHROW(vm::linalg::gemm(1.0, vm::linalg::transpose(column), column, 0.0,
                                     vm::linalg::column_major_view(&dot_value, 1U, 1U)));
    REQUIRE_THAT(dot_value, WithinAbs(29.0, 1.0e-13));
    REQUIRE_NOTHROW(vm::linalg::gemm(2.0, vm::linalg::column_major_view(row_values.data(), 1U, 1U),
                                     vm::linalg::column_major_view(column_values.data(), 1U, 1U),
                                     0.0, vm::linalg::column_major_view(&scalar_value, 1U, 1U)));
    REQUIRE_THAT(scalar_value, WithinAbs(4.0, 1.0e-13));

    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, MatrixView<const double>{a.data(), 2U, 2U, 1U, 2U}, b, 0.0, c)),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, a, b, 0.0, MatrixView<double>{c.data(), 1U, 2U, 1U, 2U})),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, a, b, 0.0, MatrixView<double>{c.data(), 2U, 1U, 1U, 2U})),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, a, b, 0.0, MatrixView<double>{nullptr, 2U, 2U, 1U, 2U})),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, a, b, 0.0, MatrixView<double>{c.data(), 2U, 2U, 2U, 4U})),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, a, b, 0.0, MatrixView<double>{c.data(), 2U, 2U, 1U, 1U})),
        std::invalid_argument);

    MatrixView<const double> unsupported(a.data(), 2U, 3U, 2U, 7U);
    REQUIRE_THROWS_AS((vm::linalg::gemm(1.0, unsupported, b, 0.0, c)), std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::gemm(1.0, a, MatrixView<const double>{b.data(), 3U, 2U, 2U, 7U}, 0.0, c)),
        std::invalid_argument);
    const std::size_t too_large = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    vm::linalg::detail::BlasOperand mapped{};
    REQUIRE_THROWS_AS((vm::linalg::detail::map_blas_operand(
                          MatrixView<const double>{a.data(), too_large, 1U, 1U, 1U}, mapped)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::detail::map_blas_operand(
                          MatrixView<const double>{a.data(), 1U, too_large, 1U, 1U}, mapped)),
                      std::invalid_argument);

    MatrixView<const double> huge(a.data(), too_large, 1U, 1U, too_large);
    MatrixView<const double> scalar(b.data(), 1U, 1U, 1U, 1U);
    MatrixView<double> huge_output(c.data(), too_large, 1U, 1U, too_large);
    REQUIRE_THROWS_AS((vm::linalg::gemm(1.0, huge, scalar, 0.0, huge_output)),
                      std::invalid_argument);
}

TEST_CASE("linalg host eigensolver QR and SVD operations preserve LAPACK semantics",
          "[linalg][lapack]") {
    MatrixView<double> empty_matrix(nullptr, 0U, 0U, 1U, 0U);
    vm::linalg::VectorView<double> empty_vector(nullptr, 0U);
    REQUIRE_NOTHROW(vm::linalg::symmetric_eigenvectors_upper(empty_matrix, empty_vector));
    REQUIRE_NOTHROW(vm::linalg::qr_factor(empty_matrix, empty_vector));
    REQUIRE_NOTHROW(vm::linalg::qr_form_thin_q(MatrixView<double>(nullptr, 0U, 3U, 1U, 0U),
                                               VectorView<const double>(nullptr, 0U)));
    REQUIRE_NOTHROW(vm::linalg::svd_thin(MatrixView<double>(nullptr, 0U, 3U, 1U, 0U), empty_vector,
                                         MatrixView<double>(nullptr, 0U, 0U, 1U, 0U),
                                         MatrixView<double>(nullptr, 0U, 3U, 1U, 0U)));

    double validation_storage = 0.0;
    REQUIRE_THROWS_AS((vm::linalg::symmetric_eigenvectors_upper(
                          MatrixView<double>(&validation_storage, 1U, 2U, 1U, 1U),
                          VectorView<double>(&validation_storage, 1U))),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::symmetric_eigenvectors_upper(
                          MatrixView<double>(&validation_storage, 2U, 2U, 1U, 2U),
                          VectorView<double>(&validation_storage, 1U))),
                      std::invalid_argument);

    vibemaquis::DenseMatrix<double> symmetric(2U, 2U);
    symmetric(0U, 0U) = 2.0;
    symmetric(1U, 0U) = 1.0;
    symmetric(0U, 1U) = 1.0;
    symmetric(1U, 1U) = 2.0;
    std::vector<double> eigenvalues(2U);
    REQUIRE_NOTHROW(vm::linalg::symmetric_eigenvectors_upper(vm::linalg::view(symmetric),
                                                             vm::linalg::view(eigenvalues)));
    REQUIRE_THAT(eigenvalues[0U], WithinAbs(1.0, 1.0e-13));
    REQUIRE_THAT(eigenvalues[1U], WithinAbs(3.0, 1.0e-13));

    vibemaquis::DenseMatrix<double> qr(3U, 2U);
    qr(0U, 0U) = 1.0;
    qr(1U, 0U) = 2.0;
    qr(2U, 0U) = 3.0;
    qr(0U, 1U) = 4.0;
    qr(1U, 1U) = 5.0;
    qr(2U, 1U) = 7.0;
    const std::array<double, 6> original{1.0, 2.0, 3.0, 4.0, 5.0, 7.0};
    std::vector<double> tau(2U);
    REQUIRE_NOTHROW(vm::linalg::qr_factor(vm::linalg::view(qr), vm::linalg::view(tau)));
    const double r00 = qr(0U, 0U);
    const double r01 = qr(0U, 1U);
    const double r11 = qr(1U, 1U);
    REQUIRE_NOTHROW(vm::linalg::qr_form_thin_q(vm::linalg::view(qr), vm::linalg::view(tau)));
    for (std::size_t row = 0; row < 3U; ++row) {
        REQUIRE_THAT(qr(row, 0U) * r00, WithinAbs(original[row], 2.0e-13));
        REQUIRE_THAT(qr(row, 0U) * r01 + qr(row, 1U) * r11, WithinAbs(original[row + 3U], 2.0e-13));
    }

    vibemaquis::DenseMatrix<double> svd_input(3U, 2U);
    svd_input.fill(0.0);
    svd_input(0U, 0U) = 3.0;
    svd_input(1U, 1U) = 2.0;
    vibemaquis::DenseMatrix<double> u(3U, 2U);
    vibemaquis::DenseMatrix<double> vt(2U, 2U);
    std::vector<double> singular(2U);
    REQUIRE_NOTHROW(vm::linalg::svd_thin(vm::linalg::view(svd_input), vm::linalg::view(singular),
                                         vm::linalg::view(u), vm::linalg::view(vt)));
    REQUIRE_THAT(singular[0U], WithinAbs(3.0, 1.0e-13));
    REQUIRE_THAT(singular[1U], WithinAbs(2.0, 1.0e-13));

    double dummy = 0.0;
    const std::size_t too_large = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
    REQUIRE_THROWS_AS((vm::linalg::symmetric_eigenvectors_upper(
                          MatrixView<double>(&dummy, too_large, too_large, 1U, too_large),
                          vm::linalg::VectorView<double>(&dummy, too_large))),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_factor(MatrixView<double>(&dummy, too_large, 1U, 1U, too_large),
                               vm::linalg::VectorView<double>(&dummy, 1U))),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::symmetric_eigenvectors_upper(MatrixView<double>(&dummy, 1U, 1U, 1U, 1U),
                                                  VectorView<double>(&dummy, too_large))),
        std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::qr_form_thin_q(MatrixView<double>(&dummy, 1U, 1U, 1U, 1U),
                                                  VectorView<const double>(&dummy, too_large))),
                      std::invalid_argument);

    std::array<double, 12> wide_qr_storage{};
    MatrixView<double> wide_qr(wide_qr_storage.data(), 2U, 3U, 1U, 4U);
    const std::array<double, 6> wide_original{1.0, 2.0, 3.0, 5.0, 7.0, 11.0};
    for (std::size_t column = 0; column < 3U; ++column)
        for (std::size_t row = 0; row < 2U; ++row)
            wide_qr.data()[row + column * wide_qr.col_stride()] = wide_original[row + column * 2U];
    std::array<double, 2> wide_tau{};
    REQUIRE_NOTHROW(vm::linalg::qr_factor(wide_qr, vm::linalg::view(std::span<double>(wide_tau))));
    std::array<double, 6> wide_r{};
    for (std::size_t column = 0; column < 3U; ++column)
        for (std::size_t row = 0; row < std::min<std::size_t>(2U, column + 1U); ++row)
            wide_r[row + column * 2U] = wide_qr.data()[row + column * wide_qr.col_stride()];
    REQUIRE_NOTHROW(
        vm::linalg::qr_form_thin_q(wide_qr, vm::linalg::view(std::span<double>(wide_tau))));
    for (std::size_t column = 0; column < 3U; ++column)
        for (std::size_t row = 0; row < 2U; ++row) {
            double reconstructed = 0.0;
            for (std::size_t inner = 0; inner < 2U; ++inner)
                reconstructed += wide_qr.data()[row + inner * wide_qr.col_stride()] *
                                 wide_r[inner + column * 2U];
            REQUIRE_THAT(reconstructed, WithinAbs(wide_original[row + column * 2U], 3.0e-13));
        }
    for (std::size_t lhs = 0; lhs < 2U; ++lhs)
        for (std::size_t rhs = 0; rhs < 2U; ++rhs) {
            double dot = 0.0;
            for (std::size_t row = 0; row < 2U; ++row)
                dot += wide_qr.data()[row + lhs * wide_qr.col_stride()] *
                       wide_qr.data()[row + rhs * wide_qr.col_stride()];
            REQUIRE_THAT(dot, WithinAbs(lhs == rhs ? 1.0 : 0.0, 3.0e-13));
        }

    std::array<double, 12> wide_svd_storage{};
    MatrixView<double> wide_svd(wide_svd_storage.data(), 2U, 3U, 1U, 4U);
    wide_svd.data()[0U] = 3.0;
    wide_svd.data()[1U + wide_svd.col_stride()] = 2.0;
    std::array<double, 6> wide_u_storage{};
    std::array<double, 12> wide_vt_storage{};
    MatrixView<double> wide_u(wide_u_storage.data(), 2U, 2U, 1U, 3U);
    MatrixView<double> wide_vt(wide_vt_storage.data(), 2U, 3U, 1U, 4U);
    std::array<double, 2> wide_singular{};
    REQUIRE_NOTHROW(vm::linalg::svd_thin(
        wide_svd, vm::linalg::view(std::span<double>(wide_singular)), wide_u, wide_vt));
    REQUIRE_THAT(wide_singular[0U], WithinAbs(3.0, 1.0e-13));
    REQUIRE_THAT(wide_singular[1U], WithinAbs(2.0, 1.0e-13));
    for (std::size_t row = 0; row < 2U; ++row)
        for (std::size_t column = 0; column < 3U; ++column) {
            double reconstructed = 0.0;
            for (std::size_t inner = 0; inner < 2U; ++inner)
                reconstructed += wide_u.data()[row + inner * wide_u.col_stride()] *
                                 wide_singular[inner] *
                                 wide_vt.data()[inner + column * wide_vt.col_stride()];
            const double expected = row == column ? (row == 0U ? 3.0 : 2.0) : 0.0;
            REQUIRE_THAT(reconstructed, WithinAbs(expected, 3.0e-13));
        }
}

TEST_CASE("linalg host decompositions validate views and reconstruct tiny matrices",
          "[linalg][lapack]") {
    constexpr double tolerance = 5.0e-13;

    const std::array<double, 4> original_qr{1.0, 3.0, 2.0, 4.0};
    auto qr = original_qr;
    std::array<double, 2> tau{};
    auto qr_view = vm::linalg::column_major_view(qr.data(), 2U, 2U);
    auto tau_view = vm::linalg::view(std::span<double>(tau));
    REQUIRE_NOTHROW(vm::linalg::qr_factor(qr_view, tau_view));
    const std::array<double, 4> r{qr[0U], 0.0, qr[2U], qr[3U]};
    REQUIRE_NOTHROW(vm::linalg::qr_form_thin_q(qr_view, tau_view));
    for (std::size_t row = 0; row < 2U; ++row)
        for (std::size_t column = 0; column < 2U; ++column) {
            double reconstructed = 0.0;
            double orthogonality = 0.0;
            for (std::size_t inner = 0; inner < 2U; ++inner) {
                reconstructed += qr[row + inner * 2U] * r[inner + column * 2U];
                orthogonality += qr[inner + row * 2U] * qr[inner + column * 2U];
            }
            REQUIRE_THAT(reconstructed, WithinAbs(original_qr[row + column * 2U], tolerance));
            REQUIRE_THAT(orthogonality, WithinAbs(row == column ? 1.0 : 0.0, tolerance));
        }

    REQUIRE_THROWS_AS((vm::linalg::qr_factor(qr_view, VectorView<double>{tau.data(), 1U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_factor(MatrixView<double>{nullptr, 2U, 2U, 1U, 2U}, tau_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_factor(MatrixView<double>{qr.data(), 2U, 2U, 2U, 4U}, tau_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::qr_factor(qr_view, VectorView<double>{nullptr, 2U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::qr_factor(qr_view, VectorView<double>{tau.data(), 2U, 2U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_form_thin_q(qr_view, VectorView<const double>{tau.data(), 1U})),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_form_thin_q(MatrixView<double>{nullptr, 2U, 2U, 1U, 2U}, tau_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_form_thin_q(MatrixView<double>{qr.data(), 2U, 2U, 2U, 4U}, tau_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::qr_form_thin_q(qr_view, VectorView<const double>{nullptr, 2U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::qr_form_thin_q(qr_view, VectorView<const double>{tau.data(), 2U, 2U})),
        std::invalid_argument);

    const std::array<double, 4> original_svd{3.0, 0.0, 1.0, 2.0};
    auto svd = original_svd;
    std::array<double, 2> singular_values{};
    std::array<double, 4> u{};
    std::array<double, 4> vt{};
    auto svd_view = vm::linalg::column_major_view(svd.data(), 2U, 2U);
    auto singular_values_view = vm::linalg::view(std::span<double>(singular_values));
    auto u_view = vm::linalg::column_major_view(u.data(), 2U, 2U);
    auto vt_view = vm::linalg::column_major_view(vt.data(), 2U, 2U);
    REQUIRE_NOTHROW(vm::linalg::svd_thin(svd_view, singular_values_view, u_view, vt_view));
    for (std::size_t row = 0; row < 2U; ++row)
        for (std::size_t column = 0; column < 2U; ++column) {
            double reconstructed = 0.0;
            double u_orthogonality = 0.0;
            double vt_orthogonality = 0.0;
            for (std::size_t inner = 0; inner < 2U; ++inner) {
                reconstructed +=
                    u[row + inner * 2U] * singular_values[inner] * vt[inner + column * 2U];
                u_orthogonality += u[inner + row * 2U] * u[inner + column * 2U];
                vt_orthogonality += vt[row + inner * 2U] * vt[column + inner * 2U];
            }
            REQUIRE_THAT(reconstructed, WithinAbs(original_svd[row + column * 2U], tolerance));
            REQUIRE_THAT(u_orthogonality, WithinAbs(row == column ? 1.0 : 0.0, tolerance));
            REQUIRE_THAT(vt_orthogonality, WithinAbs(row == column ? 1.0 : 0.0, tolerance));
        }

    REQUIRE_THROWS_AS(
        (vm::linalg::svd_thin(svd_view, VectorView<double>{singular_values.data(), 1U}, u_view,
                              vt_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::svd_thin(MatrixView<double>{nullptr, 2U, 2U, 1U, 2U},
                                            singular_values_view, u_view, vt_view)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::svd_thin(MatrixView<double>{svd.data(), 2U, 2U, 2U, 4U},
                                            singular_values_view, u_view, vt_view)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::svd_thin(svd_view, VectorView<double>{nullptr, 2U}, u_view, vt_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        (vm::linalg::svd_thin(svd_view, VectorView<double>{singular_values.data(), 2U, 2U}, u_view,
                              vt_view)),
        std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::svd_thin(svd_view, singular_values_view,
                                            MatrixView<double>{nullptr, 2U, 2U, 1U, 2U}, vt_view)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::svd_thin(svd_view, singular_values_view,
                                            MatrixView<double>{u.data(), 2U, 2U, 2U, 4U}, vt_view)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::svd_thin(svd_view, singular_values_view, u_view,
                                            MatrixView<double>{nullptr, 2U, 2U, 1U, 2U})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::svd_thin(svd_view, singular_values_view, u_view,
                                            MatrixView<double>{vt.data(), 2U, 2U, 2U, 4U})),
                      std::invalid_argument);
}

TEST_CASE("prepared GEMM reuses a validated padded shape with changing storage", "[linalg][gemm]") {
    const bool ta = GENERATE(false, true);
    const bool tb = GENERATE(false, true);
    constexpr std::size_t m = 3U, n = 2U, k = 4U;
    const auto lda = (ta ? k : m) + 2U;
    const auto ldb = (tb ? n : k) + 3U;
    constexpr auto ldc = m + 4U;
    const vm::linalg::PreparedGemm plan(m, n, k, ta, tb, lda, ldb, ldc);
    std::array<std::vector<double>, 2U> a, b, c;
    for (std::size_t sample = 0U; sample < a.size(); ++sample) {
        a[sample].resize(lda * (ta ? m : k));
        b[sample].resize(ldb * (tb ? k : n));
        c[sample].assign(ldc * n, 0.75);
        for (std::size_t i = 0U; i < a[sample].size(); ++i)
            a[sample][i] = std::sin(static_cast<double>(i + sample) + 0.3);
        for (std::size_t i = 0U; i < b[sample].size(); ++i)
            b[sample][i] = std::cos(static_cast<double>(i + sample) + 0.7);
    }
    for (std::size_t sample = 0U; sample < a.size(); ++sample) {
        const MatrixView<const double> av(a[sample].data(), m, k, ta ? lda : 1U, ta ? 1U : lda);
        const MatrixView<const double> bv(b[sample].data(), k, n, tb ? ldb : 1U, tb ? 1U : ldb);
        plan.apply(1.7, a[sample].data(), b[sample].data(), -0.3, c[sample].data());
        for (std::size_t j = 0U; j < n; ++j)
            for (std::size_t i = 0U; i < m; ++i) {
                double expected = -0.3 * 0.75;
                for (std::size_t p = 0U; p < k; ++p)
                    expected += 1.7 * element(av, i, p) * element(bv, p, j);
                REQUIRE_THAT(c[sample][i + j * ldc], WithinAbs(expected, 1e-12));
            }
        for (std::size_t j = 0U; j < n; ++j)
            for (std::size_t i = m; i < ldc; ++i)
                REQUIRE(c[sample][i + j * ldc] == 0.75);
    }
    REQUIRE_THROWS_AS((vm::linalg::PreparedGemm(0U, n, k, ta, tb, lda, ldb, ldc)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::PreparedGemm(m, n, k, false, tb, m - 1U, ldb, ldc)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::PreparedGemm(m, n, k, ta, true, lda, n - 1U, ldc)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::PreparedGemm(m, n, k, ta, tb, lda, ldb, m - 1U)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((vm::linalg::PreparedGemm(std::numeric_limits<std::size_t>::max(), n, k, ta,
                                                tb, lda, ldb, ldc)),
                      std::invalid_argument);
}

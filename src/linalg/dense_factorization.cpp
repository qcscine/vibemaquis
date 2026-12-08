#include "linalg/dense_factorization.hpp"
#include "base/text.hpp"

#include "linalg/dense_matrix.hpp"
#include "linalg/host.hpp"
#include "linalg/orientation.hpp"
#include "linalg/view.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {

DenseEigen dense_eigen(DenseMatrix<double> input) {
    if (input.rows() == 0U || input.rows() != input.cols())
        throw std::invalid_argument("symmetric eigensolve requires a nonempty square matrix: got " +
                                    vm::base::text(input.rows()) + "x" +
                                    vm::base::text(input.cols()));
    std::vector<double> values(input.rows());
    vm::linalg::symmetric_eigenvectors_upper(vm::linalg::view(input), vm::linalg::view(values));
    return {std::move(input), std::move(values)};
}

DenseEigen DenseFactorizationProvider::eigen(DenseMatrix<double> input) const {
    return dense_eigen(std::move(input));
}

DenseQr dense_qr(DenseMatrix<double> input) {
    const std::size_t m = input.rows();
    const std::size_t n = input.cols();
    const std::size_t rank = std::min(m, n);
    if (rank == 0U)
        throw std::invalid_argument("vibemaquis dense QR received an empty matrix: " +
                                    vm::base::text(m) + "x" + vm::base::text(n));
    std::vector<double> tau(rank);
    vm::linalg::qr_factor(vm::linalg::view(input), vm::linalg::view(tau));

    DenseMatrix<double> r(rank, n);
    r.fill(0.0);
    for (std::size_t column = 0; column < n; ++column)
        for (std::size_t row = 0; row < std::min(rank, column + 1U); ++row)
            r(row, column) = input(row, column);

    vm::linalg::qr_form_thin_q(vm::linalg::view(input), vm::linalg::view(tau));
    DenseMatrix<double> q(m, rank);
    for (std::size_t column = 0; column < rank; ++column)
        for (std::size_t row = 0; row < m; ++row)
            q(row, column) = input(row, column);
    return {std::move(q), std::move(r)};
}

DenseMatrix<double> canonical_eigenspace(vm::linalg::MatrixView<const double> vectors,
                                         std::string_view caller, std::size_t offset,
                                         std::optional<std::size_t> block) {
    const auto n = vectors.rows(), k = vectors.cols();
    if (k == 0U || n < k || vectors.data() == nullptr ||
        ((vectors.row_stride() != 1U || vectors.col_stride() < n) &&
         (vectors.col_stride() != 1U || vectors.row_stride() < k)))
        throw std::invalid_argument("eigenspace canonicalization needs a nonempty n x k basis: " +
                                    vm::base::text(n) + "x" + vm::base::text(k));
    DenseMatrix<double> work(k, n);
    for (std::size_t axis = 0U; axis < n; ++axis)
        for (std::size_t row = 0U; row < k; ++row) {
            const double value =
                vectors.data()[axis * vectors.row_stride() + row * vectors.col_stride()];
            if (!std::isfinite(value))
                throw std::invalid_argument("eigenspace canonicalization basis is nonfinite");
            work(row, axis) = value;
        }
    std::vector<double> tau(k);
    vm::linalg::qr_factor_pivoted(vm::linalg::view(work), vm::linalg::view(tau));
    const double threshold = 64.0 * std::numeric_limits<double>::epsilon() *
                             std::max(1.0, std::sqrt(static_cast<double>(k)));
    for (std::size_t p = 0U; p < k; ++p) {
        const double pivot = std::abs(work(p, p));
        if (!std::isfinite(pivot) || !(pivot > threshold))
            throw std::runtime_error(
                std::string(caller) + (block ? "=" + vm::base::text(*block) : std::string{}) +
                ", cluster offset=" + vm::base::text(offset) +
                ": eigenspace canonicalization lost rank: cluster size=" + vm::base::text(k) +
                ", extent=" + vm::base::text(n) + ", pivot=" + vm::base::text(p) +
                ", norm=" + vm::base::text(pivot) + ", threshold=" + vm::base::text(threshold));
    }
    vm::linalg::qr_form_thin_q(vm::linalg::view(work), vm::linalg::view(tau));
    DenseMatrix<double> canonical(n, k);
    vm::linalg::gemm(1.0, vectors, vm::linalg::submatrix(vm::linalg::view(work), 0U, 0U, k, k), 0.0,
                     vm::linalg::view(canonical));
    for (std::size_t column = 0U; column < k; ++column)
        (void)vm::linalg::orient_positive(std::span(canonical.data() + column * n, n));
    return canonical;
}

DenseMatrix<double> dense_transpose_copy(const DenseMatrix<double>& input) {
    DenseMatrix<double> output(input.cols(), input.rows());
    for (std::size_t column = 0; column < input.cols(); ++column)
        for (std::size_t row = 0; row < input.rows(); ++row)
            output(column, row) = input(row, column);
    return output;
}

DenseSvd dense_svd(const DenseMatrix<double>& input) {
    const std::size_t rows = input.rows();
    const std::size_t cols = input.cols();
    const std::size_t rank = std::min(rows, cols);
    if (rank == 0U)
        throw std::invalid_argument("vibemaquis dense SVD received an empty matrix: " +
                                    vm::base::text(rows) + "x" + vm::base::text(cols));
    DenseMatrix<double> work(rows, cols);
    std::copy(input.data(), input.data() + input.size(), work.data());
    DenseMatrix<double> u(rows, rank);
    DenseMatrix<double> vt(rank, cols);
    std::vector<double> singular(rank);
    vm::linalg::svd_thin(vm::linalg::view(work), vm::linalg::view(singular), vm::linalg::view(u),
                         vm::linalg::view(vt));

    DenseSvd result{std::move(u), std::move(singular), std::move(vt)};
    normalize_svd_signs(result);
    return result;
}

void normalize_svd_signs(DenseSvd& svd) {
    auto& u = svd.u;
    auto& vt = svd.vt;
    const std::size_t rows = u.rows();
    const std::size_t cols = vt.cols();
    const std::size_t rank = svd.singular.size();
    for (std::size_t k = 0; k < rank; ++k)
        if (vm::linalg::orient_positive(std::span<double>(u.data() + k * u.ld(), rows)))
            for (std::size_t column = 0; column < cols; ++column)
                vt(k, column) = -vt(k, column);
}

} // namespace vibemaquis

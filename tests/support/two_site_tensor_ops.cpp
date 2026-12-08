#include "two_site_tensor_ops.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "solver/local_linear_algebra.hpp"
#include <cmath>
#include <stdexcept>

namespace vibemaquis {
namespace {
bool same_shape(const TwoSiteTensor& expected, const TwoSiteTensor& actual) {
    if (!detail::same_index(expected.physical_left_index(), actual.physical_left_index()) ||
        !detail::same_index(expected.physical_right_index(), actual.physical_right_index()) ||
        !detail::same_index(expected.left_index(), actual.left_index()) ||
        !detail::same_index(expected.right_index(), actual.right_index()))
        return false;
    const auto lhs = expected.data().blocks();
    const auto rhs = actual.data().blocks();
    if (lhs.size() != rhs.size())
        return false;
    for (std::size_t block = 0; block < lhs.size(); ++block)
        if (lhs[block].source != rhs[block].source || lhs[block].target != rhs[block].target ||
            lhs[block].values.rows() != rhs[block].values.rows() ||
            lhs[block].values.cols() != rhs[block].values.cols())
            return false;
    return true;
}

void require_same_shape(const TwoSiteTensor& expected, const TwoSiteTensor& actual) {
    if (!same_shape(expected, actual))
        throw std::invalid_argument("vibemaquis two-site tensor shape differs");
}

} // namespace

TwoSiteTensor TwoSiteTensorOps::clone(const TwoSiteTensor& value) const {
    return value.clone();
}

TwoSiteTensor TwoSiteTensorOps::zero_like(const TwoSiteTensor& value) const {
    return value.zero_like();
}

double TwoSiteTensorOps::dot(const TwoSiteTensor& lhs, const TwoSiteTensor& rhs) const {
    require_same_shape(lhs, rhs);
    return frobenius_inner_product(lhs.data(), rhs.data());
}

std::size_t TwoSiteTensorOps::storage_bytes(const TwoSiteTensor& value) const noexcept {
    std::size_t nscalars = 0U;
    for (const auto& block : value.data().blocks())
        nscalars += block.values.size();
    return nscalars * sizeof(double);
}

void TwoSiteTensorOps::scale(double alpha, TwoSiteTensor& value) const {
    value.data().scale(alpha);
}

void TwoSiteTensorOps::axpy(double alpha, const TwoSiteTensor& x, TwoSiteTensor& y) const {
    require_same_shape(x, y);
    y.data().axpy(alpha, x.data());
}

} // namespace vibemaquis

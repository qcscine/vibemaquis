#include "base/text.hpp"
#include "dmrg/measurement/dense_rdm_tensor_access.hpp"
#include "dmrg/measurement/packed_rdm3_access.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0U && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::length_error("packed 3-RDM size overflow: product of " + vm::base::text(a) +
                                " and " + vm::base::text(b) + " exceeds size_t");
    return a * b;
}

// Number of non-increasing triples drawn from n values: C(n+2, 3).
std::size_t triples(std::size_t n) {
    std::array<std::size_t, 3> f{n, n + 1U, n + 2U};
    if (f[2] < n)
        throw std::length_error("packed 3-RDM size overflow: triple count for " +
                                vm::base::text(n) + " values exceeds size_t");
    // Divide before multiplying so the result stays exact whenever it fits.
    for (auto& x : f)
        if (x % 3U == 0U) {
            x /= 3U;
            break;
        }
    for (auto& x : f)
        if (x % 2U == 0U) {
            x /= 2U;
            break;
        }
    return checked_mul(checked_mul(f[0], f[1]), f[2]);
}

std::size_t pairs(std::size_t n) {
    return n % 2U == 0U ? checked_mul(n / 2U, n + 1U) : checked_mul(n, (n + 1U) / 2U);
}

std::size_t pair_count(std::size_t norbitals) {
    return checked_mul(norbitals, norbitals);
}

} // namespace

struct PackedRDM3::Impl {
    std::vector<double> values;
    std::size_t norbitals = 0U;
};

PackedRDM3 detail::PackedRDM3Access::make(std::vector<double>&& values, std::size_t norbitals) {
    if (values.size() != PackedRDM3::packed_size(norbitals))
        throw std::invalid_argument("packed 3-RDM storage has wrong size: got " +
                                    vm::base::text(values.size()) + " values, expected " +
                                    vm::base::text(PackedRDM3::packed_size(norbitals)) + " for " +
                                    vm::base::text(norbitals) + " orbitals");
    auto impl = std::make_shared<PackedRDM3::Impl>();
    impl->values = std::move(values);
    impl->norbitals = norbitals;
    PackedRDM3 out;
    out.impl_ = std::move(impl);
    return out;
}

PackedRDM3::PackedRDM3() noexcept = default;
PackedRDM3::PackedRDM3(const PackedRDM3&) noexcept = default;
PackedRDM3::PackedRDM3(PackedRDM3&&) noexcept = default;
PackedRDM3& PackedRDM3::operator=(const PackedRDM3&) noexcept = default;
PackedRDM3& PackedRDM3::operator=(PackedRDM3&&) noexcept = default;
PackedRDM3::~PackedRDM3() = default;

bool PackedRDM3::valid() const noexcept {
    return bool(impl_);
}
std::size_t PackedRDM3::norbitals() const noexcept {
    return impl_ ? impl_->norbitals : 0U;
}
std::span<const double> PackedRDM3::values() const noexcept {
    return impl_ ? std::span<const double>(impl_->values) : std::span<const double>{};
}

std::size_t PackedRDM3::packed_size(std::size_t norbitals) {
    return triples(pair_count(norbitals));
}

std::size_t PackedRDM3::packed_offset(std::size_t norbitals, std::size_t t, std::size_t u,
                                      std::size_t v, std::size_t x, std::size_t y, std::size_t z) {
    for (const auto index : {t, u, v, x, y, z})
        if (index >= norbitals)
            throw std::out_of_range("packed 3-RDM orbital index is out of range: index " +
                                    vm::base::text(index) + " with " + vm::base::text(norbitals) +
                                    " orbitals");
    std::array<std::size_t, 3> p{t * norbitals + u, v * norbitals + x, y * norbitals + z};
    std::sort(p.begin(), p.end(), [](std::size_t a, std::size_t b) { return a > b; });
    return triples(p[0]) + pairs(p[1]) + p[2];
}

double PackedRDM3::operator()(std::size_t t, std::size_t u, std::size_t v, std::size_t x,
                              std::size_t y, std::size_t z) const {
    if (!impl_)
        throw std::logic_error("packed 3-RDM is invalid: element access on an empty object");
    return impl_->values[packed_offset(impl_->norbitals, t, u, v, x, y, z)];
}

DenseRDMTensor PackedRDM3::to_dense() const {
    if (!impl_)
        throw std::logic_error("packed 3-RDM is invalid: to_dense on an empty object");
    const auto k = impl_->norbitals;
    const auto pairs_total = pair_count(k);
    const auto count = checked_mul(checked_mul(pairs_total, pairs_total), pairs_total);
    std::vector<double> dense(count);
    std::size_t o = 0U;
    for (std::size_t a = 0; a < pairs_total; ++a)
        for (std::size_t b = 0; b < pairs_total; ++b)
            for (std::size_t c = 0; c < pairs_total; ++c, ++o) {
                std::array<std::size_t, 3> p{a, b, c};
                std::sort(p.begin(), p.end(), [](std::size_t l, std::size_t r) { return l > r; });
                dense[o] = impl_->values[triples(p[0]) + pairs(p[1]) + p[2]];
            }
    return detail::DenseRDMTensorAccess::make(std::move(dense), k, 3U);
}

} // namespace vibemaquis

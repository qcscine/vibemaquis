#pragma once

#include "dmrg/tensor/two_site.hpp"

#include <cstddef>

namespace vibemaquis {

// Solver-vector operations internal to the SU2 two-site backend.
// Every binary operation validates the complete reduced block layout before
// touching storage.

struct TwoSiteTensorOps {
    [[nodiscard]] TwoSiteTensor clone(const TwoSiteTensor& value) const;
    [[nodiscard]] TwoSiteTensor zero_like(const TwoSiteTensor& value) const;
    [[nodiscard]] double dot(const TwoSiteTensor& lhs, const TwoSiteTensor& rhs) const;
    [[nodiscard]] std::size_t storage_bytes(const TwoSiteTensor& value) const noexcept;
    [[nodiscard]] std::size_t scalar_size(const TwoSiteTensor& value) const noexcept {
        return storage_bytes(value) / sizeof(double);
    }
    void scale(double alpha, TwoSiteTensor& value) const;
    void axpy(double alpha, const TwoSiteTensor& x, TwoSiteTensor& y) const;
};

} // namespace vibemaquis

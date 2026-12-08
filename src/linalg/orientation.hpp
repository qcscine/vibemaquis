#pragma once

#include "linalg/view.hpp"

#include <cmath>
#include <cstddef>
#include <span>

namespace vm::linalg {

// The index of the largest-magnitude entry, the first on a tie; 0 for an empty view.
[[nodiscard]] inline std::size_t largest_magnitude_index(VectorView<const double> values) noexcept {
    std::size_t pivot = 0U;
    for (std::size_t i = 1U; i < values.size(); ++i)
        if (std::abs(values.data()[i * values.stride()]) >
            std::abs(values.data()[pivot * values.stride()]))
            pivot = i;
    return pivot;
}

[[nodiscard]] inline std::size_t largest_magnitude_index(std::span<const double> values) noexcept {
    return largest_magnitude_index(view(values));
}

// Negates `values` when its largest-magnitude entry is negative, the deterministic sign every
// factorization and eigensolver here shares; returns whether it did.
inline bool orient_positive(VectorView<double> values) noexcept {
    if (values.empty() || values.data()[largest_magnitude_index(values) * values.stride()] >= 0.0)
        return false;
    for (std::size_t i = 0U; i < values.size(); ++i)
        values.data()[i * values.stride()] = -values.data()[i * values.stride()];
    return true;
}

inline bool orient_positive(std::span<double> values) noexcept {
    return orient_positive(view(values));
}

} // namespace vm::linalg

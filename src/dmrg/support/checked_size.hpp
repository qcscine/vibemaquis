#pragma once

#include "base/text.hpp"
#include "dmrg/support/errors.hpp"

#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vibemaquis::dmrg_detail {

[[nodiscard]] inline std::size_t checked_size_multiply(std::size_t lhs, std::size_t rhs,
                                                       std::string_view what) {
    if (rhs != 0U && lhs > std::numeric_limits<std::size_t>::max() / rhs)
        throw ValidationError(std::string(what) + " size overflows: " + vm::base::text(lhs) +
                              " * " + vm::base::text(rhs) + " exceeds size_t maximum " +
                              vm::base::text(std::numeric_limits<std::size_t>::max()));
    return lhs * rhs;
}

// n(n + 1)/2, the number of pairs (a, b) with b <= a < n.
[[nodiscard]] inline std::size_t checked_npairs(std::size_t n, std::string_view what) {
    if (n == std::numeric_limits<std::size_t>::max())
        throw ValidationError(std::string(what) + " size overflows: n = " + vm::base::text(n) +
                              " is the size_t maximum, so n + 1 wraps");
    return checked_size_multiply(n, n + 1U, what) / 2U;
}

template <class T>
[[nodiscard]] inline std::size_t checked_vector_size(std::size_t count, std::string_view what) {
    if (count > std::vector<T>{}.max_size())
        throw ValidationError(std::string(what) +
                              " exceeds container capacity: " + vm::base::text(count) +
                              " elements, maximum " + vm::base::text(std::vector<T>{}.max_size()));
    return count;
}

template <class T>
[[nodiscard]] inline std::size_t checked_vector_bytes(std::size_t count, std::string_view what) {
    (void)checked_vector_size<T>(count, what);
    return checked_size_multiply(count, sizeof(T), what);
}

[[nodiscard]] inline std::pair<std::size_t, std::size_t>
checked_dense_integral_counts(std::size_t norb) {
    const auto n2 = checked_size_multiply(norb, norb, "dense integral N^2");
    const auto n4 = checked_size_multiply(n2, n2, "dense integral N^4");
    (void)checked_vector_size<double>(n2, "one-body integral owner");
    (void)checked_vector_size<double>(n4, "two-body integral owner");
    return {n2, n4};
}

} // namespace vibemaquis::dmrg_detail

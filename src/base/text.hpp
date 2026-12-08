#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>

namespace vm::base {

// A number as message text: an integer in full, a floating value in the shortest form that reads
// back to the same value (std::to_string prints 1e-14 as 0.000000 and 0.1 as 0.100000).
template <class T>
    requires std::is_arithmetic_v<T>
[[nodiscard]] std::string text(T value) {
    if constexpr (std::is_floating_point_v<T>) {
        char buffer[32];
        for (int digits = 1; digits <= 17; ++digits) { // numeric-literal: double round-trip digits
            std::snprintf(buffer, sizeof(buffer), "%.*g", digits, static_cast<double>(value));
            if (std::strtod(buffer, nullptr) == static_cast<double>(value))
                break;
        }
        return buffer;
    } else {
        return std::to_string(value);
    }
}

template <class Values>
std::string list(const Values& schedule) {
    std::string text = "[";
    for (std::size_t i = 0U; i < schedule.size(); ++i)
        text += (i == 0U ? "" : ", ") + vm::base::text(schedule[i]);
    return text + "]";
}

} // namespace vm::base

#pragma once

#include "base/call_site.hpp"
#include "base/text.hpp"

#include <cstddef>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

namespace vm::base {

// a + b, or std::overflow_error(`what`, the operands and the caller) when it does not fit in
// size_t.
[[nodiscard]] inline std::size_t
checked_add(std::size_t a, std::size_t b, const char* what,
            const std::source_location& where = std::source_location::current()) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error(
            std::string(what) + ": " + vm::base::text(a) + " + " + vm::base::text(b) + " exceeds " +
            vm::base::text(std::numeric_limits<std::size_t>::max()) + call_site(where));
    return a + b;
}

// a * b, or std::overflow_error(`what`, the operands and the caller) when it does not fit in
// size_t.
[[nodiscard]] inline std::size_t
checked_multiply(std::size_t a, std::size_t b, const char* what,
                 const std::source_location& where = std::source_location::current()) {
    if (a != 0U && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error(
            std::string(what) + ": " + vm::base::text(a) + " * " + vm::base::text(b) + " exceeds " +
            vm::base::text(std::numeric_limits<std::size_t>::max()) + call_site(where));
    return a * b;
}

} // namespace vm::base

#pragma once

#include <cstdio>
#include <exception>

namespace vibemaquis::detail {

[[noreturn]] inline void invariant_failure(const char* expression, const char* message,
                                           const char* file, int line,
                                           const char* function) noexcept {
    std::fprintf(stderr, "vibemaquis invariant failed at %s:%d in %s: (%s) -- %s\n", file, line,
                 function, expression, message);
    std::fflush(stderr);
    std::terminate();
}

inline void check_invariant(bool condition, const char* expression, const char* message,
                            const char* file, int line, const char* function) noexcept {
    if (!condition)
        invariant_failure(expression, message, file, line, function);
}

} // namespace vibemaquis::detail

#define VM_INVARIANT(condition, message)                                                           \
    ::vibemaquis::detail::check_invariant(static_cast<bool>(condition), #condition, (message),     \
                                          __FILE__, __LINE__, static_cast<const char*>(__func__))

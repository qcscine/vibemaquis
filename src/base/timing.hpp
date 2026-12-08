#pragma once

#include <chrono>

namespace vm::base {

// Seconds of steady-clock time elapsed since `started`.
[[nodiscard]] inline double seconds_since(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

} // namespace vm::base

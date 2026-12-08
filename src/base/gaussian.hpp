#pragma once

#include <cmath>
#include <numbers>
#include <random>

namespace vm::base {

// A standard normal value from two draws of `engine` (Box–Muller). std::normal_distribution's
// algorithm is left to the standard library, so libstdc++ and libc++ turn one seed into different
// starts; this gives the same values everywhere, up to the last bit of the platform's log and cos.
[[nodiscard]] inline double standard_normal(std::mt19937_64& engine) {
    const double u =
        1.0 - static_cast<double>(engine() >> 11U) * 0x1.0p-53;        // (0, 1]: log(u) finite
    const double v = static_cast<double>(engine() >> 11U) * 0x1.0p-53; // [0, 1)
    return std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * std::numbers::pi * v);
}

} // namespace vm::base

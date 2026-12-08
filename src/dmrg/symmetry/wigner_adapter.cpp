#include "base/fnv.hpp"
#include "dmrg/symmetry/wigner.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <wignernj.h>

namespace vibemaquis {
namespace {

bool admissible_triangle(int two_a, int two_b, int two_c) noexcept {
    if (two_a < 0 || two_b < 0 || two_c < 0) {
        return false;
    }
    const auto a = static_cast<std::int64_t>(two_a);
    const auto b = static_cast<std::int64_t>(two_b);
    const auto c = static_cast<std::int64_t>(two_c);
    return ((a + b + c) % 2) == 0 && std::abs(a - b) <= c && c <= a + b;
}

struct WignernjThreadLifecycle {
    ~WignernjThreadLifecycle() { wignernj_thread_cleanup(); }
};

void register_wignernj_thread_cleanup() {
    static thread_local WignernjThreadLifecycle lifecycle;
    (void)lifecycle;
}

struct Wigner9jCacheEntry {
    std::array<int, 9> key{};
    long double value = 0.0L;
    bool occupied = false;
};

constexpr std::size_t wigner9j_cache_size = 4096U;
static_assert((wigner9j_cache_size & (wigner9j_cache_size - 1U)) == 0U);

std::size_t wigner9j_cache_slot(const std::array<int, 9>& key) noexcept {
    auto hash = vm::base::fnv_legacy_offset;
    for (const int value : key)
        vm::base::fnv1a(hash, static_cast<std::uint32_t>(value));
    return static_cast<std::size_t>(hash) & (wigner9j_cache_size - 1U);
}

} // namespace

long double wigner_6j(int two_j1, int two_j2, int two_j3, int two_j4, int two_j5, int two_j6) {
    if (!admissible_triangle(two_j1, two_j2, two_j3) ||
        !admissible_triangle(two_j1, two_j5, two_j6) ||
        !admissible_triangle(two_j4, two_j2, two_j6) ||
        !admissible_triangle(two_j4, two_j5, two_j3)) {
        return 0.0L;
    }
    register_wignernj_thread_cleanup();
    return wigner6j_l(two_j1, two_j2, two_j3, two_j4, two_j5, two_j6);
}

long double wigner_9j(int two_j11, int two_j12, int two_j13, int two_j21, int two_j22, int two_j23,
                      int two_j31, int two_j32, int two_j33) {
    if (!admissible_triangle(two_j11, two_j12, two_j13) ||
        !admissible_triangle(two_j21, two_j22, two_j23) ||
        !admissible_triangle(two_j31, two_j32, two_j33) ||
        !admissible_triangle(two_j11, two_j21, two_j31) ||
        !admissible_triangle(two_j12, two_j22, two_j32) ||
        !admissible_triangle(two_j13, two_j23, two_j33)) {
        return 0.0L;
    }
    const std::array<int, 9> key{two_j11, two_j12, two_j13, two_j21, two_j22,
                                 two_j23, two_j31, two_j32, two_j33};
    static thread_local std::array<Wigner9jCacheEntry, wigner9j_cache_size> cache;
    auto& entry = cache[wigner9j_cache_slot(key)];
    if (entry.occupied && entry.key == key)
        return entry.value;
    register_wignernj_thread_cleanup();
    const long double value =
        wigner9j_l(two_j11, two_j12, two_j13, two_j21, two_j22, two_j23, two_j31, two_j32, two_j33);
    entry = Wigner9jCacheEntry{key, value, true};
    return value;
}

} // namespace vibemaquis

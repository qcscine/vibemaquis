#pragma once

#include <cstdint>

namespace vm::base {

// FNV-1a over 64-bit hashes. Some tables seed with a truncated offset basis
// (fnv_legacy_offset); their seeds are kept, as their hashes order lookups.
inline constexpr std::uint64_t fnv_offset = 14695981039346656037ULL;
inline constexpr std::uint64_t fnv_legacy_offset = 1469598103934665603ULL;
inline constexpr std::uint64_t fnv_prime = 1099511628211ULL;

// Folds one value into `hash`.
constexpr void fnv1a(std::uint64_t& hash, std::uint64_t value) noexcept {
    hash ^= value;
    hash *= fnv_prime;
}

} // namespace vm::base

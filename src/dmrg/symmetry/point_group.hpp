#pragma once

#include <compare>
#include <cstdint>

namespace vibemaquis {

// Values required by VibeMaquis: C1 is zero and D2h is Z2 x Z2 x Z2.
struct PG {
    std::uint8_t irrep = 0;

    constexpr PG() noexcept = default;
    constexpr explicit PG(unsigned value) noexcept
        : irrep(static_cast<std::uint8_t>(value & 0x7U)) {}

    [[nodiscard]] constexpr PG operator+(PG other) const noexcept {
        return PG{static_cast<unsigned>(irrep ^ other.irrep)};
    }
    [[nodiscard]] constexpr PG operator-(PG other) const noexcept { return *this + other; }
    [[nodiscard]] constexpr bool operator==(PG other) const noexcept {
        return irrep == other.irrep;
    }
    [[nodiscard]] constexpr auto operator<=>(const PG&) const noexcept = default;
};

} // namespace vibemaquis

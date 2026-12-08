#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace vibemaquis::su2_rdm {

inline constexpr std::size_t max_particle_rank = 4;
inline constexpr std::size_t max_leaves = 8;
inline constexpr std::size_t max_vertices = 7;
inline constexpr std::size_t max_scalar_channels = 14;

struct FusionTree {
    std::uint8_t particle_rank = 0;
    std::uint8_t channel = 0;
    std::uint8_t nleaves = 0;
    std::uint8_t nvertices = 0;
    std::array<std::int8_t, max_vertices> internal{};
    std::array<std::uint8_t, max_leaves> leaf_order{};
    std::array<std::uint8_t, max_leaves> grades{};

    friend constexpr bool operator==(const FusionTree&, const FusionTree&) = default;
};

struct ChannelExpansion {
    std::uint8_t particle_rank = 0;
    std::uint8_t size = 0;
    std::array<double, max_scalar_channels> coefficient{};
};

struct GeneratedLocalReductionTerm {
    std::string_view family;
    double coefficient = 0.0;
};

struct GeneratedLocalReduction {
    std::uint8_t count = 0;
    std::array<GeneratedLocalReductionTerm, 3> terms{};
};

[[nodiscard]] constexpr bool triangle_allowed(int lhs, int rhs, int target) noexcept {
    const auto a = static_cast<std::int64_t>(lhs);
    const auto b = static_cast<std::int64_t>(rhs);
    const auto c = static_cast<std::int64_t>(target);
    return a >= 0 && b >= 0 && c >= 0 && c >= (a > b ? a - b : b - a) && c <= a + b &&
           ((a + b + c) & 1) == 0;
}

[[nodiscard]] std::size_t nscalar_channels(std::uint8_t particle_rank) noexcept;
[[nodiscard]] FusionTree scalar_tree(std::uint8_t particle_rank, std::uint8_t channel);
[[nodiscard]] bool valid(const FusionTree& tree) noexcept;
[[nodiscard]] ChannelExpansion physical_spin_trace(std::uint8_t particle_rank);
void apply_adjacent_braid(FusionTree& tree, ChannelExpansion& expansion, std::size_t position);
void stable_site_order(FusionTree& tree, ChannelExpansion& expansion,
                       std::span<const std::size_t> sites);
[[nodiscard]] GeneratedLocalReduction
generated_local_reduction(std::span<const std::int8_t> actions, int incoming_spin_twice,
                          std::span<const std::int8_t> outgoing_path, bool source_parity);

} // namespace vibemaquis::su2_rdm

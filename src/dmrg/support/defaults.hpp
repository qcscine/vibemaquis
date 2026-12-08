#pragma once

#include <cstddef>
#include <cstdint>

namespace vibemaquis::dmrg_detail {
inline constexpr std::uint64_t deterministic_seed = UINT64_C(5855608883444533587);
inline constexpr std::size_t progress_interval_matvecs = 16U;
inline constexpr double rayleigh_consistency_tolerance = 1.0e-9;
} // namespace vibemaquis::dmrg_detail

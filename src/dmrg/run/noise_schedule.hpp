#pragma once

#include <cstddef>
#include <span>

namespace vibemaquis::dmrg_detail {

// Directional sweeps through the last positive wavefunction-noise prefactor.
[[nodiscard]] inline std::size_t noise_sweeps(std::span<const double> noise) noexcept {
    for (std::size_t sweep = noise.size(); sweep > 0U; --sweep)
        if (noise[sweep - 1U] > 0.0)
            return sweep;
    return 0U;
}

// Noise-free sweeps a run needs to converge: convergence compares a sweep with the one a round
// trip before it, and all three must be free of noise.
inline constexpr std::size_t converging_sweeps_after_noise = 3U;

} // namespace vibemaquis::dmrg_detail

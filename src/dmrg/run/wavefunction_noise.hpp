#pragma once

#include "base/text.hpp"
#include "execution/task_executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace vibemaquis::dmrg_detail {

// SplitMix64's output permutation, evaluated at a counter instead of advancing a stream.
[[nodiscard]] inline std::uint64_t noise_mix(std::uint64_t value) noexcept {
    value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31U);
}

[[nodiscard]] inline std::uint64_t noise_key(std::uint64_t seed, std::size_t sweep,
                                             std::size_t bond, std::size_t root) noexcept {
    auto key = noise_mix(seed);
    key = noise_mix(key ^ static_cast<std::uint64_t>(sweep));
    key = noise_mix(key ^ static_cast<std::uint64_t>(bond));
    return noise_mix(key ^ static_cast<std::uint64_t>(root));
}

// The first sweep uses the unit-norm discarded-weight upper bound when no history exists.
[[nodiscard]] inline double relative_noise_size(double prefactor, double previous_discarded = 1.0) {
    if (!std::isfinite(prefactor) || prefactor < 0.0 || !std::isfinite(previous_discarded) ||
        previous_discarded < 0.0)
        throw std::invalid_argument("wavefunction noise needs finite nonnegative prefactor and "
                                    "previous discarded weight");
    const double size = (0.5 * prefactor) * previous_discarded;
    if (!std::isfinite(size))
        throw std::invalid_argument("wavefunction noise amplitude overflow");
    return size;
}

[[nodiscard]] inline double noise_value(std::uint64_t key, std::size_t offset) noexcept {
    const auto bits =
        noise_mix(key + UINT64_C(0x9e3779b97f4a7c15) * (static_cast<std::uint64_t>(offset) + 1U));
    const double uniform = static_cast<double>(bits >> 11U) * 0x1p-53;
    return 2.0 * uniform - 1.0;
}

// Perturb the already-returned host vector in place, then normalize once per root. Fixed
// reduction chunks keep both the random values and normalization independent of lane count.
inline void perturb_wavefunction(std::span<double> values, std::uint64_t key, double relative_size,
                                 vm::execution::TaskExecutor* executor) {
    if (relative_size == 0.0)
        return;
    if (values.empty() || !std::isfinite(relative_size) || relative_size < 0.0)
        throw std::invalid_argument(
            "wavefunction noise requires a nonempty vector and finite relative size");
    constexpr std::size_t reduction_elements = 4096U;
    const auto chunks = (values.size() - 1U) / reduction_elements + 1U;
    std::vector<double> squared_norms(2U * chunks);
    const auto lanes = executor == nullptr ? 1U : executor->nlanes();
    const auto each = [&](const auto& work) {
        const auto job = [&](std::size_t lane) {
            for (auto chunk = lane; chunk < chunks; chunk += lanes)
                work(chunk, chunk * reduction_elements,
                     std::min(values.size(), (chunk + 1U) * reduction_elements));
        };
        if (executor != nullptr)
            executor->execute(job);
        else
            job(0U);
    };
    each([&](std::size_t chunk, std::size_t begin, std::size_t end) {
        double psi_squared = 0.0, random_squared = 0.0;
        for (auto i = begin; i < end; ++i) {
            const double random = noise_value(key, i);
            psi_squared = std::fma(values[i], values[i], psi_squared);
            random_squared = std::fma(random, random, random_squared);
        }
        squared_norms[chunk] = psi_squared;
        squared_norms[chunks + chunk] = random_squared;
    });
    double psi_squared = 0.0, random_squared = 0.0;
    for (std::size_t chunk = 0U; chunk < chunks; ++chunk) {
        psi_squared += squared_norms[chunk];
        random_squared += squared_norms[chunks + chunk];
    }
    if (!std::isfinite(psi_squared) || !(psi_squared > 0.0) || !std::isfinite(random_squared) ||
        !(random_squared > 0.0))
        throw std::runtime_error(
            "wavefunction noise requires finite positive input and random norms");
    const double random_scale = relative_size * std::sqrt(psi_squared) / std::sqrt(random_squared);
    each([&](std::size_t chunk, std::size_t begin, std::size_t end) {
        double squared_norm = 0.0;
        for (auto i = begin; i < end; ++i) {
            values[i] += random_scale * noise_value(key, i);
            squared_norm = std::fma(values[i], values[i], squared_norm);
        }
        squared_norms[chunk] = squared_norm;
    });
    double squared_norm = 0.0;
    for (std::size_t chunk = 0U; chunk < chunks; ++chunk)
        squared_norm += squared_norms[chunk];
    if (!std::isfinite(squared_norm) || !(squared_norm > 0.0))
        throw std::runtime_error("perturbed wavefunction has invalid squared norm: " +
                                 vm::base::text(squared_norm));
    const double scale = 1.0 / std::sqrt(squared_norm);
    each([&](std::size_t, std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i)
            values[i] *= scale;
    });
}

} // namespace vibemaquis::dmrg_detail

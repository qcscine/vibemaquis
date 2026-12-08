#pragma once

#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <vector>

namespace vibemaquis::dmrg_detail {

// Ratio between consecutive automatic extrapolation points, and their number.
inline constexpr double extrapolation_ratio = 0.8;
inline constexpr std::size_t automatic_extrapolation_points = 4U;
// A converged run whose largest discarded fraction is at most this (or the cutoff) discarded
// nothing to extrapolate.
inline constexpr double negligible_discarded_fraction = 1.0e-12;

// The distinct values floor(reference * 0.8^k), k = 1..4, that lie in [1, reference).
[[nodiscard]] std::vector<std::size_t> automatic_extrapolation_bond_dims(std::size_t reference);

// Fits E = E0 + slope * discarded by least squares to the points, when there are at least three
// and their normalized x variance exceeds FP64 epsilon: sets energy, slope, r_squared, each point's
// residual, and error, covering |E0 - E(first point)| / 5, the leave-largest-out intercept change,
// and propagated energy_tol uncertainty for both fits. Both fits must be resolved and finite,
// with uncertainty at most their energy range.
void fit_extrapolation(Extrapolation& extrapolation, double energy_tol);

} // namespace vibemaquis::dmrg_detail

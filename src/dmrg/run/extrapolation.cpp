#include "dmrg/run/extrapolation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <span>

namespace vibemaquis::dmrg_detail {
namespace {

struct Line {
    double intercept = 0.0;
    double slope = 0.0;
    double uncertainty = 0.0;
};

// The least-squares line through the points other than `skip`, with resolved spread and
// propagated energy tolerance no larger than their energy range.
std::optional<Line> least_squares(std::span<const ExtrapolationPoint> points, double energy_tol,
                                  std::optional<std::size_t> skip = std::nullopt) {
    double count = 0.0, mean_x = 0.0, mean_y = 0.0;
    double minimum_energy = std::numeric_limits<double>::infinity();
    double maximum_energy = -std::numeric_limits<double>::infinity();
    for (std::size_t point = 0U; point < points.size(); ++point)
        if (point != skip) {
            count += 1.0;
            mean_x += points[point].discarded_fraction;
            mean_y += points[point].energy;
            minimum_energy = std::min(minimum_energy, points[point].energy);
            maximum_energy = std::max(maximum_energy, points[point].energy);
        }
    if (count < 2.0)
        return std::nullopt;
    mean_x /= count;
    mean_y /= count;
    double sxx = 0.0, sxy = 0.0;
    for (std::size_t point = 0U; point < points.size(); ++point)
        if (point != skip) {
            const double dx = points[point].discarded_fraction - mean_x;
            sxx += dx * dx;
            sxy += dx * (points[point].energy - mean_y);
        }
    // Normalized variance bounds amplification when extrapolating from mean_x to zero.
    if (!(sxx > std::numeric_limits<double>::epsilon() * count * mean_x * mean_x))
        return std::nullopt;
    const double slope = sxy / sxx;
    const double intercept = mean_y - slope * mean_x;
    const double uncertainty = energy_tol * std::sqrt(1.0 / count + mean_x * mean_x / sxx);
    if (!std::isfinite(slope) || !std::isfinite(intercept) || !std::isfinite(uncertainty) ||
        uncertainty > maximum_energy - minimum_energy)
        return std::nullopt;
    return Line{.intercept = intercept, .slope = slope, .uncertainty = uncertainty};
}

} // namespace

std::vector<std::size_t> automatic_extrapolation_bond_dims(std::size_t reference) {
    std::vector<std::size_t> points;
    double scale = 1.0;
    for (std::size_t point = 0U; point < automatic_extrapolation_points; ++point) {
        scale *= extrapolation_ratio;
        const auto bond_dim =
            static_cast<std::size_t>(std::floor(static_cast<double>(reference) * scale));
        if (bond_dim >= 1U && bond_dim < reference && (points.empty() || bond_dim < points.back()))
            points.push_back(bond_dim);
    }
    return points;
}

void fit_extrapolation(Extrapolation& extrapolation, double energy_tol) {
    auto& points = extrapolation.points;
    extrapolation.energy.reset();
    extrapolation.slope.reset();
    extrapolation.r_squared.reset();
    extrapolation.error.reset();
    for (auto& point : points)
        point.residual.reset();
    if (points.size() < 3U)
        return;
    const auto line = least_squares(points, energy_tol);
    if (!line)
        return;
    double mean_y = 0.0;
    for (const auto& point : points)
        mean_y += point.energy;
    mean_y /= static_cast<double>(points.size());
    double residual_squares = 0.0, total_squares = 0.0;
    std::vector<double> residuals(points.size());
    for (std::size_t i = 0U; i < points.size(); ++i) {
        const auto& point = points[i];
        const double residual = residuals[i] =
            point.energy - (line->intercept + line->slope * point.discarded_fraction);
        residual_squares += residual * residual;
        total_squares += (point.energy - mean_y) * (point.energy - mean_y);
    }
    const auto largest = static_cast<std::size_t>(
        std::max_element(points.begin(), points.end(),
                         [](const auto& left, const auto& right) {
                             return left.discarded_fraction < right.discarded_fraction;
                         }) -
        points.begin());
    const auto without_largest = least_squares(points, energy_tol, largest);
    if (!without_largest)
        return;
    const double error = std::max({std::abs(line->intercept - points.front().energy) / 5.0,
                                   std::abs(line->intercept - without_largest->intercept),
                                   line->uncertainty, without_largest->uncertainty});
    const double r_squared = total_squares > 0.0 ? 1.0 - residual_squares / total_squares : 1.0;
    if (!std::isfinite(residual_squares) || !std::isfinite(total_squares) ||
        !std::isfinite(r_squared) || !std::isfinite(error))
        return;
    for (std::size_t i = 0U; i < points.size(); ++i)
        points[i].residual = residuals[i];
    extrapolation.energy = line->intercept;
    extrapolation.slope = line->slope;
    extrapolation.r_squared = r_squared;
    extrapolation.error = error;
}

} // namespace vibemaquis::dmrg_detail

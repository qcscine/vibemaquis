#include "dmrg/support/weights.hpp"
#include "base/text.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace vibemaquis::dmrg_detail {

namespace {} // namespace

WeightError::WeightError(WeightFailure failure, const std::string& detail)
    : std::invalid_argument("root weights are invalid: " + detail), failure_(failure) {}

std::vector<double> normalize_weights(std::span<const double> weights, std::size_t count,
                                      WeightSupport support) {
    if (weights.empty()) {
        if (count == 0U)
            throw WeightError(WeightFailure::count, "no weights and zero roots");
        return std::vector<double>(count, 1.0 / static_cast<double>(count));
    }
    if (weights.size() != count)
        throw WeightError(WeightFailure::count, vm::base::text(weights.size()) + " weights for " +
                                                    vm::base::text(count) + " roots");
    double maximum = 0.0;
    for (std::size_t root = 0U; root < weights.size(); ++root) {
        const double weight = weights[root];
        const bool admitted = support == WeightSupport::positive ? weight > 0.0 : weight >= 0.0;
        if (!std::isfinite(weight) || !admitted)
            throw WeightError(
                WeightFailure::value,
                "weight " + vm::base::text(root) + " is " + vm::base::text(weight) +
                    ", expected finite and " +
                    (support == WeightSupport::positive ? "positive" : "nonnegative"));
        maximum = std::max(maximum, weight);
    }
    if (!(maximum > 0.0))
        throw WeightError(WeightFailure::support,
                          "all " + vm::base::text(weights.size()) + " weights are zero");
    std::vector<double> result;
    result.reserve(weights.size());
    double scaled_sum = 0.0;
    for (const double weight : weights) {
        const double scaled = weight / maximum;
        if (weight > 0.0 && !(scaled > 0.0))
            throw WeightError(WeightFailure::underflow,
                              "weight " + vm::base::text(result.size()) + " is " +
                                  vm::base::text(weight) + " but scaled by the maximum " +
                                  vm::base::text(maximum) + " it underflows to zero");
        result.push_back(scaled);
        scaled_sum += scaled;
    }
    if (!std::isfinite(scaled_sum) || !(scaled_sum > 0.0))
        throw WeightError(WeightFailure::normalization, "scaled weight sum is " +
                                                            vm::base::text(scaled_sum) +
                                                            ", expected finite and positive");
    for (std::size_t root = 0U; root < result.size(); ++root) {
        result[root] /= scaled_sum;
        if (weights[root] > 0.0 && !(result[root] > 0.0))
            throw WeightError(WeightFailure::underflow, "weight " + vm::base::text(root) + " is " +
                                                            vm::base::text(weights[root]) +
                                                            " but normalized by the scaled sum " +
                                                            vm::base::text(scaled_sum) +
                                                            " it underflows to zero");
    }
    return result;
}

} // namespace vibemaquis::dmrg_detail

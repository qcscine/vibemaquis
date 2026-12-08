#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vibemaquis::dmrg_detail {

// Which weights a caller admits.
enum class WeightSupport : std::uint8_t {
    positive,    // optimizer weights: every root carries weight
    nonnegative, // ensemble weights: roots may carry none, at least one carries some
};

enum class WeightFailure : std::uint8_t {
    count,         // not one weight per root
    value,         // nonfinite, or outside the admitted support
    support,       // every weight zero
    underflow,     // a weight that was not zero normalized to zero
    normalization, // the scaled sum is not finite and positive
};

// Callers report the failure in their own terms.
class WeightError : public std::invalid_argument {
public:
    WeightError(WeightFailure failure, const std::string& detail);
    [[nodiscard]] WeightFailure failure() const noexcept { return failure_; }

private:
    WeightFailure failure_;
};

// The weights scaled by their maximum, then by the scaled sum, so they sum to one. Empty
// weights are equal over `count` roots. Throws WeightError.
[[nodiscard]] std::vector<double> normalize_weights(std::span<const double> weights,
                                                    std::size_t count, WeightSupport support);

} // namespace vibemaquis::dmrg_detail

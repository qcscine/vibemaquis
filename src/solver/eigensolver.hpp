#pragma once

#include "base/checked_arithmetic.hpp"
#include "base/text.hpp"
#include "linalg/host.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace vibemaquis::solver {

inline constexpr int davidson_default_max_iterations = 1000;
inline constexpr std::size_t davidson_default_basis_capacity = 50U;

[[nodiscard]] inline std::size_t
checked_davidson_add(std::size_t lhs, std::size_t rhs,
                     const std::source_location& where = std::source_location::current()) {
    return vm::base::checked_add(lhs, rhs, "Davidson workspace size overflows", where);
}

[[nodiscard]] inline std::size_t
checked_davidson_multiply(std::size_t lhs, std::size_t rhs,
                          const std::source_location& where = std::source_location::current()) {
    return vm::base::checked_multiply(lhs, rhs, "Davidson workspace size overflows", where);
}

// The largest capacity in (low, high] whose workspace `bytes(capacity)` fits `budget` (a size
// that overflows does not), or `low` when none does. `bytes` grows with the capacity.
template <class Bytes>
[[nodiscard]] std::size_t largest_fitting_capacity(std::size_t low, std::size_t high,
                                                   std::size_t budget, Bytes&& bytes) {
    while (low < high) {
        const auto candidate = low + (high - low + 1U) / 2U;
        bool fits = false;
        try {
            fits = bytes(candidate) <= budget;
        } catch (const std::overflow_error&) {
        }
        if (fits)
            low = candidate;
        else
            high = candidate - 1U;
    }
    return low;
}

inline void validate_davidson_dimensions(std::size_t capacity, std::size_t nroots) {
    if (capacity == 0U || nroots == 0U || nroots > capacity)
        throw std::invalid_argument("Davidson workspace dimensions are invalid: capacity " +
                                    vm::base::text(capacity) + ", roots " + vm::base::text(nroots));
}

[[nodiscard]] inline std::size_t davidson_retained_count(std::size_t capacity, std::size_t nroots) {
    validate_davidson_dimensions(capacity, nroots);
    // Preserve the bounded thick restart used by one-root DMRG trajectories; blocks
    // retain up to two vectors per root. Both policies feed the same restart below.
    if (nroots == 1U)
        return capacity == 1U ? 0U
                              : std::clamp(std::min<std::size_t>(6U, capacity / 2U),
                                           std::size_t{1U}, capacity - 1U);
    return std::min(checked_davidson_multiply(2U, nroots), capacity - 1U);
}

[[nodiscard]] inline std::size_t davidson_workspace_full_vector_allowance(std::size_t capacity,
                                                                          std::size_t nroots) {
    const auto retained = davidson_retained_count(capacity, nroots);
    const auto restart_work = checked_davidson_add(checked_davidson_multiply(3U, nroots),
                                                   checked_davidson_multiply(2U, retained));
    const auto work_vectors = std::max(checked_davidson_multiply(5U, nroots), restart_work);
    return checked_davidson_add(checked_davidson_multiply(2U, capacity), work_vectors);
}

[[nodiscard]] inline std::size_t davidson_projected_host_bytes(std::size_t capacity,
                                                               std::size_t nroots) {
    validate_davidson_dimensions(capacity, nroots);
    const auto capacity_square = checked_davidson_multiply(capacity, capacity);
    const auto root_square = checked_davidson_multiply(nroots, nroots);
    // Largest cluster (k=C): cache + projected matrix, k x C work, C x k result,
    // eigenvalues + tau: 4C² + 2C doubles, plus the permutation and queried LAPACK workspace.
    // C=1 only orients a singleton and never calls QR.
    const auto canonicalization = checked_davidson_add(
        checked_davidson_multiply(
            checked_davidson_add(checked_davidson_multiply(4U, capacity_square),
                                 checked_davidson_multiply(2U, capacity)),
            sizeof(double)),
        capacity == 1U ? 0U : vm::linalg::pivoted_qr_workspace_bytes(capacity, capacity));
    // Ritz Gram repair instead retains the projected cache/matrix and eigenvalues together
    // with the Gram matrix, its eigenvalues, scaled copy, and transform:
    // 2C² + C + 3R² + R doubles.
    const auto gram_repair = checked_davidson_add(
        checked_davidson_add(
            checked_davidson_add(checked_davidson_multiply(2U, capacity_square), capacity),
            checked_davidson_multiply(3U, root_square)),
        nroots);
    return std::max(canonicalization, checked_davidson_multiply(gram_repair, sizeof(double)));
}

[[nodiscard]] inline std::size_t davidson_workspace_bytes(std::size_t capacity, std::size_t nroots,
                                                          std::size_t vector_bytes) {
    if (vector_bytes == 0U)
        throw std::invalid_argument("Davidson workspace dimensions are invalid: vector bytes " +
                                    vm::base::text(vector_bytes) + " for capacity " +
                                    vm::base::text(capacity) + ", roots " + vm::base::text(nroots));
    return checked_davidson_add(
        checked_davidson_multiply(davidson_workspace_full_vector_allowance(capacity, nroots),
                                  vector_bytes),
        davidson_projected_host_bytes(capacity, nroots));
}

[[nodiscard]] inline std::size_t
davidson_basis_capacity(std::size_t max_iterations, std::size_t allowed_dimension,
                        std::size_t nroots, std::size_t vector_bytes,
                        std::optional<std::size_t> workspace_bytes = std::nullopt) {
    if (max_iterations == 0U || allowed_dimension == 0U || nroots == 0U || vector_bytes == 0U ||
        nroots > max_iterations || nroots > allowed_dimension ||
        (workspace_bytes && *workspace_bytes == 0U))
        throw std::invalid_argument("Davidson workspace dimensions are invalid: max_iterations " +
                                    vm::base::text(max_iterations) + ", allowed dimension " +
                                    vm::base::text(allowed_dimension) + ", roots " +
                                    vm::base::text(nroots) + ", vector bytes " +
                                    vm::base::text(vector_bytes) + ", workspace bytes " +
                                    (workspace_bytes ? vm::base::text(*workspace_bytes) : "unset"));
    const auto default_capacity =
        std::max(davidson_default_basis_capacity, checked_davidson_add(nroots, 1U));
    const auto automatic_capacity = std::min({max_iterations, allowed_dimension, default_capacity});
    const auto capacity =
        workspace_bytes ? largest_fitting_capacity(
                              nroots - 1U, automatic_capacity, *workspace_bytes,
                              [&](std::size_t candidate) {
                                  return davidson_workspace_bytes(candidate, nroots, vector_bytes);
                              })
                        : automatic_capacity;
    if (capacity < nroots ||
        (max_iterations > nroots && allowed_dimension > nroots && capacity < nroots + 1U))
        throw std::invalid_argument(
            "Davidson workspace budget is insufficient: capacity " + vm::base::text(capacity) +
            " for " + vm::base::text(nroots) + " roots, max_iterations " +
            vm::base::text(max_iterations) + ", allowed dimension " +
            vm::base::text(allowed_dimension) + ", vector bytes " + vm::base::text(vector_bytes) +
            ", workspace bytes " + (workspace_bytes ? vm::base::text(*workspace_bytes) : "unset"));
    return capacity;
}

class DynamicProjectedCache {
public:
    void grow(std::size_t dimension) {
        if (dimension <= dimension_)
            throw std::logic_error("Davidson projected cache dimension mismatch: requested " +
                                   vm::base::text(dimension) + ", current " +
                                   vm::base::text(dimension_));
        const auto count = checked_davidson_multiply(dimension, dimension);
        if (count > std::vector<double>{}.max_size())
            throw std::length_error("Davidson projected cache exceeds container capacity: " +
                                    vm::base::text(dimension) + "^2 = " + vm::base::text(count) +
                                    " elements, limit " +
                                    vm::base::text(std::vector<double>{}.max_size()));
        std::vector<double> grown(count, 0.0);
        for (std::size_t column = 0U; column < dimension_; ++column)
            for (std::size_t row = 0U; row < dimension_; ++row)
                grown[row + column * dimension] = values_[row + column * dimension_];
        values_ = std::move(grown);
        dimension_ = dimension;
    }

    void clear() noexcept {
        values_.clear();
        dimension_ = 0U;
    }

    [[nodiscard]] double& operator()(std::size_t row, std::size_t column) noexcept {
        return values_[row + column * dimension_];
    }
    [[nodiscard]] double operator()(std::size_t row, std::size_t column) const noexcept {
        return values_[row + column * dimension_];
    }

private:
    std::vector<double> values_;
    std::size_t dimension_ = 0U;
};

enum class SolveStatus { converged, max_iterations, breakdown };

template <class Vector>
struct EigensolverResult {
    std::vector<double> eigenvalues;
    std::vector<Vector> eigenvectors;
    std::vector<double> residuals;
    int niterations = 0;
    std::size_t nrestarts = 0U;
    std::size_t max_nbasis_vectors = 0U;
    std::size_t max_nwork_vectors = 0U;
    SolveStatus status = SolveStatus::max_iterations;

    [[nodiscard]] bool converged() const noexcept { return status == SolveStatus::converged; }
};

struct DavidsonExecutionControls {
    // Internal only. No value selects the default capacity from 50, the cumulative
    // application budget, and the exact live vector dimension.
    std::optional<std::size_t> workspace_bytes;
    double breakdown_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
};

struct EigensolverConfiguration {
    int max_iterations = davidson_default_max_iterations;
    double tolerance = 1.0e-12;
    DavidsonExecutionControls davidson;
};

} // namespace vibemaquis::solver

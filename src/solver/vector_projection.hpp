#pragma once

#include "base/checked_arithmetic.hpp"
#include "base/text.hpp"
#include "linalg/host.hpp"
#include "linalg/orientation.hpp"
#include "solver/local_linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis::solver {

inline constexpr double constraint_absolute_tolerance =
    64.0 * std::numeric_limits<double>::epsilon();

[[nodiscard]] constexpr bool constraint_singular_value_retained(double singular_value,
                                                                double rank_tolerance) noexcept {
    return singular_value > rank_tolerance;
}

namespace projection_detail {

using vm::base::checked_add;
using vm::base::checked_multiply;

} // namespace projection_detail

[[nodiscard]] inline std::size_t
orthonormal_constraint_projector_maximum_rank(std::size_t ambient_dimension, std::size_t ninputs) {
    if (ambient_dimension == 0U)
        throw std::invalid_argument(
            "constraint projector ambient dimension must be positive: got " +
            vm::base::text(ambient_dimension) + " with " + vm::base::text(ninputs) +
            " constraint vectors");
    return std::min(ambient_dimension, ninputs);
}

[[nodiscard]] inline std::size_t
orthonormal_constraint_projector_construction_live_slots(std::size_t ambient_dimension,
                                                         std::size_t ninputs) {
    const auto rank = orthonormal_constraint_projector_maximum_rank(ambient_dimension, ninputs);
    // prepare() retains one layout probe, M equilibrated inputs, at most R MGS vectors,
    // and up to R final basis vectors until its locals leave scope.
    return projection_detail::checked_add(
        projection_detail::checked_add(
            projection_detail::checked_add(1U, ninputs, "constraint projector slot count overflow"),
            rank, "constraint projector slot count overflow"),
        rank, "constraint projector slot count overflow");
}

[[nodiscard]] inline std::size_t
orthonormal_constraint_projector_persistent_live_slots(std::size_t ambient_dimension,
                                                       std::size_t ninputs) {
    const auto rank = orthonormal_constraint_projector_maximum_rank(ambient_dimension, ninputs);
    // After prepare(), either the retained basis owns R vectors or an empty basis keeps the
    // single layout probe needed to validate subsequent vectors.
    return std::max<std::size_t>(1U, rank);
}

template <class Ops, class V>
concept StructuredScalarVectorOps =
    DavidsonVectorOps<Ops, V> && requires(const Ops& ops, const V& lhs, const V& rhs) {
        { ops.scalar_size(lhs) } -> std::convertible_to<std::size_t>;
        { ops.same_layout(lhs, rhs) } -> std::convertible_to<bool>;
    };

template <class Projection, class V>
concept VectorProjection = requires(const Projection& projection, V& value, const V& input) {
    { projection.project(value) } -> std::same_as<void>;
    { projection.maximum_leakage(input) } -> std::convertible_to<double>;
    { projection.rank() } -> std::convertible_to<std::size_t>;
    { projection.allowed_dimension() } -> std::convertible_to<std::size_t>;
};

template <class V>
class IdentityProjection {
public:
    void project(V&) const noexcept {}
    [[nodiscard]] constexpr double maximum_leakage(const V&) const noexcept { return 0.0; }
    [[nodiscard]] constexpr std::size_t rank() const noexcept { return 0U; }
    [[nodiscard]] constexpr std::size_t allowed_dimension() const noexcept {
        return std::numeric_limits<std::size_t>::max();
    }
};

class ConstraintComplementExhausted : public std::runtime_error {
public:
    explicit ConstraintComplementExhausted(const std::string& message)
        : std::runtime_error(message) {}
};

class ProjectedVectorCollapsed : public std::runtime_error {
public:
    explicit ProjectedVectorCollapsed(const std::string& message) : std::runtime_error(message) {}
};

struct ConstraintProjectionDiagnostics {
    std::size_t ambient_dimension = 0U;
    std::size_t ninputs = 0U;
    std::size_t nequilibrated = 0U;
    std::size_t rank = 0U;
    std::vector<double> raw_norms;
    std::vector<std::size_t> absolute_zero_indices;
    std::vector<double> singular_values;
    double absolute_tolerance = constraint_absolute_tolerance;
    double relative_tolerance = 0.0;
    double rank_tolerance = constraint_absolute_tolerance;
    double maximum_orthonormality_error = 0.0;
};

// Owning backend-specific projector onto the complement of a small constraint
// family. Only the small MGS2 R factor crosses the host dense-SVD boundary;
// structured vectors are never flattened. The Ops object is borrowed and must
// outlive this projector.
template <class V, class Ops>
    requires StructuredScalarVectorOps<Ops, V>
class OrthonormalConstraintProjector {
public:
    OrthonormalConstraintProjector(std::span<const V> constraints, const Ops& ops) : ops_(&ops) {
        if (!constraints.empty())
            initialize_shape(constraints.front());
        prepare(constraints);
        if (!basis_.empty())
            layout_probe_.reset();
    }

    OrthonormalConstraintProjector(const V& shape, std::span<const V> constraints, const Ops& ops)
        : ops_(&ops) {
        initialize_shape(shape);
        prepare(constraints);
        if (!basis_.empty())
            layout_probe_.reset();
    }

    OrthonormalConstraintProjector(std::span<const V>, Ops&&) = delete;
    OrthonormalConstraintProjector(std::span<const V>, const Ops&&) = delete;
    OrthonormalConstraintProjector(const V&, std::span<const V>, Ops&&) = delete;
    OrthonormalConstraintProjector(const V&, std::span<const V>, const Ops&&) = delete;

    void project(V& value) const {
        validate_layout(value);
        if (basis_.empty())
            return;
        const double input_squared = ops_->dot(value, value);
        if (!std::isfinite(input_squared) || input_squared < 0.0)
            throw std::runtime_error(
                "constraint projection input norm is nonfinite: squared norm " +
                vm::base::text(input_squared));
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& constraint : basis_) {
                const double coefficient = ops_->dot(constraint, value);
                if (!std::isfinite(coefficient))
                    throw std::runtime_error("constraint projection is nonfinite: overlap " +
                                             vm::base::text(coefficient) + " with constraint of " +
                                             vm::base::text(basis_.size()) + ", pass " +
                                             vm::base::text(pass));
                ops_->axpy(-coefficient, constraint, value);
            }
        const double scale = std::max(1.0, std::sqrt(input_squared));
        double maximum_absolute_leakage = 0.0;
        for (const auto& constraint : basis_) {
            const double overlap = ops_->dot(constraint, value);
            if (!std::isfinite(overlap))
                throw std::runtime_error("constraint projection leakage is nonfinite: overlap " +
                                         vm::base::text(overlap) + " with " +
                                         vm::base::text(basis_.size()) + " constraints");
            maximum_absolute_leakage = std::max(maximum_absolute_leakage, std::abs(overlap));
        }
        if (maximum_absolute_leakage > verification_bound() * scale)
            throw std::runtime_error("constraint projection leakage verification failed: leakage " +
                                     vm::base::text(maximum_absolute_leakage) + " > bound " +
                                     vm::base::text(verification_bound() * scale) + ", " +
                                     vm::base::text(basis_.size()) + " constraints");
    }

    [[nodiscard]] double maximum_leakage(const V& value) const {
        validate_layout(value);
        const double norm_squared = ops_->dot(value, value);
        if (!std::isfinite(norm_squared) || norm_squared < 0.0)
            throw std::runtime_error("constraint leakage norm is nonfinite: squared norm " +
                                     vm::base::text(norm_squared));
        const double norm = std::sqrt(norm_squared);
        double leakage = 0.0;
        for (const auto& constraint : basis_) {
            const double overlap = ops_->dot(constraint, value);
            if (!std::isfinite(overlap))
                throw std::runtime_error("constraint leakage is nonfinite: overlap " +
                                         vm::base::text(overlap) + " with " +
                                         vm::base::text(basis_.size()) + " constraints");
            leakage = std::max(leakage, std::abs(overlap));
        }
        return norm > 0.0 ? leakage / norm : leakage;
    }

    [[nodiscard]] std::size_t rank() const noexcept { return basis_.size(); }
    [[nodiscard]] std::size_t ambient_dimension() const noexcept {
        return diagnostics_.ambient_dimension;
    }
    [[nodiscard]] std::size_t allowed_dimension() const noexcept {
        if (diagnostics_.ambient_dimension == 0U)
            return std::numeric_limits<std::size_t>::max();
        return diagnostics_.ambient_dimension - basis_.size();
    }
    [[nodiscard]] bool exhausted() const noexcept {
        return diagnostics_.ambient_dimension != 0U && allowed_dimension() == 0U;
    }
    [[nodiscard]] std::size_t storage_bytes() const {
        std::size_t result = layout_probe_.has_value() ? ops_->storage_bytes(*layout_probe_) : 0U;
        for (const auto& value : basis_)
            result = projection_detail::checked_add(result, ops_->storage_bytes(value),
                                                    "constraint projector storage size overflow");
        return result;
    }
    [[nodiscard]] const ConstraintProjectionDiagnostics& diagnostics() const noexcept {
        return diagnostics_;
    }

private:
    void initialize_shape(const V& shape) {
        const std::size_t bytes = ops_->storage_bytes(shape);
        const std::size_t nscalars = ops_->scalar_size(shape);
        if (bytes == 0U || bytes % sizeof(double) != 0U || bytes / sizeof(double) != nscalars ||
            nscalars == 0U)
            throw std::invalid_argument(
                "constraint projector has invalid structured scalar storage: " +
                vm::base::text(bytes) + " bytes holding " + vm::base::text(nscalars) +
                " scalars, need " + vm::base::text(sizeof(double)) + " bytes per scalar");
        const double shape_norm_squared = ops_->dot(shape, shape);
        if (!std::isfinite(shape_norm_squared) || shape_norm_squared < 0.0)
            throw std::runtime_error("constraint projector shape norm is nonfinite: squared norm " +
                                     vm::base::text(shape_norm_squared));
        diagnostics_.ambient_dimension = nscalars;
        shape_storage_bytes_ = bytes;
        layout_probe_.emplace(ops_->clone(shape));
    }

    void validate_layout(const V& value) const {
        if (diagnostics_.ambient_dimension == 0U)
            return;
        if (ops_->scalar_size(value) != diagnostics_.ambient_dimension ||
            ops_->storage_bytes(value) != shape_storage_bytes_)
            throw std::invalid_argument(
                "constraint projector vector layout mismatch: " +
                vm::base::text(ops_->scalar_size(value)) + " scalars in " +
                vm::base::text(ops_->storage_bytes(value)) + " bytes, expected " +
                vm::base::text(diagnostics_.ambient_dimension) + " scalars in " +
                vm::base::text(shape_storage_bytes_) + " bytes");
        const V* probe = !basis_.empty() ? &basis_.front() : &*layout_probe_;
        if (!ops_->same_layout(*probe, value))
            throw std::invalid_argument(
                "constraint projector vector layout mismatch: block layout differs from the "
                "shape probe, " +
                vm::base::text(diagnostics_.ambient_dimension) + " scalars");
        const double layout_value = ops_->dot(*probe, value);
        if (!std::isfinite(layout_value))
            throw std::runtime_error("constraint projector layout probe is nonfinite: overlap " +
                                     vm::base::text(layout_value));
    }

    void prepare(std::span<const V> constraints) {
        diagnostics_.ninputs = constraints.size();
        if (constraints.empty())
            return;
        if (diagnostics_.ambient_dimension == 0U)
            throw std::invalid_argument(
                "constraint projector has no tensor shape: " + vm::base::text(constraints.size()) +
                " constraint vectors given");

        diagnostics_.raw_norms.reserve(constraints.size());
        diagnostics_.absolute_zero_indices.reserve(constraints.size());
        std::vector<V> equilibrated;
        equilibrated.reserve(constraints.size());
        for (std::size_t column = 0U; column < constraints.size(); ++column) {
            validate_layout(constraints[column]);
            const double norm_squared = ops_->dot(constraints[column], constraints[column]);
            if (!std::isfinite(norm_squared) || norm_squared < 0.0)
                throw std::runtime_error("constraint projector input norm is nonfinite: input " +
                                         vm::base::text(column) + " of " +
                                         vm::base::text(constraints.size()) + ", squared norm " +
                                         vm::base::text(norm_squared));
            const double norm = std::sqrt(norm_squared);
            if (!std::isfinite(norm))
                throw std::runtime_error("constraint projector input norm is nonfinite: input " +
                                         vm::base::text(column) + " of " +
                                         vm::base::text(constraints.size()) + ", norm " +
                                         vm::base::text(norm));
            diagnostics_.raw_norms.push_back(norm);
            if (norm <= constraint_absolute_tolerance) {
                diagnostics_.absolute_zero_indices.push_back(column);
                continue;
            }
            auto value = ops_->clone(constraints[column]);
            ops_->scale(1.0 / norm, value);
            const double unit_norm_squared = ops_->dot(value, value);
            if (!std::isfinite(unit_norm_squared) || unit_norm_squared <= 0.0)
                throw std::runtime_error("constraint projector equilibration is nonfinite: input " +
                                         vm::base::text(column) + ", unit squared norm " +
                                         vm::base::text(unit_norm_squared));
            equilibrated.push_back(std::move(value));
        }
        diagnostics_.nequilibrated = equilibrated.size();
        if (equilibrated.empty())
            return;

        const std::size_t columns = equilibrated.size();
        std::vector<V> mgs_basis;
        mgs_basis.reserve(std::min(diagnostics_.ambient_dimension, columns));
        const std::size_t square_size = projection_detail::checked_multiply(
            columns, columns, "constraint projector small-R size overflow");
        std::vector<double> r(square_size, 0.0);
        for (std::size_t column = 0U; column < columns; ++column) {
            auto candidate = ops_->clone(equilibrated[column]);
            for (int pass = 0; pass < 2; ++pass)
                for (std::size_t row = 0U; row < mgs_basis.size(); ++row) {
                    const double coefficient = ops_->dot(mgs_basis[row], candidate);
                    if (!std::isfinite(coefficient))
                        throw std::runtime_error(
                            "constraint projector MGS2 is nonfinite: overlap " +
                            vm::base::text(coefficient) + " of column " + vm::base::text(column) +
                            " with basis vector " + vm::base::text(row));
                    r[row + column * columns] += coefficient;
                    if (!std::isfinite(r[row + column * columns]))
                        throw std::runtime_error(
                            "constraint projector MGS2 is nonfinite: R entry (" +
                            vm::base::text(row) + ", " + vm::base::text(column) + ") is " +
                            vm::base::text(r[row + column * columns]));
                    ops_->axpy(-coefficient, mgs_basis[row], candidate);
                }
            const double residual_squared = ops_->dot(candidate, candidate);
            if (!std::isfinite(residual_squared) || residual_squared < 0.0)
                throw std::runtime_error("constraint projector MGS2 norm is nonfinite: column " +
                                         vm::base::text(column) + ", squared norm " +
                                         vm::base::text(residual_squared));
            const double residual_norm = std::sqrt(residual_squared);
            if (!std::isfinite(residual_norm))
                throw std::runtime_error("constraint projector MGS2 norm is nonfinite: column " +
                                         vm::base::text(column) + ", norm " +
                                         vm::base::text(residual_norm));
            if (residual_norm <= constraint_absolute_tolerance)
                continue;
            if (mgs_basis.size() == diagnostics_.ambient_dimension)
                continue;
            const std::size_t row = mgs_basis.size();
            r[row + column * columns] = residual_norm;
            ops_->scale(1.0 / residual_norm, candidate);
            mgs_basis.push_back(std::move(candidate));
        }
        if (mgs_basis.empty())
            throw std::runtime_error(
                "constraint projector MGS2 produced no basis: " + vm::base::text(columns) +
                " equilibrated inputs, ambient dimension " +
                vm::base::text(diagnostics_.ambient_dimension));

        const std::size_t rows = mgs_basis.size();
        const std::size_t work_size = projection_detail::checked_multiply(
            rows, columns, "constraint projector small-R size overflow");
        std::vector<double> work(work_size, 0.0);
        for (std::size_t column = 0U; column < columns; ++column)
            for (std::size_t row = 0U; row < rows; ++row)
                work[row + column * rows] = r[row + column * columns];
        const std::size_t small_rank = std::min(rows, columns);
        std::vector<double> singular(small_rank, 0.0);
        std::vector<double> u(
            projection_detail::checked_multiply(rows, small_rank,
                                                "constraint projector small-SVD U size overflow"),
            0.0);
        std::vector<double> vt(
            projection_detail::checked_multiply(small_rank, columns,
                                                "constraint projector small-SVD VT size overflow"),
            0.0);
        vm::linalg::svd_thin(vm::linalg::column_major_view(work.data(), rows, columns),
                             vm::linalg::view(singular),
                             vm::linalg::column_major_view(u.data(), rows, small_rank),
                             vm::linalg::column_major_view(vt.data(), small_rank, columns));
        // Match the deterministic host-SVD sign convention: orient each mode by its
        // largest-magnitude U entry (only U is used; VT is the SVD's required output).
        for (std::size_t mode = 0U; mode < small_rank; ++mode)
            (void)vm::linalg::orient_positive(std::span<double>(u).subspan(mode * rows, rows));
        const double sigma_max = singular.empty() ? 0.0 : singular.front();
        if (!std::isfinite(sigma_max) || sigma_max < 0.0)
            throw std::runtime_error(
                "constraint projector singular values are nonfinite: largest singular value " +
                vm::base::text(sigma_max) + " of " + vm::base::text(small_rank));
        diagnostics_.relative_tolerance =
            static_cast<double>(std::max(diagnostics_.ambient_dimension, columns)) *
            std::numeric_limits<double>::epsilon();
        diagnostics_.rank_tolerance =
            std::max(constraint_absolute_tolerance, diagnostics_.relative_tolerance * sigma_max);
        if (!std::isfinite(diagnostics_.rank_tolerance))
            throw std::runtime_error("constraint projector rank tolerance is nonfinite: " +
                                     vm::base::text(diagnostics_.rank_tolerance) +
                                     ", largest singular value " + vm::base::text(sigma_max));

        basis_.reserve(std::min(diagnostics_.ambient_dimension, singular.size()));
        for (std::size_t mode = 0U; mode < singular.size(); ++mode) {
            if (!std::isfinite(singular[mode]) || singular[mode] < 0.0)
                throw std::runtime_error(
                    "constraint projector singular values are nonfinite: singular value " +
                    vm::base::text(mode) + " is " + vm::base::text(singular[mode]));
            if (!constraint_singular_value_retained(singular[mode], diagnostics_.rank_tolerance))
                continue;
            if (basis_.size() == diagnostics_.ambient_dimension)
                throw std::runtime_error(
                    "constraint projector rank exceeds ambient dimension: rank " +
                    vm::base::text(basis_.size()) + " retained, dimension " +
                    vm::base::text(diagnostics_.ambient_dimension));
            auto vector = ops_->zero_like(mgs_basis.front());
            for (std::size_t row = 0U; row < rows; ++row) {
                const double coefficient = u[row + mode * rows];
                if (!std::isfinite(coefficient))
                    throw std::runtime_error("constraint projector SVD basis is nonfinite: mode " +
                                             vm::base::text(mode) + ", coefficient " +
                                             vm::base::text(row) + " is " +
                                             vm::base::text(coefficient));
                ops_->axpy(coefficient, mgs_basis[row], vector);
            }
            const double norm_squared = ops_->dot(vector, vector);
            if (!std::isfinite(norm_squared) || norm_squared <= 0.0)
                throw std::runtime_error("constraint projector basis norm is invalid: mode " +
                                         vm::base::text(mode) + ", squared norm " +
                                         vm::base::text(norm_squared));
            const double norm = std::sqrt(norm_squared);
            if (!std::isfinite(norm) || norm <= constraint_absolute_tolerance)
                throw std::runtime_error("constraint projector basis norm is invalid: mode " +
                                         vm::base::text(mode) + ", norm " + vm::base::text(norm) +
                                         ", minimum " +
                                         vm::base::text(constraint_absolute_tolerance));
            ops_->scale(1.0 / norm, vector);
            basis_.push_back(std::move(vector));
        }
        diagnostics_.singular_values = std::move(singular);
        diagnostics_.rank = basis_.size();
        verify_basis();
    }

    [[nodiscard]] double verification_bound() const noexcept {
        return std::max(
            256.0 * std::numeric_limits<double>::epsilon() *
                static_cast<double>(std::max(diagnostics_.ambient_dimension, basis_.size())),
            8.0 * diagnostics_.rank_tolerance);
    }

    void verify_basis() {
        double maximum_error = 0.0;
        for (std::size_t column = 0U; column < basis_.size(); ++column)
            for (std::size_t row = 0U; row < basis_.size(); ++row) {
                const double overlap = ops_->dot(basis_[row], basis_[column]);
                if (!std::isfinite(overlap))
                    throw std::runtime_error(
                        "constraint projector basis verification is nonfinite: overlap (" +
                        vm::base::text(row) + ", " + vm::base::text(column) + ") is " +
                        vm::base::text(overlap));
                maximum_error =
                    std::max(maximum_error, std::abs(overlap - (row == column ? 1.0 : 0.0)));
            }
        diagnostics_.maximum_orthonormality_error = maximum_error;
        if (maximum_error > verification_bound())
            throw std::runtime_error(
                "constraint projector basis verification failed: orthonormality error " +
                vm::base::text(maximum_error) + " > bound " + vm::base::text(verification_bound()));
    }

    const Ops* ops_ = nullptr;
    std::size_t shape_storage_bytes_ = 0U;
    std::optional<V> layout_probe_;
    std::vector<V> basis_;
    ConstraintProjectionDiagnostics diagnostics_;
};

} // namespace vibemaquis::solver

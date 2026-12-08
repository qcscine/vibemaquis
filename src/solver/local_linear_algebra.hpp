#pragma once

#include "base/text.hpp"
#include "solver/jacobi_denominator.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis::solver {

template <class Ops, class V>
concept LocalVectorOps = requires(const Ops& ops, const V& x, V& y, double a) {
    { ops.clone(x) } -> std::same_as<V>;
    { ops.zero_like(x) } -> std::same_as<V>;
    { ops.dot(x, x) } -> std::convertible_to<double>;
    { ops.scale(a, y) } -> std::same_as<void>;
    { ops.axpy(a, x, y) } -> std::same_as<void>;
};

template <class Ops, class V>
concept DavidsonVectorOps = LocalVectorOps<Ops, V> && requires(const Ops& ops, const V& x) {
    { ops.storage_bytes(x) } -> std::convertible_to<std::size_t>;
};

// Optional: many inner products against one vector at once, with one host synchronization.
// Davidson then batches its projections (classical Gram-Schmidt, twice) instead of
// synchronizing on every dot.
template <class Ops, class V>
concept BatchedDotOps = requires(const Ops& ops, std::span<const V* const> vectors, const V& x,
                                 std::span<double> out) { ops.dots(vectors, x, out); };
// y += sum_i c_i x_i in one call, the terms in order (as successive axpys).
template <class Ops, class V>
concept CombineOps = requires(const Ops& ops, std::span<const double> c,
                              std::span<const V* const> xs, V& y) { ops.combine(c, xs, y); };

template <class H, class V>
concept EffectiveOperator = requires(const H& h, const V& x, V& y) {
    { h.apply(x, y) } -> std::same_as<void>;
};

template <class Apply, class V>
concept InPlaceApply = requires(Apply&& apply, const V& x, V& y) {
    { std::invoke(std::forward<Apply>(apply), x, y) } -> std::same_as<void>;
};

template <class P, class V>
concept ResidualPreconditioner = requires(const P& p, const V& residual, double theta) {
    { p(residual, theta) } -> std::same_as<V>;
};

template <class P, class V>
concept RitzAwarePreconditioner =
    requires(const P& p, const V& residual, double theta, const V& ritz) {
        { p(residual, theta, ritz) } -> std::same_as<V>;
    };

template <class P, class V>
concept Preconditioner = ResidualPreconditioner<P, V> || RitzAwarePreconditioner<P, V>;

[[nodiscard]] inline double jacobi_correction_value(double residual, double diagonal, double theta,
                                                    double absolute_floor, double relative_floor) {
    if (!std::isfinite(theta) || !std::isfinite(absolute_floor) || !std::isfinite(relative_floor) ||
        absolute_floor <= 0.0 || relative_floor <= 0.0)
        throw std::invalid_argument("Davidson preconditioner controls are invalid: theta " +
                                    vm::base::text(theta) + ", absolute floor " +
                                    vm::base::text(absolute_floor) + ", relative floor " +
                                    vm::base::text(relative_floor));
    if (!std::isfinite(residual) || !std::isfinite(diagonal))
        throw std::runtime_error("Davidson preconditioner data are non-finite: residual " +
                                 vm::base::text(residual) + ", diagonal " +
                                 vm::base::text(diagonal));
    const double correction =
        residual / jacobi_denominator(theta, diagonal, absolute_floor, relative_floor);
    if (!std::isfinite(correction))
        throw std::runtime_error("Davidson correction is non-finite: residual " +
                                 vm::base::text(residual) + ", diagonal " +
                                 vm::base::text(diagonal) + ", theta " + vm::base::text(theta));
    return correction;
}

template <class V, class Ops>
class DiagonalOlsenPreconditioner {
public:
    DiagonalOlsenPreconditioner(V diagonal, const Ops& ops, double absolute_floor,
                                double relative_floor)
        : diagonal_(std::move(diagonal)), ops_(&ops), absolute_floor_(absolute_floor),
          relative_floor_(relative_floor) {
        if (!std::isfinite(absolute_floor_) || absolute_floor_ <= 0.0 ||
            !std::isfinite(relative_floor_) || relative_floor_ <= 0.0)
            throw std::invalid_argument(
                "Davidson preconditioner controls are invalid: absolute floor " +
                vm::base::text(absolute_floor_) + ", relative floor " +
                vm::base::text(relative_floor_) + " in the diagonal Olsen preconditioner");
    }

    DiagonalOlsenPreconditioner(V, Ops&&, double, double) = delete;
    DiagonalOlsenPreconditioner(V, const Ops&&, double, double) = delete;

    [[nodiscard]] V operator()(const V& residual, double theta, const V& ritz) const {
        auto inverse_residual =
            ops_->jacobi_correction(residual, diagonal_, theta, absolute_floor_, relative_floor_);
        auto inverse_ritz =
            ops_->jacobi_correction(ritz, diagonal_, theta, absolute_floor_, relative_floor_);
        const double numerator = ops_->dot(ritz, inverse_residual);
        const double denominator = ops_->dot(ritz, inverse_ritz);
        const double ritz_squared = ops_->dot(ritz, ritz);
        const double inverse_ritz_squared = ops_->dot(inverse_ritz, inverse_ritz);
        if (!std::isfinite(numerator) || !std::isfinite(denominator) ||
            !std::isfinite(ritz_squared) || ritz_squared < 0.0 ||
            !std::isfinite(inverse_ritz_squared) || inverse_ritz_squared < 0.0)
            throw std::runtime_error(
                "Olsen preconditioner inner product is invalid: <ritz, inverse residual> " +
                vm::base::text(numerator) + ", <ritz, inverse ritz> " +
                vm::base::text(denominator) + ", <ritz, ritz> " + vm::base::text(ritz_squared) +
                ", <inverse ritz, inverse ritz> " + vm::base::text(inverse_ritz_squared));
        const double scale = std::sqrt(ritz_squared) * std::sqrt(inverse_ritz_squared);
        constexpr double cancellation_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
        // Without a usable Olsen denominator the plain Jacobi correction still expands the
        // subspace.
        if (!std::isfinite(scale) ||
            std::abs(denominator) <= cancellation_tolerance * std::max(1.0, scale))
            return inverse_residual;
        const double coefficient = numerator / denominator;
        if (!std::isfinite(coefficient))
            throw std::runtime_error(
                "Olsen preconditioner coefficient is invalid: " + vm::base::text(numerator) +
                " / " + vm::base::text(denominator));
        ops_->axpy(-coefficient, inverse_ritz, inverse_residual);
        return inverse_residual;
    }

private:
    V diagonal_;
    const Ops* ops_;
    double absolute_floor_;
    double relative_floor_;
};

} // namespace vibemaquis::solver

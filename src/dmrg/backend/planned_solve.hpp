#pragma once

#include "base/timing.hpp"
#include "dmrg/backend/planned_backend.hpp"
#include "solver/davidson.hpp"
#include "solver/local_eigensolver.hpp"
#include "solver/local_linear_algebra.hpp"
#include "solver/vector_projection.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis {

// A prepared action's local solve, for either backend's vectors: the lowest roots by Davidson,
// preconditioned by the action's diagonal, kept orthogonal to `constraints`; then per root its
// residual from an independent apply, and the largest leakage into the constraints. `apply`
// applies the action; `counted_apply` is the one Davidson runs (accounted by the caller);
// `to_host` turns the result's eigenvectors into host pair-basis vectors.
template <class Vector, class Ops, class Apply, class CountedApply, class ToHost>
[[nodiscard]] BatchedSolve
solve_batched(std::span<const Vector> initial, std::span<const Vector> constraints, Vector diagonal,
              const Ops& ops, const Apply& apply, const CountedApply& counted_apply,
              const solver::EigensolverConfiguration& configuration,
              std::optional<std::size_t> workspace_bytes, ToHost&& to_host) {
    validate_typed_local_eigensolver_configuration(configuration);
    const solver::DiagonalOlsenPreconditioner<Vector, Ops> preconditioner(
        std::move(diagonal), ops, solver::jacobi_absolute_floor, solver::jacobi_relative_floor);
    auto params = solver::davidson_params(configuration);
    if (workspace_bytes)
        params.workspace_bytes = workspace_bytes;
    const auto solve = [&](const auto& projection) {
        auto solved = solver::davidson_lowest(initial, counted_apply, preconditioner, ops, params,
                                              projection);
        if (!constraints.empty())
            for (auto& vector : solved.eigenvectors)
                projection.project(vector);
        const auto started = std::chrono::steady_clock::now();
        std::vector<double> residuals;
        residuals.reserve(solved.eigenvectors.size());
        for (std::size_t root = 0U; root < solved.eigenvectors.size(); ++root) {
            if (constraints.empty()) {
                auto applied = ops.zero_like(solved.eigenvectors[root]);
                apply(solved.eigenvectors[root], applied);
                residuals.push_back(solver::relative_residual_norm(
                    solved.eigenvectors[root], solved.eigenvalues[root], applied, ops));
            } else {
                residuals.push_back(solver::projected_independent_residual_norm(
                    solved.eigenvectors[root], solved.eigenvalues[root], apply, ops, projection));
            }
        }
        const auto seconds = vm::base::seconds_since(started);
        double leakage = 0.0;
        for (const auto& vector : solved.eigenvectors)
            leakage = std::max(leakage, projection.maximum_leakage(vector));
        return BatchedSolve{to_host(std::move(solved)), std::move(residuals), seconds, {}, leakage};
    };
    if (constraints.empty())
        return solve(solver::IdentityProjection<Vector>{});
    const solver::OrthonormalConstraintProjector<Vector, Ops> projection(initial.front(),
                                                                         constraints, ops);
    auto result = solve(projection);
    result.projection = projection.diagnostics();
    return result;
}

} // namespace vibemaquis

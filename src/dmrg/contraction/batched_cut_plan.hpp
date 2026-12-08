#pragma once

#include "base/text.hpp"
#include "solver/eigensolver.hpp"
#include "solver/vector_projection.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>

namespace vibemaquis {

// The configured solve shape; checkpoint planning preserves its basis.
struct DavidsonSolveShape {
    std::size_t roots = 1U;       // simultaneous roots
    std::size_t constraints = 0U; // vectors projected out; with several
                                  // roots, the arena also holds that one-root projected solve
                                  // (a state-averaged stability probe)

    friend constexpr bool operator==(const DavidsonSolveShape&,
                                     const DavidsonSolveShape&) = default;
};

// A Davidson solve's arena: its fixed vectors (the initial vectors, then any constraints) and
// the pool behind them that its basis and work vectors lease.
struct DavidsonArena {
    DavidsonArena(DavidsonSolveShape shape, std::size_t vector_size)
        : shape(shape), vector_size(vector_size) {
        if (shape.roots == 0U)
            throw std::invalid_argument("batched Davidson solve shape is invalid: roots 0 (must be "
                                        "at least 1), constraints " +
                                        vm::base::text(shape.constraints) + ", vector size " +
                                        vm::base::text(vector_size));
    }

    [[nodiscard]] std::size_t vector_bytes() const {
        return solver::checked_davidson_multiply(vector_size, sizeof(double));
    }
    // The inputs of the larger solve it holds: the roots, or one start and the constraints.
    [[nodiscard]] std::size_t fixed() const {
        return std::max(shape.roots, solver::checked_davidson_add(shape.constraints, 1U));
    }
    // The basis capacity the configuration asks for.
    [[nodiscard]] std::size_t
    capacity(const solver::EigensolverConfiguration& configuration) const {
        const auto iterations = static_cast<std::size_t>(configuration.max_iterations);
        return solver::davidson_basis_capacity(iterations, vector_size, shape.roots, vector_bytes(),
                                               configuration.davidson.workspace_bytes);
    }
    [[nodiscard]] std::size_t slots(std::size_t capacity) const {
        if (shape.roots > 1U)
            return solver::davidson_workspace_full_vector_allowance(capacity, shape.roots);
        const auto davidson = solver::davidson_workspace_full_vector_allowance(capacity, 1U);
        if (shape.constraints == 0U)
            return davidson;
        return std::max(solver::orthonormal_constraint_projector_construction_live_slots(
                            vector_size, shape.constraints),
                        solver::checked_davidson_add(
                            solver::orthonormal_constraint_projector_persistent_live_slots(
                                vector_size, shape.constraints),
                            davidson));
    }
    [[nodiscard]] std::size_t bytes(std::size_t capacity) const {
        return solver::checked_davidson_multiply(
            solver::checked_davidson_add(fixed(), slots(capacity)), vector_bytes());
    }
    DavidsonSolveShape shape;
    std::size_t vector_size = 0U;
};

} // namespace vibemaquis

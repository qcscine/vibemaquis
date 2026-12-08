#pragma once

#include "base/text.hpp"
#include "solver/davidson.hpp"
#include "solver/local_linear_algebra.hpp"

#include <cmath>
#include <span>
#include <stdexcept>
#include <string>

namespace vibemaquis {

inline void validate_typed_local_eigensolver_configuration(
    const solver::EigensolverConfiguration& configuration) {
    if (configuration.max_iterations < 1 || !std::isfinite(configuration.tolerance) ||
        configuration.tolerance <= 0.0)
        throw std::invalid_argument("local eigensolver controls are invalid: max_iterations " +
                                    vm::base::text(configuration.max_iterations) + ", tolerance " +
                                    vm::base::text(configuration.tolerance));
    const auto& controls = configuration.davidson;
    if ((controls.workspace_bytes && *controls.workspace_bytes == 0U) ||
        !std::isfinite(controls.breakdown_tolerance) || controls.breakdown_tolerance <= 0.0)
        throw std::invalid_argument(
            "Davidson controls are invalid: breakdown_tolerance " +
            vm::base::text(controls.breakdown_tolerance) + ", workspace_bytes " +
            (controls.workspace_bytes ? vm::base::text(*controls.workspace_bytes) : "unset") +
            " in the local eigensolver configuration");
}

namespace solver {

[[nodiscard]] inline DavidsonParams davidson_params(const EigensolverConfiguration& configuration) {
    return {.max_iterations = configuration.max_iterations,
            .tolerance = configuration.tolerance,
            .breakdown_tolerance = configuration.davidson.breakdown_tolerance,
            .workspace_bytes = configuration.davidson.workspace_bytes};
}

} // namespace solver

} // namespace vibemaquis

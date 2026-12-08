#pragma once

#include "dmrg/backend/engine.hpp"

#include "dmrg/run/transition.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "dmrg/support/defaults.hpp"
#include "solver/eigensolver.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis {
class TwoSiteTensor;
} // namespace vibemaquis

namespace vibemaquis::dmrg_detail {

struct ChkpRuntime;
struct RestartState;
struct ParsedInput;
struct StateCapture;
struct WFMetadata;

// Synchronous run state; options stay in the validated public request.
struct RunContext {
    solver::EigensolverConfiguration eigensolver;
    std::uint64_t seed = deterministic_seed;
    StateCapture* initial_state = nullptr;
    StateCapture* state_capture = nullptr;
    ScalarPhaseTiming* phase_timing = nullptr;
    ChkpRuntime* chkp = nullptr;
    RestartState* initial_checkpoint = nullptr;
    // The run's one engine: every sweep, norm, overlap and projection of the run runs on it.
    std::shared_ptr<RunEngine> engine;
};

[[nodiscard]] inline bool local_residual_accepted(bool backend_converged, double eigenvalue,
                                                  double residual, double tolerance) noexcept {
    return backend_converged && std::isfinite(eigenvalue) && std::isfinite(residual) &&
           residual <= tolerance;
}

// The last two sweep energies. A sweep runs in one direction; once the bond dimension saturates
// the two directions settle on slightly different truncations, so convergence compares a sweep
// with the previous one in the same direction: the change over a full round trip.
struct SweepEnergies {
    std::optional<double> previous, earlier;
    [[nodiscard]] std::optional<double> round_trip_delta(double energy) const noexcept {
        return earlier ? std::optional{std::abs(energy - *earlier)} : std::nullopt;
    }
    void push(double energy) noexcept {
        earlier = previous;
        previous = energy;
    }
};

// Convergence is declared only after a right-to-left sweep, so a run always ends with its
// centre on the left; a following run with other integrals (the next DMRG-SCF iteration) then
// starts left to right and ends the same way, and runs compared with each other end alike.
[[nodiscard]] inline bool sweep_converged(std::size_t completed_sweeps, std::size_t min_sweeps,
                                          std::optional<double> energy_delta, double tolerance,
                                          bool ended_right_to_left) noexcept {
    return ended_right_to_left && completed_sweeps >= min_sweeps && energy_delta &&
           std::isfinite(*energy_delta) && *energy_delta <= tolerance;
}

[[nodiscard]] WFMetadata make_wavefunction_metadata(const ::vibemaquis::DMRGOpts& opts,
                                                    std::span<const PG> irreps,
                                                    double norm_squared);

} // namespace vibemaquis::dmrg_detail

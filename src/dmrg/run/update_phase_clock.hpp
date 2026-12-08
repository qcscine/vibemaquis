#pragma once

#include "dmrg/runtime/telemetry.hpp"

#include <algorithm>
#include <chrono>

namespace vibemaquis::dmrg_detail {

// Times the phases of one bond update when the run records phase timing; otherwise free.
class UpdatePhaseClock {
public:
    using Clock = std::chrono::steady_clock;
    using Phase = double ScalarUpdatePhaseWallSeconds::*;

    explicit UpdatePhaseClock(bool enabled) : enabled_(enabled) {}

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    // Starts the next phase.
    void start() {
        if (enabled_)
            started_ = Clock::now();
    }
    // Ends the current phase, adding its time to `phase`.
    void stop(Phase phase) {
        if (enabled_)
            phases_.*phase += std::chrono::duration<double>(Clock::now() - started_).count();
    }
    // Moves time measured inside one phase to another.
    void transfer(double seconds, Phase from, Phase to) {
        phases_.*from -= seconds;
        phases_.*to += seconds;
    }
    // Closes the update: its wall time, and the part no phase covers.
    [[nodiscard]] const ScalarUpdatePhaseWallSeconds& finish(double update_seconds) {
        close_update_phases(phases_, update_seconds);
        return phases_;
    }

private:
    bool enabled_ = false;
    Clock::time_point started_;
    ScalarUpdatePhaseWallSeconds phases_;
};

} // namespace vibemaquis::dmrg_detail

#pragma once

#include "dmrg/backend/host_planned_backend.hpp"

// The host engine tests run their norms and overlaps on, one per test process.
inline vibemaquis::PlannedBackend& host_engine() {
    static vibemaquis::HostPlannedBackend engine;
    return engine;
}

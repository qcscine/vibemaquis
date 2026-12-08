#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/runtime/execution_guard.hpp"
#include "execution/communicator.hpp"

#include <cstdio>
#include <exception>
#include <utility>

namespace vibemaquis::dmrg_detail {

RootSetControl::RootSetControl(Clock::time_point started, ProgressCallback callback)
    : started_(started), callback_(std::move(callback)),
      has_callback_(static_cast<bool>(callback_)) {}

void RootSetControl::emit(const ProgressEvent& event) const {
    if (!has_callback())
        return;
    OperationRegion progress_region(OperationPhase::progress_output);
    CallbackScope callback_scope;
    try {
        callback_(event);
    } catch (const std::exception& error) {
        // One rank cannot leave a distributed run alone: its peers would wait in a collective.
        if (auto* world = vm::execution::world(); world != nullptr && world->size() > 1U) {
            std::fprintf(stderr, "rank %zu: progress callback failed: %s\n", world->rank(),
                         error.what());
            std::fflush(stderr);
            vm::execution::abort_world(1);
        }
        throw;
    }
}

} // namespace vibemaquis::dmrg_detail

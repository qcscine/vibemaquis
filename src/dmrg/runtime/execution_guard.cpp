#include "dmrg/runtime/execution_guard.hpp"
#include <cstddef>
#include <mutex>
#include <span>

namespace vibemaquis::dmrg_detail {
namespace {
thread_local unsigned callback_depth = 0U;
} // namespace

bool callback_active() noexcept {
    return callback_depth != 0U;
}

MeasurementLease::MeasurementLease(std::mutex& state_mutex) noexcept : state_mutex_(&state_mutex) {
    if (!callback_active() && state_mutex.try_lock())
        acquired_ = true;
}
MeasurementLease::~MeasurementLease() {
    if (acquired_)
        state_mutex_->unlock();
}

MeasurementGroupLease::MeasurementGroupLease(std::span<std::mutex* const> state_mutexes) noexcept
    : state_mutexes_(state_mutexes) {
    if (callback_active() || state_mutexes_.empty())
        return;
    for (std::size_t i = 0U; i < state_mutexes_.size(); ++i) {
        if (state_mutexes_[i] == nullptr)
            return;
        for (std::size_t j = 0U; j < i; ++j)
            if (state_mutexes_[i] == state_mutexes_[j])
                return;
    }
    for (; locked_ < state_mutexes_.size(); ++locked_) {
        if (state_mutexes_[locked_]->try_lock())
            continue;
        while (locked_ != 0U)
            state_mutexes_[--locked_]->unlock();
        return;
    }
    acquired_ = true;
}

MeasurementGroupLease::~MeasurementGroupLease() {
    while (locked_ != 0U)
        state_mutexes_[--locked_]->unlock();
}

CallbackScope::CallbackScope() noexcept {
    ++callback_depth;
}
CallbackScope::~CallbackScope() {
    --callback_depth;
}

} // namespace vibemaquis::dmrg_detail

#pragma once

#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <utility>

namespace vibemaquis::dmrg_detail {

// One rank-local driver clock. Switching phases closes the previous interval at the same tick.
class OperationClock {
public:
    using Clock = std::chrono::steady_clock;
    explicit OperationClock(OperationPhase phase) : phase_(phase) {}
    OperationPhase switch_to(OperationPhase phase) noexcept {
        const auto now = Clock::now();
        ticks_[static_cast<std::size_t>(phase_)] += now - boundary_;
        if (detail_ != OperationDetail::count &&
            phase_ == (detail_ < OperationDetail::cleanup_route
                           ? OperationPhase::checkpoint_load_validate
                           : OperationPhase::cleanup))
            detail_ticks_[static_cast<std::size_t>(detail_)] += now - boundary_;
        boundary_ = now;
        const auto previous = phase_;
        phase_ = phase;
        return previous;
    }
    OperationDetail switch_detail(OperationDetail detail) noexcept {
        switch_to(phase_);
        return std::exchange(detail_, detail);
    }
    OperationTiming snapshot() noexcept {
        switch_to(phase_);
        OperationTiming out;
        for (std::size_t i = 0; i < ticks_.size(); ++i)
            out.seconds[i] = std::chrono::duration<double>(ticks_[i]).count();
        for (std::size_t i = 0; i < detail_ticks_.size(); ++i)
            out.detail_seconds[i] = std::chrono::duration<double>(detail_ticks_[i]).count();
        out.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_norm_overlap)] +=
            out.detail_seconds[static_cast<std::size_t>(
                OperationDetail::checkpoint_norm_planning)] +
            out.detail_seconds[static_cast<std::size_t>(
                OperationDetail::checkpoint_norm_execution)];
        for (auto i = static_cast<std::size_t>(OperationDetail::checkpoint_norm_algebra);
             i <= static_cast<std::size_t>(OperationDetail::checkpoint_norm_overlap); ++i)
            out.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_validation)] +=
                out.detail_seconds[i];
        double cleanup = 0.0;
        for (auto i = static_cast<std::size_t>(OperationDetail::cleanup_route);
             i < static_cast<std::size_t>(OperationDetail::cleanup_unattributed); ++i)
            cleanup += out.detail_seconds[i];
        out.detail_seconds[static_cast<std::size_t>(OperationDetail::cleanup_unattributed)] =
            std::max(0.0, out.seconds[static_cast<std::size_t>(OperationPhase::cleanup)] - cleanup);
        out.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_unattributed)] =
            std::max(
                0.0,
                out.seconds[static_cast<std::size_t>(OperationPhase::checkpoint_load_validate)] -
                    out.detail_seconds[static_cast<std::size_t>(
                        OperationDetail::checkpoint_metadata)] -
                    out.detail_seconds[static_cast<std::size_t>(OperationDetail::checkpoint_read)] -
                    out.detail_seconds[static_cast<std::size_t>(
                        OperationDetail::checkpoint_validation)]);
        return out;
    }
    OperationPhase phase() const noexcept { return phase_; }

private:
    OperationPhase phase_;
    OperationDetail detail_ = OperationDetail::count;
    std::array<Clock::duration, static_cast<std::size_t>(OperationDetail::count)> detail_ticks_{};
    Clock::time_point boundary_ = Clock::now();
    std::array<Clock::duration, static_cast<std::size_t>(OperationPhase::count)> ticks_{};
};

[[nodiscard]] VIBEMAQUIS_API OperationClock*& active_operation() noexcept;
[[nodiscard]] VIBEMAQUIS_API OperationTiming& completed_operation() noexcept;

class OperationRegion {
public:
    explicit OperationRegion(OperationPhase phase) noexcept : clock_(active_operation()) {
        // A warm-up is an exclusive parent; its solver's phases remain nested detail.
        if (clock_ != nullptr) {
            previous_ = clock_->phase();
            clock_->switch_to(previous_ == OperationPhase::warmup &&
                                      phase != OperationPhase::progress_output
                                  ? previous_
                                  : phase);
        }
    }
    explicit OperationRegion(OperationDetail detail) noexcept
        : clock_(active_operation()), detail_(true) {
        if (clock_ != nullptr && clock_->phase() != (detail < OperationDetail::cleanup_route
                                                         ? OperationPhase::checkpoint_load_validate
                                                         : OperationPhase::cleanup))
            clock_ = nullptr;
        if (clock_ != nullptr)
            previous_detail_ = clock_->switch_detail(detail);
    }
    ~OperationRegion() {
        if (clock_ != nullptr) {
            if (detail_)
                clock_->switch_detail(previous_detail_);
            else
                clock_->switch_to(previous_);
        }
    }
    OperationRegion(const OperationRegion&) = delete;
    OperationRegion& operator=(const OperationRegion&) = delete;

private:
    OperationClock* clock_;
    bool detail_ = false;
    OperationDetail previous_detail_ = OperationDetail::count;
    OperationPhase previous_ = OperationPhase::unaccounted;
};

class OperationScope {
public:
    explicit OperationScope(OperationPhase phase) noexcept
        : clock_(phase), owner_(active_operation() == nullptr), region_(phase) {
        if (owner_)
            active_operation() = &clock_;
    }
    ~OperationScope() {
        if (owner_) {
            completed_operation() = clock_.snapshot();
            active_operation() = nullptr;
        }
    }
    OperationTiming snapshot(std::string_view boundary = "api_return") noexcept {
        auto timing = active_operation()->snapshot();
        timing.snapshot_boundary = boundary;
        return timing;
    }
    OperationScope(const OperationScope&) = delete;
    OperationScope& operator=(const OperationScope&) = delete;

private:
    OperationClock clock_;
    bool owner_;
    OperationRegion region_;
};

// A result's operation timing and its wall time.
inline void record_operation(DMRGResult& result, OperationTiming timing) noexcept {
    result.wall_seconds = timing.wall_seconds();
    result.operation = timing;
}

inline OperationTiming operation_snapshot() noexcept {
    auto timing =
        active_operation() == nullptr ? completed_operation() : active_operation()->snapshot();
    timing.snapshot_boundary = "before_result_serialization";
    return timing;
}

} // namespace vibemaquis::dmrg_detail

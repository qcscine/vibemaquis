#pragma once

#include "vibemaquis/progress.hpp"

#include <chrono>

namespace vibemaquis::dmrg_detail {

class RootSetControl {
public:
    using Clock = std::chrono::steady_clock;

    RootSetControl(Clock::time_point started, ProgressCallback callback = {});
    RootSetControl(const RootSetControl&) = delete;
    RootSetControl& operator=(const RootSetControl&) = delete;
    RootSetControl(RootSetControl&&) = delete;
    RootSetControl& operator=(RootSetControl&&) = delete;

    [[nodiscard]] Clock::time_point started() const noexcept { return started_; }
    void emit(const ProgressEvent& event) const;
    [[nodiscard]] bool has_callback() const noexcept { return has_callback_; }

private:
    Clock::time_point started_;
    ProgressCallback callback_;

    bool has_callback_ = false;
};

} // namespace vibemaquis::dmrg_detail

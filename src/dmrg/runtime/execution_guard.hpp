#pragma once

#include <cstddef>
#include <mutex>
#include <span>

namespace vibemaquis::dmrg_detail {

[[nodiscard]] bool callback_active() noexcept;

class MeasurementLease {
public:
    explicit MeasurementLease(std::mutex& state_mutex) noexcept;
    MeasurementLease(const MeasurementLease&) = delete;
    MeasurementLease& operator=(const MeasurementLease&) = delete;
    MeasurementLease(MeasurementLease&&) = delete;
    MeasurementLease& operator=(MeasurementLease&&) = delete;
    ~MeasurementLease();
    [[nodiscard]] bool acquired() const noexcept { return acquired_; }

private:
    std::mutex* state_mutex_ = nullptr;
    bool acquired_ = false;
};

class MeasurementGroupLease {
public:
    explicit MeasurementGroupLease(std::span<std::mutex* const> state_mutexes) noexcept;
    MeasurementGroupLease(const MeasurementGroupLease&) = delete;
    MeasurementGroupLease& operator=(const MeasurementGroupLease&) = delete;
    MeasurementGroupLease(MeasurementGroupLease&&) = delete;
    MeasurementGroupLease& operator=(MeasurementGroupLease&&) = delete;
    ~MeasurementGroupLease();
    [[nodiscard]] bool acquired() const noexcept { return acquired_; }

private:
    std::span<std::mutex* const> state_mutexes_;
    std::size_t locked_ = 0U;
    bool acquired_ = false;
};

class CallbackScope {
public:
    CallbackScope() noexcept;
    CallbackScope(const CallbackScope&) = delete;
    CallbackScope& operator=(const CallbackScope&) = delete;
    ~CallbackScope();
};

} // namespace vibemaquis::dmrg_detail

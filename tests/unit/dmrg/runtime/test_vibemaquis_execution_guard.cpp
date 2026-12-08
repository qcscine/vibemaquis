#include "dmrg/runtime/execution_guard.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <mutex>
#include <span>

namespace guard = vibemaquis::dmrg_detail;

namespace {

void require_unlocked(std::mutex& mutex) {
    const bool unlocked = mutex.try_lock();
    if (unlocked)
        mutex.unlock();
    REQUIRE(unlocked);
}

} // namespace

TEST_CASE("vibemaquis execution guard restores callback state and rejects invalid leases",
          "[vibemaquis][execution-guard]") {
    std::mutex first;
    std::mutex second;

    REQUIRE_FALSE(guard::callback_active());
    {
        guard::CallbackScope outer;
        REQUIRE(guard::callback_active());
        {
            guard::CallbackScope inner;
            REQUIRE(guard::callback_active());
        }
        REQUIRE(guard::callback_active());

        guard::MeasurementLease rejected(first);
        REQUIRE_FALSE(rejected.acquired());
    }
    REQUIRE_FALSE(guard::callback_active());
    require_unlocked(first);

    {
        guard::MeasurementGroupLease rejected(std::span<std::mutex* const>{});
        REQUIRE_FALSE(rejected.acquired());
    }

    {
        const std::array<std::mutex*, 3U> mutexes{&first, nullptr, &second};
        guard::MeasurementGroupLease rejected(mutexes);
        REQUIRE_FALSE(rejected.acquired());
    }
    require_unlocked(first);
    require_unlocked(second);

    {
        const std::array<std::mutex*, 3U> mutexes{&first, &second, &first};
        guard::MeasurementGroupLease rejected(mutexes);
        REQUIRE_FALSE(rejected.acquired());
    }
    require_unlocked(first);
    require_unlocked(second);
}

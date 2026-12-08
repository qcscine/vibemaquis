#pragma once

#include "base/timing.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>

namespace vibemaquis {

// Host service since the last report; only the owning worker or the tier's lock updates it.
struct StorageTelemetry {
    enum Operation : std::size_t {
        store_wait,
        fetch_wait,
        pinned_growth,
        file_write,
        file_read,
        host_store,
        file_store,
        count
    };
    static constexpr std::array names{"store_wait", "fetch_wait", "pinned_growth", "file_write",
                                      "file_read",  "host_store", "file_store"};
    struct Sample {
        double sum = 0.0, maximum = 0.0;
        std::size_t bytes = 0U, operations = 0U;
    };
    std::array<Sample, count> samples{};

    void add(Operation op, std::size_t bytes, double seconds = 0.0) {
        auto& sample = samples[op];
        sample.sum += seconds;
        sample.maximum = std::max(sample.maximum, seconds);
        sample.bytes += bytes;
        ++sample.operations;
    }
    template <class F>
    void measure(Operation op, std::size_t bytes, F&& action) {
        const auto started = std::chrono::steady_clock::now();
        action();
        add(op, bytes, vm::base::seconds_since(started));
    }
};

} // namespace vibemaquis

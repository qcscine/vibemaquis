#include "dmrg/backend/cuda/gpu_pinned.hpp"
#include "dmrg/backend/cuda/gpu_tier.hpp"

#include <catch2/catch_test_macros.hpp>

#include <utility>
#include <vector>

namespace gr = vibemaquis::gpu_run;

TEST_CASE("a report's disk totals count every other process's GPUs once", "[cuda][storage]") {
    // Three processes of two GPUs; each rank's list ends with its written and read bytes.
    std::vector<std::vector<gr::Word>> all;
    for (gr::Word r = 0; r < 6; ++r)
        all.push_back({7U, 100U * (r + 1U), r + 1U});
    // Process 1 (ranks 2 and 3) adds the other four ranks.
    CHECK(gr::other_processes_disk(all, 2U, 1U, 1U) ==
          std::pair<gr::Word, gr::Word>{100U + 200U + 500U + 600U, 1U + 2U + 5U + 6U});
    // One process: nothing from others.
    CHECK(gr::other_processes_disk({{0U, 9U, 9U}, {0U, 9U, 9U}}, 2U, 0U, 1U) ==
          std::pair<gr::Word, gr::Word>{0U, 0U});
}

TEST_CASE("pinned staging rejects wrapped extents before allocating", "[cuda][storage]") {
    gr::Pinned pinned;
    vibemaquis::StorageTelemetry telemetry;
    CHECK_THROWS_AS(pinned.at_least(std::numeric_limits<gr::Word>::max(), telemetry),
                    std::overflow_error);
    CHECK(pinned.p == nullptr);
    CHECK(pinned.bytes == 0);
    CHECK(telemetry.samples[vibemaquis::StorageTelemetry::pinned_growth].operations == 0);
}

TEST_CASE("pinned staging grows only when capacity is exceeded", "[cuda][buffers]") {
    using namespace vibemaquis;
    using namespace vibemaquis::gpu_run;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Pinned pinned;
    StorageTelemetry telemetry;
    const auto* first = pinned.at_least(1, telemetry);
    CHECK(pinned.bytes == align_bytes);
    CHECK(pinned.at_least(512, telemetry) == first);
    CHECK(telemetry.samples[StorageTelemetry::pinned_growth].operations == 1);
    const auto* grown = pinned.at_least(513, telemetry);
    CHECK(pinned.bytes == 2 * align_bytes);
    CHECK(pinned.at_least(1, telemetry) == grown);
    CHECK(telemetry.samples[StorageTelemetry::pinned_growth].operations == 2);
    CHECK(telemetry.samples[StorageTelemetry::pinned_growth].bytes == 3 * align_bytes);
}

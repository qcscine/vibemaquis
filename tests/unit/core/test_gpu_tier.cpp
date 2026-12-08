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

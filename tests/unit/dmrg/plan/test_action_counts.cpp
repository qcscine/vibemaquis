#include "dmrg/backend/action_counts.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>

namespace {

using vibemaquis::plan::CallKey;
using vibemaquis::plan::Calls;
using vibemaquis::plan::Index;
using vibemaquis::plan::Word;

// A call of `count` products m x n x k in (chunk, phase).
void add(Calls& calls, Word chunk, Word phase, Word m, Word n, Word k, Index count) {
    CallKey key{};
    key.w[0] = chunk;
    key.w[1] = phase;
    key.w[4] = m;
    key.w[5] = n;
    key.w[6] = k;
    calls.keys.push_back(key);
    calls.first.push_back(calls.count.empty() ? 0 : calls.first.back() + calls.count.back());
    calls.count.push_back(count);
}

} // namespace

TEST_CASE("an action's census counts each apply phase, chunk and share", "[plan][counts]") {
    Calls calls;
    add(calls, 0U, 0U, 9U, 9U, 9U, 5); // the mixes: preparation only, not counted
    add(calls, 0U, 1U, 2U, 3U, 4U, 2); // stage 1: 2 * 2*3*4 multiply-adds
    add(calls, 0U, 2U, 1U, 1U, 1U, 3); // stage 2
    add(calls, 1U, 2U, 2U, 2U, 2U, 1); // stage 2 in chunk 1
    add(calls, 1U, 3U, 1U, 2U, 1U, 4); // finals: 4 outputs
    const auto counts = vibemaquis::share_counts(calls);
    CHECK(counts.stage1 == 2.0 * 2 * 24);
    CHECK(counts.stage2 == 2.0 * (3 * 1 + 1 * 8));
    CHECK(counts.finals == 2.0 * 4 * 2);
    CHECK(counts.outputs == 4U);
    CHECK(counts.largest_chunk == 2.0 * (2 * 24 + 3)); // chunk 0: 99 vs chunk 1: 32
    CHECK(counts.largest_device == counts.stage1 + counts.stage2 + counts.finals);

    // Merged shares: work and outputs add up, the largest chunk and share are maxima.
    vibemaquis::PlannedActionCounts total;
    vibemaquis::merge_counts(total, counts);
    Calls small;
    add(small, 0U, 3U, 1U, 1U, 1U, 1);
    vibemaquis::merge_counts(total, vibemaquis::share_counts(small));
    CHECK(total.finals == counts.finals + 2.0);
    CHECK(total.outputs == 5U);
    CHECK(total.largest_chunk == counts.largest_chunk);
    CHECK(total.largest_device == counts.largest_device);
}

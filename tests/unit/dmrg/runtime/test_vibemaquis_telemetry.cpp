#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/transfer_telemetry.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "dmrg/tensor/two_site.hpp"
#include <catch2/catch_approx.hpp>

#include <catch2/catch_test_macros.hpp>

namespace telemetry = vibemaquis::dmrg_detail;

TEST_CASE("combined device sessions sum work and keep the most devices",
          "[vibemaquis][telemetry][batched]") {
    telemetry::ScalarBatchedGpuTimingRecord earlier;
    earlier.solves = 3U;
    earlier.applies = 30U;
    earlier.action_flops = 1.5;
    earlier.disk_spilled_bytes = 8U;
    earlier.devices = 2U;

    telemetry::ScalarBatchedGpuTimingRecord session;
    session.solves = 4U;
    session.applies = 40U;
    session.action_flops = 2.0;
    session.devices = 1U;

    const auto total = telemetry::combine_batched_gpu(earlier, session);
    REQUIRE(total.sessions == 2U);
    REQUIRE(total.solves == 7U);
    REQUIRE(total.applies == 70U);
    REQUIRE(total.action_flops == 3.5);
    REQUIRE(total.disk_spilled_bytes == 8U);
    REQUIRE(total.devices == 2U);

    // A third session folds in the same way.
    const auto third = telemetry::combine_batched_gpu(total, session);
    REQUIRE(third.sessions == 3U);
    REQUIRE(third.solves == 11U);
}

TEST_CASE("setup timing accumulates over the roots of a run", "[vibemaquis][telemetry]") {
    telemetry::ScalarSetupPhaseTimingRecord total{.mps_wall_seconds = 1.0,
                                                  .initial_boundary_wall_seconds = 2.0,
                                                  .device_wall_seconds = 4.0,
                                                  .preflight_prepare_wall_seconds = 1.5,
                                                  .preflight_wall_seconds = 5.0,
                                                  .preflight_wait_seconds = 0.5,
                                                  .total_wall_seconds = 15.0};
    total.segment_seconds[static_cast<std::size_t>(telemetry::Segment::device)] = 3.0;
    total.segment_seconds[static_cast<std::size_t>(telemetry::Segment::device_workers)] = 2.0;
    telemetry::accumulate_setup(total, total);
    REQUIRE(total.segment_seconds[static_cast<std::size_t>(telemetry::Segment::device_workers)] ==
            4.0);
    REQUIRE(total.mps_wall_seconds == 2.0);
    REQUIRE(total.device_wall_seconds == 8.0);
    REQUIRE(total.preflight_prepare_wall_seconds == 3.0);
    REQUIRE(total.preflight_wait_seconds == 1.0);
    REQUIRE(total.total_wall_seconds == 30.0);
    REQUIRE(total.segment_seconds[static_cast<std::size_t>(telemetry::Segment::device)] == 6.0);
}

TEST_CASE("nested operation detail stays exclusive and follows its parent",
          "[vibemaquis][telemetry]") {
    using namespace vibemaquis;
    telemetry::OperationClock clock(OperationPhase::cleanup);
    clock.switch_detail(OperationDetail::cleanup_engine);
    clock.switch_detail(OperationDetail::cleanup_gpu_workers);
    clock.switch_detail(OperationDetail::cleanup_engine);
    clock.switch_to(OperationPhase::warmup);
    const auto before = clock.snapshot();
    const auto after = clock.snapshot();
    REQUIRE(after.detail_seconds == before.detail_seconds);
    clock.switch_detail(OperationDetail::count);
    clock.switch_to(OperationPhase::cleanup);
    const auto timing = clock.snapshot();
    double sum = 0.0;
    for (std::size_t i = static_cast<std::size_t>(OperationDetail::cleanup_route);
         i <= static_cast<std::size_t>(OperationDetail::cleanup_unattributed); ++i)
        sum += timing.detail_seconds[i];
    REQUIRE(sum == Catch::Approx(timing.seconds[static_cast<std::size_t>(OperationPhase::cleanup)])
                       .margin(1e-12));
}

TEST_CASE("checkpoint norm children are included once and ignore cleanup detail",
          "[vibemaquis][telemetry]") {
    using namespace vibemaquis;
    telemetry::OperationScope operation(OperationPhase::checkpoint_load_validate);
    {
        telemetry::OperationRegion validation(OperationDetail::checkpoint_validation);
        {
            telemetry::OperationRegion engine(OperationDetail::checkpoint_norm_engine);
            telemetry::OperationRegion unrelated(OperationDetail::cleanup_threads);
        }
        {
            telemetry::OperationRegion overlap(OperationDetail::checkpoint_norm_overlap);
            {
                telemetry::OperationRegion planning(OperationDetail::checkpoint_norm_planning);
            }
            {
                telemetry::OperationRegion execution(OperationDetail::checkpoint_norm_execution);
            }
        }
    }
    const auto before = operation.snapshot();
    const auto after = operation.snapshot();
    for (auto i = static_cast<std::size_t>(OperationDetail::checkpoint_validation);
         i <= static_cast<std::size_t>(OperationDetail::checkpoint_norm_execution); ++i)
        REQUIRE(before.detail_seconds[i] == after.detail_seconds[i]);
    const auto detail = [&](OperationDetail key) {
        return after.detail_seconds[static_cast<std::size_t>(key)];
    };
    REQUIRE(detail(OperationDetail::cleanup_threads) == 0.0);
    REQUIRE(detail(OperationDetail::checkpoint_norm_engine) > 0.0);
    REQUIRE(detail(OperationDetail::checkpoint_norm_overlap) >=
            detail(OperationDetail::checkpoint_norm_planning) +
                detail(OperationDetail::checkpoint_norm_execution));
    REQUIRE(detail(OperationDetail::checkpoint_validation) >=
            detail(OperationDetail::checkpoint_norm_engine) +
                detail(OperationDetail::checkpoint_norm_overlap));
    REQUIRE(detail(OperationDetail::checkpoint_read) +
                detail(OperationDetail::checkpoint_validation) +
                detail(OperationDetail::checkpoint_unattributed) ==
            Catch::Approx(
                after.seconds[static_cast<std::size_t>(OperationPhase::checkpoint_load_validate)])
                .margin(1e-12));
}

TEST_CASE("runtime transfer telemetry counts planned batches by physical node",
          "[telemetry][exchange]") {
    using namespace vibemaquis;
    // Interleaved ranks, asymmetric pieces, a self copy and three cap-limited batches.
    const std::vector<std::vector<plan::Word>> send{{0, 99, 0}, {0, 9, 0}, {0, 3, 0}, {}};
    const std::vector<std::vector<plan::Word>> recv{{0, 99, 0}, {0, 2, 0}, {}, {0, 6, 0}};
    copy_plan::ExchangePlan plan;
    plan.plan(0, 4, send, recv, 4);
    for (const auto& nodes :
         {std::vector<std::uint64_t>{0, 1, 0, 1}, std::vector<std::uint64_t>{0, 0, 0, 0},
          std::vector<std::uint64_t>{0, 1, 2, 3}}) {
        TransferCounters counter;
        counter.exchange(plan, 0, nodes, 5);
        REQUIRE(counter.bytes[0] + counter.bytes[2] == 12U * 8U);
        REQUIRE(counter.bytes[1] + counter.bytes[3] == 8U * 8U);
        REQUIRE(counter.messages[0] + counter.messages[2] == 4U);
        REQUIRE(counter.messages[1] + counter.messages[3] == 3U);
        REQUIRE(counter.batches == 3U);
        REQUIRE(counter.scheduled_batches == 5U);
        if (nodes[1] == 0U) {
            REQUIRE(counter.bytes[2] == 0U);
            REQUIRE(counter.bytes[3] == 0U);
        } else if (nodes[2] == 0U) {
            REQUIRE(counter.bytes[0] == 24U);
            REQUIRE(counter.bytes[2] == 72U);
            REQUIRE(counter.bytes[3] == 64U);
        } else {
            REQUIRE(counter.bytes[0] == 0U);
            REQUIRE(counter.bytes[1] == 0U);
        }
        std::array<TransferCounters, 4> gather, reduce;
        for (std::size_t r = 0; r < 4; ++r) {
            gather[r].collective(r, nodes, 7, nodes.size());
            reduce[r].collective(r, nodes, 11, 2);
            REQUIRE(gather[r].collectives == 1U);
            REQUIRE(gather[r].bytes[0] + gather[r].bytes[2] == 3U * 7U * 8U);
            REQUIRE(reduce[r].bytes[0] + reduce[r].bytes[2] == (r == 2 ? 0U : 11U * 8U));
        }
        for (std::size_t scope = 0; scope < 4; scope += 2) {
            std::uint64_t gs = 0, gr = 0, rs = 0, rr = 0;
            for (std::size_t r = 0; r < 4; ++r) {
                gs += gather[r].bytes[scope];
                gr += gather[r].bytes[scope + 1];
                rs += reduce[r].bytes[scope];
                rr += reduce[r].bytes[scope + 1];
            }
            REQUIRE(gs == gr);
            REQUIRE(rs == rr);
        }
    }
}

TEST_CASE("rank telemetry retains host phases and local split details", "[telemetry]") {
    telemetry::ScalarUpdatePhaseWallSeconds phases;
    phases.descriptor = 1.25;
    vibemaquis::SplitTiming split;
    split.device_svd_seconds = 2.0;
    split.largest_block_rows = 17;
    split.largest_block_cols = 13;
    const auto rows = telemetry::collect_rank_telemetry(phases, {}, split);
    const auto find = [&](const char* key) {
        return std::find_if(rows.begin(), rows.end(),
                            [&](const auto& row) { return row.first == key; })
            ->second;
    };
    REQUIRE(find("phase.descriptor") == std::vector{1.25});
    REQUIRE(find("split.device_svd_seconds") == std::vector{2.0});
    REQUIRE(find("split.largest_block_rows") == std::vector{17.0});
}

#include "dmrg/backend/cuda/gpu_copies.hpp"
#include "dmrg/backend/planning_memory.hpp"

#include <catch2/catch_test_macros.hpp>

using namespace vibemaquis;
using namespace vibemaquis::gpu_run;

TEST_CASE("pinned staging grows only when capacity is exceeded", "[dryrun][cuda][buffers]") {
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

TEST_CASE("copy scratch accounting matches CUDA CUB", "[dryrun][cuda][buffers]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    for (const Index count : {1, 2, 511, 512, 513, 65536}) {
        CAPTURE(count);
        CHECK(Pieces::scratch_bytes(count) == dry_memory::pieces_scratch(std::size_t(count)));
    }
}

TEST_CASE("home exchanges share one workspace across batches and self copies",
          "[dryrun][cuda][buffers]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena data(gpu.stream);
        auto* source = data.get<double>(128);
        auto* target = data.get<double>(128);
        auto* stage = data.get<double>(16);
        std::vector<double> input(128), expected(128, 0);
        for (Word i = 0; i < input.size(); ++i)
            input[i] = double(i + 1U);
        x.copy(source, input.data(), Index(input.size() * sizeof(double)));
        std::vector<std::vector<Word>> send(8), receive(8);
        receive[0] = {0, 2, 0, 4, 2, 4};
        for (const Word peer : {1U, 5U})
            send[peer] = receive[peer] = {16 * peer, 11, 16 * peer};
        for (const auto& list : receive)
            for (std::size_t q = 0; q < list.size(); q += 3)
                std::copy_n(input.begin() + Index(list[q]), list[q + 1],
                            expected.begin() + Index(list[q + 2]));
        for (const Word cap : {Word{4}, plan::exchange_stage_cap}) {
            Arena values(gpu.stream);
            Exchange exchange;
            exchange.build_device(0, 8, send, receive, cap, 128, stage, stage, values, x);
            copy_plan::ExchangePlan planned;
            planned.plan(0, 8, send, receive, cap);
            REQUIRE(planned.batches.size() > 1);
            std::size_t descriptor_bytes = planned.self.size() * sizeof(Word);
            std::size_t max_count = planned.self.size() / 3;
            for (const auto& batch : planned.batches) {
                descriptor_bytes += (batch.pack.size() + batch.unpack.size()) * sizeof(Word);
                max_count = std::max({max_count, batch.pack.size() / 3, batch.unpack.size() / 3});
            }
            CHECK(values.bytes == descriptor_bytes + Pieces::scratch_bytes(Index(max_count)));
            if (cap == plan::exchange_stage_cap) {
                CHECK(values.bytes == dry_memory::exchange(0, 8, send, receive, true));
                continue;
            }
            x.zero(target, Index(expected.size() * sizeof(double)));
            exchange.copy_self(source, target, gpu.stream);
            for (std::size_t b = 0; b < exchange.batches.size(); ++b) {
                exchange.pack_from(b, source, gpu.stream);
                exchange.unpack_into(b, target, gpu.stream);
            }
            CHECK(x.read(target, 128) == expected);
        }
    });
}

TEST_CASE("queued copy chunks reuse GPU descriptors through the final drain",
          "[dryrun][cuda][buffers]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena work(gpu.stream);
        auto* source = work.get<double>(256);
        auto* target = work.get<double>(256);
        auto* assembled = work.get<double>(12);
        auto* stage = work.get<double>(0);
        std::vector<double> input(256), expected(256, 0);
        for (Word i = 0; i < input.size(); ++i)
            input[i] = double(i + 1U);
        x.copy(source, input.data(), Index(input.size() * sizeof(double)));
        x.zero(target, Index(expected.size() * sizeof(double)));
        copy_plan::CopyPlan cp;
        cp.local = {0, 0, 2, 2, 2, 2, 0, plan::as_word(3.0), 1};
        for (Word i = 0; i < 4U; ++i)
            expected[i] = 3.0 * input[i];
        cp.staging = 12;
        for (Word k = 0; k < 16U; ++k) {
            auto& round = cp.rounds.emplace_back();
            round.send.resize(1);
            round.receive.resize(1);
            const Word start = 4U + 12U * k, destination = 16U + 12U * k;
            for (Word at = 0; at < 12U;) {
                const Word size = std::min(12U - at, k % 5U + 1U);
                round.receive[0].insert(round.receive[0].end(), {start + at, size, at});
                at += size;
            }
            const Word transpose = k % 2U, source_ld = transpose ? 4U : 6U;
            round.remote = {0, destination, source_ld, 6, 3, 2, transpose, plan::as_word(-2.0), 2};
            for (Word m = 0; m < 2U; ++m)
                for (Word j = 0; j < 2U; ++j)
                    for (Word i = 0; i < 3U; ++i)
                        expected[destination + m * 3U + i + j * 6U] =
                            -2.0 * input[start + (transpose ? m * 2U + j + i * source_ld
                                                            : m * 3U + i + j * source_ld)];
        }
        copy_plan::CopyTables tables(cp, 0, 1);
        // Empty color groups still need their timing marks and ordered descriptor reuse.
        for (auto& chunk : tables.chunks) {
            auto& batch = chunk.exchange.batches.emplace_back();
            batch.send_count = batch.recv_count = {0};
        }
        const auto before = work.bytes;
        const auto arena_bytes =
            tables.device_words * sizeof(Word) + Pieces::scratch_bytes(Index(tables.max_pieces));
        StorageTelemetry telemetry;
        copy_chunks(tables, source, target, assembled, stage, 0, 256, work, node, gpu, telemetry,
                    TransferClass::storage_trim, [](PhaseClock::Phase) {});
        CHECK(work.bytes - before == arena_bytes);
        CHECK(x.read(target, 256) == expected);
        const auto* pinned = gpu.copy_descriptors.p;
        const auto capacity = gpu.copy_descriptors.bytes;
        x.zero(target, Index(expected.size() * sizeof(double)));
        copy_plan::CopyTables repeated(cp, 0, 1);
        copy_chunks(repeated, source, target, assembled, stage, 0, 256, work, node, gpu, telemetry,
                    TransferClass::storage_trim, [](PhaseClock::Phase) {});
        CHECK(x.read(target, 256) == expected);
        CHECK(gpu.copy_descriptors.p == pinned);
        CHECK(gpu.copy_descriptors.bytes == capacity);
        CHECK(telemetry.samples[StorageTelemetry::pinned_growth].operations == 1);
    });
}

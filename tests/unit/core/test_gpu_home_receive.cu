#include "dmrg/backend/cuda/gpu_home_device_routes.cuh"
#include "dmrg/backend/cuda/gpu_home_receive.cuh"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/backend/cuda/step_assembly.cuh"
#include "dmrg/plan/gpu_home_mix_routes.hpp"
#include <catch2/catch_test_macros.hpp>
#include <numeric>

using namespace vibemaquis;
using namespace vibemaquis::gpu_run;
using namespace vibemaquis::gpu_run::gpu_home_action_detail;

TEST_CASE("GPU home receive additions preserve holes missing locals and concurrent sources",
          "[cuda][gpu-homes][receive]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena arena(gpu.stream);
        const auto upload = [&]<class T>(const std::vector<T>& values) {
            auto* data = arena.get<T>(plan::Index(values.size()));
            x.copy(data, values.data(), plan::Index(values.size() * sizeof(T)));
            return data;
        };
        std::vector<plan::GpuHomeMixColumnView> columns(2);
        columns[0].rows = 3;
        columns[0].cols = 2;
        columns[0].leading_dimension = 11;
        columns[0].offset = 4;
        columns[1].rows = 4097;
        columns[1].cols = 1;
        columns[1].leading_dimension = 4100;
        columns[1].offset = 40;
        const Word elements = 12 + columns[1].rows;
        const auto* shape = upload(columns);
        const auto* order = upload(std::vector<Word>{0, 1, 2, 3});
        const auto* first = upload(std::vector<Word>{0, 2, 4});
        // The first column is locally complete, the second has no local contribution.
        const auto* prefix = upload(std::vector<Word>{0, 0, columns[1].rows});
        std::vector<double> packet(elements), initial(4140, -7), expected = initial;
        for (Word i = 0; i < elements; ++i)
            packet[i] = double(i % 13) - 6;
        const auto* receive = upload(packet);
        for (const bool concurrent : {false, true}) {
            const std::vector<plan::GpuHomeSparseMixRun> runs{
                {0, 2, 0, 0, 0, 0, Word(concurrent)},
                {1, 1, 0, 0, 12, 0, Word(concurrent)},
                {0, 2, 1, 0, 0, 0, Word(concurrent)},
                {1, 1, 1, 0, 12, 0, Word(concurrent)}};
            const auto* table = upload(runs);
            auto* output = upload(initial);
            zero_device_mix_missing<<<1, 128, 0, gpu.stream>>>(shape, prefix, 0, 2, columns[1].rows,
                                                               output);
            cuda_detail::check(cudaStreamSynchronize(gpu.stream), "receive fixture ready");
            const Word sources = concurrent ? 2 : 1;
            expected = initial;
            std::fill_n(expected.begin() + 40, columns[1].rows, 0);
            for (Word source = 0; source < sources; ++source) {
                const auto stream = source ? gpu.comm_stream : gpu.stream;
                add_device_mix_packet<<<2, 128, 0, stream>>>(table, order, first, shape, source,
                                                             elements, receive, output);
                for (Word i = 0; i < elements; ++i) {
                    const auto& run = runs[i < 12 ? 0 : 1];
                    const auto& column = columns[run.column];
                    const auto target = plan::gpu_home_sparse_target(
                        column, column.rows * run.columns, i - run.offset);
                    expected[target] += packet[i];
                }
            }
            // Empty packets may contain no tables or buffers.
            add_device_mix_packet<<<1, 128, 0, gpu.stream>>>(nullptr, nullptr, nullptr, nullptr, 0,
                                                             0, nullptr, nullptr);
            cuda_detail::check(cudaGetLastError(), "receive additions");
            cuda_detail::check(cudaStreamSynchronize(gpu.comm_stream), "receive peer complete");
            CHECK(x.read(output, plan::Index(expected.size())) == expected);
        }
    });
}

TEST_CASE("GPU home cache packets use the same precomputed send and receive offsets",
          "[cuda][gpu-homes][routes]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena arena(gpu.stream);
        const std::array<RouteRequest, 4> requests{{{0, 1, 0, 0, 1, 1, 0, 2},
                                                    {0, 2, 0, 2, 1, 1, 0, 3},
                                                    {2, 1, 0, 5, 1, 1, 2, 4},
                                                    {0, 1, 0, 9, 1, 1, 6, 1}}};
        auto* uploaded = arena.get<RouteRequest>(requests.size());
        x.copy(uploaded, requests.data(), requests.size() * sizeof(RouteRequest));
        auto routes = count_device_routes(x, uploaded, requests.size(), 1, 3, arena);
        bind_device_routes(routes, 12, x, arena);
        REQUIRE(routes.modes[0].cap == 0);
        std::array<Regions, 3> regions;
        const std::array<double, 10> source{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        auto* values = arena.get<double>(source.size());
        x.copy(values, source.data(), sizeof(source));
        for (Word rank = 0; rank < 3; ++rank) {
            auto& r = regions[rank];
            r.at[0] = values;
            for (const Word buffer : {Word{1}, Word{20}, Word{21}}) {
                r.at[buffer] = arena.get<double>(12);
                x.zero(r.at[buffer], 12 * sizeof(double));
            }
            const Word sending = routes.row_count(0, rank, true);
            if (sending)
                route_packet<<<unsigned(sending), 128, 0, gpu.stream>>>(routes, r, rank, 0, 0, 0);
        }
        for (Word from = 0; from < 3; ++from)
            for (Word to = 0; to < 3; ++to)
                x.copy(regions[to].at[21] + routes.base(0, from, to, false),
                       regions[from].at[20] + routes.base(0, from, to, true),
                       routes.count(0, from, to, 0) * sizeof(double));
        for (Word rank = 0; rank < 3; ++rank) {
            const Word receiving = routes.row_count(0, rank, false);
            if (receiving)
                route_packet<<<unsigned(receiving), 128, 0, gpu.stream>>>(routes, regions[rank],
                                                                          rank, 0, 0, 1);
        }
        cuda_detail::check(cudaGetLastError(), "cache packet prefix fixture");
        CHECK(x.read(regions[1].at[1], 7) == std::vector<double>{0, 1, 5, 6, 7, 8, 9});
        CHECK(x.read(regions[2].at[1], 3) == std::vector<double>{2, 3, 4});
    });
}

TEST_CASE("GPU mixed frames finish local aggregation before batched node sends",
          "[cuda][gpu-homes][mixes]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena arena(gpu.stream);
        const std::array<Word, 3> nodes{0, 0, 1};
        std::vector<plan::GpuHomeMixColumnView> columns(6);
        std::vector<plan::GpuHomeMixShape> shapes(6);
        std::vector<plan::GpuHomeTransfer> transfers;
        for (Word c = 0; c < 6; ++c) {
            columns[c] = {0, c, 2, 2 * c, 2, 2, 12, 0, 0, Word(transfers.size()), 2};
            shapes[c] = {4 * c, 2, 2};
            transfers.push_back({1 - c % 2, c % 2, 0, 4, 0, 1});
            transfers.push_back({c % 2, 2, 0, 4, 1, 1});
        }
        const std::array<plan::GpuHomeMixFrame, 3> frames{
            {{0, 2, 8, 0}, {2, 4, 8, 8}, {4, 6, 8, 16}}};
        const auto plan = plan::gpu_home_mix_exchange(columns, shapes, frames, transfers, nodes,
                                                      std::vector<Word>(18, 1), 8);
        const auto upload = [&]<class T>(const std::vector<T>& values) {
            auto* ptr = arena.get<T>(values.size());
            x.copy(ptr, values.data(), values.size() * sizeof(T));
            return ptr;
        };
        const auto* dense = upload(plan.columns);
        const auto* runs = upload(plan.runs);
        const auto* first = upload(plan.first);
        std::vector<Word> sequence(plan.runs.size());
        std::iota(sequence.begin(), sequence.end(), Word{0});
        const auto* order = upload(sequence);
        const std::vector<Word> populated(18, 1);
        const std::array<Word, 6> frame_of{0, 0, 1, 1, 2, 2};
        plan::GpuHomeMixPlanView mixes;
        mixes.columns = columns.data();
        mixes.column_count = 6;
        mixes.devices = 3;
        mixes.transfers = transfers.data();
        mixes.transfer_count = Word(transfers.size());
        plan::HostArena host;
        const auto sparse = plan::gpu_home_sparse_mix(plan::HostExecution{}, mixes,
                                                      {frames.data(), frame_of.data(), 3},
                                                      populated.data(), host, host);
        std::array<plan::GpuHomeMixRoutes, 3> copy_plan;
        std::array<DeviceCopyRoutes, 3> copy_routes;
        std::array<Regions, 3> regions;
        for (Word rank = 0; rank < 3; ++rank) {
            copy_plan[rank] = plan::gpu_home_mix_routes(plan, columns, {sparse.runs, sparse.count},
                                                        {sparse.positions + rank * 6, 6},
                                                        sparse.packets, rank, 3);
            copy_routes[rank] = upload_copy_routes(x, copy_plan[rank].copies, arena);
            regions[rank].at[19] = arena.get<double>(8);
        }
        std::array<std::array<double*, 2>, 3> partial{}, receive{};
        std::array<double*, 3> wire{}, home{};
        for (Word rank = 0; rank < 3; ++rank) {
            wire[rank] = arena.get<double>(8);
            home[rank] = arena.get<double>(24);
            std::vector<double> local(24);
            for (Word c = 0; c < 6; ++c)
                for (Word col = 0; col < 2; ++col)
                    for (Word row = 0; row < 2; ++row)
                        local[2 * c + row + 12 * col] = double(100 * rank + 10 * c + row + 2 * col);
            x.copy(home[rank], local.data(), 24 * sizeof(double));
            regions[rank].at[10] = home[rank];
            regions[rank].at[21] = wire[rank];
            for (Word bank = 0; bank < 2; ++bank) {
                partial[rank][bank] = arena.get<double>(8);
                receive[rank][bank] = arena.get<double>(8);
            }
        }
        std::array<cudaEvent_t, 2> ready{}, done{};
        for (Word bank = 0; bank < 2; ++bank) {
            cuda_detail::check(cudaEventCreateWithFlags(&ready[bank], cudaEventDisableTiming),
                               "fixture ready event");
            cuda_detail::check(cudaEventCreateWithFlags(&done[bank], cudaEventDisableTiming),
                               "fixture done event");
        }
        std::vector<std::vector<double>> inputs(9, std::vector<double>(8));
        for (Word f = 0; f < 3; ++f) {
            const Word bank = f % 2;
            if (f >= 2)
                cuda_detail::check(cudaStreamWaitEvent(gpu.stream, done[bank], 0),
                                   "fixture frame reuse");
            for (Word rank = 0; rank < 3; ++rank) {
                auto& values = inputs[f * 3 + rank];
                for (Word c = frames[f].begin; c < frames[f].end; ++c)
                    for (Word col = 0; col < 2; ++col)
                        for (Word row = 0; row < 2; ++row)
                            values[plan.columns[c].offset + row +
                                   col * plan.columns[c].leading_dimension] =
                                double(100 * rank + 10 * c + row + 2 * col);
                x.copy(regions[rank].at[19], values.data(), 8 * sizeof(double));
                x.zero(partial[rank][bank], 8 * sizeof(double));
                regions[rank].at[22] = partial[rank][bank];
                gather_copy_routes(copy_routes[rank], copy_plan[rank].frames[f].formation,
                                   regions[rank], gpu.stream);
            }
            cuda_detail::check(cudaEventRecord(ready[bank], gpu.stream), "fixture frame ready");
            cuda_detail::check(cudaStreamWaitEvent(gpu.comm_stream, ready[bank], 0),
                               "fixture exchange dependency");
            for (Word b = 0; b < plan.frames[f].batches.size(); ++b) {
                const auto batch = plan.frames[f].batches[b];
                for (Word rank = 0; rank < 3; ++rank)
                    gather_copy_routes(copy_routes[rank], copy_plan[rank].frames[f].sends[b],
                                       regions[rank], gpu.comm_stream);
                for (Word p = batch.first; p < batch.end; ++p) {
                    const auto packet = plan.packets[p];
                    cuda_detail::check(cudaMemcpyAsync(receive[packet.target][packet.receive_slot] +
                                                           packet.receive,
                                                       wire[packet.source] + packet.send,
                                                       packet.elements * sizeof(double),
                                                       cudaMemcpyDeviceToDevice, gpu.comm_stream),
                                       "fixture batched peer copy");
                }
                for (Word p = batch.first; p < batch.end; ++p) {
                    const auto packet = plan.packets[p];
                    add_device_mix_packet<<<1, 128, 0, gpu.comm_stream>>>(
                        runs, order, first, dense, p, packet.elements,
                        receive[packet.target][packet.receive_slot] + packet.receive,
                        partial[packet.target][bank]);
                }
            }
            for (Word rank = 0; rank < 3; ++rank)
                gather_copy_routes(copy_routes[rank], copy_plan[rank].frames[f].outputs,
                                   regions[rank], gpu.comm_stream);
            cuda_detail::check(cudaEventRecord(done[bank], gpu.comm_stream), "fixture frame done");
        }
        for (Word bank = 0; bank < 2; ++bank)
            cuda_detail::check(cudaStreamWaitEvent(gpu.stream, done[bank], 0), "fixture join");
        const auto result = x.read(home[2], 24);
        for (Word c = 0; c < 6; ++c)
            for (Word col = 0; col < 2; ++col)
                for (Word row = 0; row < 2; ++row)
                    CHECK(result[2 * c + row + 12 * col] ==
                          double(300 + 3 * (10 * c + row + 2 * col)));
        for (Word bank = 0; bank < 2; ++bank) {
            (void)cudaEventDestroy(ready[bank]);
            (void)cudaEventDestroy(done[bank]);
        }
    });
}

TEST_CASE("GPU boundary assembly skips absent global frames without reindexing slots",
          "[cuda][gpu-homes][step][assembly]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    using namespace gpu_home_step_detail;
    std::vector<std::unique_ptr<gpu_home_step_detail::Context>> contexts(1);
    workers.run(
        [&](Gpu& gpu) { contexts[0] = std::make_unique<gpu_home_step_detail::Context>(gpu, 0); });
    StepAssembly assembly(contexts, workers, node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        assembly.values[0] = std::make_unique<StepArena>(*contexts[0]);
        auto& arena = *assembly.values[0];
        assembly.plans[0].rounds = 5;
        assembly.devices[0] = std::make_unique<StepBond>(*contexts[0], 0, 1, assembly.plans[0]);
        auto& step = *assembly.devices[0];
        step.exchange.rounds = {{.frame = 1, .elements = 1, .first = 0, .count = 1},
                                {.frame = 3, .elements = 1, .first = 1, .count = 1}};
        step.partial[0] = arena.get<double>(1);
        step.partial[1] = arena.get<double>(1);
        step.out = arena.get<double>(2);
        const std::array<double, 2> initial{-7., -7.};
        x.copy(step.partial[0], initial.data(), sizeof(double));
        x.copy(step.out, initial.data(), sizeof(initial));
        std::array<plan::StepOutputRoute, 2> routes;
        for (Word i = 0; i < routes.size(); ++i) {
            routes[i].target = {0, i, 1, 1, 1, false, 1, true, {}};
            routes[i].partial_offset = 0;
            routes[i].active = {0, 1};
        }
        auto* output_routes = arena.get<plan::StepOutputRoute>(2);
        x.copy(output_routes, routes.data(), sizeof(routes));
        step.output_routes = output_routes;
        step.output_count = 2;
        auto* active = arena.get<Word>(1);
        const Word bits = 1;
        x.copy(active, &bits, sizeof(bits));
        step.reductions.active = active;
    });
    const BatchedLayout layout;
    const State source(layout, layout, {}, {});
    assembly.run(source);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        CHECK(x.read(assembly.devices[0]->out, 2) == std::vector<double>{0., 0.});
        CHECK(x.read(assembly.devices[0]->partial[0]) == -7.);
    });
    assembly.retire();
}

TEST_CASE("GPU boundary reductions preserve shared frames across three virtual ranks",
          "[cuda][gpu-homes][step][receive]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena arena(gpu.stream);
        const auto upload = [&]<class T>(const std::vector<T>& values) {
            auto* data = arena.get<T>(plan::Index(values.size()));
            x.copy(data, values.data(), plan::Index(values.size() * sizeof(T)));
            return data;
        };
        constexpr Word ranks = 3, outputs = 7, home_elements = outputs * 12;
        const std::array<Word, ranks> nodes{17, 17, 31};
        const std::vector<Word> active{7, 5, 3, 6, 3, 4, 0};
        std::vector<plan::StepOutputRoute> routes(outputs);
        std::vector<plan::StepCompleteRound> base(outputs);
        std::vector<plan::MemberView> targets(outputs);
        for (Word c = 0; c < outputs; ++c) {
            targets[c] = {c < 5 ? c % ranks : Word{2}, 12 * c, 2, 2, 5, false, 1, true, {}};
            routes[c].target = targets[c];
            routes[c].active = {c, 1};
            base[c] = {targets[c].owner, c % 2, 4, routes[c].active, c, 1};
        }
        plan::HostArena scratch, retained;
        const auto schedule = plan::step_output_schedule(
            plan::HostExecution{}, routes.data(), outputs, ranks, active.data(), active.size(), 4,
            8, base.data(), base.size(), scratch, retained);
        REQUIRE(schedule.frame_count == 3);
        const auto exchange =
            plan::step_reduction_exchange(routes, {schedule.order, schedule.output_count},
                                          {schedule.frames, schedule.frame_count}, active, nodes);
        std::array<plan::StepLocalReduction, ranks> local;
        std::array<std::array<double*, 2>, ranks> partial{}, receive{};
        std::array<double*, ranks> wire{}, home{};
        std::array<const plan::GpuHomeSparseMixRun*, ranks> runs{};
        std::array<const plan::GpuHomeMixColumnView*, ranks> columns{};
        std::array<const plan::StepOutputRoute*, ranks> output_routes{};
        std::array<const Word*, ranks> first{}, order{};
        for (Word rank = 0; rank < ranks; ++rank) {
            local[rank] = plan::step_local_reduction(
                exchange, routes, {schedule.order, schedule.output_count},
                {schedule.round, outputs}, {schedule.offset, outputs},
                {schedule.frames, schedule.frame_count}, rank);
            const auto& plan = local[rank];
            runs[rank] = upload(plan.runs);
            columns[rank] = upload(plan.columns);
            first[rank] = upload(plan.first);
            order[rank] = upload(plan.order);
            output_routes[rank] = upload(plan.outputs);
            wire[rank] = arena.get<double>(plan.send);
            home[rank] = upload(std::vector<double>(home_elements, -7));
            for (Word slot = 0; slot < 2; ++slot) {
                partial[rank][slot] = arena.get<double>(plan.partial[slot]);
                receive[rank][slot] = arena.get<double>(plan.receive[slot]);
            }
        }
        CHECK(local[2].rounds.size() == 2);
        plan::StepOutputSchedule device_schedule;
        device_schedule.round = upload(std::vector<Word>(schedule.round, schedule.round + outputs));
        device_schedule.offset =
            upload(std::vector<Word>(schedule.offset, schedule.offset + outputs));
        plan::StepRuntimeGeometry geometry;
        geometry.groups = upload(std::vector<plan::StepGeometryGroup>{{.rows = 2, .cols = 2}});
        geometry.destination.members = upload(targets);
        std::vector<Word> output_ids(outputs);
        std::iota(output_ids.begin(), output_ids.end(), Word{1});
        geometry.output_by_member = upload(output_ids);
        const auto value = [](Word rank, Word c, Word i) {
            return double(100 * rank + 10 * c + i);
        };
        const auto scatter = [&](Word rank, const std::vector<Word>& members) {
            if (members.empty())
                return;
            std::vector<double> input;
            std::vector<plan::StepConsumerRow> consumers;
            for (const Word c : members) {
                consumers.push_back({c, 0, 0, 0});
                for (Word i = 0; i < 4; ++i)
                    input.push_back(value(rank, c, i));
            }
            plan::StepReuseTables tables;
            tables.rows =
                upload(std::vector<plan::StepReuseRow>{{.consumer_count = Word(members.size())}});
            tables.consumers = upload(consumers);
            const auto* input_values = upload(input);
            const auto* rows = upload(
                std::vector<plan::ReuseScatter>{{0, 0, 0, 4, 2, input_values, Word(input.size())}});
            reuse_scatter<<<1, 128, 0, gpu.stream>>>(rows, 1, 1, geometry, tables, device_schedule,
                                                     home[rank], partial[rank][0],
                                                     partial[rank][1]);
        };
        const auto* bits = upload(active);
        for (Word rank = 0; rank < ranks; ++rank)
            clear_step_outputs<<<unsigned(local[rank].outputs.size()), 256, 0, gpu.stream>>>(
                output_routes[rank], local[rank].outputs.size(), rank, bits, home[rank], true);
        scatter(2, {5});
        std::array<cudaEvent_t, 2> ready{}, done{};
        for (Word slot = 0; slot < 2; ++slot) {
            cuda_detail::check(cudaEventCreateWithFlags(&ready[slot], cudaEventDisableTiming),
                               "boundary ready");
            cuda_detail::check(cudaEventCreateWithFlags(&done[slot], cudaEventDisableTiming),
                               "boundary done");
        }
        for (Word f = 0; f < schedule.frame_count; ++f) {
            const Word slot = f % 2;
            if (f >= 2)
                cuda_detail::check(cudaStreamWaitEvent(gpu.stream, done[slot], 0),
                                   "boundary slot reuse");
            for (Word rank = 0; rank < ranks; ++rank) {
                const auto it = std::find_if(local[rank].rounds.begin(), local[rank].rounds.end(),
                                             [=](const auto& round) { return round.frame == f; });
                if (it == local[rank].rounds.end())
                    continue;
                x.zero(partial[rank][slot], it->elements * sizeof(double));
                std::vector<Word> members;
                const auto frame = schedule.frames[f];
                for (Word c = frame.first; c < frame.first + frame.count; ++c) {
                    const Word id = schedule.order[c];
                    if (routes[id].active.contains(active.data(), rank))
                        members.push_back(id);
                }
                scatter(rank, members);
            }
            cuda_detail::check(cudaEventRecord(ready[slot], gpu.stream), "boundary computed");
            cuda_detail::check(cudaStreamWaitEvent(gpu.comm_stream, ready[slot], 0),
                               "boundary reduce dependency");
            for (const auto batch : exchange.wire.frames[f].batches) {
                for (Word rank = 0; rank < ranks; ++rank) {
                    const auto round =
                        std::find_if(local[rank].rounds.begin(), local[rank].rounds.end(),
                                     [=](const auto& r) { return r.frame == f; });
                    if (round == local[rank].rounds.end())
                        continue;
                    for (const auto& group : round->batches)
                        for (const auto& item : group)
                            if (item.wire.source == rank &&
                                item.wire.level == exchange.wire.packets[batch.first].level)
                                for (const auto copy : item.copies)
                                    cuda_detail::check(
                                        cudaMemcpyAsync(wire[rank] + copy.to,
                                                        partial[rank][slot] + copy.from,
                                                        copy.elements * sizeof(double),
                                                        cudaMemcpyDeviceToDevice, gpu.comm_stream),
                                        "boundary pack");
                }
                for (Word p = batch.first; p < batch.end; ++p) {
                    const auto packet = exchange.wire.packets[p];
                    cuda_detail::check(cudaMemcpyAsync(receive[packet.target][packet.receive_slot] +
                                                           packet.receive,
                                                       wire[packet.source] + packet.send,
                                                       packet.elements * sizeof(double),
                                                       cudaMemcpyDeviceToDevice, gpu.comm_stream),
                                       "boundary virtual transfer");
                    const auto& plan = local[packet.target];
                    const auto& round = *std::find_if(plan.rounds.begin(), plan.rounds.end(),
                                                      [=](const auto& r) { return r.frame == f; });
                    for (const auto& group : round.batches)
                        for (const auto& item : group)
                            if (item.wire.source == packet.source &&
                                item.wire.target == packet.target &&
                                item.wire.level == packet.level)
                                add_device_mix_packet<<<1, 128, 0, gpu.comm_stream>>>(
                                    runs[packet.target], order[packet.target], first[packet.target],
                                    columns[packet.target], item.add, packet.elements,
                                    receive[packet.target][packet.receive_slot] + packet.receive,
                                    partial[packet.target][slot]);
                }
            }
            for (Word rank = 0; rank < ranks; ++rank)
                for (const auto& round : local[rank].rounds)
                    if (round.frame == f && round.count)
                        finish_step_outputs<<<unsigned(round.count), 256, 0, gpu.comm_stream>>>(
                            output_routes[rank], round.first, partial[rank][slot], home[rank]);
            cuda_detail::check(cudaEventRecord(done[slot], gpu.comm_stream), "boundary reduced");
        }
        for (Word slot = 0; slot < 2; ++slot)
            cuda_detail::check(cudaStreamWaitEvent(gpu.stream, done[slot], 0),
                               "boundary drain dependency");
        for (Word rank = 0; rank < ranks; ++rank) {
            clear_step_outputs<<<unsigned(local[rank].outputs.size()), 256, 0, gpu.stream>>>(
                output_routes[rank], local[rank].outputs.size(), rank, bits, home[rank], false);
            const auto result = x.read(home[rank], home_elements);
            auto expected = std::vector<double>(home_elements, -7);
            for (Word c = 0; c < outputs; ++c)
                if (targets[c].owner == rank)
                    for (Word i = 0; i < 4; ++i) {
                        double sum = 0;
                        for (Word contributor = 0; contributor < ranks; ++contributor)
                            if (routes[c].active.contains(active.data(), contributor))
                                sum += value(contributor, c, i);
                        expected[targets[c].offset + i % 2 + (i / 2) * 5] = sum;
                    }
            CHECK(result == expected);
        }
        cuda_detail::check(cudaGetLastError(), "boundary virtual reduction");
        for (Word slot = 0; slot < 2; ++slot) {
            (void)cudaEventDestroy(ready[slot]);
            (void)cudaEventDestroy(done[slot]);
        }
    });
}

TEST_CASE("GPU matrix gather batches preserve strides regions and tile boundaries",
          "[cuda][gpu-homes][routes]") {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        SKIP("no CUDA device");
    Node node({0}, nullptr);
    Workers workers(node);
    workers.run([&](Gpu& gpu) {
        const plan::DeviceExecution x{gpu.stream};
        Arena arena(gpu.stream);
        plan::GpuHomeCopyRoutes routes;
        const std::array<plan::GpuHomeMatrixRoute, 1> first{{{0, 1, {3, 7, 2, 3, 5, 6}}}};
        const auto a = routes.append(first);
        const std::array<plan::GpuHomeMatrixRoute, 3> copies{
            {{0, 1, {101, 101, 5003, 3, 5010, 5020}},
             {2, 3, {17, 19, 3, 17, 7, 8}},
             {0, 1, {0, 0, 0, 0, 0, 0}}}};
        const auto b = routes.append(copies);
        const auto empty = routes.append({});
        CHECK(a.count == 1);
        CHECK(b.first == 1);
        CHECK(b.count == 2);
        CHECK(b.tiles == 5);
        Regions regions;
        std::array<std::vector<double>, 4> expected;
        for (Word region = 0; region < 4; ++region) {
            expected[region].resize(16000, -7);
            if (region % 2 == 0)
                for (Word i = 0; i < expected[region].size(); ++i)
                    expected[region][i] = double(region * 100000 + i);
            regions.at[region] = arena.get<double>(16000);
            x.copy(regions.at[region], expected[region].data(), 16000 * sizeof(double));
        }
        const auto device = upload_copy_routes(x, routes, arena);
        gather_copy_routes(device, a, regions, gpu.stream);
        gather_copy_routes(device, b, regions, gpu.stream);
        gather_copy_routes(device, empty, regions, gpu.stream);
        for (const auto r : routes.rows)
            for (Word col = 0; col < r.copy.cols; ++col)
                for (Word row = 0; row < r.copy.rows; ++row)
                    expected[r.to_region][r.copy.to + row + col * r.copy.to_stride] =
                        expected[r.from_region][r.copy.from + row + col * r.copy.from_stride];
        CHECK(x.read(regions.at[1], 16000) == expected[1]);
        CHECK(x.read(regions.at[3], 16000) == expected[3]);
    });
}

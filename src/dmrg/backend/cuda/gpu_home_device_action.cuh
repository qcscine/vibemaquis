#pragma once
#include "dmrg/backend/cuda/gpu_bonds.hpp"
#include "dmrg/backend/cuda/gpu_home_device_routes.cuh"
#include "dmrg/backend/cuda/gpu_home_receive.cuh"
#include "dmrg/plan/gpu_home_action_input.hpp"
#include "dmrg/plan/gpu_home_mix_deep.hpp"
#include "dmrg/plan/gpu_home_mix_routes.hpp"
#include "dmrg/plan/gpu_home_mix_scratch.hpp"
#include <climits>
#include <nvtx3/nvtx3.hpp>

namespace vibemaquis::gpu_run::gpu_home_action_detail {
struct DeepPass {
    Word pack = 0, elements = 0, submissions = 0;
    plan::Calls calls;
};
struct FrameCalls {
    std::vector<DeepPass> passes;
    double flops = 0;
};
struct DeviceSource {
    Arena arena;
    Regions regions;
    plan::GpuHomeActionInput input;
    plan::GpuHomeActionScheduleView schedule;
    plan::GpuHomeDiagonalPlan diagonal_plan;
    plan::Calls diagonal;
    plan::GpuHomeMixBatchView mix;
    plan::GpuHomeMixFrames geometry;
    const plan::GpuHomeDeepSource* deep_sources = nullptr;
    const plan::GpuHomeDeepGroup* deep_groups = nullptr;
    const plan::GpuHomeDeepPack* packs = nullptr;
    const plan::GpuHomeDeepPass* pack_passes = nullptr;
    plan::GpuHomeSparseMix sparse;
    std::array<cudaEvent_t, 4> pipeline_events{};
    std::array<double*, 2> frame_values{}, receives{};
    plan::GpuHomeMixExchange exchange;
    std::vector<plan::GpuHomeMixRouteFrame> copy_frames;
    DeviceCopyRoutes copy_routes;
    const plan::GpuHomeSparseMixRun* exchange_runs = nullptr;
    const plan::GpuHomeMixColumnView* exchange_columns = nullptr;
    const Word *exchange_order = nullptr, *exchange_first = nullptr;
    Word pack_bytes = 0;
    std::vector<plan::GpuHomeMixFrame> host_frames;
    std::vector<FrameCalls> frames;
    RouteRequest* cache_requests = nullptr;
    RouteRequest *cache_send = nullptr, *cache_all = nullptr;
    Word cache_count = 0, staging = 1;
    const Word* active = nullptr;
    Word* all_active = nullptr;
    DeviceRoutes caches;
    explicit DeviceSource(cudaStream_t stream) : arena(stream) {}
    ~DeviceSource() {
        for (auto event : pipeline_events)
            if (event)
                (void)cudaEventDestroy(event);
    }
};
inline plan::ActionArenas action_arenas(const ActionBond& state) {
    return {state.input,
            state.output,
            plan::gpu_home_program_address(2),
            plan::gpu_home_program_address(3),
            state.partial,
            state.stage,
            state.weights,
            plan::gpu_home_program_address(7)};
}
template <class Context>
void prepare_source(ActionBond& state, std::span<const Word> words, plan::GpuHomeLayoutView left,
                    plan::GpuHomeLayoutView right, Context& context) {
    using namespace plan;
    const GpuHomeProgramView program(gpu_home_word_section(words, gpu_home_input_section));
    const auto header = program.table(0);
    if (header.size() != 5 || header[0] != left.devices || header[0] != right.devices)
        throw std::invalid_argument("bound home action topology differs");
    const nvtx3::scoped_range resolve_range{"gpu_home_action_resolve", nvtx3::payload{header[1]}};
    state.clock.mark(context.stream, PhaseClock::plan);
    state.source = std::make_shared<DeviceSource>(context.stream);
    auto& source = *state.source;
    const DeviceExecution x{context.stream};
    source.input =
        gpu_home_action_input(x, words, left, right, context.gpu->physical_nodes, source.arena);
    state.planning.action_bytes = source.arena.bytes;
    const auto mix_sizes = x.read(source.input.mixes.elements, Index(header[0]));
    state.extent = ((header[1] + header[0] - 1) / header[0]) * header[0];
    state.zero_elements = header[3];
    state.mix_elements = mix_sizes[std::size_t(context.rank)];
    state.input = state.arena.template get<double>(Index(state.extent));
    state.output = state.arena.template get<double>(Index(state.extent));
    state.mix = state.arena.template get<double>(Index(state.mix_elements));
    state.zero = state.arena.template get<double>(Index(state.zero_elements));
    x.zero(state.zero, Index(state.zero_elements * sizeof(double)));
    const auto& original = source.input.action;
    {
        Arena calls(context.stream);
        const auto parts = source.input.parts;
        const auto native =
            native_action(x, original, parts, source.input.layouts[0], source.input.layouts[1],
                          Word(context.rank), source.input.mixes.reader_columns, calls);
        state.share = action_share(x, native.action, native.parts, Word(context.rank), header[2],
                                   false, calls, true);
        state.partial = state.arena.template get<double>(Index(state.share.partial_elements));
        state.stage = state.arena.template get<double>(Index(state.share.stage_elements));
        state.weights = state.arena.template get<double>(state.share.weights_count);
        x.copy(state.weights, state.share.weights,
               state.share.weights_count * Index(sizeof(double)));
        state.clock.mark(context.stream, PhaseClock::tables);
        const auto at = action_arenas(state);
        const auto emitted = gpu_home_action_calls(x, native, state.share, at, calls);
        source.schedule = gpu_home_action_schedule(
            x, native, emitted, at, Word(context.rank), calls,
            {original, source.input.mixes, source.input.layouts[0], source.input.layouts[1]});
        const auto& schedule = source.schedule;
        state.cached_single_elements = schedule.cached_single_elements;
        state.cached_scalar_elements = schedule.cached_scalar_elements;
        state.cached_singles =
            state.arena.template get<double>(Index(state.cached_single_elements));
        state.cache = state.arena.template get<double>(Index(state.cached_scalar_elements));
        GpuHomeCallBinding places;
        places.a = schedule.placements_a;
        places.b = schedule.placements_b;
        places.storage[0] = state.storage[0];
        places.storage[1] = state.storage[1];
        places.mix = state.mix;
        places.cached_singles = state.cached_singles;
        places.cached_scalars = state.cache;
        places.zero = state.zero;
        places.rank = Word(context.rank);
        places.vector_elements = state.extent;
        places.mix_elements = state.mix_elements;
        places.single_elements = state.cached_single_elements;
        places.scalar_elements = state.cached_scalar_elements;
        places.zero_elements = state.zero_elements;
        places.mixed_columns = source.input.mixes.mixed_columns;
        auto bound = gpu_home_bind_calls(x, native, state.share, at, emitted, places, calls);
        source.diagonal_plan =
            gpu_home_diagonal_plan(x, native, state.share, at, places, schedule.remotes,
                                   schedule.remote_count, source.arena);
        auto& regions = source.regions.at;
        regions[0] = state.input;
        regions[1] = state.output;
        regions[4] = state.partial;
        regions[5] = state.stage;
        regions[6] = state.weights;
        regions[8] = state.storage[0];
        regions[9] = state.storage[1];
        regions[10] = state.mix;
        regions[11] = state.cached_singles;
        regions[12] = state.cache;
        regions[13] = state.zero;
        regions[14] = source.diagonal_plan.scalar_diagonals;
        regions[15] = source.arena.template get<double>(Index(state.share.diagonal_scratch[0]));
        regions[16] = source.arena.template get<double>(Index(state.share.diagonal_scratch[1]));
        source.diagonal =
            diagonal_calls(x, state.share, regions[15], regions[16], state.output, source.arena);
        const Index entries = bound.first.empty() ? 0 : bound.first.back() + bound.count.back();
        const auto persist = [&](auto* pointers) {
            using T = std::remove_pointer_t<decltype(pointers)>;
            auto* out = state.arena.template get<T>(entries);
            x.copy(out, pointers, entries * Index(sizeof(T)));
            return out;
        };
        bound.a = persist(bound.a);
        bound.b = persist(bound.b);
        bound.c = persist(bound.c);
        state.calls = std::move(bound);
        for (std::size_t i = 0; i < state.calls.keys.size(); ++i) {
            const auto* k = state.calls.keys[i].w;
            state.flops.at(k[1]) +=
                2.0 * double(k[4]) * double(k[5]) * double(k[6]) * double(state.calls.count[i]);
        }
        auto* remotes =
            source.arena.template get<GpuHomeActionRemote>(Index(schedule.remote_count));
        x.copy(remotes, schedule.remotes,
               Index(schedule.remote_count * sizeof(GpuHomeActionRemote)));
        source.schedule.remotes = remotes;
        source.schedule.placements_a = source.schedule.placements_b = nullptr;
        state.planning.call_scope_bytes = calls.bytes;
        state.planning.pointer_entries = std::size_t(entries);
    } // Calls are stream-retired before mix scratch can reuse their storage.
    nvtx3::mark("gpu_home_call_scope_bytes",
                nvtx3::payload{std::uint64_t(state.planning.call_scope_bytes)});
    const auto& schedule = source.schedule;
    const auto* remotes = schedule.remotes;
    if (source.input.mixes.column_count) {
        {
            Arena mix_scratch(context.stream);
            const auto whole = gpu_home_mix_batch(
                x, original, source.input.mixes, source.input.layouts[0], source.input.layouts[1],
                0, Word(context.rank), mix_scratch, gpu_home_none, remotes, schedule.remote_count);
            const auto before = source.arena.bytes;
            source.mix = retain_gpu_home_mix_work(x, whole, source.arena);
            state.planning.mix_work_bytes = source.arena.bytes - before;
            state.planning.mix_work_prepare_bytes =
                mix_scratch.bytes + state.planning.mix_work_bytes;
            nvtx3::mark("gpu_home_mix_scratch_bytes",
                        nvtx3::payload{std::uint64_t(mix_scratch.bytes)});
            nvtx3::mark("gpu_home_mix_retained_bytes",
                        nvtx3::payload{std::uint64_t(state.planning.mix_work_bytes)});
        }
        source.active =
            gpu_home_mix_active(x, source.mix, source.input.mixes.column_count, source.arena);
    }
    source.cache_count = schedule.remote_count + source.diagonal_plan.read_count;
    source.cache_requests = source.arena.template get<RouteRequest>(Index(source.cache_count));
    const auto diagonal = source.diagonal_plan;
    auto* requests = source.cache_requests;
    const Word rank = Word(context.rank), remote_count = schedule.remote_count;
    each(x, Index(source.cache_count), [=] VM_PLAN_FN(Index i) {
        if (Word(i) < remote_count) {
            const auto r = remotes[i];
            const bool single = gpu_home_single_family(Word(r.family));
            requests[i] = {r.owner,  rank,       8 + r.side,
                           r.offset, 1,          single ? Word{11} : Word{12},
                           r.cache,  r.elements, single ? Word{0} : Word{1}};
        } else {
            const auto r = diagonal.reads[Word(i) - remote_count];
            requests[i] = {r.owner, rank, 8 + r.side, r.offset, r.stride, 14, r.cache, r.count, 2};
        }
    });
    state.planning.retained_bytes = source.arena.bytes;
}

template <class Context>
void capture_device_calls(ActionBond& state, Context& context) {
    const nvtx3::scoped_range phase{"gpu_home_action_capture"};
    state.clock.mark(context.stream, PhaseClock::capture);
    const auto snapshot = [&](std::size_t device_at, std::size_t pool_at) {
        std::size_t free = 0, total = 0;
        cudaMemPool_t pool = nullptr;
        cuda_detail::check(cudaMemGetInfo(&free, &total), "action capture device residency");
        state.capture_resources[device_at] = Word(total - free);
        int device = 0;
        cuda_detail::check(cudaGetDevice(&device), "action capture device");
        cuda_detail::check(cudaDeviceGetDefaultMemPool(&pool, device), "action capture pool");
        cuda_detail::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent,
                                                   &state.capture_resources[pool_at]),
                           "action capture reserve");
    };
    snapshot(0, 2);
    state.graphs.capture(state.share, state.calls, *context.lanes, true);
    snapshot(1, 3);
    snapshot(4, 5);
    state.clock.mark(context.stream, PhaseClock::mix_groups);
}

static __global__ void pack_device_mix_sources(const plan::GpuHomeDeepSource* sources,
                                               const plan::GpuHomeDeepGroup* groups,
                                               const plan::GpuHomeDeepPack* packs,
                                               const plan::GpuHomeDeepPass* passes, Word pass,
                                               Regions regions) {
    const auto batch = passes[pass];
    double* bases[]{regions.at[8], regions.at[9], regions.at[11], regions.at[12]};
    for (Word i = blockIdx.x * blockDim.x + threadIdx.x; i < batch.elements;
         i += Word(gridDim.x) * blockDim.x) {
        Word lo = batch.first, hi = batch.end;
        while (lo + 1 < hi) {
            const Word mid = lo + (hi - lo) / 2;
            if (packs[mid].offset <= i)
                lo = mid;
            else
                hi = mid;
        }
        const auto p = packs[lo];
        const auto g = groups[p.group];
        const Word local = i - p.offset;
        regions.at[20][i] =
            sources[g.source + local / p.rows].value(bases, p.first + local % p.rows);
    }
}

static __global__ void gather_device_gpu_home_diagonal(const plan::GpuHomeDiagonalTerm* terms,
                                                       Word count, double* a, double* b) {
    const Word i = blockIdx.x;
    if (i >= count)
        return;
    const auto d = terms[i];
    for (Word row = threadIdx.x; row < d.rows; row += blockDim.x)
        a[d.a + d.k + d.depth * row] = d.alpha * d.left[row * d.left_stride];
    for (Word col = threadIdx.x; col < d.cols; col += blockDim.x)
        b[d.b + col + d.cols * d.k] = d.right[col * d.right_stride];
}

template <class Runtime>
void prepare_device_routes(Runtime& runtime,
                           const std::vector<std::unique_ptr<ActionBond>>& states) {
    using namespace plan;
    Word maximum = 0, columns = 0, pack_capacity = 0;
    std::vector<const Word*> cache_from(runtime.ranks), active_from(runtime.ranks);
    std::vector<Word*> cache_to(runtime.ranks), active_to(runtime.ranks);
    runtime.run([&](Context& c) {
        auto& source = *states[c.rank]->source;
        const DeviceExecution x{c.stream};
        const Word column_count = source.input.mixes.column_count;
        const auto sizes = runtime.node.gather(
            c.gpu->local, {source.cache_count, column_count,
                           plan::gpu_home_mix_capacity(source.mix, mix_frame_bytes)});
        Word cache_count = 0, capacity = 0;
        for (const auto& size : sizes) {
            if (size[1] != column_count)
                throw std::logic_error("home devices resolved different mixed column keys");
            cache_count = std::max(cache_count, size[0]);
            capacity = std::max(capacity, size[2]);
        }
        if (c.gpu->local == 0) {
            maximum = cache_count;
            columns = column_count;
            pack_capacity = capacity;
        }
        source.cache_send = source.arena.template get<RouteRequest>(Index(cache_count));
        source.cache_all =
            source.arena.template get<RouteRequest>(Index(cache_count * runtime.ranks));
        x.zero(source.cache_send, Index(cache_count * sizeof(RouteRequest)));
        x.copy(source.cache_send, source.cache_requests,
               Index(source.cache_count * sizeof(RouteRequest)));
        source.all_active = source.arena.template get<Word>(Index(column_count * runtime.ranks));
        cache_from[c.rank] = reinterpret_cast<const Word*>(source.cache_send);
        cache_to[c.rank] = reinterpret_cast<Word*>(source.cache_all);
        active_from[c.rank] = source.active;
        active_to[c.rank] = source.all_active;
    });
    runtime.allgather(cache_from, cache_to, maximum * sizeof(RouteRequest) / sizeof(Word));
    runtime.allgather(active_from, active_to, columns);
    runtime.run([&](Context& c) {
        auto& source = *states[c.rank]->source;
        const DeviceExecution x{c.stream};
        source.caches = count_device_routes(x, source.cache_all, maximum * runtime.ranks, 3,
                                            runtime.ranks, source.arena);
        if (source.input.mixes.column_count) {
            source.geometry = gpu_home_mix_frames(x, source.mix, pack_capacity, source.arena);
            source.host_frames = x.read(source.geometry.rows, Index(source.geometry.count));
        }
        std::vector<Word> geometry;
        for (const auto& frame : source.host_frames)
            geometry.insert(geometry.end(), {frame.begin, frame.end, frame.elements, frame.base});
        for (const auto& other : runtime.node.gather(c.gpu->local, geometry))
            if (other != geometry)
                throw std::logic_error("home devices resolved different mixed frame geometry");
        {
            Arena scratch(c.stream);
            source.sparse = gpu_home_sparse_mix(x, source.input.mixes, source.geometry,
                                                source.all_active, scratch, source.arena);
        }
        const Word ranks = runtime.ranks;
        source.staging = std::max<Word>(
            std::max<Word>(1, ranks - 1),
            std::min<Word>(mix_frame_bytes / sizeof(double), source.caches.largest_packet()));
        for (const auto& frame : source.host_frames)
            source.staging = std::max(source.staging, frame.elements);
        source.staging = std::max(source.staging, pack_capacity);
        // Gathered routes, agreed pack capacity and checked frames define one staging size.
        bind_device_routes(source.caches, source.staging, x, source.arena);
        auto& state = *states[c.rank];
        const auto placement = gpu_home_mix_scratch(
            state.share.stage_elements, state.share.partial_elements, source.staging, 7);
        double* pools[] = {state.stage, state.partial,
                           source.arena.template get<double>(Index(placement.allocated))};
        constexpr unsigned regions[] = {19, 20, 21};
        for (unsigned i = 0; i < 3; ++i) {
            const auto at = placement.buffers[i];
            source.regions.at[regions[i]] = pools[at.region] + at.offset;
        }
        for (unsigned i = 0; i < 2; ++i) {
            const auto frame = placement.buffers[3 + i], receive = placement.buffers[5 + i];
            source.frame_values[i] = pools[frame.region] + frame.offset;
            source.receives[i] = pools[receive.region] + receive.offset;
        }
        state.planning.mix_scratch_bytes = placement.allocated * sizeof(double);
        plan::Calls calls;
        std::vector<GpuHomeDeepPass> host_passes;
        {
            Arena scratch(c.stream);
            const auto deep = gpu_home_deep_mix_calls(
                x, source.mix, source.input.mixes, source.geometry, source.sparse, Word(c.rank),
                source.regions.at[20], source.regions.at[19], state.mix, pack_capacity, scratch,
                source.arena);
            calls = deep.calls;
            source.deep_sources = deep.sources;
            source.deep_groups = deep.groups;
            source.packs = deep.packs;
            source.pack_passes = deep.passes;
            source.pack_bytes = deep.pack_bytes;
            host_passes = deep.host_passes;
        }
        source.frames.resize(std::size_t(source.geometry.count));
        if (!source.frames.empty())
            for (auto& event : source.pipeline_events)
                cuda_detail::check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                                   "create sparse receive pipeline event");
        for (std::size_t i = 0; i < calls.keys.size(); ++i) {
            const auto* key = calls.keys[i].w;
            auto& frame = source.frames.at(key[1] / 2);
            if (frame.passes.empty() || frame.passes.back().pack != key[0]) {
                frame.passes.emplace_back();
                auto& pass = frame.passes.back();
                pass.pack = key[0];
                pass.elements = host_passes.at(key[0]).elements;
                pass.calls.a = calls.a;
                pass.calls.b = calls.b;
                pass.calls.c = calls.c;
            }
            auto& pass = frame.passes.back();
            pass.calls.keys.push_back(calls.keys[i]);
            pass.calls.first.push_back(calls.first[i]);
            pass.calls.count.push_back(calls.count[i]);
            pass.submissions += Word((calls.count[i] + 65534) / 65535);
            frame.flops +=
                2.0 * double(key[4]) * double(key[5]) * double(key[6]) * double(calls.count[i]);
            ++c.gpu->matrix_counts[3];
        }
        const auto columns =
            x.read(source.input.mixes.columns, Index(source.input.mixes.column_count));
        const auto shapes = x.read(source.mix.shapes, Index(source.input.mixes.column_count));
        const auto transfers =
            x.read(source.input.mixes.transfers, Index(source.input.mixes.transfer_count));
        source.exchange = gpu_home_mix_exchange(
            columns, shapes, source.host_frames, transfers, c.gpu->physical_nodes,
            x.read(source.all_active, Index(source.input.mixes.column_count * ranks)),
            source.staging);
        const auto upload = [&]<class T>(const std::vector<T>& host) {
            auto* out = source.arena.template get<T>(Index(host.size()));
            x.copy(out, host.data(), Index(host.size() * sizeof(T)));
            return out;
        };
        source.exchange_columns = upload(source.exchange.columns);
        source.exchange_runs = upload(source.exchange.runs);
        source.exchange_first = upload(source.exchange.first);
        auto* order = source.arena.template get<Word>(Index(source.exchange.runs.size()));
        thrust::sequence(x.policy(), order, order + source.exchange.runs.size());
        source.exchange_order = order;
        const Word n = source.input.mixes.column_count;
        const auto positions =
            x.read(n ? source.sparse.positions + Word(c.rank) * n : nullptr, Index(n));
        const auto runs = x.read(source.sparse.runs, Index(source.sparse.count));
        auto copies = gpu_home_mix_routes(source.exchange, columns, runs, positions,
                                          source.sparse.packets, Word(c.rank), ranks);
        source.copy_routes = upload_copy_routes(x, copies.copies, source.arena);
        source.copy_frames = std::move(copies.frames);
        state.planning.retained_bytes = source.arena.bytes;
    });
}
template <class Runtime>
void execute_routes(Runtime& runtime, const std::vector<std::unique_ptr<ActionBond>>& states,
                    Word kind, Word batch) {
    runtime.run([&](Context& c) {
        auto& source = *states[c.rank]->source;
        auto& plan = source.caches;
        states[c.rank]->clock.mark(c.stream, runtime.phase);
        const Word sending = plan.row_count(kind, Word(c.rank), true);
        if (!sending)
            return;

        const unsigned blocks = unsigned(std::min<Word>(65535, sending));
        route_packet<<<blocks, 128, 0, c.stream>>>(static_cast<DeviceRoutesView>(plan),
                                                   source.regions, Word(c.rank), kind, batch, 0);
        cuda_detail::check(cudaGetLastError(), "pack home cache routes");
    });
    std::vector<typename Runtime::Copy> peers;
    for (Word from = 0; from < runtime.ranks; ++from) {
        const Word begin = states[from] ? 0 : Word(runtime.node.first);
        const Word end = states[from] ? runtime.ranks : Word(runtime.node.first + runtime.node.G);
        for (Word to = begin; to < end; ++to) {
            const auto* sender = states[from] ? states[from]->source.get() : nullptr;
            const auto* receiver = states[to] ? states[to]->source.get() : nullptr;
            const auto& routes = (sender ? sender : receiver)->caches;
            const Word n = routes.count(kind, from, to, batch);
            if (n)
                peers.push_back(
                    {from, to, n,
                     sender ? sender->regions.at[20] + sender->caches.base(kind, from, to, true)
                            : nullptr,
                     receiver
                         ? receiver->regions.at[21] + receiver->caches.base(kind, from, to, false)
                         : nullptr});
        }
    }
    runtime.copy(peers, runtime.compute_streams);
    runtime.run([&](Context& c) {
        auto& source = *states[c.rank]->source;
        auto& plan = source.caches;
        states[c.rank]->clock.mark(c.stream, runtime.phase);
        const Word receiving = plan.row_count(kind, Word(c.rank), false);
        if (!receiving)
            return;

        const unsigned blocks = unsigned(std::min<Word>(65535, receiving));
        route_packet<<<blocks, 128, 0, c.stream>>>(static_cast<DeviceRoutesView>(plan),
                                                   source.regions, Word(c.rank), kind, batch, 2);
        cuda_detail::check(cudaGetLastError(), "scatter home cache routes");
    });
}
template <class Runtime>
void populate_device_caches(Runtime& runtime,
                            const std::vector<std::unique_ptr<ActionBond>>& states) {
    constexpr TransferClass kinds[] = {TransferClass::action_single_cache,
                                       TransferClass::action_scalar_cache,
                                       TransferClass::action_diagonal};
    runtime.phase = PhaseClock::place;
    for (Word kind = 0; kind < 3; ++kind) {
        runtime.kind = kinds[kind];
        const Word batches = states[runtime.node.first]->source->caches.modes[kind].batches;
        for (Word batch = 0; batch < batches; ++batch)
            execute_routes(runtime, states, kind, batch);
    }
}
template <class Runtime>
void form_device_mixes(Runtime& runtime, const std::vector<std::unique_ptr<ActionBond>>& states) {
    runtime.kind = TransferClass::action_mix;
    runtime.phase = PhaseClock::mix_reduce;
    const auto& plan = states[runtime.node.first]->source->exchange;
    runtime.run([&](Context& c) { c.gpu->matrix_counts[2] += states[c.rank]->source->pack_bytes; });
    for (Word f = 0; f < plan.frames.size(); ++f) {
        const Word bank = f % 2;
        runtime.run([&](Context& c) {
            auto& state = *states[c.rank];
            auto& source = *state.source;
            state.clock.mark(c.stream, PhaseClock::mix_compute);
            if (f >= 2)
                cuda_detail::check(
                    cudaStreamWaitEvent(c.stream, source.pipeline_events[2 + bank], 0),
                    "reuse exchanged mixed frame");
            cuda_detail::check(cudaMemsetAsync(source.frame_values[bank], 0,
                                               source.host_frames[f].elements * sizeof(double),
                                               c.stream),
                               "clear mixed frame partials");
            for (const auto& pass : source.frames[f].passes) {
                pack_device_mix_sources<<<
                    unsigned(std::max<Word>(1, std::min<Word>(65535, (pass.elements + 127) / 128))),
                    128, 0, c.stream>>>(source.deep_sources, source.deep_groups, source.packs,
                                        source.pack_passes, pass.pack, source.regions);
                cuda_detail::check(cudaGetLastError(), "pack deep canonical sources");
                ++c.gpu->matrix_counts[1];
                plan_gpu::fan_out(pass.calls, *c.lanes, pass.pack, 2 * f);
                c.gpu->matrix_counts[0] += pass.submissions;
            }
            c.gpu->flops[PhaseClock::mix_compute] += source.frames[f].flops;
            auto regions = source.regions;
            regions.at[22] = source.frame_values[bank];
            gather_copy_routes(source.copy_routes, source.copy_frames[f].formation, regions,
                               c.stream);
            cuda_detail::check(cudaEventRecord(source.pipeline_events[bank], c.stream),
                               "mixed frame formed");
        });
        runtime.run([&](Context& c) {
            auto& state = *states[c.rank];
            const auto stream = runtime.exchange_streams[c.gpu->local];
            state.exchange_clock.mark(stream, PhaseClock::mix_reduce);
            cuda_detail::check(cudaStreamWaitEvent(stream, state.source->pipeline_events[bank], 0),
                               "exchange waits for mixed frame");
        });
        for (Word b = 0; b < plan.frames[f].batches.size(); ++b) {
            const auto batch = plan.frames[f].batches[b];
            // This stream completes level-0 adds before packing any level-1 aggregate.
            runtime.run([&](Context& c) {
                auto& source = *states[c.rank]->source;
                const auto stream = runtime.exchange_streams[c.gpu->local];
                auto regions = source.regions;
                regions.at[22] = source.frame_values[bank];
                gather_copy_routes(source.copy_routes, source.copy_frames[f].sends[b], regions,
                                   stream);
            });
            std::vector<typename Runtime::Copy> peers;
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = plan.packets[p];
                if (!states[packet.source] && !states[packet.target])
                    continue;
                peers.push_back(
                    {packet.source, packet.target, packet.elements,
                     states[packet.source]
                         ? states[packet.source]->source->regions.at[21] + packet.send
                         : nullptr,
                     states[packet.target]
                         ? states[packet.target]->source->receives[packet.receive_slot] +
                               packet.receive
                         : nullptr});
            }
            runtime.copy(peers, runtime.exchange_streams);
            runtime.run([&](Context& c) {
                auto& state = *states[c.rank];
                auto& source = *state.source;
                const auto stream = runtime.exchange_streams[c.gpu->local];
                // A single stream and ascending source order make every sum deterministic.
                for (Word p = batch.first; p < batch.end; ++p) {
                    const auto packet = plan.packets[p];
                    if (packet.target != Word(c.rank))
                        continue;
                    add_device_mix_packet<<<unsigned(std::min<Word>(65535,
                                                                    (packet.elements + 127) / 128)),
                                            128, 0, stream>>>(
                        source.exchange_runs, source.exchange_order, source.exchange_first,
                        source.exchange_columns, p, packet.elements,
                        source.receives[packet.receive_slot] + packet.receive,
                        source.frame_values[bank]);
                    cuda_detail::check(cudaGetLastError(), "add node-first mixed packet");
                    c.gpu->flops[PhaseClock::mix_reduce] += double(packet.elements);
                }
            });
        }
        runtime.run([&](Context& c) {
            auto& state = *states[c.rank];
            auto& source = *state.source;
            const auto stream = runtime.exchange_streams[c.gpu->local];
            auto regions = source.regions;
            regions.at[22] = source.frame_values[bank];
            gather_copy_routes(source.copy_routes, source.copy_frames[f].outputs, regions, stream);
            cuda_detail::check(cudaEventRecord(source.pipeline_events[2 + bank], stream),
                               "mixed frame exchanged");
            state.exchange_clock.mark(stream, PhaseClock::wait);
        });
    }
    runtime.run([&](Context& c) {
        auto& state = *states[c.rank];
        state.clock.mark(c.stream, PhaseClock::mix_reduce);
        for (Word bank = 0; bank < std::min<Word>(2, plan.frames.size()); ++bank)
            cuda_detail::check(
                cudaStreamWaitEvent(c.stream, state.source->pipeline_events[2 + bank], 0),
                "prepared mixes wait for frame exchange");
    });
}
template <class Runtime>
void prepare_device_diagonal(Runtime& runtime,
                             const std::vector<std::unique_ptr<ActionBond>>& states) {
    runtime.run([&](Context& c) {
        auto& state = *states[c.rank];
        auto& source = *state.source;
        const auto& terms = source.diagonal_plan;
        const plan::DeviceExecution x{c.stream};
        state.clock.mark(c.stream, PhaseClock::diagonal);

        x.zero(state.output, Index(state.extent * sizeof(double)));
        if (terms.term_count) {
            gather_device_gpu_home_diagonal<<<unsigned(terms.term_count), 128, 0, c.stream>>>(
                terms.terms, terms.term_count, source.regions.at[15], source.regions.at[16]);
            cuda_detail::check(cudaGetLastError(), "gather home diagonal");
        }
        plan_gpu::fan_out(source.diagonal, *c.lanes, 0, 0);
        double flops = double(state.share.diagonal_scratch[0]);
        for (std::size_t i = 0; i < source.diagonal.keys.size(); ++i) {
            const auto* k = source.diagonal.keys[i].w;
            flops +=
                2.0 * double(k[4]) * double(k[5]) * double(k[6]) * double(source.diagonal.count[i]);
        }
        c.gpu->flops[PhaseClock::diagonal] += flops;
    });
}
} // namespace vibemaquis::gpu_run::gpu_home_action_detail

#pragma once
#include "dmrg/backend/cuda/gpu_home_receive.cuh"
#include "dmrg/backend/cuda/gpu_home_step_execution.cuh"
#include "dmrg/backend/cuda/planned_run.cuh"
#include "dmrg/backend/cuda/step_reuse_glue.cuh"
#include "dmrg/plan/step_reduce_exchange.hpp"
#include <optional>
namespace vibemaquis::gpu_run {
// Copy only this reader's completed outputs after deterministic node-first adds.
__global__ inline void finish_step_outputs(const plan::StepOutputRoute* routes, Word first,
                                           const double* partial, double* destination) {
    const auto route = routes[first + blockIdx.x];
    const auto target = route.target;
    for (Word i = threadIdx.x; i < target.rows * target.cols; i += blockDim.x)
        destination[target.offset + i % target.rows +
                    (i / target.rows) * target.leading_dimension] =
            partial[route.partial_offset + i];
}

__global__ inline void clear_step_outputs(const plan::StepOutputRoute* routes, Word count,
                                          Word rank, const Word* active, double* destination,
                                          bool direct) {
    const Word r = blockIdx.x;
    if (r >= count)
        return;
    const auto route = routes[r];
    if (route.target.owner != rank ||
        (direct ? !(route.direct || (route.active.contains(active, rank) &&
                                     route.partial_offset == plan::gpu_home_none))
                : route.active.count(active) != 0))
        return;
    const auto target = route.target;
    for (Word i = threadIdx.x; i < target.rows * target.cols; i += blockDim.x)
        destination[target.offset + i % target.rows +
                    (i / target.rows) * target.leading_dimension] = 0;
}

// Native reuse schedule, direct grouped calls and two-slot complete-output reductions.
struct StepBond {
    gpu_home_step_detail::Context& gpu;
    Word rank, devices;
    TransferClass transfer_kind = TransferClass::step_reduce;
    plan::DeviceExecution x;
    plan::StepPlan p;
    const plan::StepOutputRoute* output_routes = nullptr;
    Word output_count = 0;
    plan::StepLocalReduction exchange;
    const plan::GpuHomeMixColumnView* exchange_columns = nullptr;
    const plan::GpuHomeSparseMixRun* exchange_runs = nullptr;
    const Word *exchange_order = nullptr, *exchange_first = nullptr;
    double* send = nullptr;
    double *packs = nullptr, *operands = nullptr, *out = nullptr, *partial[2]{}, *receive[2]{};
    cudaEvent_t computed[2]{}, reduced[2]{};
    Word flops[3]{}, cache_elements = 0, partial_sizes[2]{};
    double* cache = nullptr;
    std::vector<plan::GpuHomeStepSingleRead> reads;
    std::vector<plan::GpuHomeStepSingleBatch> source_batches;
    plan::StepEmitBindings bound;
    std::vector<Word> resource_sizes;
    plan::StepRuntimeGeometry geometry;
    plan::StepReuseTables reuse;
    plan::GpuHomeStepMembers coefficients;
    plan::StepOutputSchedule reductions;
    plan::StepDirectCalls direct;
    std::vector<plan::StepLaunchVariant> variants;
    struct GemmWave {
        Word work, depth;
        std::size_t first;
        std::optional<plan_gpu::GroupedGemms> calls;
    };
    std::vector<GemmWave> gemm_waves;
    plan::ReuseGlueRows<plan::ReuseClear> clears;
    plan::ReuseGlueRows<plan::ReuseWeight> weights;
    plan::ReuseGlueRows<plan::ReuseTranspose> transposes;
    plan::ReuseGlueRows<plan::ReuseScatter> scatters;
    std::vector<Word> prefix;
    StepBond(gpu_home_step_detail::Context& context, Word gpu_home_rank, Word owners,
             const plan::StepPlan& plan)
        : gpu(context), rank(gpu_home_rank), devices(owners), x{context.stream}, p(plan) {
        gpu.enter();
        for (int b = 0; b < 2; ++b) {
            gpu_home_step_detail::ck(
                cudaEventCreateWithFlags(&computed[b], cudaEventDisableTiming));
            gpu_home_step_detail::ck(cudaEventCreateWithFlags(&reduced[b], cudaEventDisableTiming));
            gpu_home_step_detail::ck(cudaEventRecord(reduced[b], gpu.stream));
        }
    }
    StepBond(const StepBond&) = delete;
    StepBond& operator=(const StepBond&) = delete;
    ~StepBond() {
        (void)cudaSetDevice(gpu.device);
        if (std::uncaught_exceptions())
            (void)cudaStreamSynchronize(gpu.comm_stream);
        for (int b = 0; b < 2; ++b) {
            (void)cudaEventDestroy(computed[b]);
            (void)cudaEventDestroy(reduced[b]);
        }
    }
    template <class Arena>
    void prepare_cache(plan::GpuHomeStepDispatch dispatch, Arena& values) {
        reads = x.read(dispatch.reads, Index(dispatch.read_count));
        source_batches = x.read(dispatch.batches, Index(dispatch.batch_count));
        for (const auto& b : source_batches)
            if (b.reader == rank)
                cache_elements = std::max(cache_elements, b.cache_offset + b.elements);
        cache = values.template get<double>(Index(cache_elements));
    }
    void gather_source(const gpu_home_step_detail::State& source) {
        gpu_home_step_detail::gather_step_source(gpu, rank, reads, source_batches, cache,
                                                 cache_elements, source);
    }
    template <class Arena>
    void prepare_reuse(plan::GpuHomeStepMembers members, plan::StepGeometry g,
                       plan::StepConsumerTiles tiles, std::span<const double> site,
                       std::span<const double> bra, const gpu_home_step_detail::State& source,
                       double* destination, Arena& scratch, Arena& tables, Arena& values) {
        using namespace gpu_home_step_detail;
        coefficients = members;
        geometry = plan::step_runtime_geometry(x, g, tiles, tables);
        geometry.source = plan::retain_gpu_home_layout(x, g.source, tables);
        geometry.destination = plan::retain_gpu_home_layout(x, g.destination, tables);
        reductions = plan::step_reuse_reductions(x, tiles, devices, scratch, tables);
        reuse = plan::step_reuse_tables(x, g, tiles, reductions, rank, scratch, tables);
        const auto* sized = plan::step_reuse_resources(x, g, tiles, reuse, scratch);
        resource_sizes = x.read(sized, 24);
        plan::StepEmitBindings bindings;
        for (Word b = 0; b < 12; ++b)
            for (Word slot = 0; slot < 2; ++slot)
                bindings.base[b][slot] = reinterpret_cast<double*>((b * 2 + slot + 1) << 48U);
        bound.base[plan::StepOperandRef::source][0] = source.data[rank];
        out = destination;
        bound.base[plan::StepOperandRef::destination][0] = out;
        const auto upload = [&](std::span<const double> data) {
            auto* v = values.template get<double>(Index(data.size()));
            x.copy(v, data.data(), Index(data.size_bytes()));
            return v;
        };
        auto* ket = upload(site);
        auto* operand = bra.empty() ? ket : upload(bra);
        packs = values.template get<double>(Index(p.pack_elements));
        operands = values.template get<double>(Index(p.operand_elements));
        plan_gpu::step_values(p, ket, operand, packs, operands, gpu.stream);
        bound.base[plan::StepOperandRef::packs][0] = packs;
        bound.base[plan::StepOperandRef::operands][0] = operands;
        bound.base[plan::StepOperandRef::cache][0] = cache;
        direct = plan::step_direct_calls(
            x, tiles.count, plan::StepReuseEmitter{g, tiles, reuse, bindings}, scratch, tables);
        variants = x.read(direct.variants, Index(direct.variant_count));
        auto glue = plan::step_reuse_glue(x, g, tiles, reuse, bindings, scratch, tables);
        clears = std::move(glue.clear);
        weights = std::move(glue.weight);
        transposes = std::move(glue.transpose);
        scatters = std::move(glue.scatter);
        const auto original = x.read(reductions.routes, Index(tiles.outputs.count));
        const auto order = x.read(reductions.order, Index(reductions.output_count));
        const auto frames = x.read(reductions.round, Index(tiles.outputs.count));
        const auto offsets = x.read(reductions.offset, Index(tiles.outputs.count));
        const auto network = x.read(reductions.frames, Index(reductions.frame_count));
        const auto active = x.read(reductions.active, Index(reductions.active_words));
        const auto shared = plan::step_reduction_exchange(original, order, network, active,
                                                          gpu.runtime_gpu->physical_nodes);
        exchange =
            plan::step_local_reduction(shared, original, order, frames, offsets, network, rank);
        p.rounds = Index(reductions.frame_count);
        for (Word b = 0; b < 2; ++b)
            partial_sizes[b] = exchange.partial[b];
        const auto upload_table = [&]<class T>(const std::vector<T>& rows) {
            auto* values = tables.template get<T>(Index(rows.size()));
            x.copy(values, rows.data(), Index(rows.size() * sizeof(T)));
            return values;
        };
        output_routes = upload_table(exchange.outputs);
        output_count = Word(exchange.outputs.size());
        exchange_columns = upload_table(exchange.columns);
        exchange_runs = upload_table(exchange.runs);
        exchange_order = upload_table(exchange.order);
        exchange_first = upload_table(exchange.first);
        const auto work = x.read(reuse.work, Index(reuse.work_count));
        for (const auto w : work) {
            if (w.kind != plan::StepWorkRange::reduction)
                prefix.push_back(w.index);
            else {
                auto it =
                    std::lower_bound(exchange.rounds.begin(), exchange.rounds.end(), w.reference,
                                     [](const auto& r, Word f) { return r.frame < f; });
                if (it == exchange.rounds.end() || it->frame != w.reference)
                    throw std::logic_error("local boundary work has no exchange frame");
                it->work.push_back(w.index);
            }
        }
        for (std::size_t i = 0; i < direct.calls.keys.size(); ++i) {
            const auto* k = direct.calls.keys[i].w;
            flops[variants[k[2]].stage] += 2 * k[4] * k[5] * k[6] * Word(direct.calls.count[i]);
            if (gpu.runtime_gpu)
                ++gpu.runtime_gpu->matrix_counts[5];
        }
        for (Word i = 0; i < 3; ++i)
            gpu.gemm_flops[i] += flops[i];
        auto descriptors = direct.calls;
        for (auto& key : descriptors.keys) {
            const auto v = variants[key.w[2]];
            key.w[2] = v.transpose_a;
            key.w[3] = plan::as_double(v.beta) != 0;
            key.w[10] = v.transpose_b;
            key.w[11] = v.alpha;
        }
        for (std::size_t begin = 0; begin < descriptors.keys.size();) {
            auto end = begin + 1;
            const auto* key = direct.calls.keys[begin].w;
            // Presums write private inputs too; direct accumulations keep their writer order.
            while ((variants[key[2]].stage == 2 || variants[key[2]].beta == plan::as_word(0.)) &&
                   end < descriptors.keys.size() &&
                   std::equal(key, key + 4, direct.calls.keys[end].w))
                ++end;
            gemm_waves.push_back({key[0], key[1], begin, std::nullopt});
            if (end - begin > 1)
                gemm_waves.back().calls.emplace(descriptors, begin, end);
            begin = end;
        }
        const Word destination_elements = x.read(geometry.destination.elements + rank);
        if (g.linear.kind) {
            if (output_count)
                clear_step_outputs<<<unsigned(output_count), 256, 0, gpu.stream>>>(
                    output_routes, output_count, rank, reductions.active, out, true);
        } else
            ck(cudaMemsetAsync(out, 0, destination_elements * sizeof(double), gpu.stream));
    }
    template <class Arena>
    void bind_values(Arena& values) {
        for (Word buffer = plan::StepOperandRef::t; buffer <= plan::StepOperandRef::weights;
             ++buffer) {
            bound.base[buffer][0] = values.template get<double>(Index(resource_sizes[buffer * 2]));
            if (buffer == plan::StepOperandRef::x || buffer == plan::StepOperandRef::z)
                bound.base[buffer][1] =
                    values.template get<double>(Index(resource_sizes[buffer * 2 + 1]));
        }
        for (Word slot = 0; slot < 2; ++slot) {
            partial[slot] = values.template get<double>(Index(partial_sizes[slot]));
            receive[slot] = values.template get<double>(Index(exchange.receive[slot]));
            bound.base[plan::StepOperandRef::partial][slot] = partial[slot];
            bound.base[plan::StepOperandRef::receive][slot] = receive[slot];
        }
        send = values.template get<double>(Index(exchange.send));
        bind_reuse_calls<<<plan_gpu::blocks(Index((direct.entries + 127) / 128)), 128, 0,
                           gpu.stream>>>(
            const_cast<const double**>(direct.calls.a), const_cast<const double**>(direct.calls.b),
            const_cast<double**>(direct.calls.c), direct.entries, bound);
        const auto bind = [&](auto& table) {
            if (table.groups.empty())
                return;
            const Word count = table.groups.back().first + table.groups.back().count;
            using Row = std::remove_const_t<std::remove_pointer_t<decltype(table.rows)>>;
            bind_reuse_glue<<<plan_gpu::blocks(Index((count + 127) / 128)), 128, 0, gpu.stream>>>(
                const_cast<Row*>(table.rows), count, bound);
        };
        bind(clears);
        bind(weights);
        bind(transposes);
        bind(scatters);
    }
    template <class Row, class F>
    void glue_at(const plan::ReuseGlueRows<Row>& rows, Word work, Word depth, F&& launch) {
        const auto key = std::pair{work, depth};
        auto it = std::lower_bound(
            rows.groups.begin(), rows.groups.end(), key,
            [](const auto& g, const auto& k) { return std::pair{g.work, g.depth} < k; });
        for (; it != rows.groups.end() && it->work == work && it->depth == depth; ++it)
            launch(rows.rows + it->first, it->count, it->tiles);
    }
    void execute_work(Word work) {
        using namespace gpu_home_step_detail;
        Word max_depth = 0;
        const auto end = std::upper_bound(direct.calls.keys.begin(), direct.calls.keys.end(), work,
                                          [](Word w, const auto& k) { return w < k.w[0]; });
        if (end != direct.calls.keys.begin() && std::prev(end)->w[0] == work)
            max_depth = std::prev(end)->w[1];
        const auto maximum = [&](const auto& rows) {
            const auto last = std::upper_bound(rows.groups.begin(), rows.groups.end(), work,
                                               [](Word w, const auto& g) { return w < g.work; });
            if (last != rows.groups.begin() && std::prev(last)->work == work)
                max_depth = std::max(max_depth, std::prev(last)->depth);
        };
        maximum(clears);
        maximum(weights);
        maximum(transposes);
        maximum(scatters);
        for (Word depth = 0; depth <= max_depth; ++depth) {
            glue_at(clears, work, depth, [&](const auto* p, Word n, Word tiles) {
                reuse_clear<<<unsigned(n * tiles), 128, 0, gpu.stream>>>(p, n, tiles);
            });
            glue_at(weights, work, depth, [&](const auto* p, Word n, Word tiles) {
                reuse_weights<<<unsigned(n * tiles), 128, 0, gpu.stream>>>(p, n, geometry, reuse,
                                                                           coefficients);
            });
            glue_at(transposes, work, depth, [&](const auto* p, Word n, Word tiles) {
                reuse_transpose<<<unsigned(n * tiles), 128, 0, gpu.stream>>>(p, n, tiles, geometry,
                                                                             reuse);
            });
            glue_at(scatters, work, depth, [&](const auto* p, Word n, Word tiles) {
                reuse_scatter<<<unsigned(n * tiles), 128, 0, gpu.stream>>>(
                    p, n, tiles, geometry, reuse, reductions, out, partial[0], partial[1]);
            });
            const auto at =
                std::lower_bound(gemm_waves.begin(), gemm_waves.end(), std::pair{work, depth},
                                 [](const auto& wave, const auto& key) {
                                     return std::pair{wave.work, wave.depth} < key;
                                 });
            for (auto it = at; it != gemm_waves.end() && it->work == work && it->depth == depth;
                 ++it) {
                if (it->calls) {
                    it->calls->launch(gpu.blas, direct.calls);
                    if (gpu.runtime_gpu)
                        ++gpu.runtime_gpu->matrix_counts[4];
                    continue;
                }
                const auto r = it->first;
                const auto* k = direct.calls.keys[r].w;
                const auto v = variants[k[2]];
                const double alpha = plan::as_double(v.alpha), beta = plan::as_double(v.beta);
                for (Index first = 0; first < direct.calls.count[r]; first += 65535) {
                    const Index at = direct.calls.first[r] + first,
                                n = std::min<Index>(65535, direct.calls.count[r] - first);
                    plan_gpu::gemm_batched(gpu.blas, v.transpose_a != 0, k[4], k[5], k[6], &alpha,
                                           direct.calls.a + at, k[7], direct.calls.b + at, k[8],
                                           &beta, direct.calls.c + at, k[9], Word(n),
                                           "home reuse GEMMs", v.transpose_b != 0);
                    if (gpu.runtime_gpu)
                        ++gpu.runtime_gpu->matrix_counts[4];
                }
            }
        }
    }
    void phase_a() {
        if (gpu.runtime_gpu)
            gpu.runtime_gpu->enter(PhaseClock::step_phase_a);
        for (const Word w : prefix)
            execute_work(w);
    }
    void issue_round(const plan::StepReductionRound& round) {
        using namespace gpu_home_step_detail;
        if (gpu.runtime_gpu)
            gpu.runtime_gpu->enter(PhaseClock::step_rounds);
        const Word slot = round.frame % 2;
        ck(cudaStreamWaitEvent(gpu.stream, reduced[slot], 0));
        ck(cudaMemsetAsync(partial[slot], 0, round.elements * sizeof(double), gpu.stream));
        for (const Word work : round.work)
            execute_work(work);
        ck(cudaEventRecord(computed[slot], gpu.stream));
    }
    void reduce_round(const plan::StepReductionRound& round) {
        using namespace gpu_home_step_detail;
        const Word slot = round.frame % 2;
        ck(cudaStreamWaitEvent(gpu.comm_stream, computed[slot], 0));
        for (const auto& batch : round.batches) {
            // Level-0 adds precede the level-1 pack on this stream.
            for (const auto& packet : batch)
                for (const auto copy : packet.copies)
                    ck(cudaMemcpyAsync(send + copy.to, partial[slot] + copy.from,
                                       copy.elements * sizeof(double), cudaMemcpyDeviceToDevice,
                                       gpu.comm_stream));
            if (gpu.runtime_gpu)
                ++gpu.runtime_gpu->transfer(transfer_kind).batches;
            nc(ncclGroupStart());
            for (const auto& item : batch) {
                const auto packet = item.wire;
                if (packet.source == rank)
                    nc(ncclSend(send + packet.send, packet.elements, ncclDouble, int(packet.target),
                                gpu.comm, gpu.comm_stream));
                else
                    nc(ncclRecv(receive[packet.receive_slot] + packet.receive, packet.elements,
                                ncclDouble, int(packet.source), gpu.comm, gpu.comm_stream));
                if (gpu.runtime_gpu)
                    gpu.runtime_gpu->transfer(transfer_kind)
                        .peer(packet.source, packet.target, gpu.runtime_gpu->physical_nodes,
                              packet.source == rank ? packet.elements * 8 : 0,
                              packet.target == rank ? packet.elements * 8 : 0);
            }
            nc(ncclGroupEnd());
            // Packets retain ascending source order within each level; no atomic receive adds.
            for (const auto& item : batch)
                if (item.add != plan::gpu_home_none) {
                    const auto packet = item.wire;
                    gpu_home_action_detail::add_device_mix_packet<<<
                        unsigned(std::min<Word>(65535, (packet.elements + 127) / 128)), 128, 0,
                        gpu.comm_stream>>>(exchange_runs, exchange_order, exchange_first,
                                           exchange_columns, item.add, packet.elements,
                                           receive[packet.receive_slot] + packet.receive,
                                           partial[slot]);
                    ck(cudaGetLastError());
                }
        }
        if (round.count)
            finish_step_outputs<<<unsigned(round.count), 256, 0, gpu.comm_stream>>>(
                output_routes, round.first, partial[slot], out);
        ck(cudaEventRecord(reduced[slot], gpu.comm_stream));
    }
    void drain() {
        using namespace gpu_home_step_detail;
        if (gpu.runtime_gpu)
            gpu.runtime_gpu->enter(PhaseClock::step_drain);
        for (int b = 0; b < 2; ++b)
            ck(cudaStreamWaitEvent(gpu.stream, reduced[b], 0));
        if (output_count)
            clear_step_outputs<<<unsigned(output_count), 256, 0, gpu.stream>>>(
                output_routes, output_count, rank, reductions.active, out, false);
    }
};
} // namespace vibemaquis::gpu_run

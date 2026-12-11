#pragma once
#include <exception>

#include "dmrg/backend/cuda/gpu_home_device_routes.cuh"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/plan/gpu_home_step.hpp"
#include "dmrg/plan/gpu_home_step_dispatch.hpp"

#include <algorithm>
#include <array>
#include <span>
#include <vector>

namespace vibemaquis::gpu_run::gpu_home_step_detail {
using plan::Index;
using plan::Word;
constexpr Word batch_elements = plan::single_batch_bytes / sizeof(double);
constexpr Word stage_elements = plan::step_batch_cap;
inline void ck(cudaError_t e) {
    cuda_detail::check(e, "home step CUDA");
}
inline void cb(cublasStatus_t e) {
    cuda_detail::check(e, "home step cuBLAS");
}
inline void nc(ncclResult_t e) {
    if (e != ncclSuccess)
        throw std::runtime_error(ncclGetErrorString(e));
}
inline bool same(const OperatorIdentity& a, const OperatorIdentity& b) {
    return std::tie(a.family, a.first, a.second, a.two_rank, a.external_particle_delta) ==
           std::tie(b.family, b.first, b.second, b.two_rank, b.external_particle_delta);
}
struct Context {
    int device = -1;
    Gpu* runtime_gpu = nullptr;
    cudaStream_t stream{}, comm_stream{};
    cublasHandle_t blas{};
    ncclComm_t comm{};
    Arena allocations{nullptr};
    Word bytes = 0, peak = 0;
    std::array<Word, 3> gemm_flops{};
    DeviceMemory program_memory;
    Context() = default;
    Context(Gpu& gpu, int physical)
        : device(physical), runtime_gpu(&gpu), stream(gpu.stream), comm_stream(gpu.comm_stream),
          blas(gpu.blas), comm(gpu.comm), allocations(gpu.stream) {}
    void enter() const {
        if (device >= 0)
            ck(cudaSetDevice(device));
    }
    template <class T>
    T* allocate(Word n) {
        enter();
        auto* pointer = allocations.get<T>(Index(n));
        bytes += std::max<Word>(1, n) * sizeof(T);
        peak = std::max(peak, bytes);
        return pointer;
    }
    void release(double*& pointer, Word elements) {
        if (!pointer)
            return;
        enter();
        ck(cudaStreamSynchronize(stream));
        ck(cudaStreamSynchronize(comm_stream));
        const auto it = std::find(allocations.blocks.begin(), allocations.blocks.end(), pointer);
        if (it == allocations.blocks.end())
            throw std::logic_error("untracked allocation");
        ck(cudaFreeAsync(pointer, stream));
        allocations.blocks.erase(it);
        const Word size = std::max<Word>(1, elements) * sizeof(double);
        allocations.bytes -= size;
        bytes -= size;
        pointer = nullptr;
    }
    void observe() {
        const auto live = device_memory(runtime_gpu->pool);
        if (live.device_used > program_memory.device_used)
            program_memory = live;
    }
    ~Context() {
        if (device < 0)
            return;
        (void)cudaSetDevice(device);
        // Normal retirement finishes through StepAssembly::run.
        if (std::uncaught_exceptions()) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamSynchronize(comm_stream);
        }
    }
};
struct StepArena : Arena {
    Context& context;
    explicit StepArena(Context& c) : Arena(c.stream), context(c) {}
    ~StepArena() {
        (void)cudaSetDevice(context.device);
        context.bytes -= bytes;
    }
    template <class T>
    T* get(Index count, const std::source_location& where = std::source_location::current()) {
        auto* pointer = Arena::get<T>(count, where);
        context.bytes += Word(std::max<Index>(count, 1)) * sizeof(T);
        context.peak = std::max(context.peak, context.bytes);
        return pointer;
    }
};
struct State {
    const BatchedLayout& stored;
    const BatchedLayout& logical;
    plan::GpuHomeLayout layout;
    std::vector<double*> data;
    State(const BatchedLayout& s, const BatchedLayout& l, plan::GpuHomeLayout ownership,
          std::span<double* const> values)
        : stored(s), logical(l), layout(std::move(ownership)), data(values.begin(), values.end()) {}
    static void sync(std::vector<std::unique_ptr<Context>>& contexts) {
        for (const auto& c : contexts) {
            if (c->device < 0)
                continue;
            c->enter();
            ck(cudaStreamSynchronize(c->stream));
            ck(cudaStreamSynchronize(c->comm_stream));
            c->observe();
        }
    }
    void release(std::vector<std::unique_ptr<Context>>& contexts) {
        for (Word owner = 0; owner < contexts.size(); ++owner) {
            contexts[owner]->release(data[owner], layout.elements[owner]);
        }
    }
};

// Pure cache transport completes before the direct StepBond GEMM/reduce schedule begins. Reads
// travel as one packed message per peer (the H.v cache routes), so a step's NCCL group holds at
// most two operations per peer however many reads it has.
inline void gather_step_source(Context& c, Word rank,
                               std::span<const plan::GpuHomeStepSingleRead> reads,
                               std::span<const plan::GpuHomeStepSingleBatch> batches, double* cache,
                               Word cache_elements, const State& source) {
    using namespace gpu_home_action_detail;
    c.enter();
    if (c.runtime_gpu) {
        c.runtime_gpu->enter(PhaseClock::step_gather);
        c.runtime_gpu->exchange_clock.mark(c.comm_stream, PhaseClock::step_gather);
    }
    if (cache_elements)
        ck(cudaMemsetAsync(cache, 0, cache_elements * sizeof(double), c.comm_stream));
    const Word ranks = Word(source.data.size());
    std::vector<RouteRequest> requests;
    bool participates = false;
    for (const auto& batch : batches) {
        participates |= rank == batch.reader || rank == batch.sender;
        for (Word r = batch.first; r < batch.first + batch.count;) {
            auto read = reads[r++];
            while (r < batch.first + batch.count && reads[r].offset == read.offset + read.elements)
                read.elements += reads[r++].elements;
            const Word to = batch.cache_offset + read.offset - batch.offset;
            if (batch.sender == batch.reader) {
                if (rank == batch.reader)
                    ck(cudaMemcpyAsync(cache + to, source.data[rank] + read.offset,
                                       read.elements * sizeof(double), cudaMemcpyDeviceToDevice,
                                       c.comm_stream));
                continue;
            }
            requests.push_back(
                {batch.sender, batch.reader, 0, read.offset, 1, 1, to, read.elements, 0, 0});
        }
    }
    if (!requests.empty()) {
        const plan::DeviceExecution x{c.comm_stream};
        Arena arena(c.comm_stream);
        auto* device_requests = arena.get<RouteRequest>(Index(requests.size()));
        x.copy(device_requests, requests.data(), Index(requests.size() * sizeof(RouteRequest)));
        auto routes =
            count_device_routes(x, device_requests, Word(requests.size()), 1, ranks, arena);
        const Word capacity =
            std::max<Word>(std::max<Word>(1, ranks - 1),
                           std::min(routes.largest_packet(), plan::exchange_stage_cap));
        bind_device_routes(routes, capacity, x, arena);
        Regions regions;
        regions.at[0] = source.data[rank];
        regions.at[1] = cache;
        regions.at[20] = arena.get<double>(Index(capacity));
        regions.at[21] = arena.get<double>(Index(capacity));
        const Word sending = routes.row_count(0, rank, true),
                   receiving = routes.row_count(0, rank, false);
        for (Word b = 0; b < routes.modes[0].batches; ++b) {
            if (sending)
                route_packet<<<unsigned(std::min<Word>(65535, sending)), 128, 0, c.comm_stream>>>(
                    static_cast<DeviceRoutesView>(routes), regions, rank, 0, b, 0);
            ck(cudaGetLastError());
            nc(ncclGroupStart());
            for (Word peer = 0; peer < ranks; ++peer) {
                if (peer == rank)
                    continue;
                const Word out = routes.count(0, rank, peer, b),
                           in = routes.count(0, peer, rank, b);
                if (c.runtime_gpu && (out || in))
                    c.runtime_gpu->transfer(TransferClass::step_source)
                        .peer(rank, peer, c.runtime_gpu->physical_nodes, out * 8, in * 8);
                if (out)
                    nc(ncclSend(regions.at[20] + routes.base(0, rank, peer, true), out, ncclDouble,
                                int(peer), c.comm, c.comm_stream));
                if (in)
                    nc(ncclRecv(regions.at[21] + routes.base(0, peer, rank, false), in, ncclDouble,
                                int(peer), c.comm, c.comm_stream));
            }
            nc(ncclGroupEnd());
            if (receiving)
                route_packet<<<unsigned(std::min<Word>(65535, receiving)), 128, 0, c.comm_stream>>>(
                    static_cast<DeviceRoutesView>(routes), regions, rank, 0, b, 1);
            ck(cudaGetLastError());
        }
    }
    ck(cudaStreamSynchronize(c.comm_stream));
    if (c.runtime_gpu) {
        auto& counter = c.runtime_gpu->transfer(TransferClass::step_source);
        counter.batches += Word(participates);
        counter.scheduled_batches += Word(participates);
        c.runtime_gpu->exchange_clock.mark(c.comm_stream, PhaseClock::wait);
    }
}

} // namespace vibemaquis::gpu_run::gpu_home_step_detail

#pragma once
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/plan/gpu_home_action_program.hpp"
#include "dmrg/plan/gpu_home_route_copy.hpp"
#include "dmrg/plan/gpu_home_route_index.hpp"

namespace vibemaquis::gpu_run::gpu_home_action_detail {
struct Context {
    int rank = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    plan_gpu::Lanes* lanes = nullptr;
    ncclComm_t comm = nullptr;
    Gpu* gpu = nullptr;
};
struct Regions {
    double* at[plan::gpu_home_program_regions]{};
};
struct RouteRequest {
    Word source = 0, target = 0, from_region = 0, from = 0, stride = 1, to_region = 0, to = 0,
         elements = 0, kind = 0, accumulate = 0;
};
static_assert(sizeof(RouteRequest) == 10 * sizeof(Word));
struct RouteMode {
    Word cap = 0, batches = 0;
};
struct DeviceRoutesView {
    const RouteRequest* requests = nullptr;
    const Word *order = nullptr, *offsets = nullptr;
    const Word *receive_order = nullptr, *send_first = nullptr, *receive_first = nullptr;
    const Word *send_offsets = nullptr, *receive_offsets = nullptr;
    const RouteMode* modes_device = nullptr;
    Word entries = 0, kinds = 0, ranks = 0;
    const plan::GpuHomeMatrixRoute* copies = nullptr;
    const Word* copy_first = nullptr;
};
struct DeviceRoutes : DeviceRoutesView {
    std::vector<Word> totals, rows, send_bases, receive_bases;
    Word row_count(Word kind, Word rank, bool sending) const {
        Word n = 0;
        for (Word peer = 0; peer < ranks; ++peer)
            n += rows[(kind * ranks + (sending ? rank : peer)) * ranks + (sending ? peer : rank)];
        return n;
    }
    std::vector<RouteMode> modes;
    Word total(Word kind, Word from, Word to) const {
        return totals[(kind * ranks + from) * ranks + to];
    }
    Word largest_packet() const {
        Word maximum = 0;
        for (Word k = 0; k < kinds; ++k)
            for (Word rank = 0; rank < ranks; ++rank) {
                Word sent = 0, received = 0;
                for (Word peer = 0; peer < ranks; ++peer) {
                    if (total(k, rank, peer) > plan::gpu_home_none - sent ||
                        total(k, peer, rank) > plan::gpu_home_none - received)
                        throw std::overflow_error("home packet sum exceeds one word");
                    sent += total(k, rank, peer);
                    received += total(k, peer, rank);
                }
                maximum = std::max({maximum, sent, received});
            }
        return maximum;
    }
    Word base(Word kind, Word from, Word to, bool sending) const {
        const auto cap = modes[kind].cap;
        if (cap) {
            const Word rank = sending ? from : to, peer = sending ? to : from;
            return (peer < rank ? peer : peer - 1) * cap;
        }
        const auto key = (kind * ranks + from) * ranks + to;
        return sending ? send_bases[key] : receive_bases[key];
    }
    Word count(Word kind, Word from, Word to, Word batch) const {
        const Word n = total(kind, from, to), cap = modes[kind].cap;
        return !cap ? n : batch >= (n + cap - 1) / cap ? 0 : std::min(cap, n - batch * cap);
    }
};
inline DeviceRoutes count_device_routes(const plan::DeviceExecution& x,
                                        const RouteRequest* requests, Word entries, Word kinds,
                                        Word ranks, Arena& arena) {
    const Word keys_count = kinds * ranks * ranks;
    Arena scratch(x.stream);
    auto* keys = scratch.get<Word>(Index(entries));
    auto* order = arena.get<Word>(Index(entries));
    auto* lengths = scratch.get<Word>(Index(entries));
    auto* offsets = arena.get<Word>(Index(entries));
    auto* totals = arena.get<Word>(Index(4 * keys_count + 1));
    x.zero(totals, Index((2 * keys_count + 1) * sizeof(Word)));
    plan::each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        const auto r = requests[i];
        const bool valid = r.elements && r.source < ranks && r.target < ranks &&
                           r.source != r.target && r.kind < kinds;
        if (r.elements && !valid)
            plan::atomic_max(totals + keys_count, Word{1});
        keys[i] = valid ? (r.kind * ranks + r.source) * ranks + r.target : keys_count;
        order[i] = Word(i);
    });
    thrust::stable_sort_by_key(x.policy(), keys, keys + entries, order);
    plan::each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        lengths[i] = keys[i] < keys_count ? requests[order[i]].elements : 0;
    });
    thrust::exclusive_scan_by_key(x.policy(), keys, keys + entries, lengths, offsets, Word{0});
    plan::each(x, Index(entries), [=] VM_PLAN_FN(Index i) {
        if (keys[i] >= keys_count)
            return;
        const Word end = offsets[i] + lengths[i];
        if (end < offsets[i])
            plan::atomic_max(totals + keys_count, Word{1});
        plan::atomic_max(totals + keys[i], end);
    });
    const auto index = plan::gpu_home_route_index(x, keys, entries, kinds, ranks,
                                                  totals + keys_count + 1, scratch, arena);
    auto* send_offsets = totals + 2 * keys_count + 1;
    auto* receive_offsets = totals + 3 * keys_count + 1;
    plan::gpu_home_route_offsets(x, totals, kinds, ranks, send_offsets, receive_offsets,
                                 totals + keys_count);
    const auto host = x.read(totals, Index(4 * keys_count + 1));
    if (host[keys_count])
        throw std::invalid_argument("home device route has invalid peers or overflowing payload");
    DeviceRoutes result;
    result.requests = requests;
    result.order = order;
    result.offsets = offsets;
    result.receive_order = index.receive_order;
    result.send_first = index.send_first;
    result.receive_first = index.receive_first;
    result.send_offsets = send_offsets;
    result.receive_offsets = receive_offsets;
    result.entries = entries;
    result.kinds = kinds;
    result.ranks = ranks;
    result.totals.assign(host.begin(), host.begin() + keys_count);
    result.rows.assign(host.begin() + keys_count + 1, host.begin() + 2 * keys_count + 1);
    result.send_bases.assign(host.begin() + 2 * keys_count + 1, host.begin() + 3 * keys_count + 1);
    result.receive_bases.assign(host.begin() + 3 * keys_count + 1, host.end());
    return result;
}
inline void bind_device_routes(DeviceRoutes& routes, Word capacity, const plan::DeviceExecution& x,
                               Arena& arena) {
    if (capacity < std::max<Word>(1, routes.ranks - 1))
        throw std::invalid_argument("home peer staging cannot hold its peer slots");
    routes.modes.resize(routes.kinds);
    for (Word k = 0; k < routes.kinds; ++k) {
        Word largest = 0, pair = 0;
        for (Word rank = 0; rank < routes.ranks; ++rank) {
            Word sent = 0, received = 0;
            for (Word peer = 0; peer < routes.ranks; ++peer) {
                if (routes.total(k, rank, peer) > plan::gpu_home_none - sent ||
                    routes.total(k, peer, rank) > plan::gpu_home_none - received)
                    throw std::overflow_error("home packet sum exceeds one word");
                sent += routes.total(k, rank, peer);
                received += routes.total(k, peer, rank);
                pair = std::max(pair, routes.total(k, rank, peer));
            }
            largest = std::max({largest, sent, received});
        }
        auto& mode = routes.modes[k];
        mode.cap = largest > capacity ? capacity / std::max<Word>(1, routes.ranks - 1) : 0;
        mode.batches = !largest ? 0 : !mode.cap ? 1 : (pair + mode.cap - 1) / mode.cap;
    }
    auto* device = arena.get<RouteMode>(Index(routes.modes.size()));
    x.copy(device, routes.modes.data(), Index(routes.modes.size() * sizeof(RouteMode)));
    routes.modes_device = device;
}
// Concatenate this rank's compact peer-packet lists, retaining each packet's byte offsets.
static __global__ void route_packet(DeviceRoutesView routes, Regions regions, Word rank, Word kind,
                                    Word batch, unsigned pass) {
    if (pass == 3) {
        const auto* prefix = routes.copy_first;
        for (Word tile = prefix[0] + blockIdx.x; tile < prefix[routes.entries]; tile += gridDim.x) {
            Word lo = 0, hi = routes.entries;
            while (lo + 1 < hi) {
                const Word mid = lo + (hi - lo) / 2;
                if (prefix[mid] <= tile)
                    lo = mid;
                else
                    hi = mid;
            }
            const auto r = routes.copies[lo];
            const auto c = r.copy;
            const Word first = (tile - prefix[lo]) * plan::gpu_home_copy_tile_elements;
            const Word remaining = c.rows * c.cols - first;
            const Word end = first + (remaining < plan::gpu_home_copy_tile_elements
                                          ? remaining
                                          : plan::gpu_home_copy_tile_elements);
            for (Word i = first + threadIdx.x; i < end; i += blockDim.x)
                regions.at[r.to_region][c.to + i % c.rows + (i / c.rows) * c.to_stride] =
                    regions.at[r.from_region][c.from + i % c.rows + (i / c.rows) * c.from_stride];
        }
        return;
    }
    const Word key = (kind * routes.ranks + rank) * routes.ranks;
    const auto* first = pass == 0 ? routes.send_first : routes.receive_first;
    const Word begin = first[key], end_rows = first[key + routes.ranks];
    for (Word row = begin + blockIdx.x; row < end_rows; row += gridDim.x) {
        const Word i = pass == 0 ? row : routes.receive_order[row];
        const auto r = routes.requests[routes.order[i]];
        const Word peer = pass == 0 ? r.target : r.source;
        const Word cap = routes.modes_device[kind].cap;
        const Word offset = routes.offsets[i], low = cap ? batch * cap : 0,
                   high = cap ? low + cap : ~Word{0};
        const Word first = offset > low ? offset : low,
                   end = offset + r.elements < high ? offset + r.elements : high;
        if (first >= end)
            continue;
        Word base = 0;
        if (cap)
            base = (peer < rank ? peer : peer - 1) * cap;
        else {
            const Word packet = (kind * routes.ranks + r.source) * routes.ranks + r.target;
            base = pass == 0 ? routes.send_offsets[packet] : routes.receive_offsets[packet];
        }
        for (Word j = first + threadIdx.x; j < end; j += blockDim.x) {
            const Word local = j - offset, packed = base + j - low;
            if (pass == 0)
                regions.at[20][packed] = regions.at[r.from_region][r.from + local * r.stride];
            else
                regions.at[r.to_region][r.to + local] = regions.at[21][packed];
        }
    }
}
struct DeviceCopyRoutes {
    const plan::GpuHomeMatrixRoute* rows = nullptr;
    const Word* first = nullptr;
};
inline DeviceCopyRoutes upload_copy_routes(const plan::DeviceExecution& x,
                                           const plan::GpuHomeCopyRoutes& routes, Arena& arena) {
    auto* rows = arena.get<plan::GpuHomeMatrixRoute>(Index(routes.rows.size()));
    auto* first = arena.get<Word>(Index(routes.first.size()));
    x.copy(rows, routes.rows.data(), Index(routes.rows.size() * sizeof(*rows)));
    x.copy(first, routes.first.data(), Index(routes.first.size() * sizeof(*first)));
    return {rows, first};
}
inline void gather_copy_routes(DeviceCopyRoutes routes, plan::GpuHomeCopyBatch batch,
                               Regions regions, cudaStream_t stream) {
    if (!batch.tiles)
        return;
    DeviceRoutesView view;
    view.copies = routes.rows + batch.first;
    view.copy_first = routes.first + batch.first;
    view.entries = batch.count;
    route_packet<<<unsigned(std::min<Word>(65535, batch.tiles)), 128, 0, stream>>>(view, regions, 0,
                                                                                   0, 0, 3);
    cuda_detail::check(cudaGetLastError(), "gather matrix routes");
}
} // namespace vibemaquis::gpu_run::gpu_home_action_detail

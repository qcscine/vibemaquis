#pragma once

#include "dmrg/backend/copy_plan.hpp"
#include "dmrg/plan/execution.hpp"
#include "dmrg/plan/home_routes.hpp"
#include "dmrg/plan/memory.hpp"

namespace dry_memory {
using vibemaquis::plan::Word;

// Bytes as the stream-ordered pool counts them in use: each request exactly (a request for no
// elements still takes one); pages the pool reserves beyond them are not modelled.
inline std::size_t doubles(Word elements) {
    return std::max<Word>(elements, 1U) * sizeof(double);
}

// Run the real host planners, counting each allocation as the stream-ordered pool does.
struct Arena : vibemaquis::plan::HostArena {
    std::size_t pool_bytes = 0U;
    template <class T>
    T* get(vibemaquis::plan::Index count) {
        pool_bytes += (std::size_t(std::max<vibemaquis::plan::Index>(count, 1)) * sizeof(T));
        return HostArena::get<T>(count);
    }
};

// CUDA 13.0 CUB DeviceMemcpy::Batched: four buffer arrays (pointer, pointer, size_t,
// uint32_t) and two ScanTileState<uint32_t> arrays, 512 buffers/tile, 32 padded tile states.
// AliasTemporaries aligns each slot and adds 255 bytes, including the nested scan layouts.
inline std::size_t pieces_scratch(std::size_t count) {
    const auto n = std::min<std::size_t>(count, std::size_t{512U} * 1024U * 1024U);
    const auto tiles = (n + 511U) / 512U;
    const auto align = [](std::size_t bytes) { return (bytes + 255U) / 256U * 256U; };
    const auto scan = align(8U * (tiles + 32U)) + 255U;
    return 3U * align(n * 8U) + align(n * 4U) + 2U * align(scan) + 255U;
}
inline std::size_t pieces(const std::vector<Word>& list) {
    return list.empty() ? 0U : (list.size() * sizeof(Word)) + (pieces_scratch(list.size() / 3U));
}
inline std::size_t exchange(Word rank, Word ranks, const std::vector<std::vector<Word>>& send,
                            const std::vector<std::vector<Word>>& receive,
                            bool shared_scratch = false) {
    vibemaquis::copy_plan::ExchangePlan p;
    p.plan(int(rank), int(ranks), send, receive, vibemaquis::plan::exchange_stage_cap);
    std::size_t bytes = 0, max_count = 0;
    const auto add = [&](const std::vector<Word>& list) {
        const auto count = list.size() / 3U;
        max_count = std::max(max_count, count);
        bytes += shared_scratch ? list.size() * sizeof(Word) : pieces(list);
    };
    add(p.self);
    for (const auto& batch : p.batches) {
        add(batch.pack);
        add(batch.unpack);
    }
    return bytes + (shared_scratch && max_count != 0U ? pieces_scratch(max_count) : 0U);
}
// Scratch is released before value staging and output allocations in the device route paths.
inline std::size_t exchange_plan_scratch(Word ranks, Word bound,
                                         const std::vector<std::vector<Word>>& send,
                                         const std::vector<std::vector<Word>>& receive,
                                         bool upload_lists) {
    Word actual = 0;
    std::size_t inputs = 0;
    for (const auto* side : {&send, &receive})
        for (const auto& list : *side) {
            Word elements = 0;
            for (std::size_t q = 0; q < list.size(); q += 3)
                elements += list[q + 1];
            actual = std::max(actual, elements);
            inputs += std::max<std::size_t>(list.size(), 1) * sizeof(Word);
        }
    const Word cap = vibemaquis::plan::exchange_stage_cap;
    const Word colors = (ranks + vibemaquis::plan::exchange_peer_slots - 1U) /
                        vibemaquis::plan::exchange_peer_slots;
    const Word limit = std::max<Word>((bound + cap - 1) / cap, 1) * colors;
    const Word batches = (actual + cap - 1) / cap * colors;
    const auto counts = (3 + limit * 4 * ranks + 2 * ranks) * sizeof(Word);
    const auto pointers = std::max<Word>(2 * batches, 1) * sizeof(Word);
    std::size_t entries = 0;
    for (const auto* side : {&send, &receive})
        for (const auto& list : *side)
            entries += list.size() / 3;
    return counts + pointers + limit * 2 * ranks * sizeof(Word) + entries * 32 +
           (upload_lists ? entries * 32 + inputs + (2 * ranks + 1) * sizeof(Word) : 0);
}

// A column may contribute send and receive rows. Include stable grouping and coalescing
// arrays before the bounded descriptors are allocated; Thrust's own allocator is outside the pool.
inline std::size_t route_generation(Word segments, Word columns, Word ranges = 0) {
    constexpr auto row = sizeof(vibemaquis::plan::RoutePiece);
    constexpr auto word = sizeof(Word);
    return segments * (sizeof(vibemaquis::plan::RouteSegment) + 6 * word) +
           columns * (2 * word + 2 * (3 * word + 2 * row)) + (ranges + 1) * 8 * word;
}

inline std::size_t copy_work(const std::vector<Word>& blocks, const std::vector<Word>& source,
                             const std::vector<Word>& destination, Word rank,
                             const vibemaquis::plan::OperandHomes* homes = nullptr) {
    const auto cp = vibemaquis::copy_plan::plan_copy(blocks, source, destination, int(rank), homes);
    const auto ranks = Word(source.size() - 1U);
    if (homes != nullptr && !homes->empty())
        return doubles(vibemaquis::plan::exchange_staging(ranks, 2U)) +
               exchange(rank, ranks, cp.send, cp.receive, true);
    const vibemaquis::copy_plan::CopyTables tables(cp, int(rank), int(ranks));
    const auto arena = tables.device_words * sizeof(Word) +
                       (tables.max_pieces == 0U ? 0U : pieces_scratch(tables.max_pieces));
    return doubles(cp.staging) + doubles(vibemaquis::plan::exchange_staging(ranks, 2U)) +
           std::max<std::size_t>(arena, 1U);
}
} // namespace dry_memory

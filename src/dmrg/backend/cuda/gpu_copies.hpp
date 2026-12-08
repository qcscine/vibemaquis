// Block copies of a state between its slices over the ranks (plain, scaled, transposed) from a
// state cut one way into one cut another, local or through NCCL staging.
#pragma once

#include "base/text.hpp"
#include "dmrg/backend/copy_plan.hpp"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/backend/slab_rows.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/mix_plan.hpp"

namespace vibemaquis::gpu_run {

// ---- block copies over the ranks ------------------------------------------------------------

// BatchedAdjointExpansion::Block as words: source, destination, source ld, destination ld, rows,
// cols, transposed, scale bits, batch.
using copy_plan::block_words;
using copy_plan::plan_copy;
// A block row's 32 x 32 tiles: a plain copy runs its members' columns as one (rows batch elements
// contiguous in both); a transposed one tiles each member.
constexpr Word tile = copy_plan::CopyTables::tile;
// One CUDA block (32 x 8 threads) per tile of a block table (`first`: each row's first tile, rows +
// 1 entries); this rank writes destination elements [lo, hi) into `mine`.
__global__ inline void copy_tiles(const Word* table, const Word* first, Word rows_count,
                                  const double* from, double* mine, Word lo, Word hi) {
    __shared__ double t[tile][tile + 1];
    const Word id = blockIdx.x;
    Word a = 0, z = rows_count; // the row: the last whose first tile is at most id
    while (z - a > 1) {
        const Word m = (a + z) / 2;
        (first[m] <= id ? a : z) = m;
    }
    const Word* b = table + a * block_words;
    const Word rows = b[4], cols = b[5];
    const double scale = plan::as_double(b[7]);
    Word k = id - first[a];
    if (b[6] == 0U) { // plain: element (i, j) of the rows-batch x cols block
        const Word height = rows * b[8], across = (height + tile - 1) / tile;
        const Word i = (k % across) * tile + threadIdx.x, j0 = (k / across) * tile;
        for (Word y = threadIdx.y; y < tile; y += blockDim.y) {
            const Word j = j0 + y, to = b[1] + i + j * b[3];
            if (i < height && j < cols && to >= lo && to < hi)
                mine[to - lo] = scale * from[b[0] + i + j * b[2]];
        }
        return;
    }
    // transposed: destination (i, j) of a member reads its source (j, i), through shared memory
    const Word down = (rows + tile - 1) / tile, across = (cols + tile - 1) / tile;
    const Word member = k / (down * across);
    k %= down * across;
    const Word i0 = (k % down) * tile, j0 = (k / down) * tile;
    const double* source = from + b[0] + member * cols;
    for (Word y = threadIdx.y; y < tile; y += blockDim.y) {
        const Word i = i0 + y, j = j0 + threadIdx.x;
        if (i < rows && j < cols)
            t[y][threadIdx.x] = source[j + i * b[2]];
    }
    __syncthreads();
    for (Word y = threadIdx.y; y < tile; y += blockDim.y) {
        const Word i = i0 + threadIdx.x, j = j0 + y, to = b[1] + member * rows + i + j * b[3];
        if (i < rows && j < cols && to >= lo && to < hi)
            mine[to - lo] = scale * t[threadIdx.x][y];
    }
}
// Prepare every chunk before issuing work. Pinned descriptors outlive their asynchronous
// uploads; stream order protects the single device descriptor/scratch arena from reuse.
template <class Enter>
void copy_chunks(copy_plan::CopyTables& tables, const double* source, double* target,
                 double* assembled, double* stage, Word lo, Word hi, Arena& work, Node& node,
                 Gpu& gpu, StorageTelemetry& telemetry, TransferClass transfer, Enter&& enter) {
    const auto stream = gpu.stream;
    const auto scratch_bytes = Pieces::scratch_bytes(Index(tables.max_pieces));
    const auto descriptor_bytes = std::size_t(tables.device_words) * sizeof(Word);
    auto* device = work.get<unsigned char>(Index(descriptor_bytes + scratch_bytes));
    auto* words = reinterpret_cast<Word*>(device);
    Word* host = nullptr;
    if (!tables.words.empty()) {
        host =
            reinterpret_cast<Word*>(gpu.copy_descriptors.at_least(tables.words.size(), telemetry));
        std::copy(tables.words.begin(), tables.words.end(), host);
    }
    std::vector<Exchange> exchanges(tables.chunks.size());
    std::vector<Word> counts;
    counts.reserve(exchanges.size());
    for (std::size_t i = 0; i < exchanges.size(); ++i) {
        auto& e = exchanges[i];
        static_cast<copy_plan::ExchangePlan&>(e) = std::move(tables.chunks[i].exchange);
        Word offset = 0;
        e.bind(
            stage,
            node.R > 1 ? stage + plan::exchange_peer_slots * plan::exchange_stage_cap : nullptr,
            [&](const std::vector<Word>& list) {
                const Pieces p(Index(list.size() / 3U), words + offset, device + descriptor_bytes,
                               scratch_bytes);
                offset += list.size();
                return p;
            },
            transfer);
        counts.push_back(e.batches.size());
    }
    // One agreement for the whole copy, including ranks with no local transfers.
    for (const auto& peer : node.gather(gpu.local, counts))
        for (std::size_t i = 0; i < counts.size(); ++i)
            counts[i] = std::max(counts[i], peer[i]);
    gpu.exchange_clock.reserve(
        2U * std::count_if(counts.begin(), counts.end(), [](Word n) { return n != 0U; }));
    const auto upload = [&](Word begin, Word size) {
        if (size != 0U)
            cuda_detail::check(cudaMemcpyAsync(words, host + begin, size * sizeof(Word),
                                               cudaMemcpyHostToDevice, stream),
                               "copy descriptors");
    };
    const auto blocks = [&](const copy_plan::CopyTables::Blocks& b, const double* from) {
        if (b.rows != 0U) {
            const auto* table = words + b.offset;
            copy_tiles<<<unsigned(b.tiles), dim3(tile, 8), 0, stream>>>(
                table, table + b.rows * block_words, b.rows, from, target, lo, hi);
            cuda_detail::check(cudaGetLastError(), "copy blocks");
        }
    };
    try {
        upload(0, tables.local_words);
        blocks(tables.local, source);
        for (std::size_t i = 0; i < exchanges.size(); ++i) {
            const auto& chunk = tables.chunks[i];
            const auto& e = exchanges[i];
            upload(chunk.begin, chunk.words);
            e.copy_self(source, assembled, stream);
            enter(PhaseClock::pair_exchange);
            run_batches(
                counts[i], {&e}, [&](std::size_t) { return source; },
                [&](std::size_t) { return assembled; }, gpu, node.R);
            enter(PhaseClock::pair_pack);
            blocks(chunk.blocks, assembled);
        }
        cuda_detail::check(cudaStreamSynchronize(stream), "copy chunks");
    } catch (...) {
        (void)cudaStreamSynchronize(stream); // pinned uploads must finish before unwinding
        throw;
    }
}

} // namespace vibemaquis::gpu_run

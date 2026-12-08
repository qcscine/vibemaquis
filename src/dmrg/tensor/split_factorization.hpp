#pragma once

#include "base/fnv.hpp"
#include "base/text.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "execution/communicator.hpp"
#include "linalg/shared_factorization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace vibemaquis::detail {

// Local providers already interleave GPUs before streams. Interleave ranks inside that order:
// (stream, local GPU, rank), so the first R*G blocks reach distinct GPUs in every layout.
template <class Shape>
std::vector<SharedFactorizationSchedule>
schedule_split_factorizations(std::span<const std::size_t> blocks,
                              std::span<const DenseFactorizationProvider* const> providers,
                              std::span<const std::size_t> host_lanes, Shape&& shape) {
    const auto ranks = host_lanes.size();
    std::vector<const DenseFactorizationProvider*> global;
    for (const auto* provider : providers)
        global.insert(global.end(), ranks, provider);
    const auto scheduled = schedule_factorizations(blocks, global, shape);
    std::vector<SharedFactorizationSchedule> result(ranks);
    for (auto& rank : result)
        rank.device.resize(providers.size());
    for (std::size_t p = 0U; p < global.size(); ++p)
        result[p % ranks].device[p / ranks] = scheduled.device[p];
    std::vector<std::size_t> costs, hosts;
    for (const auto block : scheduled.host) {
        const auto [rows, cols] = shape(block);
        costs.push_back(rows * cols * std::min(rows, cols));
    }
    for (std::size_t lane = 0U; lane < *std::max_element(host_lanes.begin(), host_lanes.end());
         ++lane)
        for (std::size_t rank = 0U; rank < ranks; ++rank)
            if (lane < host_lanes[rank])
                hosts.push_back(rank);
    const auto lanes = vm::execution::lane_schedule(costs, hosts.size());
    // Preserve input order for stable ties when factorize_shared schedules local host lanes.
    std::vector<std::size_t> owners(costs.size());
    for (std::size_t lane = 0U; lane < hosts.size(); ++lane)
        for (const auto position : lanes[lane])
            owners[position] = hosts[lane];
    for (std::size_t i = 0U; i < scheduled.host.size(); ++i)
        result[owners[i]].host.push_back(scheduled.host[i]);
    return result;
}

// Every input is hashed on every rank; each block is factorized once and broadcast by its owner.
// Density splits retain root ownership and their selected device-0 providers.
template <class Shape, class Input, class Svd>
SharedFactorizationTiming
factorize_split(std::span<DenseSvd> factors, const SplitExecution& execution, Shape&& shape,
                Input&& input, Svd&& svd, bool distribute = true, SplitTiming* details = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    std::vector<double> block_seconds;
    std::vector<unsigned char> block_device;
    auto* const ranks = execution.ranks;
    std::vector<std::size_t> blocks;
    const auto factorize = [&](std::size_t block, const DenseFactorizationProvider* provider) {
        input(block, [&](const DenseMatrix<double>& matrix) {
            const auto before = Clock::now();
            factors[block] = svd(block, matrix, provider);
            block_seconds[block] = std::chrono::duration<double>(Clock::now() - before).count();
            block_device[block] = provider != nullptr;
        });
    };
    const auto finish = [&] {
        if (details == nullptr)
            return;
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            if (block_seconds[block] == 0.0)
                continue;
            const auto [rows, cols] = shape(block);
            if (rows * cols > details->largest_block_rows * details->largest_block_cols) {
                details->largest_block_rows = rows;
                details->largest_block_cols = cols;
                details->largest_block_seconds = block_seconds[block];
                details->largest_block_device = block_device[block] != 0U;
            }
        }
    };
    if (ranks == nullptr) {
        block_seconds.resize(factors.size());
        block_device.resize(factors.size());
        blocks.resize(factors.size());
        std::iota(blocks.begin(), blocks.end(), std::size_t{0U});
        const auto timing = factorize_shared(blocks, execution.factorizations, execution.executor,
                                             shape, factorize);
        finish();
        return timing;
    }
    // Guard all fallible local preparation before the following collective, including allocation.
    const auto collectively = [&](const auto& work) {
        std::exception_ptr failure;
        try {
            work();
        } catch (...) {
            failure = std::current_exception();
        }
        if (!ranks->all(!failure)) {
            if (failure)
                std::rethrow_exception(failure);
            throw std::runtime_error("split factorization failed on another rank: this is rank " +
                                     vm::base::text(ranks->rank()) + " of " +
                                     vm::base::text(ranks->size()) + ", " +
                                     vm::base::text(factors.size()) + " blocks");
        }
    };
    std::vector<std::size_t> host_lanes;
    std::vector<std::uint64_t> digests, all_digests;
    const std::size_t lanes = execution.executor == nullptr ? 1U : execution.executor->nlanes();
    collectively([&] {
        block_seconds.resize(factors.size());
        block_device.resize(factors.size());
        blocks.resize(factors.size());
        std::iota(blocks.begin(), blocks.end(), std::size_t{0U});
        host_lanes.resize(ranks->size());
        digests.assign(factors.size(), vm::base::fnv_offset);
        all_digests.resize(factors.size() * ranks->size());
        (void)factorize_shared(
            blocks, {}, execution.executor, shape,
            [&](std::size_t block, const DenseFactorizationProvider*) {
                input(block, [&](const DenseMatrix<double>& matrix) {
                    for (const double value : std::span(matrix.data(), matrix.size()))
                        vm::base::fnv1a(digests[block], std::bit_cast<std::uint64_t>(value));
                });
            });
    });
    ranks->gather(std::as_bytes(std::span(&lanes, 1U)),
                  std::as_writable_bytes(std::span(host_lanes)));
    ranks->gather(std::as_bytes(std::span(digests)),
                  std::as_writable_bytes(std::span(all_digests)));
    std::vector<SharedFactorizationSchedule> schedule;
    std::vector<std::size_t> owners;
    std::vector<std::vector<std::uint64_t>> extents;
    SharedFactorizationTiming timing;
    auto exchange_started = Clock::now();
    collectively([&] {
        for (std::size_t rank = 1U; rank < ranks->size(); ++rank)
            for (std::size_t block = 0U; block < factors.size(); ++block)
                if (all_digests[rank * factors.size() + block] != all_digests[block]) {
                    const auto [rows, cols] = shape(block);
                    throw std::runtime_error(
                        "distributed ranks hold different split inputs: block " +
                        vm::base::text(block) + " (" + vm::base::text(rows) + " x " +
                        vm::base::text(cols) + ") differs between ranks 0 and " +
                        vm::base::text(rank));
                }
        schedule.resize(ranks->size());
        if (distribute)
            schedule =
                schedule_split_factorizations(blocks, execution.factorizations, host_lanes, shape);
        else {
            for (auto& rank : schedule)
                rank.device.resize(execution.factorizations.size());
            schedule[0] = schedule_factorizations(blocks, execution.factorizations, shape);
        }
        owners.resize(factors.size());
        for (std::size_t rank = 0U; rank < ranks->size(); ++rank) {
            for (const auto block : schedule[rank].host)
                owners[block] = rank;
            for (const auto& provider : schedule[rank].device)
                for (const auto block : provider)
                    owners[block] = rank;
        }
        if (details != nullptr)
            details->input_agreement_seconds =
                std::chrono::duration<double>(Clock::now() - started).count();
        timing = factorize_shared(schedule[ranks->rank()], execution.factorizations,
                                  execution.executor, shape, factorize);
        exchange_started = Clock::now();
        extents.resize(ranks->size());
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            const auto& f = factors[block];
            auto& e = extents[owners[block]];
            e.insert(e.end(),
                     {f.u.rows(), f.u.cols(), f.singular.size(), f.vt.rows(), f.vt.cols()});
        }
    });
    // Broadcast directly into the factors: variable-sized payloads need no padded gather or copy.
    const auto broadcast = [&](std::span<std::byte> bytes, std::size_t owner) {
        constexpr std::size_t chunk = std::size_t{1U} << 30U; // MPI counts bytes as ints
        for (std::size_t first = 0U; first < bytes.size(); first += chunk)
            ranks->broadcast(bytes.subspan(first, std::min(chunk, bytes.size() - first)), owner);
    };
    for (std::size_t rank = 0U; rank < ranks->size(); ++rank)
        broadcast(std::as_writable_bytes(std::span(extents[rank])), rank);
    collectively([&] {
        std::vector<std::size_t> offsets(ranks->size());
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            const auto owner = owners[block];
            const auto* e = extents[owner].data() + offsets[owner];
            if (owner != ranks->rank())
                factors[block] = {DenseMatrix<double>(e[0], e[1]), std::vector<double>(e[2]),
                                  DenseMatrix<double>(e[3], e[4])};
            offsets[owner] += 5U;
        }
    });
    for (std::size_t block = 0U; block < factors.size(); ++block) {
        auto& f = factors[block];
        for (const auto part : std::array{std::span(f.u.data(), f.u.size()), std::span(f.singular),
                                          std::span(f.vt.data(), f.vt.size())})
            broadcast(std::as_writable_bytes(part), owners[block]);
    }
    if (details != nullptr)
        details->exchange_seconds =
            std::chrono::duration<double>(Clock::now() - exchange_started).count();
    finish();
    return timing;
}

} // namespace vibemaquis::detail

#pragma once

#include "base/checked_arithmetic.hpp"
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

// Hash original input storage without materializing its sequential/stacked factorization matrix.
inline std::uint64_t split_input_digest(std::span<const double> values,
                                        std::uint64_t hash = vm::base::fnv_offset) {
    for (const double value : values)
        vm::base::fnv1a(hash, std::bit_cast<std::uint64_t>(value));
    return hash;
}

// Exchange spectra before the global cut, then only retained vectors in ordinal order.
// Singular arrays keep the full spectrum; U/VT contain only the selected columns/rows.
template <class Shape, class Digest, class Input, class Svd, class Select>
SharedFactorizationTiming factorize_split(std::span<DenseSvd> factors,
                                          const SplitExecution& execution, Shape&& shape,
                                          Digest&& digest, Input&& input, Svd&& svd,
                                          Select&& select, SplitTiming* details = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    auto* const ranks = execution.ranks;
    const auto rank = ranks == nullptr ? 0U : ranks->rank();
    const auto processes = ranks == nullptr ? 1U : ranks->size();
    std::vector<double> block_seconds;
    std::vector<unsigned char> block_device;
    std::vector<std::size_t> blocks;
    const auto collectively = [&](const auto& work) {
        std::exception_ptr failure;
        try {
            work();
        } catch (...) {
            failure = std::current_exception();
        }
        if (ranks != nullptr && !ranks->all(!failure)) {
            if (failure)
                std::rethrow_exception(failure);
            throw std::runtime_error("split factorization failed on another rank: this is rank " +
                                     vm::base::text(rank) + " of " + vm::base::text(processes));
        }
        if (failure)
            std::rethrow_exception(failure);
    };
    std::vector<std::size_t> host_lanes, owners;
    std::vector<std::uint64_t> vectors;
    collectively([&] {
        block_seconds.resize(factors.size());
        block_device.resize(factors.size());
        blocks.resize(factors.size());
        std::iota(blocks.begin(), blocks.end(), std::size_t{0U});
        host_lanes.resize(processes);
        owners.resize(factors.size());
        vectors.resize(factors.size());
    });
    const std::size_t lanes = execution.executor == nullptr ? 1U : execution.executor->nlanes();
    if (ranks != nullptr) {
        if (!ranks->agree(factors.size()))
            throw std::runtime_error("distributed ranks hold different split inputs: block count");
        std::vector<std::uint64_t> digests, all_digests;
        collectively([&] {
            digests.resize(factors.size());
            all_digests.resize(
                vm::base::checked_multiply(factors.size(), processes, "split digest count"));
            (void)factorize_shared(blocks, {}, execution.executor, shape,
                                   [&](std::size_t block, const DenseFactorizationProvider*) {
                                       auto hash = digest(block);
                                       const auto [rows, cols] = shape(block);
                                       vm::base::fnv1a(hash, rows);
                                       vm::base::fnv1a(hash, cols);
                                       digests[block] = hash;
                                   });
        });
        ranks->gather(std::as_bytes(std::span(&lanes, 1U)),
                      std::as_writable_bytes(std::span(host_lanes)));
        ranks->gather(std::as_bytes(std::span(digests)),
                      std::as_writable_bytes(std::span(all_digests)));
        collectively([&] {
            for (std::size_t other = 1U; other < processes; ++other)
                for (std::size_t block = 0U; block < factors.size(); ++block)
                    if (all_digests[other * factors.size() + block] != all_digests[block])
                        throw std::runtime_error(
                            "distributed ranks hold different split inputs: block " +
                            vm::base::text(block) + " differs between ranks 0 and " +
                            vm::base::text(other));
        });
    } else
        host_lanes[0] = lanes;
    std::vector<SharedFactorizationSchedule> schedule;
    SharedFactorizationTiming timing;
    collectively([&] {
        schedule =
            schedule_split_factorizations(blocks, execution.factorizations, host_lanes, shape);
        for (std::size_t owner = 0U; owner < processes; ++owner) {
            for (const auto block : schedule[owner].host)
                owners[block] = owner;
            for (const auto& provider : schedule[owner].device)
                for (const auto block : provider)
                    owners[block] = owner;
        }
        for (std::size_t block = 0U; block < factors.size(); ++block)
            if (owners[block] != rank)
                factors[block] = {};
        if (details != nullptr && ranks != nullptr)
            details->input_agreement_seconds =
                std::chrono::duration<double>(Clock::now() - started).count();
        timing = factorize_shared(
            schedule[rank], execution.factorizations, execution.executor, shape,
            [&](std::size_t block, const DenseFactorizationProvider* provider) {
                input(block, [&](const DenseMatrix<double>& matrix) {
                    const auto before = Clock::now();
                    auto& f = factors[block];
                    f = svd(block, matrix, provider);
                    block_seconds[block] =
                        std::chrono::duration<double>(Clock::now() - before).count();
                    block_device[block] = provider != nullptr;
                    const auto [rows, cols] = shape(block);
                    const auto extent = std::min(rows, cols);
                    if (f.singular.size() != extent ||
                        (f.u.size() && (f.u.rows() != rows || f.u.cols() != extent)) ||
                        (f.vt.size() && (f.vt.rows() != extent || f.vt.cols() != cols)))
                        throw std::runtime_error("split SVD returned inconsistent factor extents");
                    vectors[block] =
                        std::uint64_t(f.u.size() != 0U) | (std::uint64_t(f.vt.size() != 0U) << 1U);
                });
            });
    });
    auto exchange_started = Clock::now();
    if (ranks != nullptr) {
        ranks->max(vectors);
        std::vector<std::size_t> counts, offsets;
        std::vector<double> local, all;
        std::size_t width = 0U;
        collectively([&] {
            counts.resize(processes);
            offsets.resize(factors.size());
            for (std::size_t block = 0U; block < factors.size(); ++block) {
                const auto [rows, cols] = shape(block);
                offsets[block] = counts[owners[block]];
                counts[owners[block]] = vm::base::checked_add(
                    counts[owners[block]], std::min(rows, cols), "split spectrum count");
            }
            width = *std::max_element(counts.begin(), counts.end());
            local.resize(width);
            all.resize(vm::base::checked_multiply(width, processes, "split gathered spectra"));
            for (std::size_t block = 0U; block < factors.size(); ++block)
                if (owners[block] == rank)
                    std::copy(factors[block].singular.begin(), factors[block].singular.end(),
                              local.begin() + std::ptrdiff_t(offsets[block]));
        });
        ranks->gather(std::as_bytes(std::span(local)), std::as_writable_bytes(std::span(all)));
        collectively([&] {
            for (std::size_t block = 0U; block < factors.size(); ++block) {
                const auto [rows, cols] = shape(block);
                const auto first =
                    all.begin() + std::ptrdiff_t(owners[block] * width + offsets[block]);
                factors[block].singular.assign(first, first + std::ptrdiff_t(std::min(rows, cols)));
            }
        });
    }
    double exchanged = std::chrono::duration<double>(Clock::now() - exchange_started).count();
    std::vector<std::vector<std::size_t>> retained;
    std::uint64_t cut = vm::base::fnv_offset;
    collectively([&] {
        retained = select(factors);
        if (retained.size() != factors.size())
            throw std::logic_error("split selection has the wrong block count");
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            vm::base::fnv1a(cut, retained[block].size());
            for (const auto ordinal : retained[block]) {
                if (ordinal >= factors[block].singular.size())
                    throw std::logic_error("split selection exceeds its spectrum");
                vm::base::fnv1a(cut, ordinal);
            }
        }
    });
    if (ranks != nullptr && !ranks->agree(cut))
        throw std::runtime_error("distributed ranks selected different split vectors");
    exchange_started = Clock::now();
    std::vector<std::size_t> payloads;
    std::vector<std::vector<std::size_t>> owned;
    std::vector<double> local_vectors, payload;
    collectively([&] {
        payloads.resize(processes);
        owned.resize(processes);
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            const auto [rows, cols] = shape(block);
            owned[owners[block]].push_back(block);
            const auto extent = vm::base::checked_add(vectors[block] & 1U ? rows : 0U,
                                                      vectors[block] & 2U ? cols : 0U,
                                                      "split retained vector extent");
            payloads[owners[block]] =
                vm::base::checked_add(payloads[owners[block]],
                                      vm::base::checked_multiply(retained[block].size(), extent,
                                                                 "split retained vectors"),
                                      "split retained payload");
        }
        local_vectors.resize(payloads[rank]);
        payload.resize(*std::max_element(payloads.begin(), payloads.end()));
        std::size_t at = 0U;
        for (const auto block : owned[rank]) {
            const auto& f = factors[block];
            for (const auto ordinal : retained[block])
                if (vectors[block] & 1U)
                    for (std::size_t row = 0U; row < f.u.rows(); ++row)
                        local_vectors[at++] = f.u(row, ordinal);
            if (vectors[block] & 2U)
                for (std::size_t col = 0U; col < f.vt.cols(); ++col)
                    for (const auto ordinal : retained[block])
                        local_vectors[at++] = f.vt(ordinal, col);
        }
        // All allocations finish before any owner broadcasts, including zero-retention blocks.
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            auto& f = factors[block];
            const auto [rows, cols] = shape(block);
            const auto kept = retained[block].size();
            f.u = vectors[block] & 1U ? DenseMatrix<double>(rows, kept) : DenseMatrix<double>{};
            f.vt = vectors[block] & 2U ? DenseMatrix<double>(kept, cols) : DenseMatrix<double>{};
        }
    });
    for (std::size_t owner = 0U; owner < processes; ++owner) {
        if (!payloads[owner])
            continue;
        auto values =
            owner == rank ? std::span(local_vectors) : std::span(payload).first(payloads[owner]);
        if (ranks != nullptr) {
            auto bytes = std::as_writable_bytes(values);
            constexpr std::size_t chunk = std::size_t{1U} << 30U;
            for (std::size_t first = 0U; first < bytes.size(); first += chunk)
                ranks->broadcast(bytes.subspan(first, std::min(chunk, bytes.size() - first)),
                                 owner);
        }
        std::size_t at = 0U;
        for (const auto block : owned[owner]) {
            auto& f = factors[block];
            for (const auto part : std::array{std::span(f.u.data(), f.u.size()),
                                              std::span(f.vt.data(), f.vt.size())}) {
                if (!part.empty())
                    std::copy_n(values.data() + at, part.size(), part.data());
                at += part.size();
            }
        }
    }
    exchanged += std::chrono::duration<double>(Clock::now() - exchange_started).count();
    if (details != nullptr) {
        details->exchange_seconds = exchanged;
        for (std::size_t block = 0U; block < factors.size(); ++block) {
            const auto [rows, cols] = shape(block);
            if (block_seconds[block] &&
                rows * cols > details->largest_block_rows * details->largest_block_cols) {
                details->largest_block_rows = rows;
                details->largest_block_cols = cols;
                details->largest_block_seconds = block_seconds[block];
                details->largest_block_device = block_device[block] != 0U;
            }
        }
    }
    return timing;
}

} // namespace vibemaquis::detail

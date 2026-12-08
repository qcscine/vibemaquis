#pragma once

#include "dmrg/backend/copy_plan.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace vibemaquis {

// Directed logical payload, excluding self copies; collectives do not reveal NCCL wire routes.
enum class TransferClass : std::size_t {
    action_pack_left,
    action_pack_right,
    action_mix,
    placement,
    boundary_expand,
    step_source,
    step_reduce,
    storage_trim,
    apply_allgather,
    apply_reduce_scatter,
    diagonal_reduce_scatter,
    pair_pack_left,
    pair_pack_right,
    count
};
inline constexpr std::array transfer_names{"action_pack_left",
                                           "action_pack_right",
                                           "action_mix",
                                           "placement",
                                           "boundary_expand",
                                           "step_source",
                                           "step_reduce",
                                           "storage_trim",
                                           "apply_allgather",
                                           "apply_reduce_scatter",
                                           "diagonal_reduce_scatter",
                                           "pair_pack_left",
                                           "pair_pack_right"};

struct TransferCounters {
    // intra send/receive, inter send/receive, in that order.
    std::array<std::uint64_t, 4> bytes{}, messages{};
    std::uint64_t batches = 0, scheduled_batches = 0, collectives = 0;
    void peer(std::size_t rank, std::size_t other, std::span<const std::uint64_t> nodes,
              std::uint64_t sent, std::uint64_t received) {
        if (rank == other)
            return;
        const std::size_t at = nodes[rank] == nodes[other] ? 0U : 2U;
        bytes[at] += sent;
        bytes[at + 1] += received;
        messages[at] += sent != 0U;
        messages[at + 1] += received != 0U;
    }
    void exchange(const copy_plan::ExchangePlan& plan, std::size_t rank,
                  std::span<const std::uint64_t> nodes, std::size_t scheduled) {
        scheduled_batches += scheduled;
        for (const auto& b : plan.batches) {
            bool active = false;
            for (std::size_t e = 0; e < nodes.size(); ++e) {
                peer(rank, e, nodes, 8U * b.send_count[e], 8U * b.recv_count[e]);
                active = active || b.send_count[e] != 0U || b.recv_count[e] != 0U;
            }
            batches += active;
        }
    }
    // AllGather/ReduceScatter: one padded segment per directed non-self contribution.
    // Reduce: every non-root contributes to root. Messages here are logical contributions.
    void collective(std::size_t rank, std::span<const std::uint64_t> nodes, std::uint64_t elements,
                    std::size_t root) {
        ++collectives;
        for (std::size_t e = 0; e < nodes.size(); ++e)
            peer(rank, e, nodes, root == nodes.size() || e == root ? 8U * elements : 0U,
                 root == nodes.size() || rank == root ? 8U * elements : 0U);
    }
};
using TransferTelemetry = std::array<TransferCounters, std::size_t(TransferClass::count)>;

} // namespace vibemaquis

#pragma once
#include "dmrg/plan/gpu_home_mix_exchange.hpp"
#include "dmrg/plan/step_schedule.hpp"

namespace vibemaquis::plan {
struct StepReductionExchange {
    GpuHomeMixExchange wire;
    std::vector<std::array<Word, 2>> partial, receive;
    std::vector<Word> send;
    std::vector<std::vector<Word>> local_frames;
    Word capacity = 0, peer_bytes = 0, inter_bytes = 0;
};
// Five banks share the existing two-partial-slot budget: two partial, two receive, one packed send.
inline StepReductionExchange step_reduction_exchange(std::span<const StepOutputRoute> routes,
                                                     std::span<const Word> order,
                                                     std::span<const StepOutputFrame> frames,
                                                     std::span<const Word> active,
                                                     std::span<const Word> nodes) {
    if (nodes.empty())
        throw std::invalid_argument("boundary reduction requires physical node IDs");
    const Word ranks = Word(nodes.size()), columns = Word(order.size());
    if (columns > Word(std::numeric_limits<Index>::max()) / ranks)
        throw std::overflow_error("boundary reduction contributor table overflows");
    StepReductionExchange out;
    out.partial.resize(ranks);
    out.receive.resize(ranks);
    out.send.resize(ranks);
    out.local_frames.resize(ranks);
    std::vector<GpuHomeMixColumnView> views(columns);
    std::vector<GpuHomeMixShape> shapes(columns);
    std::vector<GpuHomeMixFrame> windows;
    std::vector<GpuHomeTransfer> transfers;
    std::vector<Word> populated(ranks * columns);
    Word position = 0;
    for (Word f = 0; f < frames.size(); ++f) {
        const auto frame = frames[f];
        if (frame.first != position || frame.count > columns - position ||
            frame.elements > Word(std::numeric_limits<Index>::max()))
            throw std::invalid_argument("boundary reduction frames are not a partition");
        out.capacity = std::max(out.capacity, frame.elements);
        windows.push_back({frame.first, frame.first + frame.count, frame.elements, 0});
        Word offset = 0;
        std::vector<bool> involved(ranks);
        for (Word c = frame.first; c < frame.first + frame.count; ++c) {
            if (order[c] >= routes.size())
                throw std::invalid_argument("boundary reduction output index is invalid");
            const auto route = routes[order[c]];
            const auto target = route.target;
            if (target.owner >= ranks || route.active.first > active.size() ||
                route.active.words > active.size() - route.active.first)
                throw std::invalid_argument("boundary reduction contributor set is invalid");
            const auto set = route.active;
            if ((set.words && set.words != (ranks - 1) / 64 + 1) ||
                (set.words && ranks % 64 && (active[set.first + set.words - 1] >> (ranks % 64))) ||
                (target.rows && target.cols > gpu_home_none / target.rows))
                throw std::invalid_argument(
                    "boundary reduction rank set or matrix extent is invalid");
            const Word area = target.rows * target.cols;
            if (area > frame.elements - std::min(frame.elements, offset))
                throw std::invalid_argument("boundary reduction output exceeds its frame");
            views[c] = {c,
                        0,
                        target.owner,
                        target.offset,
                        target.rows,
                        target.cols,
                        target.leading_dimension,
                        0,
                        0,
                        Word(transfers.size()),
                        0};
            shapes[c] = {offset, target.rows, target.cols};
            offset += area;
            std::map<Word, std::vector<Word>> contributors;
            for (Word rank = 0; rank < ranks; ++rank)
                if (route.active.contains(active.data(), rank)) {
                    contributors[nodes[rank]].push_back(rank);
                    populated[rank * columns + c] = 1;
                    involved[rank] = true;
                }
            involved[target.owner] = true;
            for (Word level = 0; level < 2; ++level)
                for (const auto& [node, members] : contributors) {
                    const Word aggregate = node == nodes[target.owner]
                                               ? target.owner
                                               : members[order[c] % members.size()];
                    if (!level) {
                        for (const Word source : members)
                            if (source != aggregate)
                                transfers.push_back({source, aggregate, 0, area, 0, 1});
                    } else if (node != nodes[target.owner])
                        transfers.push_back({aggregate, target.owner, 0, area, 1, 1});
                }
            views[c].transfer_count = Word(transfers.size()) - views[c].transfer_begin;
        }
        if (offset != frame.elements)
            throw std::invalid_argument("boundary reduction frame extent differs");
        for (Word rank = 0; rank < ranks; ++rank)
            if (involved[rank]) {
                out.local_frames[rank].push_back(f);
                out.partial[rank][f % 2] = std::max(out.partial[rank][f % 2], frame.elements);
            }
        position += frame.count;
    }
    if (position != columns)
        throw std::invalid_argument("boundary reduction frames omit outputs");
    out.wire = gpu_home_mix_exchange(views, shapes, windows, transfers, nodes, populated,
                                     std::max<Word>(1, out.capacity));
    for (const auto packet : out.wire.packets) {
        out.send[packet.source] = std::max(out.send[packet.source], packet.send + packet.elements);
        auto& receive = out.receive[packet.target][packet.receive_slot];
        receive = std::max(receive, packet.receive + packet.elements);
        out.peer_bytes += packet.elements * sizeof(double);
        if (nodes[packet.source] != nodes[packet.target])
            out.inter_bytes += packet.elements * sizeof(double);
    }
    return out;
}
struct StepReductionCopy {
    Word from = 0, to = 0, elements = 0;
};
struct StepReductionPacket {
    GpuHomeMixPacket wire;
    std::vector<StepReductionCopy> copies;
    Word add = gpu_home_none;
};
struct StepReductionRound {
    Word frame = 0, elements = 0, first = 0, count = 0;
    std::vector<std::vector<StepReductionPacket>> batches;
    std::vector<Word> work;
};
struct StepLocalReduction {
    std::vector<StepOutputRoute> outputs;
    std::vector<StepReductionRound> rounds;
    std::vector<GpuHomeMixColumnView> columns;
    std::vector<GpuHomeSparseMixRun> runs;
    std::vector<Word> first{0}, order;
    std::array<Word, 2> partial{}, receive{};
    Word send = 0;
};
inline StepLocalReduction step_local_reduction(const StepReductionExchange& exchange,
                                               std::span<const StepOutputRoute> routes,
                                               std::span<const Word> order,
                                               std::span<const Word> round,
                                               std::span<const Word> offset,
                                               std::span<const StepOutputFrame> frames, Word rank) {
    if (rank >= exchange.local_frames.size() || round.size() != routes.size() ||
        offset.size() != routes.size())
        throw std::invalid_argument("invalid local boundary reduction extent");
    StepLocalReduction out;
    out.columns = exchange.wire.columns;
    out.partial = exchange.partial[rank];
    out.receive = exchange.receive[rank];
    out.send = exchange.send[rank];
    for (Word i = 0; i < routes.size(); ++i)
        if (routes[i].target.owner == rank && round[i] == gpu_home_none) {
            auto route = routes[i];
            route.direct = true;
            out.outputs.push_back(route);
        }
    for (const Word f : exchange.local_frames[rank]) {
        const auto frame = frames[f];
        StepReductionRound local;
        local.frame = f;
        local.elements = frame.elements;
        local.first = Word(out.outputs.size());
        for (Word c = frame.first; c < frame.first + frame.count; ++c) {
            const Word id = order[c];
            if (routes[id].target.owner == rank) {
                auto route = routes[id];
                route.round = f;
                route.partial_offset = offset[id];
                out.outputs.push_back(route);
            }
        }
        local.count = Word(out.outputs.size()) - local.first;
        for (const auto batch : exchange.wire.frames[f].batches) {
            std::vector<StepReductionPacket> packets;
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = exchange.wire.packets[p];
                if (packet.source != rank && packet.target != rank)
                    continue;
                StepReductionPacket item{packet, {}, gpu_home_none};
                if (packet.source == rank) {
                    for (Word i = exchange.wire.first[p]; i < exchange.wire.first[p + 1]; ++i) {
                        const auto run = exchange.wire.runs[i];
                        const auto column = exchange.wire.columns[run.column];
                        StepReductionCopy copy{column.offset, packet.send + run.offset,
                                               column.rows * column.cols * run.columns};
                        if (!item.copies.empty() &&
                            item.copies.back().from + item.copies.back().elements == copy.from &&
                            item.copies.back().to + item.copies.back().elements == copy.to)
                            item.copies.back().elements += copy.elements;
                        else
                            item.copies.push_back(copy);
                    }
                } else {
                    item.add = Word(out.first.size() - 1);
                    for (Word i = exchange.wire.first[p]; i < exchange.wire.first[p + 1]; ++i) {
                        out.order.push_back(Word(out.runs.size()));
                        out.runs.push_back(exchange.wire.runs[i]);
                    }
                    out.first.push_back(Word(out.runs.size()));
                }
                packets.push_back(std::move(item));
            }
            if (!packets.empty())
                local.batches.push_back(std::move(packets));
        }
        out.rounds.push_back(std::move(local));
    }
    return out;
}
} // namespace vibemaquis::plan

#pragma once
#include "dmrg/plan/gpu_home_mix_sparse.hpp"
#include "dmrg/plan/gpu_home_route_copy.hpp"
#include <array>
#include <map>
#include <set>
#include <span>

namespace vibemaquis::plan {
struct GpuHomeMixPacket {
    Word frame = 0, level = 0, source = 0, target = 0, elements = 0, send = 0;
    Word receive_slot = 0, receive = 0;
};
struct GpuHomeMixExchangeFrame {
    struct Batch {
        Word first = 0, end = 0;
    };
    std::vector<Batch> batches;
    std::vector<std::vector<GpuHomeMixCopy>> outputs;
};
struct GpuHomeMixExchange {
    std::vector<GpuHomeMixColumnView> columns;
    std::vector<GpuHomeMixPacket> packets;
    std::vector<GpuHomeSparseMixRun> runs;
    std::vector<Word> first;
    std::vector<GpuHomeMixExchangeFrame> frames;
};
// One packed message per peer and level; two existing receive slots bound each source batch.
inline GpuHomeMixExchange gpu_home_mix_exchange(std::span<const GpuHomeMixColumnView> columns,
                                                std::span<const GpuHomeMixShape> shapes,
                                                std::span<const GpuHomeMixFrame> frames,
                                                std::span<const GpuHomeTransfer> transfers,
                                                std::span<const Word> nodes,
                                                std::span<const Word> active, Word capacity) {
    if (!capacity || nodes.empty() || columns.size() != shapes.size() ||
        columns.size() > std::numeric_limits<std::size_t>::max() / nodes.size() ||
        active.size() != columns.size() * nodes.size())
        throw std::invalid_argument("invalid mixed exchange geometry");
    GpuHomeMixExchange out;
    out.columns.assign(columns.begin(), columns.end());
    out.frames.resize(frames.size());
    std::map<std::array<Word, 4>, std::vector<Word>> groups;
    for (Word f = 0; f < frames.size(); ++f) {
        const auto frame = frames[f];
        if (frame.begin > frame.end || frame.end > columns.size() || frame.elements > capacity)
            throw std::invalid_argument("mixed frame exceeds its staging capacity");
        out.frames[f].outputs.resize(nodes.size());
        for (Word begin = frame.begin; begin < frame.end;) {
            Word end = begin + 1;
            while (end < frame.end && columns[end].block == columns[begin].block)
                ++end;
            for (Word c = begin; c < end; ++c) {
                const auto original = columns[c];
                auto& dense = out.columns[c];
                if (original.reader >= nodes.size() || shapes[begin].offset < frame.base ||
                    original.rows != columns[begin].rows || original.cols != columns[begin].cols)
                    throw std::invalid_argument("mixed dense frame has inconsistent columns");
                dense.offset = shapes[begin].offset - frame.base + (c - begin) * original.rows;
                dense.leading_dimension = original.rows * (end - begin);
                auto& copies = out.frames[f].outputs[original.reader];
                GpuHomeMixCopy copy{
                    dense.offset,  original.offset,         original.rows,
                    original.cols, dense.leading_dimension, original.leading_dimension};
                if (!copies.empty() && copies.back().from + copies.back().rows == copy.from &&
                    copies.back().to + copies.back().rows == copy.to &&
                    copies.back().cols == copy.cols &&
                    copies.back().from_stride == copy.from_stride &&
                    copies.back().to_stride == copy.to_stride &&
                    copies.back().rows + copy.rows <= std::min(copy.from_stride, copy.to_stride))
                    copies.back().rows += copy.rows;
                else
                    copies.push_back(copy);
                if (original.transfer_begin > transfers.size() ||
                    original.transfer_count > transfers.size() - original.transfer_begin)
                    throw std::invalid_argument("mixed transfer list is truncated");
                std::vector<bool> filled(nodes.size());
                for (Word rank = 0; rank < nodes.size(); ++rank)
                    filled[rank] = active[rank * columns.size() + c] != 0;
                std::set<Word> inter_nodes;
                for (Word t = original.transfer_begin;
                     t < original.transfer_begin + original.transfer_count; ++t) {
                    const auto transfer = transfers[t];
                    if (transfer.source >= nodes.size() || transfer.destination >= nodes.size() ||
                        transfer.source == transfer.destination || transfer.level > 1 ||
                        transfer.elements != original.rows * original.cols ||
                        (nodes[transfer.source] != nodes[transfer.destination]) !=
                            bool(transfer.level) ||
                        (transfer.level && !inter_nodes.insert(nodes[transfer.source]).second))
                        throw std::invalid_argument("mixed transfer violates node-first reduction");
                    if (transfer.elements && filled[transfer.source]) {
                        filled[transfer.destination] = true;
                        groups[{f, transfer.level, transfer.source, transfer.destination}]
                            .push_back(c);
                    }
                }
            }
            begin = end;
        }
    }
    Word previous_frame = gpu_home_none, previous_level = gpu_home_none,
         previous_source = gpu_home_none, send = 0;
    for (const auto& [key, members] : groups) {
        const auto [frame, level, source, target] = key;
        if (frame != previous_frame || level != previous_level || source != previous_source)
            send = 0;
        out.first.push_back(Word(out.runs.size()));
        Word elements = 0;
        for (Word i = 0; i < members.size();) {
            const Word column = members[i];
            const auto c = out.columns[column];
            Word end = i + 1;
            while (end < members.size() && members[end] == members[end - 1] + 1 &&
                   out.columns[members[end]].block == c.block &&
                   out.columns[members[end]].rows == c.rows &&
                   out.columns[members[end]].cols == c.cols &&
                   out.columns[members[end]].leading_dimension == c.leading_dimension &&
                   out.columns[members[end]].offset == c.offset + (end - i) * c.rows)
                ++end;
            out.runs.push_back({column, end - i, source, frame, elements, 0, 0});
            elements += (end - i) * c.rows * c.cols;
            i = end;
        }
        if (elements > capacity - send)
            throw std::invalid_argument("mixed send frame exceeds its staging capacity");
        out.packets.push_back({frame, level, source, target, elements, send});
        send += elements;
        previous_frame = frame;
        previous_level = level;
        previous_source = source;
    }
    out.first.push_back(Word(out.runs.size()));
    for (Word first = 0; first < out.packets.size();) {
        const Word frame = out.packets[first].frame, level = out.packets[first].level;
        std::vector<std::array<Word, 2>> used(nodes.size());
        Word end = first;
        while (end < out.packets.size() && out.packets[end].frame == frame &&
               out.packets[end].level == level) {
            Word next = end + 1;
            while (next < out.packets.size() && out.packets[next].frame == frame &&
                   out.packets[next].level == level &&
                   out.packets[next].source == out.packets[end].source)
                ++next;
            bool fits = true;
            for (Word p = end; p < next; ++p) {
                const auto packet = out.packets[p];
                const auto space = used[packet.target];
                fits &= packet.elements <= capacity - space[0] ||
                        packet.elements <= capacity - space[1];
            }
            if (!fits)
                break;
            for (Word p = end; p < next; ++p) {
                auto& packet = out.packets[p];
                auto& space = used[packet.target];
                packet.receive_slot = packet.elements <= capacity - space[0] ? 0 : 1;
                packet.receive = space[packet.receive_slot];
                space[packet.receive_slot] += packet.elements;
            }
            end = next;
        }
        if (end == first)
            throw std::invalid_argument("mixed packet exceeds both receive slots");
        out.frames[frame].batches.push_back({first, end});
        first = end;
    }
    return out;
}
} // namespace vibemaquis::plan

#pragma once
#include "dmrg/plan/gpu_home_mix_exchange.hpp"

namespace vibemaquis::plan {
struct GpuHomeMixRouteFrame {
    GpuHomeCopyBatch formation, outputs;
    std::vector<GpuHomeCopyBatch> sends;
};
struct GpuHomeMixRoutes {
    GpuHomeCopyRoutes copies;
    std::vector<GpuHomeMixRouteFrame> frames;
};
// Region 22 binds the current dense bank; all request geometry is immutable across execution.
inline GpuHomeMixRoutes gpu_home_mix_routes(const GpuHomeMixExchange& exchange,
                                            std::span<const GpuHomeMixColumnView> columns,
                                            std::span<const GpuHomeSparseMixRun> sparse,
                                            std::span<const Word> positions,
                                            std::span<const Word> packets, Word rank, Word ranks) {
    const Word n = Word(columns.size());
    if (!ranks || rank >= ranks || positions.size() != columns.size() ||
        exchange.columns.size() != columns.size() ||
        packets.size() != exchange.frames.size() * ranks * ranks)
        throw std::invalid_argument("mixed copy routes have inconsistent geometry");
    GpuHomeMixRoutes out;
    out.frames.resize(exchange.frames.size());
    std::vector<Word> column_at(n, gpu_home_none);
    for (Word c = 0; c < n; ++c)
        if (positions[c] != gpu_home_none) {
            if (positions[c] >= n || column_at[positions[c]] != gpu_home_none)
                throw std::invalid_argument("mixed source positions are not unique");
            column_at[positions[c]] = c;
        }
    std::vector<std::vector<GpuHomeMatrixRoute>> partials(exchange.frames.size());
    for (const auto run : sparse) {
        if (run.source != rank)
            continue;
        if (run.column >= n || run.frame >= out.frames.size() || run.position > n ||
            run.columns > n - run.position)
            throw std::invalid_argument("mixed source run exceeds its frame");
        const auto column = columns[run.column];
        Word base = run.offset;
        for (Word to = 0; to < column.reader; ++to)
            base += packets[(run.frame * ranks + rank) * ranks + to];
        for (Word i = 0; i < run.columns; ++i) {
            const Word id = column_at[run.position + i];
            if (id == gpu_home_none)
                throw std::invalid_argument("mixed source run has no dense column");
            const auto dense = exchange.columns[id];
            const bool home = column.reader == rank;
            GpuHomeMatrixRoute route{home ? Word{10} : Word{19},
                                     22,
                                     {(home ? column.offset : base) + i * column.rows, dense.offset,
                                      column.rows, column.cols,
                                      home ? column.leading_dimension : column.rows * run.columns,
                                      dense.leading_dimension}};
            auto& rows = partials[run.frame];
            if (!rows.empty() && rows.back().from_region == route.from_region &&
                rows.back().copy.from + rows.back().copy.rows == route.copy.from &&
                rows.back().copy.to + rows.back().copy.rows == route.copy.to &&
                rows.back().copy.cols == route.copy.cols &&
                rows.back().copy.from_stride == route.copy.from_stride &&
                rows.back().copy.to_stride == route.copy.to_stride &&
                rows.back().copy.rows + route.copy.rows <=
                    std::min(route.copy.from_stride, route.copy.to_stride))
                rows.back().copy.rows += route.copy.rows;
            else
                rows.push_back(route);
        }
    }
    for (Word f = 0; f < out.frames.size(); ++f) {
        auto& frame = out.frames[f];
        frame.formation = out.copies.append(partials[f]);
        for (const auto batch : exchange.frames[f].batches) {
            std::vector<GpuHomeMatrixRoute> requests;
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = exchange.packets[p];
                if (packet.source != rank)
                    continue;
                for (Word r = exchange.first[p]; r < exchange.first[p + 1]; ++r) {
                    const auto run = exchange.runs[r];
                    const auto column = exchange.columns[run.column];
                    requests.push_back(
                        {22,
                         21,
                         {column.offset, packet.send + run.offset, column.rows * run.columns,
                          column.cols, column.leading_dimension, column.rows * run.columns}});
                }
            }
            frame.sends.push_back(out.copies.append(requests));
        }
        std::vector<GpuHomeMatrixRoute> outputs;
        for (const auto copy : exchange.frames[f].outputs[rank])
            outputs.push_back({22, 10, copy});
        frame.outputs = out.copies.append(outputs);
    }
    return out;
}
} // namespace vibemaquis::plan

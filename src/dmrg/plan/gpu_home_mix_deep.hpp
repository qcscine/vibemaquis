#pragma once
#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/gpu_home_mix_sparse.hpp"

namespace vibemaquis::plan {
struct GpuHomeDeepSource {
    Word side = 0, from = 0, rows = 0, cols = 0, stride = 0, transposed = 0;
    VM_PLAN_FN double value(double* const* bases, Word i) const {
        const Word logical_rows = transposed ? cols : rows;
        const Word row = i % logical_rows, col = i / logical_rows;
        return bases[side][from + (transposed ? col + row * stride : row + col * stride)];
    }
};
struct GpuHomeDeepGroup {
    Word first = 0, columns = 0, rows = 0, frame = 0, output = 0, source = 0, depth = 0, weight = 0;
    Word run_first = 0, run_end = 0;
};
struct GpuHomeDeepPack {
    Word group = 0, first = 0, rows = 0, offset = 0, pass = 0;
};
struct GpuHomeDeepPass {
    Word first = 0, end = 0, elements = 0, frame = 0;
};
struct GpuHomeDeepMixCalls {
    Calls calls;
    const GpuHomeDeepSource* sources = nullptr;
    const GpuHomeDeepGroup* groups = nullptr;
    const GpuHomeDeepPack* packs = nullptr;
    const GpuHomeDeepPass* passes = nullptr;
    Word pack_count = 0, pack_bytes = 0;
    std::vector<GpuHomeDeepPass> host_passes;
};
namespace gpu_home_mix_deep_detail {
struct Term {
    Word work = 0, member = 0, group = gpu_home_none;
};
VM_PLAN_FN inline GpuHomeDeepSource source(GpuHomeMixWork w, Word member) {
    return {w.side,          w.from + member * (w.pairs ? w.rows : w.rows * w.cols),
            w.rows,          w.cols,
            w.column_stride, Word(w.transposed)};
}
VM_PLAN_FN inline CallKey key(Term t, const GpuHomeMixWork* work) {
    if (t.group == gpu_home_none)
        return {{gpu_home_none}};
    const auto s = source(work[t.work], t.member);
    return {{t.group, s.side, s.from, s.rows, s.cols, s.stride, s.transposed}};
}
VM_PLAN_FN inline bool equal(CallKey a, CallKey b) {
    return !call_detail::key_before(a, b) && !call_detail::key_before(b, a);
}
} // namespace gpu_home_mix_deep_detail

// One local sum per logical output. Pack canonical orientations together along K, not waves.
template <class Execution, class Scratch, class Arena>
GpuHomeDeepMixCalls gpu_home_deep_mix_calls(const Execution& x, GpuHomeMixBatchView batch,
                                            GpuHomeMixPlanView mixes, GpuHomeMixFrames frames,
                                            const GpuHomeSparseMix& sparse, Word rank,
                                            double* packed, double* send, double* output,
                                            Word capacity, Scratch& scratch, Arena& arena) {
    using namespace gpu_home_mix_deep_detail;
    if (!capacity || batch.shape_count != mixes.column_count || (batch.work_count && !frames.count))
        throw std::invalid_argument("deep mixed work has invalid geometry or workspace");
    if (!mixes.column_count || !batch.work_count)
        return {};
    const Word columns = mixes.column_count, terms = batch.weight_count;
    if (!columns || terms > Word(std::numeric_limits<Index>::max()) ||
        columns > Word(std::numeric_limits<Index>::max()) - 1)
        throw std::overflow_error("deep mixed work exceeds its index range");
    const auto* work = batch.work;
    const auto* original = batch.weights;
    const auto* mixed = mixes.columns;
    const auto* frame_of = frames.columns;
    auto* heads = scratch.template get<Word>(Index(columns));
    auto* group_ids = scratch.template get<Word>(Index(columns));
    each(x, Index(columns), [=] VM_PLAN_FN(Index i) {
        heads[i] = !i || mixed[i].block != mixed[i - 1].block || frame_of[i] != frame_of[i - 1];
    });
    thrust::inclusive_scan(x.policy(), heads, heads + columns, group_ids);
    auto* groups = arena.template get<GpuHomeDeepGroup>(Index(columns));
    x.zero(groups, Index(columns * sizeof(GpuHomeDeepGroup)));
    const auto* shapes = batch.shapes;
    const auto* sparse_positions = sparse.positions;
    const auto* runs = sparse.runs;
    const auto* packet_sizes = sparse.packet_sizes;
    const Word run_count = sparse.count, ranks = mixes.devices;
    each(x, Index(columns), [=] VM_PLAN_FN(Index i) {
        if (!heads[i])
            return;
        Word end = Word(i) + 1;
        while (end < columns && group_ids[end] == group_ids[i])
            ++end;
        const auto s = shapes[i];
        Word count = 0, first = gpu_home_none;
        for (Word j = Word(i); j < end; ++j) {
            const Word at = sparse_positions[rank * columns + j];
            count += at != gpu_home_none;
            first = at < first ? at : first;
        }
        groups[group_ids[i] - 1] = {Word(i), count, s.rows * s.cols, frame_of[i], first};
    });
    each(x, Index(run_count), [=] VM_PLAN_FN(Index i) {
        const auto r = runs[i];
        if (r.source != rank)
            return;
        const Word g = group_ids[r.column] - 1;
        if (!i || runs[i - 1].source != rank || group_ids[runs[i - 1].column] - 1 != g)
            groups[g].run_first = Word(i);
        if (Word(i + 1) == run_count || runs[i + 1].source != rank ||
            group_ids[runs[i + 1].column] - 1 != g)
            groups[g].run_end = Word(i + 1);
    });
    auto* weights_first = scratch.template get<Word>(Index(batch.work_count + 1));
    each(x, Index(batch.work_count),
         [=] VM_PLAN_FN(Index i) { weights_first[i] = work[i].weight; });
    x.copy(weights_first + batch.work_count, &terms, sizeof(Word));
    auto* sorted = scratch.template get<Term>(Index(terms));
    each(x, Index(terms), [=] VM_PLAN_FN(Index i) {
        const Word w =
            Word(action_detail::owner(weights_first, Index(batch.work_count), Word(i), 1));
        sorted[i] = {w, Word(i) - work[w].weight,
                     original[i] != 0 ? group_ids[work[w].column] - 1 : gpu_home_none};
    });
    thrust::stable_sort(x.policy(), sorted, sorted + terms, [=] VM_PLAN_FN(Term a, Term b) {
        return call_detail::key_before(key(a, work), key(b, work));
    });
    auto* source_heads = scratch.template get<Word>(Index(terms + 1));
    auto* source_ids = scratch.template get<Word>(Index(terms + 1));
    x.zero(source_heads, sizeof(Word));
    each(x, Index(terms), [=] VM_PLAN_FN(Index i) {
        source_heads[i + 1] = sorted[i].group != gpu_home_none &&
                              (!i || !equal(key(sorted[i - 1], work), key(sorted[i], work)));
    });
    thrust::inclusive_scan(x.policy(), source_heads, source_heads + terms + 1, source_ids);
    auto* source_first = scratch.template get<Word>(Index(terms + 1));
    x.zero(source_first, sizeof(Word));
    each(x, Index(terms), [=] VM_PLAN_FN(Index i) {
        if (source_heads[i + 1]) {
            const Word id = source_ids[i + 1] - 1;
            source_first[id] = Word(i);
            if (!i || sorted[i - 1].group != sorted[i].group)
                groups[sorted[i].group].source = id;
        }
        if (sorted[i].group != gpu_home_none &&
            (Word(i + 1) == terms || sorted[i + 1].group == gpu_home_none))
            source_first[source_ids[terms]] = Word(i + 1);
    });
    each(x, Index(terms), [=] VM_PLAN_FN(Index i) {
        if (sorted[i].group != gpu_home_none &&
            (Word(i + 1) == terms || sorted[i + 1].group != sorted[i].group))
            groups[sorted[i].group].depth = source_ids[i + 1] - groups[sorted[i].group].source;
    });
    auto* sizes = scratch.template get<Word>(Index(columns + 1));
    auto* positions = scratch.template get<Word>(Index(columns + 1));
    auto* tile_sizes = scratch.template get<Word>(Index(columns + 1));
    auto* tile_first = scratch.template get<Word>(Index(columns + 1));
    auto* error = scratch.template get<Word>(1);
    x.zero(error, sizeof(Word));
    each(x, Index(columns + 1), [=] VM_PLAN_FN(Index i) {
        sizes[i] = tile_sizes[i] = 0;
        if (Word(i) >= group_ids[columns - 1] || !groups[i].depth)
            return;
        const auto g = groups[i];
        if (g.depth > capacity || g.columns > gpu_home_none / g.depth) {
            atomic_max(error, Word{1});
            return;
        }
        sizes[i] = g.depth * g.columns;
        const Word step = capacity / g.depth;
        tile_sizes[i] = g.rows / step + Word(g.rows % step != 0);
    });
    thrust::exclusive_scan(x.policy(), sizes, sizes + columns + 1, positions);
    thrust::exclusive_scan(x.policy(), tile_sizes, tile_sizes + columns + 1, tile_first);
    auto* summary = scratch.template get<Word>(4);
    each(x, 1, [=] VM_PLAN_FN(Index) {
        Word payload = 0;
        for (Word i = 0; i < group_ids[columns - 1]; ++i) {
            const auto g = groups[i];
            if ((g.rows && g.depth > (gpu_home_none - payload) / g.rows) ||
                positions[i + 1] < positions[i] || tile_first[i + 1] < tile_first[i])
                atomic_max(error, Word{1});
            else
                payload += g.rows * g.depth;
        }
        summary[0] = source_ids[terms];
        summary[1] = positions[columns];
        summary[2] = tile_first[columns];
        summary[3] = *error || payload > gpu_home_none / sizeof(double) ? gpu_home_none : payload;
    });
    const auto counts = x.read(summary, 4);
    if (counts[3] == gpu_home_none ||
        counts[1] > Word(std::numeric_limits<Index>::max() / sizeof(double)) ||
        counts[2] > Word(std::numeric_limits<Index>::max() / action_detail::gemm_words))
        throw std::overflow_error("deep formation coefficients or K workspace exceed bounds");
    auto* sources = arena.template get<GpuHomeDeepSource>(Index(counts[0]));
    auto* coefficients = arena.template get<double>(Index(counts[1]));
    x.zero(coefficients, Index(counts[1] * sizeof(double)));
    each(x, Index(columns), [=] VM_PLAN_FN(Index i) { groups[i].weight = positions[i]; });
    each(x, Index(counts[0]), [=] VM_PLAN_FN(Index i) {
        const auto t = sorted[source_first[i]];
        sources[i] = source(work[t.work], t.member);
        const auto g = groups[t.group];
        for (Word j = source_first[i]; j < source_first[i + 1]; ++j) {
            const auto a = sorted[j];
            const Word at =
                g.weight + Word(i) - g.source +
                (sparse_positions[rank * columns + work[a.work].column] - g.output) * g.depth;
            coefficients[at] = sum(coefficients[at], original[work[a.work].weight + a.member]);
        }
    });
    const Word tiles = counts[2];
    auto* packs = arena.template get<GpuHomeDeepPack>(Index(tiles));
    auto* passes = arena.template get<GpuHomeDeepPass>(Index(tiles));
    x.zero(passes, Index(tiles * sizeof(GpuHomeDeepPass)));
    each(x, Index(columns), [=] VM_PLAN_FN(Index i) {
        if (!groups[i].depth)
            return;
        const auto g = groups[i];
        const Word step = capacity / g.depth;
        for (Word t = tile_first[i]; t < tile_first[i + 1]; ++t) {
            const Word first = (t - tile_first[i]) * step;
            packs[t] = {Word(i), first, step < g.rows - first ? step : g.rows - first};
        }
    });
    each(x, 1, [=] VM_PLAN_FN(Index) {
        Word count = 0;
        for (Word i = 0; i < tiles; ++i) {
            auto& p = packs[i];
            const auto g = groups[p.group];
            const Word elements = p.rows * g.depth;
            if (!count || passes[count - 1].frame != g.frame ||
                elements > capacity - passes[count - 1].elements)
                passes[count++] = {i, i, 0, g.frame};
            auto& pass = passes[count - 1];
            p.offset = pass.elements;
            p.pass = count - 1;
            pass.elements += elements;
            pass.end = i + 1;
        }
    });
    auto* row_counts = scratch.template get<Word>(Index(tiles + 1));
    auto* row_first = scratch.template get<Word>(Index(tiles + 1));
    x.zero(row_counts + tiles, sizeof(Word));
    each(x, Index(tiles), [=] VM_PLAN_FN(Index i) {
        const auto g = groups[packs[i].group];
        row_counts[i] = 3 * (g.run_end - g.run_first);
    });
    thrust::exclusive_scan(x.policy(), row_counts, row_counts + tiles + 1, row_first);
    const Word formation_rows = x.read(row_first + tiles);
    const Word rows = formation_rows;
    if (rows > Word(std::numeric_limits<Index>::max()) / action_detail::gemm_words)
        throw std::overflow_error("sparse formation call rows exceed their index range");
    auto* gemms = scratch.template get<Word>(Index(rows * action_detail::gemm_words));
    auto* labels = scratch.template get<Word>(Index(rows * 2));
    x.zero(gemms, Index(rows * action_detail::gemm_words * sizeof(Word)));
    each(x, Index(tiles), [=] VM_PLAN_FN(Index i) {
        const auto p = packs[i];
        const auto g = groups[p.group];
        for (Word run = g.run_first; run < g.run_end; ++run) {
            const auto r = runs[run];
            const auto c = mixed[r.column];
            Word base = r.offset;
            for (Word dst = 0; dst < c.reader; ++dst)
                base += packet_sizes[(g.frame * ranks + rank) * ranks + dst];
            const Word ld = c.reader == rank ? c.leading_dimension : c.rows * r.columns;
            const Word out = c.reader == rank ? c.offset : base;
            Word first = p.first, left = p.rows;
            for (Word part = 0; part < 3; ++part) {
                const Word row = first % c.rows, col = first / c.rows;
                Word height = 0, batch = 0;
                if (left) {
                    if (row || left < c.rows) {
                        height = left < c.rows - row ? left : c.rows - row;
                        batch = 1;
                    } else {
                        height = c.rows;
                        batch = left / c.rows;
                    }
                }
                const Word at = row_first[i] + 3 * (run - g.run_first) + part;
                labels[2 * at] = p.pass;
                labels[2 * at + 1] = 2 * g.frame;
                const Word words[]{0,
                                   height,
                                   r.columns,
                                   g.depth,
                                   0,
                                   action_detail::left_arena,
                                   p.offset + first - p.first,
                                   p.rows,
                                   c.rows,
                                   action_detail::weights_arena,
                                   g.weight + (r.position - g.output) * g.depth,
                                   g.depth,
                                   0,
                                   c.reader == rank ? action_detail::mix_arena
                                                    : action_detail::right_arena,
                                   out + row + col * ld,
                                   c.rows,
                                   ld,
                                   batch,
                                   0,
                                   0};
                for (Word j = 0; j < action_detail::gemm_words; ++j)
                    gemms[at * action_detail::gemm_words + j] = words[j];
                first += height * batch;
                left -= height * batch;
            }
        }
    });
    ActionShare emitted;
    emitted.gemms[0] = gemms;
    emitted.gemm_count[0] = Index(rows);
    emitted.call_labels = labels;
    for (auto& f : emitted.chunk_first)
        f = {0};
    ActionArenas bases{};
    bases[action_detail::left_arena] = packed;
    bases[action_detail::right_arena] = send;
    bases[action_detail::weights_arena] = coefficients;
    bases[action_detail::mix_arena] = output;
    auto calls = action_calls(x, emitted, bases, scratch);
    const Word entries = calls.keys.empty() ? 0 : Word(calls.first.back() + calls.count.back());
    auto** a = reinterpret_cast<const double**>(arena.template get<Word>(Index(entries)));
    auto** b = reinterpret_cast<const double**>(arena.template get<Word>(Index(entries)));
    auto** c = reinterpret_cast<double**>(arena.template get<Word>(Index(entries)));
    x.copy(a, calls.a, Index(entries * sizeof(double*)));
    x.copy(b, calls.b, Index(entries * sizeof(double*)));
    x.copy(c, calls.c, Index(entries * sizeof(double*)));
    calls.a = a;
    calls.b = b;
    calls.c = c;
    auto host_passes = x.read(passes, Index(tiles));
    while (!host_passes.empty() && host_passes.back().end == 0)
        host_passes.pop_back();
    return {
        std::move(calls),      sources, groups, packs, passes, tiles, counts[3] * sizeof(double),
        std::move(host_passes)};
}
} // namespace vibemaquis::plan

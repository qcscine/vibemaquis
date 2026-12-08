#pragma once
#include "dmrg/plan/operand_homes.hpp"
#include "dmrg/plan/route_pieces.hpp"

namespace vibemaquis::plan {
template <class Execution, class Arena, class T>
const T* route_table(const Execution& x, const std::vector<T>& values, Arena& scratch) {
    auto* p = scratch.template get<T>(Index(values.size()));
    x.copy(p, values.data(), Index(values.size() * sizeof(T)));
    return p;
}
template <class Execution, class Arena>
HomeDeviceView place_homes(const Execution& x, const OperandHomes& h, Arena& scratch) {
    return {route_table(x, h.slabs, scratch),  route_table(x, h.block_first, scratch),
            route_table(x, h.blocks, scratch), Index(h.slabs.size() / 6),
            route_table(x, h.first, scratch),  route_table(x, h.run_end, scratch)};
}
struct RouteSegment {
    Word from = 0, to = 0, rows = 0, columns = 0, source_ld = 0, target_ld = 0;
    Word source = 0, receiver = 0, mode = 0;
    Word group_first = 0, group_size = 1; // fixed, canonical target, canonical source
};
struct SegmentRoutes {
    const RouteSegment* segments = nullptr;
    Index count = 0;
    const Word* cuts = nullptr;
    Word rank = 0, ranks = 0;
    bool coalesce = false;
    template <class Emit>
    VM_PLAN_FN void column(Index segment, Word col, Emit emit) const {
        const auto b = segments[segment];
        const Word from = b.from + col * b.source_ld, to = b.to + col * b.target_ld;
        const Word begin = b.mode == 1 ? to : from;
        const Word loops = b.mode == 0 ? 1 : ranks;
        for (Word peer = 0; peer < loops; ++peer) {
            const Word low = b.mode == 0 ? 0 : (begin > cuts[peer] ? begin : cuts[peer]) - begin;
            const Word high =
                b.mode == 0 ? b.rows
                            : (begin + b.rows < cuts[peer + 1] ? begin + b.rows : cuts[peer + 1]);
            if (b.mode != 0 && high <= begin + low)
                continue;
            const Word n = b.mode == 0 ? b.rows : high - begin - low;
            const Word source = b.mode == 2 ? peer : b.source;
            const Word receiver = b.mode == 1 ? peer : b.receiver;
            const Word f = from + low - (b.mode == 2 ? cuts[peer] : 0);
            const Word t = to + low - (b.mode == 1 ? cuts[peer] : 0);
            if (source == rank)
                emit(receiver, RoutePiece{f, n, t});
            if (receiver == rank)
                emit(ranks + source, RoutePiece{f, n, t});
        }
    }
    template <class Execution, class Arena>
    RoutePieces pieces(const Execution& x, Arena& scratch) const {
        const auto me = *this;
        auto* first = scratch.template get<Word>(count + 1);
        each(x, count + 1, [=] VM_PLAN_FN(Index i) {
            first[i] = i < me.count && me.segments[i].group_first == Word(i)
                           ? me.segments[i].columns * me.segments[i].group_size
                           : 0;
        });
        thrust::exclusive_scan(x.policy(), first, first + count + 1, first);
        const Index columns = Index(x.read(first + count));
        auto* segment = scratch.template get<Word>(columns);
        x.zero(segment, columns * Index(sizeof(Word)));
        each(x, count, [=] VM_PLAN_FN(Index i) {
            if (me.segments[i].columns != 0 && me.segments[i].group_first == Word(i))
                segment[first[i]] = Word(i);
        });
        thrust::inclusive_scan(x.policy(), segment, segment + columns, segment,
                               thrust::maximum<Word>{});
        auto* at = scratch.template get<Word>(columns + 1);
        each(x, columns + 1, [=] VM_PLAN_FN(Index i) {
            Word n = 0;
            if (i < columns)
                me.column(Index(segment[i] +
                                (Word(i) - first[segment[i]]) % me.segments[segment[i]].group_size),
                          (Word(i) - first[segment[i]]) / me.segments[segment[i]].group_size,
                          [&](Word, RoutePiece) { ++n; });
            at[i] = n;
        });
        thrust::exclusive_scan(x.policy(), at, at + columns + 1, at);
        const Index n = Index(x.read(at + columns));
        auto out = route_storage(x, n, scratch);
        each(x, columns, [=] VM_PLAN_FN(Index i) {
            Word next = at[i];
            me.column(Index(segment[i] +
                            (Word(i) - first[segment[i]]) % me.segments[segment[i]].group_size),
                      (Word(i) - first[segment[i]]) / me.segments[segment[i]].group_size,
                      [&](Word key, RoutePiece p) {
                          out.keys[next] = key;
                          out.rows[next++] = p;
                      });
        });
        return group_routes(x, out, 2 * ranks, coalesce, scratch);
    }
};

struct SourceHomeRoutes {
    HomeDeviceView homes;
    const Word *slabs = nullptr, *first = nullptr, *count = nullptr;
    Index slab_count = 0;
    const Word* sub = nullptr;
    Word rank = 0, ranks = 0;
    template <class Execution, class Arena>
    RoutePieces pieces(const Execution& x, Arena& scratch) const {
        const auto me = *this;
        const Index ranges = Index(ranks) * slab_count;
        auto* members = scratch.template get<Word>(ranges + 1);
        auto* sizes = scratch.template get<Word>(ranges);
        auto* keys = scratch.template get<Word>(ranges);
        auto* target = scratch.template get<Word>(ranges);
        auto* home_slab = scratch.template get<Word>(ranges);
        each(x, ranges + 1, [=] VM_PLAN_FN(Index i) {
            if (i == ranges) {
                members[i] = 0;
                return;
            }
            const Word n = me.sub != nullptr ? me.sub[i * 3 + 2] : me.count[i];
            const Word* sl = me.slabs + (i % me.slab_count) * 6;
            home_slab[i] = me.homes.slab_at(sl[5]);
            members[i] = n;
            sizes[i] = sl[2] * sl[3] * n;
            keys[i] = Word(i / me.slab_count);
        });
        thrust::exclusive_scan_by_key(x.policy(), keys, keys + ranges, sizes, target);
        thrust::exclusive_scan(x.policy(), members, members + ranges + 1, members);
        const Index n = Index(x.read(members + ranges));
        auto* segments = scratch.template get<RouteSegment>(n);
        each(x, n, [=] VM_PLAN_FN(Index i) {
            const Index q = route_row(members, ranges, Word(i));
            const Word* sl = me.slabs + (q % me.slab_count) * 6;
            const Word f = me.sub != nullptr ? me.sub[q * 3 + 1] : me.first[q];
            const Word height = me.sub != nullptr ? me.sub[q * 3 + 2] : me.count[q];
            const Word m = Word(i) - members[q];
            const auto h = me.homes.in_slab(home_slab[q], sl[5] + sl[2] * (f + m));
            const Word to = me.sub != nullptr ? me.sub[q * 3] : target[q];
            segments[i] = {h.offset, to + sl[2] * m, sl[2],  sl[3],
                           h.ld,     sl[2] * height, h.rank, Word(q / me.slab_count),
                           0,        members[q],     height};
        });
        return SegmentRoutes{segments, n, nullptr, rank, ranks, true}.pieces(x, scratch);
    }
};

struct TrimHomeRoutes {
    HomeDeviceView homes;
    const Word* blocks = nullptr;
    Index block_count = 0;
    const Word* cuts = nullptr;
    Word rank = 0, ranks = 0;
    template <class Execution, class Arena>
    RoutePieces pieces(const Execution& x, Arena& scratch) const {
        const auto me = *this;
        auto* first = scratch.template get<Word>(block_count + 1);
        auto* home_slab = scratch.template get<Word>(block_count);
        auto* error = scratch.template get<Word>(1);
        x.zero(error, Index(sizeof(Word)));
        each(x, block_count + 1, [=] VM_PLAN_FN(Index i) {
            if (i == me.block_count) {
                first[i] = 0;
                return;
            }
            const Word* b = me.blocks + i * 9;
            if (b[6] != 0 || b[7] != as_word(1.0)) {
                atomic_add(error, Word{1});
                first[i] = 0;
                return;
            }
            const Word s = me.homes.slab_at(b[0]);
            const Word rows = me.homes.slabs[s * 6 + 2];
            home_slab[i] = s;
            first[i] = ((b[0] - me.homes.slabs[s * 6 + 5]) % rows + b[4] * b[8] + rows - 1) / rows;
        });
        thrust::exclusive_scan(x.policy(), first, first + block_count + 1, first);
        const Index n = Index(x.read(first + block_count));
        auto* segments = scratch.template get<RouteSegment>(n);
        each(x, n, [=] VM_PLAN_FN(Index i) {
            const Index q = route_row(first, me.block_count, Word(i));
            const Word* b = me.blocks + q * 9;
            const Word s = home_slab[q], rows = me.homes.slabs[s * 6 + 2];
            const Word row = (b[0] - me.homes.slabs[s * 6 + 5]) % rows;
            const Word m = Word(i) - first[q];
            const Word skip = m == 0 ? 0 : rows - row + (m - 1) * rows;
            const Word take =
                (rows - (m == 0 ? row : 0) < b[4] * b[8] - skip ? rows - (m == 0 ? row : 0)
                                                                : b[4] * b[8] - skip);
            const auto h = me.homes.in_slab(s, b[0] + skip);
            segments[i] = {h.offset,
                           b[1] + skip,
                           take,
                           b[5],
                           h.ld,
                           b[3],
                           h.rank,
                           0,
                           1,
                           first[q],
                           first[q + 1] - first[q]};
        });
        auto out = SegmentRoutes{segments, n, cuts, rank, ranks, true}.pieces(x, scratch);
        out.error = error;
        return out;
    }
};

struct UnreadHomeRoutes {
    HomeDeviceView homes;
    const Word* cuts = nullptr;
    Index members = 0;
    Word rank = 0, ranks = 0;
    template <class Execution, class Arena>
    RoutePieces pieces(const Execution& x, Arena& scratch) const {
        const auto me = *this;
        auto* segments = scratch.template get<RouteSegment>(members);
        each(x, members, [=] VM_PLAN_FN(Index i) {
            const Index q = route_row(me.homes.base, me.homes.slab_count, Word(i));
            const auto b = me.homes.blocks[i];
            const Word* sl = me.homes.slabs + q * 6;
            const Word m = Word(i) - me.homes.base[q];
            segments[i] = {sl[5] + sl[2] * m,
                           b.offset,
                           sl[2],
                           b.unread ? sl[3] : 0,
                           sl[2] * sl[4],
                           b.ld,
                           0,
                           b.rank,
                           2,
                           Word(i),
                           1};
        });
        return SegmentRoutes{segments, members, cuts, rank, ranks, false}.pieces(x, scratch);
    }
};
} // namespace vibemaquis::plan

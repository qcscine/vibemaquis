#pragma once
#include "dmrg/plan/memory.hpp"
#include "dmrg/plan/route_pieces.hpp"
#include <algorithm>
#include <vector>

namespace vibemaquis::plan {
struct ExchangeLists {
    const RoutePiece* rows = nullptr;
    const Word* first = nullptr;
    Word ranks = 0;
    Index count = 0;
};
struct ExchangeBatchPlan {
    Word ranks = 0;
    RoutePieces routes;
    Word rank = 0, cap = 0, limit = 0;
    Word *counts = nullptr, *offsets = nullptr, *fragment = nullptr, *batch_first = nullptr;
    std::vector<Word> host;
    [[nodiscard]] Word at(Word batch, Word direction, Word peer, Word field) const {
        return host[2 + batch * 4 * ranks + direction * 2 * ranks + peer * 2 + field];
    }
    [[nodiscard]] Word pieces(Word batch, Word direction) const {
        Word n = 0;
        for (Word e = 0; e < ranks; ++e)
            n += at(batch, direction, e, 0);
        return n;
    }
};
struct ExchangeListRoutes {
    ExchangeLists lists;
    template <class Execution, class Arena>
    RoutePieces pieces(const Execution& x, Arena& scratch) const {
        auto out = route_storage(x, lists.count, scratch);
        const auto l = lists;
        each(x, lists.count, [=] VM_PLAN_FN(Index i) {
            out.keys[i] = Word(route_row(l.first, Index(2 * l.ranks), Word(i)));
            out.rows[i] = l.rows[i];
        });
        return out;
    }
};
struct JoinedExchangeRoutes {
    RoutePieces a, b;
    Word ranks = 0;
    template <class Execution, class Arena>
    RoutePieces pieces(const Execution& x, Arena& scratch) const {
        auto out = route_storage(x, a.count + b.count, scratch);
        const auto left = a, right = b;
        each(x, out.count, [=] VM_PLAN_FN(Index i) {
            const auto src = i < left.count ? left : right;
            const Index q = i < left.count ? i : i - left.count;
            out.keys[i] = src.keys[q];
            out.rows[i] = src.rows[q];
        });
        return group_routes(x, out, 2 * ranks, false, scratch);
    }
};

template <class Execution, class Arena, class Routes>
ExchangeBatchPlan count_route_exchange(const Execution& x, Routes routes, Word ranks, Word rank,
                                       Word cap, Word max_peer_elements, Arena& scratch) {
    ExchangeBatchPlan out;
    out.ranks = ranks;
    out.rank = rank;
    out.cap = cap;
    const Word colors = (ranks + exchange_peer_slots - 1U) / exchange_peer_slots;
    out.limit = std::max<Word>((max_peer_elements + cap - 1) / cap, 1) * colors;
    out.routes = routes.pieces(x, scratch);
    const auto entries = out.routes;
    const Word R = ranks, B = out.limit;
    const Index n = entries.count;
    auto* offsets = scratch.template get<Word>(n);
    auto* lengths = scratch.template get<Word>(n);
    auto* fragment = scratch.template get<Word>(n);
    auto* sizes = scratch.template get<Word>(n);
    each(x, n, [=] VM_PLAN_FN(Index i) { sizes[i] = entries.rows[i].size; });
    thrust::exclusive_scan_by_key(x.policy(), entries.keys, entries.keys + n, sizes, offsets);
    each(x, n, [=] VM_PLAN_FN(Index i) {
        const Word key = entries.keys[i], size = sizes[i];
        lengths[i] = size == 0         ? 0
                     : key % R == rank ? Word(key / R != 0)
                                       : (offsets[i] % cap + size + cap - 1) / cap;
    });
    thrust::exclusive_scan_by_key(x.policy(), entries.keys, entries.keys + n, lengths, fragment);
    auto* counts = scratch.template get<Word>(Index(3 + B * 4 * R + 2 * R));
    auto* first = scratch.template get<Word>(Index(B * 2 * R));
    x.zero(counts, Index((3 + B * 4 * R + 2 * R) * sizeof(Word)));
    if (entries.error != nullptr)
        x.copy(counts, entries.error, Index(sizeof(Word)));
    each(x, Index(B * 2 * R), [=] VM_PLAN_FN(Index i) { first[i] = ~Word{0}; });
    each(x, n, [=] VM_PLAN_FN(Index i) {
        const Word key = entries.keys[i], direction = key / R, peer = key % R;
        const Word size = sizes[i];
        if (size == 0)
            return;
        atomic_add(counts + 3 + B * 4 * R + key, Word{1});
        if (peer == rank) {
            if (direction != 0)
                atomic_add(counts + 2 + B * 4 * R, Word{1});
            return;
        }
        for (Word done = 0, piece = 0; done < size; ++piece) {
            const Word at = offsets[i] + done;
            const Word batch = (at / cap) * colors + ((rank + peer) % R) / exchange_peer_slots;
            const Word take = (size - done < cap - at % cap ? size - done : cap - at % cap);
            if (batch >= B) {
                atomic_add(counts, Word{1});
                return;
            }
            const Word row = 2 + batch * 4 * R + direction * 2 * R + peer * 2;
            atomic_add(counts + row, Word{1});
            atomic_add(counts + row + 1, take);
            atomic_min(first + batch * 2 * R + key, fragment[i] + piece);
            atomic_max(counts + 1, batch + 1);
            done += take;
        }
    });
    out.counts = counts;
    out.offsets = offsets;
    out.fragment = fragment;
    out.batch_first = first;
    return out;
}

template <class Execution, class Arena>
void emit_route_exchange(const Execution& x, const ExchangeBatchPlan& plan,
                         const std::vector<Word*>& packing, const std::vector<Word*>& unpacking,
                         Word* self, Arena& scratch) {
    const Word R = plan.ranks, rank = plan.rank, cap = plan.cap, batches = plan.host[1];
    const Word colors = (R + exchange_peer_slots - 1U) / exchange_peer_slots;
    auto** tables = scratch.template get<Word*>(Index(2 * batches));
    x.copy(tables, packing.data(), Index(batches * sizeof(Word*)));
    x.copy(tables + batches, unpacking.data(), Index(batches * sizeof(Word*)));
    const auto entries = plan.routes;
    const Word *counts = plan.counts, *offsets = plan.offsets, *fragment = plan.fragment,
               *first = plan.batch_first;
    each(x, entries.count, [=] VM_PLAN_FN(Index i) {
        const auto row = entries.rows[i];
        const Word key = entries.keys[i], direction = key / R, peer = key % R;
        if (peer == rank) {
            if (direction != 0 && row.size != 0 && self != nullptr) {
                const Word at = fragment[i] * 3;
                self[at] = row.from;
                self[at + 1] = row.size;
                self[at + 2] = row.to;
            }
            return;
        }
        for (Word done = 0, piece = 0; done < row.size; ++piece) {
            const Word at = offsets[i] + done, slot = at % cap;
            const Word batch = (at / cap) * colors + ((rank + peer) % R) / exchange_peer_slots;
            const Word peer_slot = ((rank + peer) % R) % exchange_peer_slots;
            const Word take = (row.size - done < cap - slot ? row.size - done : cap - slot);
            Word prior = 0;
            for (Word e = 0; e < peer; ++e)
                prior += counts[2 + batch * 4 * R + direction * 2 * R + e * 2];
            const Word pos = 3 * (prior + fragment[i] + piece - first[batch * 2 * R + key]);
            Word* target = tables[direction * batches + batch];
            target[pos] = direction == 0 ? row.from + done : peer_slot * cap + slot;
            target[pos + 1] = take;
            target[pos + 2] = direction == 0 ? peer_slot * cap + slot : row.to + done;
            done += take;
        }
    });
}

template <class Execution, class Arena>
ExchangeLists exchange_lists(const Execution& x, const std::vector<std::vector<Word>>& send,
                             const std::vector<std::vector<Word>>& receive, Arena& scratch) {
    const Word R = Word(send.size());
    std::vector<Word> first(2 * R + 1, 0), flat;
    for (Word d = 0; d < 2; ++d)
        for (Word e = 0; e < R; ++e) {
            const auto& list = d == 0 ? send[e] : receive[e];
            flat.insert(flat.end(), list.begin(), list.end());
            first[d * R + e + 1] = Word(flat.size() / 3);
        }
    auto* rows = scratch.template get<Word>(Index(flat.size()));
    auto* prefix = scratch.template get<Word>(Index(first.size()));
    x.copy(rows, flat.data(), Index(flat.size() * sizeof(Word)));
    x.copy(prefix, first.data(), Index(first.size() * sizeof(Word)));
    return {reinterpret_cast<const RoutePiece*>(rows), prefix, R, Index(flat.size() / 3)};
}

template <class Execution>
void read_exchange(const Execution& x, ExchangeBatchPlan& plan) {
    plan.host = x.read(plan.counts, Index(3 + plan.limit * 4 * plan.ranks + 2 * plan.ranks));
    if (plan.host[0] != 0)
        throw std::logic_error("invalid device exchange route (source/destination element bound)");
}
} // namespace vibemaquis::plan

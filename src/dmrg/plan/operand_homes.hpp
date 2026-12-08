#pragma once

#include "dmrg/plan/action_share.hpp"
#include "dmrg/plan/execution.hpp"
#include "dmrg/plan/route_pieces.hpp"
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/reverse_iterator.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace vibemaquis::plan {

// A logical slab member's canonical home. Extra readers retain their work-pack copies.
struct OperandHomes {
    using Word = std::uint64_t;
    struct Block {
        Word rank = 0, offset = 0, ld = 0;
        bool unread = false;
    };
    std::vector<Word> slabs, first, block_first, elements, run_end;
    std::vector<Block> blocks;
    [[nodiscard]] bool empty() const { return slabs.empty(); }
    struct Location {
        Word rank, offset, ld, available;
    };
    [[nodiscard]] Location locate(Word at) const {
        auto it = std::upper_bound(first.begin(), first.end(), at,
                                   [&](Word a, Word s) { return a < slabs[s * 6 + 5]; });
        if (it == first.begin())
            throw std::logic_error("home source precedes its first slab");
        const Word s = *--it;
        const Word* sl = slabs.data() + s * 6;
        const Word ld = sl[2] * sl[4], delta = at - sl[5];
        if (ld == 0 || delta >= ld * sl[3])
            throw std::logic_error("home source lies outside its slab");
        const Word member = (delta % ld) / sl[2], row = delta % sl[2], col = delta / ld;
        const auto& b = blocks[block_first[s] + member];
        return {b.rank, b.offset + row + col * b.ld, b.ld,
                sl[2] * (run_end[block_first[s] + member] - member) - row};
    }
    template <class F>
    void split(Word at, Word count, F&& emit) const {
        while (count != 0) {
            const auto b = locate(at);
            const Word n = std::min(count, b.available);
            emit(b.rank, b.offset, n);
            at += n;
            count -= n;
        }
    }
};

// Batch new metadata downloads through pinned storage and an existing planner read.
struct HomeDownloads {
    struct Span {
        void* target;
        const void* source;
        Index bytes;
    };
    std::vector<Span> spans;
    Index bytes = 0;
    const unsigned char* staged = nullptr;
    void add(void* target, const void* source, Index count) {
        if (count == 0)
            return;
        spans.push_back({target, source, count});
        bytes += count;
    }
    template <class Execution>
    void queue(const Execution& x, void* pinned) {
        auto* at = static_cast<unsigned char*>(pinned);
        staged = at;
        for (const auto& span : spans) {
            x.copy(at, span.source, span.bytes);
            at += span.bytes;
        }
    }
    void finish() const {
        const auto* at = staged;
        for (const auto& span : spans) {
            std::memcpy(span.target, at, std::size_t(span.bytes));
            at += span.bytes;
        }
    }
};

struct HomeDeviceView {
    const Word* slabs = nullptr;
    const Word* base = nullptr;
    const OperandHomes::Block* blocks = nullptr;
    Index slab_count = 0;
    const Word* first = nullptr;
    const Word* run_end = nullptr;
    VM_PLAN_FN Word slab_at(Word at) const {
        const auto rows = slabs, order = first;
        const auto begin = thrust::make_transform_iterator(
            thrust::counting_iterator<Index>(0),
            [=] VM_PLAN_FN(Index i) { return rows[order[i] * 6 + 5]; });
        const auto end = thrust::upper_bound(thrust::seq, begin, begin + slab_count, at) - begin;
        return first[end - 1];
    }

    VM_PLAN_FN OperandHomes::Location in_slab(Word s, Word at) const {
        const Word* sl = slabs + s * 6;
        const Word ld = sl[2] * sl[4], delta = at - sl[5];
        const Word member = delta % ld / sl[2], row = delta % sl[2], col = delta / ld;
        const auto b = blocks[base[s] + member];
        return {b.rank, b.offset + row + col * b.ld, b.ld,
                sl[2] * (run_end[base[s] + member] - member) - row};
    }
    VM_PLAN_FN OperandHomes::Location locate(Word at) const { return in_slab(slab_at(at), at); }
};

// Derive reader stacks from the device parts; host downloads are consumed by the share's
// existing synchronization, so home planning introduces no host wait.
template <class Execution, class Arena>
std::array<OperandHomes, 2>
work_homes(const Execution& x, std::span<const Word> words, const ActionPlan& p,
           const ActionParts& parts, Word ranks, int moving_side, Arena& scratch,
           std::array<HomeDeviceView, 2>* device = nullptr, HomeDownloads* downloads = nullptr) {
    const Index members = p.slab_members;
    const Index left_slabs = p.slabs[0].count;
    const Word* slab_position = parts.slab_position;
    auto* readers = scratch.template get<Word>(Index(ranks) * members);
    x.zero(readers, Index(ranks) * members * Index(sizeof(Word)));
    const Word* rows = parts.parts;
    each(x, parts.count, [=] VM_PLAN_FN(Index q) {
        const Word* a = rows + q * action_detail::part_words;
        const auto v = action_detail::record_view(p, a[0]);
        for (Word side = 0; side < 2; ++side) {
            if (side != v.right_first && (a[4] & (side == 0 ? 2U : 1U)) != 0U)
                continue;
            const Word slab = v.record[2 + side];
            const Word base = slab_position[(side == 0 ? 0 : left_slabs) + Index(slab)];
            const Word first = side == 0 ? a[1] : a[3];
            for (Word m = first; m < first + a[2]; ++m) {
#if defined(__CUDA_ARCH__)
                atomicOr(reinterpret_cast<unsigned long long*>(readers + Index(a[8]) * members +
                                                               base + m),
                         1ULL);
#else
                readers[Index(a[8]) * members + base + m] = 1;
#endif
            }
        }
    });
    auto* offsets = scratch.template get<Word>(Index(ranks) * members);
    auto* strides = scratch.template get<Word>(Index(ranks) * members);
    auto* elements = scratch.template get<Word>(Index(2 * ranks));
    const Index slab_count = p.slabs[0].count + p.slabs[1].count;
    auto* member_slab = scratch.template get<Word>(members);
    each(x, members, [=] VM_PLAN_FN(Index i) {
        member_slab[i] = Word(route_row(slab_position, slab_count, Word(i)));
    });
    const Index entries = Index(ranks) * members;
    auto* head = scratch.template get<Word>(entries);
    auto* end = scratch.template get<Word>(entries);
    auto* group = scratch.template get<Word>(entries);
    auto* weight = scratch.template get<Word>(entries);
    auto* prefix = scratch.template get<Word>(entries);
    each(x, entries, [=] VM_PLAN_FN(Index i) {
        const Index m = i % members, d = i / members;
        const Word slab = member_slab[m];
        const Word side = slab >= Word(left_slabs);
        const Word* sl = p.slabs[side].rows + (Index(slab) - (side != 0 ? left_slabs : 0)) * 6;
        const bool active = readers[i] != 0;
        head[i] = Word(m) == slab_position[slab] || !active || readers[i - 1] == 0 ? Word(i) : 0;
        end[i] = Word(m + 1) == slab_position[slab + 1] || !active || readers[i + 1] == 0
                     ? Word(i + 1)
                     : ~Word{0};
        group[i] = Word(d) * 2 + side;
        weight[i] = active ? sl[2] * sl[3] : 0;
    });
    thrust::inclusive_scan(x.policy(), head, head + entries, head, thrust::maximum<Word>{});
    thrust::inclusive_scan(x.policy(), thrust::make_reverse_iterator(end + entries),
                           thrust::make_reverse_iterator(end),
                           thrust::make_reverse_iterator(end + entries), thrust::minimum<Word>{});
    thrust::exclusive_scan_by_key(x.policy(), group, group + entries, weight, prefix);
    x.zero(elements, Index(2 * ranks * sizeof(Word)));
    each(x, entries, [=] VM_PLAN_FN(Index i) {
        const Index m = i % members, d = i / members;
        const Word slab = member_slab[m], side = slab >= Word(left_slabs);
        const Word* sl = p.slabs[side].rows + (Index(slab) - (side != 0 ? left_slabs : 0)) * 6;
        if (readers[i] != 0) {
            offsets[i] = prefix[head[i]] + sl[2] * (Word(i) - head[i]);
            strides[i] = sl[2] * (end[i] - head[i]);
        }
        if (m + 1 == members || (side == 0 && Word(m + 1) == slab_position[left_slabs]))
            elements[side * ranks + Word(d)] = prefix[i] + weight[i];
    });
    auto* load = scratch.template get<Word>(Index(ranks));
    x.zero(load, Index(ranks * sizeof(Word)));
    std::array<std::span<const Word>, 14> sections;
    const Word* placed[14] = {};
    for (std::size_t i = 1; i < words.size();) {
        const Word tag = words[i], n = words[i + 1], width = words[i + 2];
        if (tag < sections.size()) {
            sections[tag] = words.subspan(i + 3, n * width);
            placed[tag] = p.template_words + i + 3;
        }
        i += 3 + n * width;
    }
    std::array<OperandHomes, 2> out;
    for (int pass = 0; pass < 2; ++pass) {
        const int side = pass == 0 ? moving_side : 1 - moving_side;
        auto& h = out[side];
        const auto slabs = sections[10 + 3 * side];
        const Index ns = Index(slabs.size() / 6);
        const Word* sl = placed[10 + 3 * side];
        const Word* cl = placed[8 + 3 * side];
        const Word* bl = placed[9 + 3 * side];
        const Index nc = Index(sections[8 + 3 * side].size() / 4);
        auto* result = scratch.template get<OperandHomes::Block>(members);
        auto* ends = scratch.template get<Word>(members);
        x.zero(result, members * Index(sizeof(OperandHomes::Block)));
        x.zero(ends, members * Index(sizeof(Word)));
        const Word* global_base = slab_position + (side == 0 ? 0 : left_slabs);
        auto* base = scratch.template get<Word>(ns + 1);
        auto* first = scratch.template get<Word>(ns);
        auto* keys = scratch.template get<Word>(ns);
        each(x, ns + 1, [=] VM_PLAN_FN(Index s) {
            base[s] = global_base[s] - global_base[0];
            if (s < ns) {
                first[s] = Word(s);
                keys[s] = sl[s * 6 + 5];
            }
        });
        thrust::sort_by_key(x.policy(), keys, keys + ns, first);
        auto* class_first = scratch.template get<Word>(nc + 1);
        each(x, nc + 1, [=] VM_PLAN_FN(Index c) {
            class_first[c] = c < nc ? cl[c * 4 + 2] * cl[c * 4 + 3] : 0;
        });
        thrust::exclusive_scan(x.policy(), class_first, class_first + nc + 1, class_first);
        Index side_members = 0;
        for (std::size_t i = 0; i < slabs.size(); i += 6)
            side_members += Index(slabs[i + 4]);
        auto* position = scratch.template get<Word>(side_members);
        auto* local = scratch.template get<Word>(side_members);
        auto* weight_rows = scratch.template get<Word>(side_members);
        auto* weight_cols = scratch.template get<Word>(side_members);
        auto* unique = scratch.template get<Word>(side_members);
        each(x, side_members, [=] VM_PLAN_FN(Index q) {
            const Index c = route_row(class_first, nc, Word(q));
            const Word n = cl[c * 4 + 3], entry = Word(q) - class_first[c];
            const Word* block = bl + (cl[c * 4 + 1] + entry / n) * 2;
            const Word* slab = sl + block[0] * 6;
            const Word m = block[1] + entry % n, pos = global_base[block[0]] + m;
            Word home = ranks, readers_count = 0;
            for (Word d = 0; d < ranks; ++d)
                if (readers[Index(d) * members + Index(pos)] != 0) {
                    home = d;
                    ++readers_count;
                }
            position[q] = pos;
            local[q] = base[block[0]] + m;
            weight_rows[q] = slab[2];
            weight_cols[q] = slab[3];
            unique[q] = readers_count == 1 ? home : ranks;
            if (readers_count == 1)
                result[local[q]] = {home, offsets[home * Word(members) + pos],
                                    strides[home * Word(members) + pos], false};
        });
        auto* fixed = scratch.template get<Word>(Index(ranks) * side_members);
        auto* fixed_key = scratch.template get<Word>(Index(ranks) * side_members);
        each(x, Index(ranks) * side_members, [=] VM_PLAN_FN(Index i) {
            const Word d = Word(i / side_members), q = Word(i % side_members);
            fixed[i] = unique[q] == d ? weight_rows[q] * weight_cols[q] : 0;
            fixed_key[i] = d;
        });
        thrust::inclusive_scan_by_key(x.policy(), fixed_key,
                                      fixed_key + Index(ranks) * side_members, fixed, fixed);
        auto* choices = scratch.template get<Index>(side_members);
        const Index choice_count =
            thrust::copy_if(x.policy(), thrust::counting_iterator<Index>(0),
                            thrust::counting_iterator<Index>(side_members), choices,
                            [=] VM_PLAN_FN(Index q) { return unique[q] == ranks; }) -
            choices;
        auto* accounted = scratch.template get<Word>(Index(ranks));
        x.zero(accounted, Index(ranks * sizeof(Word)));
        // Only genuine choices are ordered; fixed homes contribute through their prefix sums.
        each(x, 1, [=] VM_PLAN_FN(Index) {
            for (Index i = 0; i < choice_count; ++i) {
                const Word q = Word(choices[i]), pos = position[q];
                Word home = ranks;
                for (Word d = 0; d < ranks; ++d) {
                    const Word f = fixed[Word(side_members) * d + q];
                    load[d] += f - accounted[d];
                    accounted[d] = f;
                    if (readers[Index(d) * members + Index(pos)] != 0 &&
                        (home == ranks || load[d] < load[home]))
                        home = d;
                }
                const bool unread = home == ranks;
                if (unread) {
                    home = 0;
                    for (Word d = 1; d < ranks; ++d)
                        if (load[d] < load[home])
                            home = d;
                }
                Word offset, ld;
                if (unread) {
                    offset = elements[Word(side) * ranks + home];
                    ld = weight_rows[q];
                    elements[Word(side) * ranks + home] += ld * weight_cols[q];
                } else {
                    offset = offsets[home * Word(members) + pos];
                    ld = strides[home * Word(members) + pos];
                }
                result[local[q]] = {home, offset, ld, unread};
                load[home] += weight_rows[q] * weight_cols[q];
            }
            if (side_members != 0)
                for (Word d = 0; d < ranks; ++d)
                    load[d] += fixed[Word(side_members) * (d + 1) - 1] - accounted[d];
        });
        auto* end_keys = scratch.template get<Word>(side_members);
        each(x, side_members, [=] VM_PLAN_FN(Index i) {
            const Word s =
                member_slab[global_base[0] + Word(i)] - (side == 0 ? 0 : Word(left_slabs));
            const Word m = Word(i) - base[s], n = sl[s * 6 + 4];
            end_keys[i] = s;
            ends[i] = m + 1 == n || result[i].rank != result[i + 1].rank ||
                              result[i].ld != result[i + 1].ld ||
                              result[i].offset + sl[s * 6 + 2] != result[i + 1].offset
                          ? m + 1
                          : ~Word{0};
        });
        thrust::inclusive_scan_by_key(x.policy(),
                                      thrust::make_reverse_iterator(end_keys + side_members),
                                      thrust::make_reverse_iterator(end_keys),
                                      thrust::make_reverse_iterator(ends + side_members),
                                      thrust::make_reverse_iterator(ends + side_members),
                                      thrust::equal_to<Word>{}, thrust::minimum<Word>{});
        h.slabs.assign(slabs.begin(), slabs.end());
        h.blocks.resize(std::size_t(members));
        h.run_end.resize(std::size_t(members));
        h.block_first.resize(std::size_t(ns + 1));
        h.first.resize(std::size_t(ns));
        h.elements.resize(std::size_t(ranks));
        if (downloads != nullptr) {
            downloads->add(h.blocks.data(), result, members * Index(sizeof(OperandHomes::Block)));
            downloads->add(h.run_end.data(), ends, members * Index(sizeof(Word)));
            downloads->add(h.block_first.data(), base, (ns + 1) * Index(sizeof(Word)));
            downloads->add(h.first.data(), first, ns * Index(sizeof(Word)));
        } else {
            x.copy(h.blocks.data(), result, members * Index(sizeof(OperandHomes::Block)));
            x.copy(h.run_end.data(), ends, members * Index(sizeof(Word)));
            x.copy(h.block_first.data(), base, (ns + 1) * Index(sizeof(Word)));
            x.copy(h.first.data(), first, ns * Index(sizeof(Word)));
        }
        if (device != nullptr)
            (*device)[side] = {sl, base, result, ns, first, ends};
        // Both sides' tails must be assigned before either side's elements are downloaded.
    }
    for (int side = 0; side < 2; ++side)
        if (downloads != nullptr)
            downloads->add(out[side].elements.data(), elements + Word(side) * ranks,
                           Index(ranks * sizeof(Word)));
        else
            x.copy(out[side].elements.data(), elements + Word(side) * ranks,
                   Index(ranks * sizeof(Word)));
    return out;
}

} // namespace vibemaquis::plan

#pragma once

#include "base/text.hpp"
#include "dmrg/plan/action_share.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Distributed mixes. A mix column is, per slab column c, a weighted sum of a member range of its
// block's slab (mix(:, j, c) = sum_q S(:, q, c) W(q, j)). Each state lies over the devices in
// slices cut at slab-column starts (column_cuts), so the device holding slab column c holds every
// source row of every mix at c: it computes them there, once, for the union of the mix columns
// any device reads, and sends each reader the columns its share's mix regions name. The plan is
// built on the host from host copies of the plan's tables and every share's mix regions.
namespace vibemaquis::plan {

// Host copies of what the mix plan reads: per side the slab rows (rows, cols, members, offset at
// words 2..5), the mix blocks and columns, and per device its mix regions (block, first, last) and
// their offsets in its mix arena.
struct MixTables {
    std::vector<Word> slabs[2], blocks, columns;
    std::vector<std::vector<Word>> regions, region_at;
};

// The plan's tables a mix plan reads, copied to the host; the caller adds the devices' regions.
template <class Execution>
[[nodiscard]] MixTables mix_tables(const Execution& execution, const ActionPlan& planned) {
    using namespace action_detail;
    MixTables t;
    for (int s = 0; s < 2; ++s)
        t.slabs[s] = execution.read(planned.slabs[s].rows, planned.slabs[s].count * slab_words);
    t.blocks = execution.read(planned.mix_blocks, planned.mix_blocks_count * mix_block_words);
    Word columns = 0U; // the mix blocks' columns end before
    for (Index b = 0; b < planned.mix_blocks_count; ++b)
        columns = std::max(columns,
                           t.blocks[b * mix_block_words + 7] + t.blocks[b * mix_block_words + 3]);
    t.columns = execution.read(planned.columns, Index(columns) * column_words);
    return t;
}

// Slice boundaries of a state over `devices`: the slab-column start at or after each equal share
// of `elements` (slabs[side] lists every slab of the state).
[[nodiscard]] inline std::vector<Word> column_cuts(const std::vector<Word>& slabs, Word elements,
                                                   Word devices) {
    using namespace action_detail;
    std::vector<Word> starts;
    for (std::size_t s = 0U; s + slab_words <= slabs.size(); s += slab_words) {
        const Word rows = slabs[s + 2], cols = slabs[s + 3], members = slabs[s + 4],
                   off = slabs[s + 5];
        for (Word c = 0U; c < cols; ++c)
            starts.push_back(off + rows * members * c);
    }
    std::sort(starts.begin(), starts.end());
    std::vector<Word> cuts(devices + 1U, elements);
    cuts[0] = 0U;
    for (Word d = 1U; d < devices; ++d) {
        const auto it = std::lower_bound(starts.begin(), starts.end(), elements / devices * d);
        cuts[d] = it == starts.end() ? elements : *it;
    }
    return cuts;
}
inline int owner(const std::vector<Word>& cuts, Word at) {
    return int(std::upper_bound(cuts.begin(), cuts.end(), at) - cuts.begin()) - 1;
}
// Cuts of `sub` (slab rows of a layout whose slabs are some of `full`'s, in the same order) giving
// each of its slab columns to the owner of the same slab column of `full` (cut at `full_cuts`).
inline std::vector<Word> derived_cuts(const std::vector<Word>& sub, Word sub_elements,
                                      const std::vector<Word>& full,
                                      const std::vector<Word>& full_cuts) {
    const int R = int(full_cuts.size()) - 1;
    std::map<std::pair<Word, Word>, std::size_t> at;
    for (std::size_t q = 0; q + 6 <= full.size(); q += 6)
        at[{full[q], full[q + 1]}] = q;
    std::vector<Word> cuts(R + 1, sub_elements);
    cuts[0] = 0;
    int current = 0;
    for (std::size_t q = 0; q + 6 <= sub.size(); q += 6) {
        const Word* f = full.data() + at.at({sub[q], sub[q + 1]});
        for (Word c = 0; c < sub[q + 3]; ++c) {
            const int o = owner(full_cuts, f[5] + f[2] * f[4] * c);
            if (o < current)
                throw std::logic_error("derived cuts: owners fall along the layout: slab row " +
                                       vm::base::text(q / 6) + " column " + vm::base::text(c) +
                                       " belongs to device " + vm::base::text(o) +
                                       ", after device " + vm::base::text(current));
            while (current < o)
                cuts[++current] = sub[q + 5] + sub[q + 2] * sub[q + 4] * c;
        }
    }
    return cuts;
}

// One device's part of the distributed mixes, in groups of merged regions (the same groups on
// every device) whose out arena fits `out_cap` elements on every device (0: one group; a region
// larger than the cap is a group of its own). Per group: its mix GEMM rows (gemm_words each: A the
// device's own slice of the slab's state (arena left or right, offsets local to the slice), B the
// plan's weights, C the group's out arena (arena mix)), the out arena's elements, and the pieces it
// sends to each device and receives from each (from offset in the sender's group out arena,
// elements, to offset in the receiver's mix arena), in the same order on both ends. A group's out
// arena is free once its pieces have moved.
struct MixGroup {
    std::vector<Word> gemms;
    Word out_elements = 0U;
    std::vector<std::vector<Word>> send, receive;
};

[[nodiscard]] inline std::vector<MixGroup>
mix_plan(const MixTables& t, const std::vector<Word> (&cuts)[2], Word device, Word out_cap = 0U) {
    using namespace action_detail;
    const auto devices = Word(t.regions.size());
    // The union of every device's regions, merged per block: (block, first, last).
    std::vector<std::tuple<Word, Word, Word>> all;
    for (const auto& regions : t.regions)
        for (std::size_t r = 0U; r + 3U <= regions.size(); r += 3U)
            all.emplace_back(regions[r], regions[r + 1U], regions[r + 2U]);
    std::sort(all.begin(), all.end());
    std::vector<std::tuple<Word, Word, Word>> merged;
    for (const auto& [b, f, l] : all)
        if (!merged.empty() && std::get<0>(merged.back()) == b && f <= std::get<2>(merged.back()))
            std::get<2>(merged.back()) = std::max(std::get<2>(merged.back()), l);
        else
            merged.emplace_back(b, f, l);
    // A block's slab and side; the slab columns device e holds.
    const auto slab = [&](Word block, Word* side) {
        const Word* b = t.blocks.data() + block * mix_block_words;
        side[0] = b[0] != 0U ? 0U : 1U;
        return t.slabs[side[0]].data() + b[1] * slab_words;
    };
    const auto held = [&](Word block, Word e, Word* c0, Word* c1) {
        Word side = 0U;
        const Word* s = slab(block, &side);
        const Word step = s[2] * s[4], cols = s[3], off = s[5];
        const auto column_at = [&](Word at) { // the first column starting at or after `at`
            return at <= off ? Word(0) : std::min(cols, (at - off + step - 1U) / step);
        };
        c0[0] = column_at(cuts[side][e]);
        c1[0] = column_at(cuts[side][e + 1U]);
    };
    // Per merged region: its group and each device's offset in that group's out arena.
    std::vector<std::size_t> group_of(merged.size(), 0U);
    std::vector<std::vector<Word>> out_at(devices, std::vector<Word>(merged.size(), 0U));
    std::vector<Word> used(devices, 0U);
    std::size_t groups = merged.empty() ? 0U : 1U;
    for (std::size_t r = 0U; r < merged.size(); ++r) {
        const auto [b, f, l] = merged[r];
        Word side = 0U;
        const Word rows = slab(b, &side)[2];
        std::vector<Word> size(devices, 0U);
        bool over = false;
        for (Word e = 0U; e < devices; ++e) {
            Word c0 = 0U, c1 = 0U;
            held(b, e, &c0, &c1);
            size[e] = rows * (l - f) * (c1 - c0);
            over = over || (out_cap != 0U && used[e] != 0U && used[e] + size[e] > out_cap);
        }
        if (over) {
            ++groups;
            std::fill(used.begin(), used.end(), 0U);
        }
        group_of[r] = groups - 1U;
        for (Word e = 0U; e < devices; ++e) {
            out_at[e][r] = used[e];
            used[e] += size[e];
        }
    }
    std::vector<MixGroup> out(groups);
    for (auto& g : out) {
        g.send.resize(devices);
        g.receive.resize(devices);
    }
    // This device's GEMMs: per merged region, its held slab columns as one batch.
    for (std::size_t r = 0U; r < merged.size(); ++r) {
        const auto [b, f, l] = merged[r];
        Word side = 0U, c0 = 0U, c1 = 0U;
        const Word* s = slab(b, &side);
        held(b, device, &c0, &c1);
        auto& g = out[group_of[r]];
        g.out_elements = std::max(g.out_elements, out_at[device][r] + s[2] * (l - f) * (c1 - c0));
        if (c1 == c0)
            continue;
        const Word* mb = t.blocks.data() + b * mix_block_words;
        Word lo = ~Word{0}, hi = 0U; // the members the region's columns combine
        for (Word c = f; c < l; ++c) {
            const Word* column = t.columns.data() + (mb[7] + c) * column_words;
            lo = std::min(lo, column[1]);
            hi = std::max(hi, column[2]);
        }
        const Word rows = s[2], members = s[4];
        const Word a = s[5] + rows * (mb[4] + lo) + rows * members * c0 - cuts[side][device];
        g.gemms.resize(g.gemms.size() + gemm_words);
        put(g.gemms.data() + g.gemms.size() - gemm_words, 0U, rows, l - f, hi - lo + 1U, 0U,
            side == 0U ? left_arena : right_arena, a, rows, rows * members, weights_arena,
            mb[6] + (lo - mb[5]) + f * mb[2], mb[2], 0U, mix_arena, out_at[device][r], rows,
            rows * (l - f), c1 - c0, 0U, 0U);
    }
    // Pieces from holder `from` to reader `to`: per reader region and held slab column, in the
    // group of the region's merged region.
    const auto pieces = [&](Word from, Word to, bool sending) {
        const auto& regions = t.regions[to];
        for (std::size_t r = 0U; r + 3U <= regions.size(); r += 3U) {
            const Word b = regions[r], f = regions[r + 1U], l = regions[r + 2U];
            const auto g = std::size_t(std::upper_bound(merged.begin(), merged.end(),
                                                        std::tuple{b, f, ~Word{0}}) -
                                       merged.begin()) -
                           1U;
            const auto [gb, gf, gl] = merged[g];
            Word side = 0U, c0 = 0U, c1 = 0U;
            const Word rows = slab(b, &side)[2];
            held(b, from, &c0, &c1);
            auto& list = sending ? out[group_of[g]].send[to] : out[group_of[g]].receive[from];
            for (Word c = c0; c < c1; ++c)
                list.insert(list.end(),
                            {out_at[from][g] + rows * (gl - gf) * (c - c0) + rows * (f - gf),
                             rows * (l - f), t.region_at[to][r / 3U] + rows * (l - f) * c});
        }
    };
    for (Word e = 0U; e < devices; ++e) {
        pieces(device, e, true);
        pieces(e, device, false);
    }
    return out;
}

} // namespace vibemaquis::plan

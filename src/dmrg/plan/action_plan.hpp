#pragma once

#include "dmrg/plan/execution.hpp"

#include <cuda/functional>
#include <cuda/std/functional>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <span>
#include <stdexcept>
#include <vector>

// A bond's action plan from its templates: the label templates of the plan's groups, the layouts'
// classes, blocks and slabs, the pair vector, tiles with their pair-basis overlaps, the local
// algebra and the unit recouplings (the template words BatchedActionProgram::template_dump writes).
// Explicit host orientations, when supplied, replace the heuristic per template group:
// zero for direct groups, one for right-mixed, two for left-mixed.
// Produces the plan tables the compiler makes: records, record tiles, mix blocks, run info, runs,
// positions and transitions. Arithmetic that decides structure (orientation costs, transition sums)
// rounds to nearest, so it matches the host compiler bit for bit.
namespace vibemaquis::plan {

// A section of tagged words: `count` rows of `width` words.
struct Table {
    const Word* rows = nullptr;
    Index count = 0, width = 0;
};

namespace action_detail {

// Words per row of the template sections.
constexpr Index group_words = 17, super_words = 7, tile_words = 9, mix_words = 6;
constexpr Index class_words = 4, block_words = 2, slab_words = 6, local_op_words = 5;
constexpr Index local_block_words = 3, direct_words = 4, mixed_words = 5, run_words = 7;
constexpr Index mix_block_words = 8, column_words = 3;

// The template sections the passes read, where the execution runs.
struct Templates {
    Table scalars, groups, direct, mixes, columns, mixed, weights;
    Table classes[2], blocks[2], slabs[2];
    Table supers, super_tiles, tiles, overlaps, local_ops, local_blocks, recoupling;
    Index kinds = 0, spins = 0;
    const Word* super_order = nullptr; // supers sorted by (left, right) charge
};

VM_PLAN_FN inline int spin_of(Word charge) {
    return static_cast<int>(charge & 0xffffU);
}
VM_PLAN_FN inline Index signed_word(Word word) {
    return static_cast<Index>(word);
}

// The pair-vector super of (left charge, right charge), or -1.
VM_PLAN_FN inline Index find_super(const Templates& in, Word left, Word right) {
    Index lo = 0, hi = in.supers.count;
    while (lo < hi) {
        const Index mid = (lo + hi) / 2;
        const Word* s = in.supers.rows + in.super_order[mid] * super_words;
        if (s[0] < left || (s[0] == left && s[1] < right))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < in.supers.count) {
        const auto k = static_cast<Index>(in.super_order[lo]);
        const Word* s = in.supers.rows + k * super_words;
        if (s[0] == left && s[1] == right)
            return k;
    }
    return -1;
}

struct Class {
    int rank;
    Index first_block, blocks, members;
};
VM_PLAN_FN inline Class class_of(const Templates& in, int side, Word index) {
    const Word* row = in.classes[side].rows + static_cast<Index>(index) * class_words;
    return {static_cast<int>(signed_word(row[0])), static_cast<Index>(row[1]),
            static_cast<Index>(row[2]), static_cast<Index>(row[3])};
}
VM_PLAN_FN inline const Word* block_of(const Templates& in, int side, const Class& c, Index b) {
    return in.blocks[side].rows + (c.first_block + b) * block_words;
}
VM_PLAN_FN inline const Word* slab_of(const Templates& in, int side, Word slab) {
    return in.slabs[side].rows + static_cast<Index>(slab) * slab_words;
}

// Whether a block pair shares sectors.
VM_PLAN_FN inline bool shares(const Templates& in, const Word* left, const Word* right) {
    return find_super(in, left[0], right[0]) >= 0 && find_super(in, left[1], right[1]) >= 0;
}
struct MixCosts {
    double left, right;
};
VM_PLAN_FN inline MixCosts mix_costs(const Templates& in, const Word* group, const Word* left,
                                     const Word* right) {
    const double lefts = as_double(group[6]), rights = as_double(group[7]);
    const Index s = find_super(in, left[0], right[0]);
    const auto tiles = static_cast<double>(in.supers.rows[s * super_words + 6]);
    const auto out = static_cast<double>(left[3] * right[3]);
    const auto inner = static_cast<double>(left[2] * right[2]);
    const double right_cost =
        sum(product(product(lefts, tiles), sum(product(out, static_cast<double>(right[2])),
                                               product(inner, static_cast<double>(left[3])))),
            product(product(lefts, rights), static_cast<double>(right[2] * right[3])));
    const double left_cost =
        sum(product(product(rights, tiles), sum(product(out, static_cast<double>(left[2])),
                                                product(inner, static_cast<double>(right[3])))),
            product(product(rights, lefts), static_cast<double>(left[2] * left[3])));
    return {left_cost, right_cost};
}
// Per weighted group: one orientation from the costs of its sharing block pairs; ties go right.
VM_PLAN_FN inline void choose_mix(Index group, const Templates& in, unsigned* group_sides) {
    const Word* g = in.groups.rows + group * group_words;
    group_sides[group] = 0U;
    if (g[5] != 0U)
        return;
    const Class left = class_of(in, 0, g[0]), right = class_of(in, 1, g[1]);
    double left_cost = 0.0, right_cost = 0.0;
    for (Index r = 0; r < right.blocks; ++r)
        for (Index l = 0; l < left.blocks; ++l) {
            const Word* ls = slab_of(in, 0, block_of(in, 0, left, l)[0]);
            const Word* rs = slab_of(in, 1, block_of(in, 1, right, r)[0]);
            if (!shares(in, ls, rs))
                continue;
            const auto cost = mix_costs(in, g, ls, rs);
            left_cost = sum(left_cost, cost.left);
            right_cost = sum(right_cost, cost.right);
            group_sides[group] = 1U;
        }
    if (left_cost < right_cost)
        group_sides[group] = 2U;
}

// A unit's key words and its runs in the emitted run table.
struct UnitKey {
    Word w0, w1, run_begin, run_count;
};
// A unit: a sharing block pair of a group, with its orientation (left-mixed).
struct Unit {
    Index group, left_block, right_block;
    int left_mixed;
};

// Last prefix <= i, clamped to zero for empty ranges or no predecessor; excludes the sentinel.
template <class Iterator, class T>
VM_PLAN_FN inline Index owner(Iterator first, Index count, T i) {
    if (count <= 0)
        return 0;
    const Index end = thrust::upper_bound(thrust::seq, first, first + count, i) - first;
    return end == 0 ? 0 : end - 1;
}
template <class T>
VM_PLAN_FN inline Index owner(const T* base, Index count, T i, Index stride) {
    const auto first =
        thrust::make_transform_iterator(thrust::counting_iterator<Index>(0),
                                        [=] VM_PLAN_FN(Index row) { return base[row * stride]; });
    return owner(first, count, i);
}
// Per group its block pairs (right block outer, left block inner, as the compiler visits them).
VM_PLAN_FN inline void count_pairs(Index group, const Templates& in, Index* pairs) {
    const Word* g = in.groups.rows + group * group_words;
    pairs[group] = class_of(in, 0, g[0]).blocks * class_of(in, 1, g[1]).blocks;
}
// Per block pair: bit 0 shares sectors, bit 1 left-mixed.
VM_PLAN_FN inline void flag_pair(Index i, const Templates& in, const Index* pair_base,
                                 const unsigned* group_sides, unsigned char* flags) {
    const Index group = owner(pair_base, in.groups.count, i);
    const Word* g = in.groups.rows + group * group_words;
    const Class left = class_of(in, 0, g[0]), right = class_of(in, 1, g[1]);
    const Index q = i - pair_base[group];
    const Word* ls = slab_of(in, 0, block_of(in, 0, left, q % left.blocks)[0]);
    const Word* rs = slab_of(in, 1, block_of(in, 1, right, q / left.blocks)[0]);
    if (!shares(in, ls, rs)) {
        flags[i] = 0;
        return;
    }
    flags[i] = static_cast<unsigned char>(1U | (group_sides[group] == 2U ? 2U : 0U));
}
// Per unit (a sharing pair, in pair order): its group, blocks, orientation and run count.
VM_PLAN_FN inline void make_unit(Index u, const Templates& in, const Index* pair_base,
                                 const Index* unit_pair, const unsigned char* flags, Unit* units,
                                 Index* run_count) {
    const Index i = unit_pair[u], group = owner(pair_base, in.groups.count, i);
    const Word* g = in.groups.rows + group * group_words;
    const Index left_blocks = class_of(in, 0, g[0]).blocks, q = i - pair_base[group];
    const int left_mixed = static_cast<int>((flags[i] >> 1U) & 1U);
    units[u] = {group, q % left_blocks, q / left_blocks, left_mixed};
    run_count[u] = static_cast<Index>(g[5] != 0U ? g[9] : left_mixed != 0 ? g[13] : g[11]);
}
// Per group its mixes (right-mixed's first, as the compiler makes them) and their weights.
VM_PLAN_FN inline void count_mixes(Index group, const Templates& in, const unsigned* group_sides,
                                   Index* mixes, Index* weights) {
    const Word* g = in.groups.rows + group * group_words;
    Index m = 0, w = 0;
    for (unsigned side = 0; side < 2U; ++side)
        if ((group_sides[group] >> side & 1U) != 0U) {
            const Word* x = in.mixes.rows + static_cast<Index>(g[16] + side) * mix_words;
            ++m;
            w += static_cast<Index>(x[1] * x[3]);
        }
    mixes[group] = m;
    weights[group] = w;
}
// Mixes (left, columns, low, count, weights offset, first column; 6 words); mix_of[2 group + side]
// its index.
VM_PLAN_FN inline void write_mixes(Index group, const Templates& in, const unsigned* group_sides,
                                   const Index* mix_base, const Index* weight_base, Word* mixes,
                                   Index* mix_of) {
    const Word* g = in.groups.rows + group * group_words;
    Index m = mix_base[group], w = weight_base[group];
    for (unsigned side = 0; side < 2U; ++side) {
        mix_of[2 * group + side] = -1;
        if ((group_sides[group] >> side & 1U) == 0U)
            continue;
        const Word* x = in.mixes.rows + static_cast<Index>(g[16] + side) * mix_words;
        Word* o = mixes + m * 6;
        o[0] = x[0];
        o[1] = x[1];
        o[2] = x[2];
        o[3] = x[3];
        o[4] = static_cast<Word>(w);
        o[5] = x[4];
        mix_of[2 * group + side] = m++;
        w += static_cast<Index>(x[1] * x[3]);
    }
}
VM_PLAN_FN inline UnitKey unit_key(const Templates& in, Unit x) {
    const Word* g = in.groups.rows + x.group * group_words;
    const Class left = class_of(in, 0, g[0]), right = class_of(in, 1, g[1]);
    const Word* lb = block_of(in, 0, left, x.left_block);
    const Word* rb = block_of(in, 1, right, x.right_block);
    UnitKey key{};
    key.w0 = g[2] << 56U | g[3] << 48U |
             static_cast<Word>(static_cast<int>(signed_word(g[4])) + 128) << 40U |
             static_cast<Word>(left.rank + 128) << 32U | static_cast<Word>(right.rank + 128) << 24U;
    key.w1 = lb[0] << 33U | rb[0] << 1U | static_cast<Word>(x.left_mixed);
    return key;
}
// Runs of each unit at its run offset: left, members, right row, flags, mix block, column,
// coefficient bits (7 words).
VM_PLAN_FN inline void write_unit(Index u, const Templates& in, const Unit* units,
                                  const Index* run_base, const Index* mix_block, UnitKey* keys,
                                  Word* runs) {
    const Unit x = units[u];
    const Word* g = in.groups.rows + x.group * group_words;
    const Word* lb = block_of(in, 0, class_of(in, 0, g[0]), x.left_block);
    const Word* rb = block_of(in, 1, class_of(in, 1, g[1]), x.right_block);
    auto key = unit_key(in, x);
    key.run_begin = static_cast<Word>(run_base[u]);
    Word* r = runs + run_base[u] * run_words;
    if (g[5] != 0U) {
        key.run_count = g[9];
        for (Word i = g[8]; i < g[8] + g[9]; ++i, r += run_words) {
            const Word* d = in.direct.rows + static_cast<Index>(i) * direct_words;
            r[0] = d[1] + lb[1];
            r[1] = d[2];
            r[2] = d[3] + rb[1];
            r[3] = 0U;
            r[4] = 0U;
            r[5] = 0U;
            r[6] = d[0];
        }
    } else {
        const bool left_mixed = x.left_mixed != 0;
        const Word first = left_mixed ? g[12] : g[10], count = left_mixed ? g[13] : g[11];
        key.run_count = count;
        for (Word i = first; i < first + count; ++i, r += run_words) {
            const Word* m = in.mixed.rows + static_cast<Index>(i) * mixed_words;
            r[0] = left_mixed ? m[0] : m[0] + lb[1];
            r[1] = m[2];
            r[2] = left_mixed ? m[1] + rb[1] : m[1];
            r[3] = left_mixed ? 2U : 1U;
            r[4] = static_cast<Word>(mix_block[u]);
            r[5] = m[3];
            r[6] = as_word(1.0);
        }
    }
    keys[u] = key;
}

// The unit recoupling (unit_recoupling) from its dense table; zero outside it.
VM_PLAN_FN inline double recoupling(const Templates& in, int a, int c, int d, int e, int f, int g,
                                    int i) {
    if (a < 0 || a > in.spins || c - a < -1 || c - a > 1 || g - a < -2 || g - a > 2 || i - g < -1 ||
        i - g > 1)
        return 0.0;
    const Index index =
        (((((static_cast<Index>(a) * 3 + (c - a + 1)) * 3 + d) * 3 + e) * 3 + f) * 5 +
         (g - a + 2)) *
            3 +
        (i - g + 1);
    return as_double(in.recoupling.rows[index]);
}
VM_PLAN_FN inline double overlap(const Templates& in, Index tile, int middle) {
    const Word* t = in.tiles.rows + tile * tile_words;
    for (Word o = t[7]; o < t[7] + t[8]; ++o)
        if (static_cast<int>(signed_word(in.overlaps.rows[o * 2])) == middle)
            return as_double(in.overlaps.rows[o * 2 + 1]);
    return 0.0;
}
VM_PLAN_FN inline double pair_spin_factor(const Templates& in, Index tile_in, Index tile_out,
                                          int left_rank, int middle_rank, int right_rank,
                                          int pl_rank, int pr_rank) {
    const Word* a = in.tiles.rows + tile_in * tile_words;
    const Word* b = in.tiles.rows + tile_out * tile_words;
    const int lbi = spin_of(a[0]), rbi = spin_of(a[1]), pli = spin_of(a[2]), pri = spin_of(a[3]);
    const int lbo = spin_of(b[0]), rbo = spin_of(b[1]), plo = spin_of(b[2]), pro = spin_of(b[3]);
    const auto lower = [](int x, int y) { return x < y ? x : y; };
    const auto upper = [](int x, int y) { return x < y ? y : x; };
    const auto magnitude_of = [](int x) { return x < 0 ? -x : x; };
    const int in_min = upper(magnitude_of(pli - lbi), magnitude_of(pri - rbi));
    const int in_max = lower(pli + lbi, pri + rbi);
    const int out_min = upper(magnitude_of(plo - lbo), magnitude_of(pro - rbo));
    const int out_max = lower(plo + lbo, pro + rbo);
    double result = 0.0, magnitude = 0.0;
    for (int mi = in_min; mi <= in_max; ++mi) {
        const double io = overlap(in, tile_in, mi);
        if (io == 0.0)
            continue;
        for (int mo = out_min; mo <= out_max; ++mo) {
            const double oo = overlap(in, tile_out, mo);
            if (oo == 0.0)
                continue;
            const double first = recoupling(in, lbi, mi, left_rank, pl_rank, middle_rank, lbo, mo);
            const double second =
                recoupling(in, mi, rbi, middle_rank, pr_rank, right_rank, mo, rbo);
            const double term = product(product(product(oo, first), second), io);
            result = sum(result, term);
            magnitude = sum(magnitude, fabs(term));
        }
    }
    return fabs(result) <= product(64.0 * 2.220446049250313e-16, magnitude) ? 0.0 : result;
}

// Per distinct unit key: its sector pairs and nonzero transition F (nout x nin,
// column-major). The coupling-key pass below assigns stage orientations.
VM_PLAN_FN inline void transition(Index k, const Templates& in, const UnitKey* sorted,
                                  const Index* key_first, Index f_stride, double* transitions,
                                  Word* records) {
    const UnitKey& u = sorted[key_first[k]];
    Word* r = records + k * 8;
    r[6] = 0U;
    const Word left_slab = u.w1 >> 33U, right_slab = (u.w1 >> 1U) & 0xffffffffU;
    const auto first_kind = static_cast<Index>(u.w0 >> 56U);
    const auto second_kind = static_cast<Index>((u.w0 >> 48U) & 0xffU);
    const int middle = static_cast<int>((u.w0 >> 40U) & 0xffU) - 128;
    const int left_rank = static_cast<int>((u.w0 >> 32U) & 0xffU) - 128;
    const int right_rank = static_cast<int>((u.w0 >> 24U) & 0xffU) - 128;
    const Word* ls = slab_of(in, 0, left_slab);
    const Word* rs = slab_of(in, 1, right_slab);
    const Index s = find_super(in, ls[0], rs[0]), so = find_super(in, ls[1], rs[1]);
    if (s < 0 || so < 0)
        return;
    const Word* super_in = in.supers.rows + s * super_words;
    const Word* super_out = in.supers.rows + so * super_words;
    const auto nin = static_cast<Index>(super_in[6]), nout = static_cast<Index>(super_out[6]);
    r[0] = static_cast<Word>(s);
    r[1] = static_cast<Word>(so);
    r[2] = left_slab;
    r[3] = right_slab;
    r[4] = static_cast<Word>(nin);
    r[5] = static_cast<Word>(nout);
    double* f = transitions + k * f_stride;
    for (Index x = 0; x < nin * nout; ++x)
        f[x] = 0.0;
    const Word* op_left = in.local_ops.rows + first_kind * local_op_words;
    const Word* op_right = in.local_ops.rows + (in.kinds + second_kind) * local_op_words;
    const int pl_rank = static_cast<int>(signed_word(op_left[2]));
    const int pr_rank = static_cast<int>(signed_word(op_right[2]));
    bool any = false;
    for (Word a = op_left[3]; a < op_left[3] + op_left[4]; ++a) {
        const Word* la = in.local_blocks.rows + a * local_block_words;
        for (Word b = op_right[3]; b < op_right[3] + op_right[4]; ++b) {
            const Word* lb = in.local_blocks.rows + b * local_block_words;
            const double local = product(as_double(la[2]), as_double(lb[2]));
            if (local == 0.0)
                continue;
            for (Index o = 0; o < nout; ++o) {
                const auto to = static_cast<Index>(in.super_tiles.rows[super_out[5] + o]);
                const Word* ko = in.tiles.rows + to * tile_words;
                if (ko[2] != la[1] || ko[3] != lb[1])
                    continue;
                for (Index t = 0; t < nin; ++t) {
                    const auto ti = static_cast<Index>(in.super_tiles.rows[super_in[5] + t]);
                    const Word* ki = in.tiles.rows + ti * tile_words;
                    if (ki[2] != la[0] || ki[3] != lb[0])
                        continue;
                    const double factor =
                        product(local, pair_spin_factor(in, ti, to, left_rank, middle, right_rank,
                                                        pl_rank, pr_rank));
                    f[o + t * nout] = sum(f[o + t * nout], factor);
                    any = any || factor != 0.0;
                }
            }
        }
    }
    if (!any)
        return;
    r[6] = 1U;
    r[7] = 0U;
}

// Storage positions: per class block, its class's members at the block's slab rows.
VM_PLAN_FN inline void place(Index b, const Templates& in, int side, const Index* slab_base,
                             const Index* flat, const Index* class_first, Index classes,
                             Index side_base, Word* positions) {
    const Index lo = owner(class_first, classes, b);
    const Index members = flat[lo + 1] - flat[lo];
    const Word* block = in.blocks[side].rows + b * block_words;
    for (Index m = 0; m < members; ++m)
        positions[slab_base[block[0]] + static_cast<Index>(block[1]) + m] =
            static_cast<Word>(side_base + flat[lo] + m);
}

struct SuperBefore {
    const Word* supers;
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        const Word* x = supers + a * super_words;
        const Word* y = supers + b * super_words;
        return x[0] < y[0] || (x[0] == y[0] && x[1] < y[1]);
    }
};
struct UnitKeyBefore {
    VM_PLAN_FN bool operator()(const UnitKey& a, const UnitKey& b) const {
        return a.w0 < b.w0 || (a.w0 == b.w0 && a.w1 < b.w1);
    }
};

} // namespace action_detail

// A bond's action plan, where the planner ran; counts on the host. Records: input, output, left
// slab, right slab, first used tile, used tiles. Run info: right first, first run, runs, input
// group key. Runs: left, members, right row, flags (1 mixed, 2 left-mixed), mix block, column,
// coefficient bits. Mix blocks: left, slab, combined members, columns, row block, first combined
// member, weights offset, first column (its rows in `columns`: member, combined range low, high).
// Supers and slabs are the templates' rows (dimensions and offsets).
struct ActionPlan {
    Word *records = nullptr, *tiles = nullptr, *mix_blocks = nullptr, *run_info = nullptr,
         *runs = nullptr, *positions = nullptr;
    Table supers, slabs[2], identities[2]; // identities in class/member order (five words)
    const Word* template_words = nullptr;
    const Word* columns = nullptr;
    double* transitions = nullptr; // per record its F (nout x nin) at record x transition_stride
    double* weights = nullptr;
    Index slab_members = 0;
    Index records_count = 0, tiles_count = 0, mix_blocks_count = 0, runs_count = 0,
          weights_count = 0, transition_stride = 1,
          members = 0; // the values positions take: left members, then right ones
};

// The plan of the bond whose templates are `words` (host memory, `count` words); tables come from
// `arena`.
template <class Execution, class Arena>
ActionPlan plan_action(const Execution& execution, const Word* words, Index count, Arena& arena,
                       std::span<const unsigned> orientations = {},
                       bool coupling_orientation = true) {
    using namespace action_detail;
    const auto policy = execution.policy();
    Word* uploaded = arena.template get<Word>(count);
    execution.copy(uploaded, words, count * static_cast<Index>(sizeof(Word)));
    std::map<Word, Table> sections;
    std::map<Word, Index> at;
    for (Index i = 1; i < count;) {
        const auto rows = static_cast<Index>(words[i + 1]),
                   width = static_cast<Index>(words[i + 2]);
        sections[words[i]] = {uploaded + i + 3, rows, width};
        at[words[i]] = i + 3;
        i += 3 + rows * width;
    }
    Templates in;
    in.scalars = sections[1];
    in.groups = sections[2];
    in.direct = sections[3];
    in.mixes = sections[4];
    in.columns = sections[5];
    in.mixed = sections[6];
    in.weights = sections[7];
    for (Word side = 0; side < 2U; ++side) {
        in.classes[side] = sections[8 + 3 * side];
        in.blocks[side] = sections[9 + 3 * side];
        in.slabs[side] = sections[10 + 3 * side];
    }
    in.supers = sections[14];
    in.super_tiles = sections[15];
    in.tiles = sections[16];
    in.overlaps = sections[17];
    in.local_ops = sections[18];
    in.local_blocks = sections[19];
    in.kinds = static_cast<Index>(words[at[1] + 5]);
    in.spins = static_cast<Index>(words[at[20]]);
    in.recoupling = {uploaded + at[20] + 1, sections[20].count - 1, 1};
    const Index groups = in.groups.count;
    if (!orientations.empty() && orientations.size() != static_cast<std::size_t>(groups))
        throw std::invalid_argument("action orientation count differs from template groups");
    for (Index group = 0; group < static_cast<Index>(orientations.size()); ++group) {
        const unsigned side = orientations[static_cast<std::size_t>(group)];
        const bool direct = words[at[2] + group * group_words + 5] != 0;
        if ((direct && side != 0) || (!direct && side != 1 && side != 2))
            throw std::invalid_argument("action orientation must be zero for direct, one for "
                                        "right-mixed, or two for left-mixed");
    }
    Word* super_order = arena.template get<Word>(in.supers.count);
    thrust::sequence(policy, super_order, super_order + in.supers.count);
    thrust::sort(policy, super_order, super_order + in.supers.count, SuperBefore{in.supers.rows});
    in.super_order = super_order;
    // 1. Every group's block pairs, flagged (sharing, orientation); units: the sharing pairs in
    // order.
    Index* pairs = arena.template get<Index>(groups + 1);
    Index* pair_base = arena.template get<Index>(groups + 1);
    execution.zero(pairs + groups, sizeof(Index));
    each(execution, groups, [=] VM_PLAN_FN(Index g) { count_pairs(g, in, pairs); });
    thrust::exclusive_scan(policy, pairs, pairs + groups + 1, pair_base);
    const Index pair_count = execution.read(pair_base + groups);
    auto* group_sides = arena.template get<unsigned>(groups);
    if (orientations.empty())
        each(execution, groups, [=] VM_PLAN_FN(Index g) { choose_mix(g, in, group_sides); });
    else
        execution.copy(group_sides, orientations.data(),
                       groups * static_cast<Index>(sizeof(unsigned)));
    auto* flags = arena.template get<unsigned char>(pair_count);
    each(execution, pair_count,
         [=] VM_PLAN_FN(Index i) { flag_pair(i, in, pair_base, group_sides, flags); });
    Index* unit_pair = arena.template get<Index>(pair_count);
    const Index units = thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                                        thrust::counting_iterator<Index>(pair_count), unit_pair,
                                        [=] VM_PLAN_FN(Index i) { return (flags[i] & 1U) != 0U; }) -
                        unit_pair;
    Unit* unit_list = arena.template get<Unit>(units);
    Index* run_count = arena.template get<Index>(units + 1);
    Index* run_base = arena.template get<Index>(units + 1);
    each(execution, units, [=] VM_PLAN_FN(Index u) {
        make_unit(u, in, pair_base, unit_pair, flags, unit_list, run_count);
    });
    // 2. Mixes and weights per group, mix blocks numbered by first use within each group, runs per
    // unit.
    Index* mix_count = arena.template get<Index>(groups + 1);
    Index* weight_count = arena.template get<Index>(groups + 1);
    Index* mix_base = arena.template get<Index>(groups + 1);
    Index* weight_base = arena.template get<Index>(groups + 1);
    execution.zero(mix_count + groups, sizeof(Index));
    execution.zero(weight_count + groups, sizeof(Index));
    execution.zero(run_count + units, sizeof(Index));
    each(execution, groups,
         [=] VM_PLAN_FN(Index g) { count_mixes(g, in, group_sides, mix_count, weight_count); });
    thrust::exclusive_scan(policy, mix_count, mix_count + groups + 1, mix_base);
    thrust::exclusive_scan(policy, weight_count, weight_count + groups + 1, weight_base);
    thrust::exclusive_scan(policy, run_count, run_count + units + 1, run_base);
    const Index mixes = execution.read(mix_base + groups);
    const Index weights = execution.read(weight_base + groups);
    const Index runs = execution.read(run_base + units);
    Word* mix_rows = arena.template get<Word>(mixes * 6);
    Index* mix_of = arena.template get<Index>(2 * groups);
    ActionPlan plan;
    plan.template_words = uploaded;
    plan.weights = reinterpret_cast<double*>(arena.template get<Word>(weights));
    plan.weights_count = weights;
    each(execution, groups, [=] VM_PLAN_FN(Index g) {
        write_mixes(g, in, group_sides, mix_base, weight_base, mix_rows, mix_of);
    });
    if (mixes > 0) { // each mix's W, from its template row
        Index* mix_source = arena.template get<Index>(mixes);
        each(execution, 2 * groups, [=] VM_PLAN_FN(Index k) {
            if (mix_of[k] >= 0)
                mix_source[mix_of[k]] =
                    static_cast<Index>(in.groups.rows[(k / 2) * group_words + 16]) + k % 2;
        });
        auto* out = reinterpret_cast<Word*>(plan.weights);
        each(execution, weights, [=] VM_PLAN_FN(Index w) {
            const Index lo = owner(mix_rows + 4, mixes, static_cast<Word>(w), 6);
            const Word* from = in.weights.rows + in.mixes.rows[mix_source[lo] * mix_words + 5];
            out[w] = from[static_cast<Word>(w) - mix_rows[lo * 6 + 4]];
        });
    }
    // Mix blocks: each mixed unit's (group, side, block); a block's first unit in pair order
    // numbers it.
    Index* mix_block = arena.template get<Index>(units);
    Index blocks_count = 0;
    Word* blocks = nullptr;
    {
        Word* block_key = arena.template get<Word>(units);
        Index* block_unit = arena.template get<Index>(units);
        const Index mixed =
            thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                            thrust::counting_iterator<Index>(units), block_unit,
                            [=] VM_PLAN_FN(Index u) {
                                return in.groups.rows[unit_list[u].group * group_words + 5] == 0U;
                            }) -
            block_unit;
        each(execution, mixed, [=] VM_PLAN_FN(Index j) {
            const Unit x = unit_list[block_unit[j]];
            block_key[j] = static_cast<Word>(x.group) << 25U |
                           static_cast<Word>(x.left_mixed) << 24U |
                           static_cast<Word>(x.left_mixed != 0 ? x.left_block : x.right_block);
        });
        thrust::stable_sort_by_key(policy, block_key, block_key + mixed, block_unit);
        Index* first = arena.template get<Index>(mixed);
        Index* event = arena.template get<Index>(units + 1);
        Index* index = arena.template get<Index>(units + 1);
        thrust::inclusive_scan_by_key(policy, block_key, block_key + mixed, block_unit, first,
                                      cuda::std::equal_to<Word>(), cuda::minimum<Index>());
        execution.zero(event, (units + 1) * static_cast<Index>(sizeof(Index)));
        each(execution, mixed, [=] VM_PLAN_FN(Index j) {
            if (j == 0 || block_key[j] != block_key[j - 1])
                event[block_unit[j]] = 1;
        });
        thrust::exclusive_scan(policy, event, event + units + 1, index);
        blocks_count = execution.read(index + units);
        blocks = arena.template get<Word>(blocks_count * 3);
        Word* block_rows = blocks;
        each(execution, mixed, [=] VM_PLAN_FN(Index j) {
            const Index u = block_unit[j];
            mix_block[u] = index[first[j]];
            if (event[u] != 0) { // the block itself: its mix (the group's left- or right-mixed
                                 // one), slab and run
                const Unit x = unit_list[u];
                const Word* g = in.groups.rows + x.group * group_words;
                const Word* block = x.left_mixed != 0
                                        ? block_of(in, 0, class_of(in, 0, g[0]), x.left_block)
                                        : block_of(in, 1, class_of(in, 1, g[1]), x.right_block);
                Word* o = block_rows + index[u] * 3;
                o[0] = static_cast<Word>(mix_of[2 * x.group + (x.left_mixed != 0 ? 1 : 0)]);
                o[1] = block[0];
                o[2] = block[1];
            }
        });
    }
    auto* keys = arena.template get<UnitKey>(units);
    Word* run_rows = arena.template get<Word>(runs * run_words);

    each(execution, units, [=] VM_PLAN_FN(Index u) {
        write_unit(u, in, unit_list, run_base, mix_block, keys, run_rows);
    });
    // 3. Units by key (stable: emission order within a key).
    thrust::stable_sort(policy, keys, keys + units, UnitKeyBefore{});
    Index* key_first = arena.template get<Index>(units + 1);
    const Index key_count = thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                                            thrust::counting_iterator<Index>(units), key_first,
                                            [=] VM_PLAN_FN(Index i) {
                                                return i == 0 || keys[i].w0 != keys[i - 1].w0 ||
                                                       keys[i].w1 != keys[i - 1].w1;
                                            }) -
                            key_first;
    // 4. Transitions per key.
    Index max_tiles = 0;
    for (Index s = 0; s < in.supers.count; ++s)
        max_tiles = std::max(max_tiles, static_cast<Index>(words[at[14] + s * super_words + 6]));
    const Index f_stride = std::max<Index>(max_tiles * max_tiles, 1);
    auto* f = reinterpret_cast<double*>(arena.template get<Word>(key_count * f_stride));
    Word* key_records = arena.template get<Word>(key_count * 8);
    each(execution, key_count,
         [=] VM_PLAN_FN(Index k) { transition(k, in, keys, key_first, f_stride, f, key_records); });
    if (!coupling_orientation) {
        each(execution, key_count, [=] VM_PLAN_FN(Index k) {
            Word* r = key_records + k * 8;
            const Word* super_in = in.supers.rows + r[0] * super_words;
            const Index last = k + 1 < key_count ? key_first[k + 1] : units;
            const Word* first_run = run_rows + keys[key_first[k]].run_begin * run_words;
            bool right_mixed = false;
            for (Index e = key_first[k]; e < last && !right_mixed; ++e)
                for (Word q = keys[e].run_begin; q < keys[e].run_begin + keys[e].run_count; ++q)
                    if ((run_rows[q * run_words + 3] & 1U) != 0U) {
                        right_mixed = true;
                        break;
                    }
            r[7] =
                (first_run[3] & 2U) != 0U || (super_in[2] < super_in[3] && !right_mixed) ? 1U : 0U;
        });
    } else {
        // One orientation per coupling, on the same execution backend as the records.
        each(execution, key_count, [=] VM_PLAN_FN(Index k) {
            const Word key = keys[key_first[k]].w0;
            if (k > 0 && keys[key_first[k - 1]].w0 == key)
                return;
            Index end = k;
            double left = 0.0, right = 0.0;
            while (end < key_count && keys[key_first[end]].w0 == key) {
                Word* r = key_records + end * 8;
                if (r[6] != 0U) {
                    const Index last = end + 1 < key_count ? key_first[end + 1] : units;
                    double pairs = 0.0;
                    bool right_mixed = false;
                    for (Index e = key_first[end]; e < last; ++e)
                        for (Word q = keys[e].run_begin; q < keys[e].run_begin + keys[e].run_count;
                             ++q) {
                            pairs += double(run_rows[q * run_words + 1]);
                            right_mixed = right_mixed || (run_rows[q * run_words + 3] & 1U) != 0U;
                        }
                    const bool forced =
                        (run_rows[keys[key_first[end]].run_begin * run_words + 3] & 2U) != 0U ||
                        right_mixed;
                    if (forced) {
                        r[7] = (run_rows[keys[key_first[end]].run_begin * run_words + 3] & 2U) != 0U
                                   ? 3U
                                   : 2U;
                    } else {
                        const Word* si = in.supers.rows + Index(r[0]) * super_words;
                        const Word* so = in.supers.rows + Index(r[1]) * super_words;
                        const double Ri = double(si[2]), Ci = double(si[3]), Ti = double(si[6]);
                        const double Ro = double(so[2]), Co = double(so[3]);
                        double used = 0.0;
                        for (Index t = 0; t < Index(r[4]); ++t) {
                            bool any = false;
                            for (Index o = 0; o < Index(r[5]); ++o)
                                any = any || f[end * f_stride + o + t * Index(r[5])] != 0.0;
                            used += any ? 1.0 : 0.0;
                        }
                        const double ScL = double(in.slabs[0].rows[r[2] * slab_words + 3]);
                        const double ScR = double(in.slabs[1].rows[r[3] * slab_words + 3]);
                        const double common = product(product(product(Co, Ro), Ci), used);
                        const double common_r = product(product(product(Co, Ro), Ri), used);
                        left = sum(
                            left, product(product(pairs, 2.0),
                                          sum(product(product(product(Ti, Ri), Ci), ScL), common)));
                        right =
                            sum(right,
                                product(product(pairs, 2.0),
                                        sum(product(product(product(Ti, Ri), Ci), ScR), common_r)));
                    }
                }
                ++end;
            }
            for (Index j = k; j < end; ++j) {
                Word* r = key_records + j * 8;
                if (r[6] != 0U)
                    r[7] = (r[7] & 2U) != 0U ? r[7] & 1U : right < left ? 1U : 0U;
            }
        });
    }
    // 5. Records: the keys with a nonzero F, in key order.
    Index* kept = arena.template get<Index>(key_count + 1);
    const Index records =
        thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                        thrust::counting_iterator<Index>(key_count), kept,
                        [=] VM_PLAN_FN(Index k) { return key_records[k * 8 + 6] != 0U; }) -
        kept;
    plan.records_count = records;
    plan.transition_stride = f_stride;
    // Per record its used tiles and runs (counts, scanned).
    Index* tiles_of = arena.template get<Index>(records + 1);
    Index* tile_base = arena.template get<Index>(records + 1);
    Index* runs_of = arena.template get<Index>(records + 1);
    Index* run_first = arena.template get<Index>(records + 1);
    each(execution, records, [=] VM_PLAN_FN(Index j) {
        const Index k = kept[j];
        const auto nin = static_cast<Index>(key_records[k * 8 + 4]);
        const auto nout = static_cast<Index>(key_records[k * 8 + 5]);
        Index used = 0;
        for (Index t = 0; t < nin; ++t) {
            bool any = false;
            for (Index o = 0; o < nout; ++o)
                any = any || f[k * f_stride + o + t * nout] != 0.0;
            used += any ? 1 : 0;
        }
        tiles_of[j] = used;
        const Index last = k + 1 < key_count ? key_first[k + 1] : units;
        Index count_runs = 0;
        for (Index e = key_first[k]; e < last; ++e)
            count_runs += static_cast<Index>(keys[e].run_count);
        runs_of[j] = count_runs;
    });
    execution.zero(tiles_of + records, sizeof(Index));
    execution.zero(runs_of + records, sizeof(Index));
    thrust::exclusive_scan(policy, tiles_of, tiles_of + records + 1, tile_base);
    thrust::exclusive_scan(policy, runs_of, runs_of + records + 1, run_first);
    plan.tiles_count = execution.read(tile_base + records);
    plan.runs_count = execution.read(run_first + records);
    plan.records = arena.template get<Word>(records * 6);
    plan.tiles = arena.template get<Word>(plan.tiles_count);
    plan.run_info = arena.template get<Word>(records * 4);
    plan.runs = arena.template get<Word>(plan.runs_count * run_words);
    plan.transitions = reinterpret_cast<double*>(arena.template get<Word>(records * f_stride));
    execution.zero(plan.transitions, records * f_stride * static_cast<Index>(sizeof(double)));
    // Input group keys (right first, stage slab, input), numbered in key order.
    Word* group_key = arena.template get<Word>(records);
    Word* group_sorted = arena.template get<Word>(records);
    each(execution, records, [=] VM_PLAN_FN(Index j) {
        const Word* x = key_records + kept[j] * 8;
        const Word right_first = x[7];
        group_key[j] = right_first << 63U | (right_first != 0U ? x[3] : x[2]) << 32U | x[0];
    });
    execution.copy(group_sorted, group_key, records * static_cast<Index>(sizeof(Word)));
    thrust::sort(policy, group_sorted, group_sorted + records);
    const Index group_count =
        thrust::unique(policy, group_sorted, group_sorted + records) - group_sorted;
    {
        const Index group_keys = group_count;
        Word* out_records = plan.records;
        Word* out_tiles = plan.tiles;
        Word* out_info = plan.run_info;
        Word* out_runs = plan.runs;
        double* out_f = plan.transitions;
        each(execution, records, [=] VM_PLAN_FN(Index j) {
            const Index k = kept[j];
            const Word* x = key_records + k * 8;
            const auto nin = static_cast<Index>(x[4]), nout = static_cast<Index>(x[5]);
            out_records[j * 6] = x[0];
            out_records[j * 6 + 1] = x[1];
            out_records[j * 6 + 2] = x[2];
            out_records[j * 6 + 3] = x[3];
            out_records[j * 6 + 4] = static_cast<Word>(tile_base[j]);
            out_records[j * 6 + 5] = static_cast<Word>(tile_base[j + 1] - tile_base[j]);
            Index w = tile_base[j];
            for (Index t = 0; t < nin; ++t) {
                bool any = false;
                for (Index o = 0; o < nout; ++o)
                    any = any || f[k * f_stride + o + t * nout] != 0.0;
                if (any)
                    out_tiles[w++] = static_cast<Word>(t);
            }
            for (Index q = 0; q < nin * nout; ++q)
                out_f[j * f_stride + q] = f[k * f_stride + q];
            const Index lo = thrust::lower_bound(thrust::seq, group_sorted,
                                                 group_sorted + group_keys, group_key[j]) -
                             group_sorted;
            out_info[j * 4] = x[7];
            out_info[j * 4 + 1] = static_cast<Word>(run_first[j]);
            out_info[j * 4 + 2] = static_cast<Word>(run_first[j + 1] - run_first[j]);
            out_info[j * 4 + 3] = static_cast<Word>(lo);
            Index b = run_first[j];
            const Index last = k + 1 < key_count ? key_first[k + 1] : units;
            for (Index e = key_first[k]; e < last; ++e)
                for (Word q = keys[e].run_begin; q < keys[e].run_begin + keys[e].run_count;
                     ++q, ++b) {
                    for (Index c = 0; c < run_words; ++c)
                        out_runs[b * run_words + c] = run_rows[q * run_words + c];
                }
        });
    }
    // Mix blocks (left, slab, count, columns, run, low, weights, first column).
    plan.mix_blocks_count = blocks_count;
    plan.mix_blocks = arena.template get<Word>(blocks_count * mix_block_words);
    {
        Word* out = plan.mix_blocks;
        each(execution, blocks_count, [=] VM_PLAN_FN(Index i) {
            const Word* m = mix_rows + blocks[i * 3] * 6;
            Word* o = out + i * mix_block_words;
            o[0] = m[0];
            o[1] = blocks[i * 3 + 1];
            o[2] = m[3];
            o[3] = m[1];
            o[4] = blocks[i * 3 + 2];
            o[5] = m[2];
            o[6] = m[4];
            o[7] = m[5];
        });
    }
    plan.supers = in.supers;
    plan.slabs[0] = in.slabs[0];
    plan.slabs[1] = in.slabs[1];
    plan.columns = in.columns.rows;
    plan.identities[0] = sections[21];
    plan.identities[1] = sections[22];
    // 6. Positions: every slab row's storage position (left members by flat ordinal, then right).
    Index left_members = 0, positions = 0;
    for (Index c = 0; c < sections[8].count; ++c)
        left_members += static_cast<Index>(words[at[8] + c * class_words + 3]);
    plan.members = left_members;
    for (Index c = 0; c < sections[11].count; ++c)
        plan.members += static_cast<Index>(words[at[11] + c * class_words + 3]);
    std::vector<Index> slab_base[2];
    for (Word side = 0; side < 2U; ++side) {
        const Index slabs = sections[10 + 3 * side].count;
        slab_base[side].resize(static_cast<std::size_t>(slabs));
        for (Index s = 0; s < slabs; ++s) {
            slab_base[side][static_cast<std::size_t>(s)] = positions;
            positions += static_cast<Index>(words[at[10 + 3 * side] + s * slab_words + 4]);
        }
    }
    plan.slab_members = positions;
    plan.positions = arena.template get<Word>(positions);
    for (Word side = 0; side < 2U; ++side) {
        const Index classes = sections[8 + 3 * side].count,
                    class_blocks = sections[9 + 3 * side].count;
        const auto slabs = static_cast<Index>(slab_base[side].size());
        // Slab bases, flat member offsets, class first blocks.
        std::vector<Index> table(static_cast<std::size_t>(slabs + 2 * (classes + 1)), 0);
        std::copy(slab_base[side].begin(), slab_base[side].end(), table.begin());
        Index* flat = table.data() + slabs;
        Index* class_first = flat + classes + 1;
        for (Index c = 0; c < classes; ++c) {
            flat[c + 1] =
                flat[c] + static_cast<Index>(words[at[8 + 3 * side] + c * class_words + 3]);
            class_first[c] = static_cast<Index>(words[at[8 + 3 * side] + c * class_words + 1]);
        }
        class_first[classes] = class_blocks;
        Index* uploaded_table = arena.template get<Index>(static_cast<Index>(table.size()));
        execution.copy(uploaded_table, table.data(),
                       static_cast<Index>(table.size() * sizeof(Index)));
        execution.sync(); // the host table is released on return
        const Index side_base = side != 0U ? left_members : 0;
        const auto side_index = static_cast<int>(side);
        Word* out = plan.positions;
        each(execution, class_blocks, [=] VM_PLAN_FN(Index b) {
            place(b, in, side_index, uploaded_table, uploaded_table + slabs,
                  uploaded_table + slabs + classes + 1, classes, side_base, out);
        });
    }
    return plan;
}

} // namespace vibemaquis::plan

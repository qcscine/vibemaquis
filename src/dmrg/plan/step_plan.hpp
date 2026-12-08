#pragma once

#include "base/text.hpp"
#include "dmrg/plan/action_plan.hpp"
#include "dmrg/plan/step_layout.hpp"

#include <cuda/functional>
#include <cuda/std/functional>
#include <string>
#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

// A boundary step planned from its skeleton and the kept site (the input words step_dump writes),
// with sort / scan / segmented passes only:
//   routes     the site's product basis keyed (physical, bond sector), in the host's route order;
//   tasks      per skeleton group: local operator blocks x class blocks x ket routes x bra routes,
//              the one-site recoupling from its table, zeros dropped;
//   layouts    the temporaries and the (full and kept) destination as BatchedLayout builds them;
//   entries    each task with its local factor: slab key, pack row, operand, destination block;
//   packs      per (sector, depth) the site rows a stage 1 multiplies, by sector;
//   operands   alpha op(B) per distinct (block, first row, alpha, k, n), by key;
//   owners     the source members and temporary members of each source block, in storage order, to
//              devices by equal FLOP shares; a device owning a temporary member needs its source
//              block;
//   products   per slab key and member range (scratch cap, cut where the owner or the phase-A item
//              changes): T = P S;
//   GEMMs      one per (entry, member): D(f) += T(m) B, within its destination round;
//   folds      a dense phase-A item whose products cost less as T = (P S') W (stage 1 on the item's
//              sources S', then its weights) than phase A plus stage 1 on its temporaries keeps
//              no temporaries;
//   phase C    the destination's combinations, by round.
// Storage is member-major: a member of a slab is a dense rows x cols block. The destination layouts
// are the ones later bonds read; the rest is the planner's own order.
namespace vibemaquis::plan {

namespace step_detail {

constexpr Word none = ~Word{0};
constexpr Index route_words = 7, task_words = 10, entry_words = 14, product_words = 16,
                dense_words = 12;

// The step's input sections, where the planner runs.
struct StepInputs {
    Word right = 0U, site = 0U, scratch_cap = 0U, finals_count = 0U, kinds = 0U, spins = 0U,
         trimmed = 0U, crossover = 0U;
    bool identity_bra = false;
    Table groups, pairs, shape_only, finals, full_classes, dest_classes, phase_a, a_rows, a_terms,
        phase_c, c_rows, c_terms, weights;
    Table source_classes, source_blocks, source_slabs, site_blocks, basis, left_index, right_index,
        local_ops, local_blocks, recoupling, bra_blocks, bra_basis, bra_left, bra_right;
};

VM_PLAN_FN inline int spin_of(Word charge) {
    return static_cast<int>(charge & 0xffffU);
}
VM_PLAN_FN inline int particles_of(Word charge) {
    return static_cast<int>((charge >> 16U) & 0xffffU) - 32768;
}

// Routes: per basis entry whose result the site holds (right step: reverse, left: forward), as
// (key physical, key sector, other sector, its dimension, site block, slice offset, sector order).
VM_PLAN_FN inline Index index_of(const Table& index, Word charge) {
    for (Index i = 0; i < index.count; ++i)
        if (index.rows[i * 2] == charge)
            return i;
    return -1;
}
VM_PLAN_FN inline Index site_block_of(const StepInputs& in, Word result) {
    for (Index b = 0; b < in.site_blocks.count; ++b)
        if (in.site_blocks.rows[b * 4] == result && in.site_blocks.rows[b * 4 + 1] == result)
            return b;
    return -1;
}
VM_PLAN_FN inline void route_row(Index i, const StepInputs& in, Word* routes,
                                 unsigned char* valid) {
    const Word* e = in.basis.rows + i * 5; // left (physical), right (bond), result, offset, extent
    Word* r = routes + i * route_words;
    valid[i] = 0;
    const Index block = site_block_of(in, e[2]);
    if (block < 0)
        return;
    if (in.identity_bra && in.right != 0U) {
        r[0] = e[0];
        r[1] = e[1];
        r[2] = e[2];
        r[3] = in.site_blocks.rows[block * 4 + 2];
        r[4] = static_cast<Word>(block);
        r[5] = e[3];
        r[6] = static_cast<Word>(block);
        valid[i] = 1;
        return;
    }
    const Table& index = in.right != 0U ? in.left_index : in.right_index;
    const Index x = index_of(index, in.right != 0U ? e[1] : e[2]);
    if (x < 0)
        return;
    r[0] = e[0];
    r[1] = in.right != 0U ? e[2] : e[1];
    r[2] = in.right != 0U ? e[1] : e[2];
    r[3] = index.rows[x * 2 + 1];
    r[4] = static_cast<Word>(block);
    r[5] = e[3];
    r[6] = static_cast<Word>(x);
    valid[i] = 1;
}
VM_PLAN_FN inline void route_range(const Word* routes, Index count, Word physical, Word sector,
                                   Index& lo, Index& hi) {
    Index a = 0, b = count;
    while (a < b) {
        const Index m = (a + b) / 2;
        const Word* r = routes + m * route_words;
        if (r[0] < physical || (r[0] == physical && r[1] < sector))
            a = m + 1;
        else
            b = m;
    }
    lo = a;
    b = count;
    while (a < b) {
        const Index m = (a + b) / 2;
        const Word* r = routes + m * route_words;
        if (r[0] < physical || (r[0] == physical && r[1] <= sector))
            a = m + 1;
        else
            b = m;
    }
    hi = a;
}

// The one-site recoupling from its dense table; zero outside it.
VM_PLAN_FN inline double recoupling(const StepInputs& in, int a, int c, int d, int e, int f, int g,
                                    int i) {
    if (a < 0 || a > static_cast<int>(in.spins) || c - a < -1 || c - a > 1 || d < 0 || d > 4 ||
        e < 0 || e > 2 || f < 0 || f > 4 || g - a < -4 || g - a > 4 || i - g < -1 || i - g > 1)
        return 0.0;
    const Index index =
        (((((static_cast<Index>(a) * 3 + (c - a + 1)) * 5 + d) * 3 + e) * 5 + f) * 9 +
         (g - a + 4)) *
            3 +
        (i - g + 1);
    return as_double(in.recoupling.rows[index]);
}

// A kernel: per skeleton group, then per shape-only (class, kind, rank) with an output class.
struct Kernel {
    Word cls, kind;
    int rank;
    Word group; // a skeleton group, or none (shape only)
};
VM_PLAN_FN inline void make_kernel(Index q, const StepInputs& in, Kernel* kernels,
                                   Word* full_class) {
    if (q < in.groups.count) {
        const Word* g = in.groups.rows + q * 7;
        kernels[q] = {g[1], g[2], static_cast<int>(g[3]), static_cast<Word>(q)};
        full_class[q] = in.finals.rows[in.pairs.rows[g[5] * 2 + 1] * 4];
        return;
    }
    const Word* s = in.shape_only.rows + (q - in.groups.count) * 4;
    kernels[q] = {s[0], s[1], static_cast<int>(s[2]), none};
    full_class[q] = s[3];
}
// Visits a kernel's candidate tasks in the host's order: f(local block, class block, ket route, bra
// route).
template <class F>
VM_PLAN_FN void visit(const StepInputs& in, const Word* routes, Index route_count,
                      const Word* bra_routes, Index bra_count, const Kernel& k, F&& f) {
    const Word* op = in.local_ops.rows + k.kind * 3;
    const Word* cls = in.source_classes.rows + k.cls * 4;
    for (Word oi = op[1]; oi < op[1] + op[2]; ++oi) {
        const Word* local = in.local_blocks.rows + oi * 3;
        for (Word si = 0; si < cls[3]; ++si) {
            const Word* slab = in.source_slabs.rows + in.source_blocks.rows[(cls[2] + si) * 2] * 6;
            Index k0 = 0, k1 = 0, b0 = 0, b1 = 0;
            route_range(routes, route_count, local[0], slab[0], k0, k1);
            route_range(bra_routes, bra_count, local[1], slab[1], b0, b1);
            for (Index ket = k0; ket < k1; ++ket)
                for (Index bra = b0; bra < b1; ++bra)
                    f(oi, si, ket, bra);
        }
    }
}
// Tasks: (kernel, local block, class block, ket route, bra route, recoupling bits, output source,
// output target, output rows, output cols); a count pass, then a write pass at `base`.
VM_PLAN_FN inline void kernel_tasks(Index q, const StepInputs& in, const Word* routes,
                                    Index route_count, const Word* bra_routes, Index bra_count,
                                    const Kernel* kernels, bool write, const Word* base,
                                    Word* count, Word* tasks) {
    const Kernel k = kernels[q];
    const int class_rank = static_cast<int>(in.source_classes.rows[k.cls * 4]);
    const int op_rank = static_cast<int>(in.local_ops.rows[k.kind * 3]);
    const int left_spin = in.right != 0U ? k.rank : class_rank;
    const int right_spin = in.right != 0U ? class_rank : k.rank;
    Word n = 0U;
    visit(in, routes, route_count, bra_routes, bra_count, k,
          [&](Word oi, Word si, Index ket_route, Index bra_route) {
              const Word* slab =
                  in.source_slabs.rows +
                  in.source_blocks.rows[(in.source_classes.rows[k.cls * 4 + 2] + si) * 2] * 6;
              const Word* ket = routes + ket_route * route_words;
              const Word* bra = bra_routes + bra_route * route_words;
              const Word kl = in.right != 0U ? ket[2] : slab[0],
                         kr = in.right != 0U ? slab[0] : ket[2];
              const Word bl = in.right != 0U ? bra[2] : slab[1],
                         br = in.right != 0U ? slab[1] : bra[2];
              const double factor = recoupling(in, spin_of(kl), spin_of(kr), left_spin, op_rank,
                                               right_spin, spin_of(bl), spin_of(br));
              if (factor == 0.0)
                  return;
              if (write) {
                  Word* t = tasks + (base[q] + n) * task_words;
                  t[0] = static_cast<Word>(q);
                  t[1] = oi;
                  t[2] = si;
                  t[3] = static_cast<Word>(ket_route);
                  t[4] = static_cast<Word>(bra_route);
                  t[5] = as_word(factor);
                  t[6] = ket[2];
                  t[7] = bra[2];
                  t[8] = ket[3];
                  t[9] = bra[3];
              }
              ++n;
          });
    count[q] = n;
}

// A layout's tables where the planner runs. Column-major (the stored boundaries): element (i, m, c)
// of a slab at offset + i + rows (m + members c); a device's compact copy holds per slab one
// column-major sub-slab of consecutive members (`sub`: per slab its offset, first member and
// members). Member-major (the step's own temporaries): a member is a dense rows x cols block;
// compact storage maps each present member to its offset (`local`, by `member_base`).
struct Layout {
    const Word *classes = nullptr, *blocks = nullptr, *slabs = nullptr;
    Index class_count = 0;
    bool member_major = false;
    const Word* sub = nullptr;
    const Word *local = nullptr, *member_base = nullptr;
};
// A class's block of key (source, target), or -1.
VM_PLAN_FN inline Index find_block(const Layout& l, Word cls, Word source, Word target) {
    const Word* c = l.classes + cls * 3;
    Index lo = 0, hi = static_cast<Index>(c[2]);
    const Word a = charge_order(source), b = charge_order(target);
    while (lo < hi) {
        const Index m = (lo + hi) / 2;
        const Word* s = l.slabs + l.blocks[(c[1] + static_cast<Word>(m)) * 2] * 6;
        if (charge_order(s[0]) < a || (charge_order(s[0]) == a && charge_order(s[1]) < b))
            lo = m + 1;
        else
            hi = m;
    }
    if (lo < static_cast<Index>(c[2])) {
        const Word* s = l.slabs + l.blocks[(c[1] + static_cast<Word>(lo)) * 2] * 6;
        if (s[0] == source && s[1] == target)
            return lo;
    }
    return -1;
}
// A member's first column, the stride between its columns, and the stride between consecutive
// members.
VM_PLAN_FN inline Word member_offset(const Layout& l, Word cls, Word b, Word member) {
    const Word* block = l.blocks + (l.classes[cls * 3 + 1] + b) * 2;
    const Word* slab = l.slabs + block[0] * 6;
    if (l.member_major)
        return l.local != nullptr ? l.local[l.member_base[block[0]] + block[1] + member]
                                  : slab[5] + slab[2] * slab[3] * (block[1] + member);
    if (l.sub != nullptr)
        return l.sub[block[0] * 3] + slab[2] * (block[1] + member - l.sub[block[0] * 3 + 1]);
    return slab[5] + slab[2] * (block[1] + member);
}
VM_PLAN_FN inline Word column_stride(const Layout& l, Word cls, Word b) {
    const Word slab_index = l.blocks[(l.classes[cls * 3 + 1] + b) * 2];
    const Word* slab = l.slabs + slab_index * 6;
    if (l.member_major)
        return slab[2];
    return slab[2] * (l.sub != nullptr ? l.sub[slab_index * 3 + 2] : slab[4]);
}
VM_PLAN_FN inline Word member_stride(const Layout& l, Word cls, Word b) {
    const Word* slab = l.slabs + l.blocks[(l.classes[cls * 3 + 1] + b) * 2] * 6;
    return l.member_major ? slab[2] * slab[3] : slab[2];
}
VM_PLAN_FN inline const Word* slab_of_block(const Layout& l, Word cls, Word b) {
    return l.slabs + l.blocks[(l.classes[cls * 3 + 1] + b) * 2] * 6;
}
// Entries: (group, temporary, slab, source run, destination slab, destination run, ket block, ket
// offset, bra block, bra offset, alpha bits, pack, operand, task).
VM_PLAN_FN inline void make_entry(Index i, const StepInputs& in, const Word* routes,
                                  const Word* bra_routes, const Kernel* kernels, const Word* tasks,
                                  const Layout& source, const Layout& temporaries,
                                  const Word* temporary_class, const Layout& destination,
                                  Word* entries, unsigned char* keep) {
    const Word* t = tasks + i * task_words;
    const Kernel k = kernels[t[0]];
    keep[i] = 0;
    if (k.group == none)
        return;
    const Word* g =
        in.groups.rows + k.group * 7; // temporary, cls, kind, rank, occupation, pair0, pairs
    const Word* local = in.local_blocks.rows + t[1] * 3;
    const double occupation = g[4] != 0U ? static_cast<double>(particles_of(local[0])) : 1.0;
    const double alpha = product(product(as_double(t[5]), as_double(local[2])), occupation);
    if (alpha == 0.0)
        return;
    const Word first_final = in.pairs.rows[g[5] * 2 + 1];
    const Word destination_class = in.finals.rows[first_final * 4 + 2];
    const Index destination_block = find_block(destination, destination_class, t[6], t[7]);
    if (destination_block < 0)
        return;
    const Word* db =
        destination.blocks +
        (destination.classes[destination_class * 3 + 1] + static_cast<Word>(destination_block)) * 2;
    const Layout& from = g[0] != 0U ? temporaries : source;
    const Word cls = g[0] != 0U ? temporary_class[k.cls] : k.cls;
    const Word* sb = from.blocks + (from.classes[cls * 3 + 1] + t[2]) * 2;
    const Word* ket = routes + t[3] * route_words;
    const Word* bra = bra_routes + t[4] * route_words;
    Word* e = entries + i * entry_words;
    e[0] = k.group;
    e[1] = g[0];
    e[2] = sb[0];
    e[3] = sb[1];
    e[4] = db[0];
    e[5] = db[1];
    e[6] = ket[4];
    e[7] = ket[5];
    e[8] = bra[4];
    e[9] = bra[5];
    e[10] = as_word(alpha);
    e[11] = none;
    e[12] = none;
    e[13] = static_cast<Word>(i);
    keep[i] = 1;
}

// Packs per (sector, depth): rows of site blocks (right steps) or basis slices (left), as
// PackBuilder.
VM_PLAN_FN inline void pack_rows(Index p, const StepInputs& in, const Word* sector,
                                 const Word* depth, Word* rows, Word* slices) {
    Word r = 0U, n = 0U;
    if (in.identity_bra && in.right != 0U) {
        for (Index j = 0; j < in.basis.count; ++j) {
            const Word* e = in.basis.rows + j * 5;
            const Index b = site_block_of(in, e[2]);
            if (b >= 0 && e[1] == sector[p]) {
                r += in.site_blocks.rows[b * 4 + 2];
                ++n;
            }
        }
        rows[p] = r;
        slices[p] = n;
        return;
    }
    for (Index b = 0; b < in.site_blocks.count; ++b) {
        const Word* block = in.site_blocks.rows + b * 4;
        if (in.right != 0U) {
            if (block[1] == sector[p]) {
                r += block[2];
                ++n;
            }
            continue;
        }
        for (Index j = 0; j < in.basis.count; ++j) {
            const Word* e = in.basis.rows + j * 5;
            if (e[1] == sector[p] && e[2] == block[0]) {
                r += (e[4] / depth[p]) * block[3];
                n += e[4] / depth[p];
            }
        }
    }
    rows[p] = r;
    slices[p] = n;
}
// Slices: (site block, start, pack row, transposed).
VM_PLAN_FN inline void pack_slices(Index p, const StepInputs& in, const Word* sector,
                                   const Word* depth, const Word* slice_base, Word* slices) {
    Word r = 0U, n = slice_base[p];
    if (in.identity_bra && in.right != 0U) {
        for (Index j = 0; j < in.basis.count; ++j) {
            const Word* e = in.basis.rows + j * 5;
            const Index b = site_block_of(in, e[2]);
            if (b >= 0 && e[1] == sector[p]) {
                Word* s = slices + n++ * 4;
                s[0] = static_cast<Word>(b);
                s[1] = e[3];
                s[2] = r;
                s[3] = 2U; // native right product: a contiguous column range
                r += in.site_blocks.rows[b * 4 + 2];
            }
        }
        return;
    }
    for (Index b = 0; b < in.site_blocks.count; ++b) {
        const Word* block = in.site_blocks.rows + b * 4;
        if (in.right != 0U) {
            if (block[1] == sector[p]) {
                Word* s = slices + n * 4;
                s[0] = static_cast<Word>(b);
                s[1] = 0U;
                s[2] = r;
                s[3] = 0U;
                r += block[2];
                ++n;
            }
            continue;
        }
        for (Index j = 0; j < in.basis.count; ++j) {
            const Word* e = in.basis.rows + j * 5;
            if (e[1] != sector[p] || e[2] != block[0])
                continue;
            for (Word q = 0; q < e[4] / depth[p]; ++q) {
                Word* s = slices + n * 4;
                s[0] = static_cast<Word>(b);
                s[1] = e[3] + q * depth[p];
                s[2] = r;
                s[3] = 1U;
                r += block[3];
                ++n;
            }
        }
    }
}
VM_PLAN_FN inline Word pack_row(const Word* slices, Word begin, Word end, Word block, Word start,
                                bool right) {
    for (Word i = begin; i < end; ++i) {
        const Word* s = slices + i * 4;
        if (s[0] == block && (right || s[1] == start))
            return s[2] + (right ? start : 0U);
    }
    return none;
}

struct RouteBefore { // routes by (physical, sector, sector order)
    const Word* routes;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        const Word* x = routes + a * route_words;
        const Word* y = routes + b * route_words;
        if (x[0] != y[0])
            return x[0] < y[0];
        if (x[1] != y[1])
            return x[1] < y[1];
        return x[6] < y[6];
    }
};
struct PieceBefore { // GEMMs by (product, round, first pack row)
    const Word *product, *round, *row;
    VM_PLAN_FN bool operator()(Index x, Index y) const {
        if (product[x] != product[y])
            return product[x] < product[y];
        if (round[x] != round[y])
            return round[x] < round[y];
        return row[x] < row[y];
    }
};
struct SlabEnd {
    const Word* slabs;
    VM_PLAN_FN Word operator()(Index q) const {
        const Word* x = slabs + q * 6;
        return x[5] + x[2] * x[3] * x[4];
    }
};
struct KeyBefore { // five-word keys
    const Word* keys;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        for (Index i = 0; i < 5; ++i)
            if (keys[a * 5 + i] != keys[b * 5 + i])
                return keys[a * 5 + i] < keys[b * 5 + i];
        return false;
    }
};
struct SameKey {
    const Word* keys;
    VM_PLAN_FN bool operator()(Index a, Index b) const {
        for (Index i = 0; i < 5; ++i)
            if (keys[a * 5 + i] != keys[b * 5 + i])
                return false;
        return true;
    }
};
// A five-word key's index among the sorted keys.
VM_PLAN_FN inline Index find_key(const Word* keys, const Index* sorted, Index count,
                                 const Word* key) {
    Index lo = 0, hi = count;
    while (lo < hi) {
        const Index m = (lo + hi) / 2;
        const Word* x = keys + sorted[m] * 5;
        int c = 0;
        for (Index i = 0; i < 5 && c == 0; ++i)
            c = x[i] < key[i] ? -1 : x[i] > key[i] ? 1 : 0;
        if (c < 0)
            lo = m + 1;
        else
            hi = m;
    }
    return lo;
}

// Phase A (temporaries from the source) or C (in the destination): an instance (item, block); phase
// A item a reads source class c and writes temporaries class a, phase C item i reads and writes its
// destination class. Only `device`'s targets (none: all).
struct Phase {
    bool c;
    Table items, rows, terms; // A: (class, dense, first, sources, targets, w0 | row0, rows);
                              // C: (class, dense, first target | row0, first source | rows,
                              // sources, targets, w0, 0)
    Layout in, out;
    const Word *owner = nullptr, *member_base = nullptr;
    Word device = none;
};
VM_PLAN_FN inline bool owned(const Phase& ph, Word out_class, Word b, Word member) {
    if (ph.device == none)
        return true;
    const Word* block = ph.out.blocks + (ph.out.classes[out_class * 3 + 1] + b) * 2;
    return ph.owner[ph.member_base[block[0]] + block[1] + member] == ph.device;
}
struct PhaseItem {
    Word in_class, out_class, row0, rows;
    bool dense;
};
VM_PLAN_FN inline PhaseItem phase_item(const Phase& ph, Word item) {
    const Word* x = ph.items.rows + item * static_cast<Word>(ph.items.width);
    if (ph.c)
        return {x[0], x[0], x[2], x[3], x[1] != 0U};
    return {x[0], item, x[5], x[6], x[1] != 0U};
}
// Counts an instance's combinations, terms and dense entries (one per run of owned targets).
VM_PLAN_FN inline void phase_count(Index i, const Phase& ph, const Word* instances, Word* combos,
                                   Word* terms, Word* dense) {
    const Word item = instances[i * 2], b = instances[i * 2 + 1];
    const PhaseItem it = phase_item(ph, item);
    const Word* x = ph.items.rows + item * static_cast<Word>(ph.items.width);
    Word term_count = 0U, combo_count = 0U, pieces = 0U;
    if (it.dense) {
        const Word t0 = ph.c ? x[2] : 0U, targets = ph.c ? x[5] : x[4];
        for (Word t = 0; t < targets; ++t)
            pieces += owned(ph, it.out_class, b, t0 + t) &&
                              (t == 0U || !owned(ph, it.out_class, b, t0 + t - 1U))
                          ? 1U
                          : 0U;
    } else
        for (Word r = it.row0; r < it.row0 + it.rows; ++r) {
            const Word* row = ph.rows.rows + r * static_cast<Word>(ph.rows.width);
            if (!owned(ph, it.out_class, b, ph.c ? row[0] : r - it.row0))
                continue;
            ++combo_count;
            term_count += row[ph.c ? 2 : 1];
        }
    combos[i] = combo_count;
    terms[i] = term_count;
    dense[i] = pieces;
}
// Writes them: combinations (destination, ld, rows, cols, term0, term1), terms (source, ld, weight
// bits), dense entries (destination, source, rows, columns, destination column stride, sources,
// targets, weights, source column stride, accumulate, destination member stride, source member
// stride).
VM_PLAN_FN inline void phase_write(Index i, const Phase& ph, const Word* instances,
                                   const Word* combo_base, const Word* term_base,
                                   const Word* dense_base, Word* combos, Word* terms, Word* dense) {
    const Word item = instances[i * 2], b = instances[i * 2 + 1];
    const PhaseItem it = phase_item(ph, item);
    const Word* x = ph.items.rows + item * static_cast<Word>(ph.items.width);
    const Word* si = slab_of_block(ph.in, it.in_class, b);
    const Word* so = slab_of_block(ph.out, it.out_class, b);
    if (it.dense) { // targets [t0 + a, t0 + e) per owned run: the output and the weight columns
                    // shift by a
        const Word t0 = ph.c ? x[2] : 0U, targets = ph.c ? x[5] : x[4];
        Word k = dense_base[i];
        for (Word a = 0; a < targets;) {
            if (!owned(ph, it.out_class, b, t0 + a)) {
                ++a;
                continue;
            }
            Word e = a + 1U;
            while (e < targets && owned(ph, it.out_class, b, t0 + e))
                ++e;
            Word* d = dense + (k++) * dense_words;
            d[0] = member_offset(ph.out, it.out_class, b, t0 + a);
            d[1] = member_offset(ph.in, it.in_class, b, ph.c ? x[3] : x[2]);
            d[2] = ph.c ? so[2] : si[2];
            d[3] = ph.c ? so[3] : si[3];
            d[4] = column_stride(ph.out, it.out_class, b);
            d[5] = ph.c ? x[4] : x[3];
            d[6] = e - a;
            d[7] = (ph.c ? x[6] : x[5]) + d[5] * a;
            d[8] = column_stride(ph.in, it.in_class, b);
            d[9] = ph.c ? 1U : 0U;
            d[10] = member_stride(ph.out, it.out_class, b);
            d[11] = member_stride(ph.in, it.in_class, b);
            a = e;
        }
        return;
    }
    Word c = combo_base[i], t = term_base[i];
    for (Word r = 0; r < it.rows; ++r) {
        const Word* row = ph.rows.rows + (it.row0 + r) * static_cast<Word>(ph.rows.width);
        const Word target = ph.c ? row[0] : r, first = ph.c ? row[1] : row[0],
                   count = ph.c ? row[2] : row[1];
        if (!owned(ph, it.out_class, b, target))
            continue;
        Word* o = combos + c * 6;
        o[0] = member_offset(ph.out, it.out_class, b, target);
        o[1] = column_stride(ph.out, it.out_class, b);
        o[2] = so[2];
        o[3] = so[3];
        o[4] = t;
        o[5] = t + count;
        for (Word q = 0; q < count; ++q) {
            const Word* term = ph.terms.rows + (first + q) * 2;
            Word* w = terms + (t + q) * 3;
            w[0] = member_offset(ph.in, it.in_class, b, term[0]);
            w[1] = column_stride(ph.in, it.in_class, b);
            w[2] = term[1];
        }
        ++c;
        t += count;
    }
}

struct TemporaryPresent {
    const Word* owner;
    Word device;
    VM_PLAN_FN bool operator()(Index i) const { return owner[i] == device; }
};
struct OwnedGemm { // a GEMM (by product) whose product runs on `device`
    const Word *product, *owner;
    Word device;
    VM_PLAN_FN bool operator()(Index i) const { return owner[product[i]] == device; }
};

} // namespace step_detail

// A stage-2 GEMM: D (m x n at c within its round, ld ldc) += T (m x k at a in its product's
// scratch) B (k x n at b among the operands, ld k).
struct StepGemm {
    Word a, b, c, ldc, m, n, k;
    Word alpha = 0U;
};

// A phase's lists: combinations, terms and dense entries.
struct PhaseLists {
    Word *combos = nullptr, *terms = nullptr, *dense = nullptr;
    Index combo_count = 0, term_count = 0, dense_count = 0;
};

template <class Execution, class Arena>
PhaseLists phase_lists(const Execution& execution, const step_detail::Phase& ph, Arena& arena) {
    using namespace step_detail;
    const auto policy = execution.policy();
    PhaseLists out;
    const Index items = ph.items.count;
    // Instances: per item the blocks of its output class.
    Word* blocks = arena.template get<Word>(items + 1);
    Word* first = arena.template get<Word>(items + 1);
    execution.zero(blocks + items, sizeof(Word));
    each(execution, items, [=] VM_PLAN_FN(Index a) {
        blocks[a] = ph.out.classes[phase_item(ph, static_cast<Word>(a)).out_class * 3 + 2];
    });
    thrust::exclusive_scan(policy, blocks, blocks + items + 1, first);
    const auto instances_count = static_cast<Index>(execution.read(first + items));
    Word* instances = arena.template get<Word>(instances_count * 2);
    each(execution, items, [=] VM_PLAN_FN(Index a) {
        for (Word k = 0; k < blocks[a]; ++k) {
            instances[(first[a] + k) * 2] = static_cast<Word>(a);
            instances[(first[a] + k) * 2 + 1] = k;
        }
    });
    Word* combos = arena.template get<Word>(instances_count + 1);
    Word* terms = arena.template get<Word>(instances_count + 1);
    Word* dense = arena.template get<Word>(instances_count + 1);
    Word* combo_base = arena.template get<Word>(instances_count + 1);
    Word* term_base = arena.template get<Word>(instances_count + 1);
    Word* dense_base = arena.template get<Word>(instances_count + 1);
    for (Word* tail : {combos, terms, dense})
        execution.zero(tail + instances_count, sizeof(Word));
    each(execution, instances_count,
         [=] VM_PLAN_FN(Index i) { phase_count(i, ph, instances, combos, terms, dense); });
    thrust::exclusive_scan(policy, combos, combos + instances_count + 1, combo_base);
    thrust::exclusive_scan(policy, terms, terms + instances_count + 1, term_base);
    thrust::exclusive_scan(policy, dense, dense + instances_count + 1, dense_base);
    out.combo_count = static_cast<Index>(execution.read(combo_base + instances_count));
    out.term_count = static_cast<Index>(execution.read(term_base + instances_count));
    out.dense_count = static_cast<Index>(execution.read(dense_base + instances_count));
    out.combos = arena.template get<Word>(out.combo_count * 6);
    out.terms = arena.template get<Word>(out.term_count * 3);
    out.dense = arena.template get<Word>(out.dense_count * dense_words);
    Word *out_combos = out.combos, *out_terms = out.terms, *out_dense = out.dense;
    each(execution, instances_count, [=] VM_PLAN_FN(Index i) {
        phase_write(i, ph, instances, combo_base, term_base, dense_base, out_combos, out_terms,
                    out_dense);
    });
    return out;
}

// A planned step: its layouts, lists and the inputs of every device's share, where the planner ran;
// the round and range tables on the host.
struct StepPlan {
    step_detail::StepInputs in;
    Word devices = 1U;
    LayoutTables full, destination, temporaries;
    step_detail::Layout source_layout, temporary_layout, destination_layout;
    Index tasks = 0, entries = 0, packs = 0, slices_count = 0, operands = 0, products_count = 0,
          gemms = 0;
    const Word *slices = nullptr, *slice_base = nullptr, *pack_rows = nullptr,
               *pack_depth = nullptr, *pack_offset = nullptr, *pack_of_slice = nullptr,
               *operand_rows = nullptr, *site_at = nullptr, *bra_at = nullptr;
    // Products (temporary, offset of the first member, pack offset, pack rows, depth, cols, slab,
    // first, count, scratch, between members, between columns; folded: the item's sources, its
    // weights' offset at the first target, the sources' slab and first member) with their
    // devices; GEMMs grouped by product, each one's product and round.
    const Word *products = nullptr, *owner = nullptr;
    const StepGemm* gemm_rows = nullptr;
    const Word *gemm_product = nullptr, *gemm_round = nullptr;
    const double* product_flops = nullptr;
    // Per source / temporary slab member: its device, the devices needing it for phase A (a range,
    // first << 32 | end), the slabs' bases.
    const Word *source_owner = nullptr, *source_need = nullptr, *source_member_base = nullptr,
               *temporary_owner = nullptr, *temporary_member_base = nullptr;
    Index source_members = 0, temporary_members = 0, folded_items = 0;
    Index rounds = 0;
    Word round_extent = 0U;
    std::vector<Word> round_begin, round_end; // per round
    // Per (device, source slab), device-major: the first member it holds and how many (its
    // sub-slab).
    std::vector<Word> source_first, source_count;
    const Word *source_range_first = nullptr, *source_range_count = nullptr;
    std::vector<Index> phase_c_combo_first, phase_c_dense_first; // per round
    PhaseLists phase_c;
    Word pack_elements = 0U, operand_elements = 0U, site_elements = 0U, bra_elements = 0U,
         source_elements = 0U;
};

// The step whose input words are `words` (host memory, `count` words), for `devices` devices with
// destination rounds of `round_cap` elements; tables come from `arena`. `fold_every_fit` folds
// every dense item whose fold fits, whatever it costs (small cases reach the fold path).
template <class Execution, class Arena>
StepPlan plan_step(const Execution& execution, const Word* words, Index count, Word devices,
                   Word round_cap, Arena& arena, bool fold_every_fit = false) {
    using namespace step_detail;
    if (devices == 0U || devices >= (Word{1} << 32U))
        throw std::invalid_argument("a step plan spans 1 to 2^32 - 1 devices: got " +
                                    vm::base::text(devices)); // need ranges
    const auto policy = execution.policy();
    StepPlan out;
    out.devices = devices;
    const Word G = devices;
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
    StepInputs in;
    {
        const Word* s = words + at[1];
        in.right = s[0];
        in.site = s[1];
        in.scratch_cap = s[2];
        in.finals_count = s[3];
        in.kinds = s[4];
        in.spins = s[5];
        in.trimmed = s[6];
        in.crossover = s[7];
    }
    in.groups = sections[2];
    in.pairs = sections[3];
    in.shape_only = sections[4];
    in.finals = sections[5];
    in.full_classes = sections[6];
    in.dest_classes = sections[7];
    in.phase_a = sections[8];
    in.a_rows = sections[9];
    in.a_terms = sections[10];
    in.phase_c = sections[11];
    in.c_rows = sections[12];
    in.c_terms = sections[13];
    in.weights = sections[14];
    in.source_classes = sections[15];
    in.source_blocks = sections[16];
    in.source_slabs = sections[17];
    in.site_blocks = sections[18];
    in.basis = sections[19];
    in.left_index = sections[20];
    in.right_index = sections[21];
    in.local_ops = sections[22];
    in.local_blocks = sections[23];
    in.recoupling = sections[24];
    in.identity_bra = sections.contains(29U);
    const bool rectangular = sections.contains(25U);
    in.bra_blocks = rectangular ? sections[25] : in.site_blocks;
    in.bra_basis = rectangular ? sections[26] : in.basis;
    in.bra_left = rectangular ? sections[27] : in.left_index;
    in.bra_right = rectangular ? sections[28] : in.right_index;
    const auto read = [&](const Word* p) { return execution.read(p); };
    // Ket and bra may have different retained bonds (an identity bra leaves a product basis open).
    const auto make_routes = [&](const StepInputs& input) {
        const Index basis = input.basis.count;
        Word* route_rows = arena.template get<Word>(basis * route_words);
        auto* valid = arena.template get<unsigned char>(basis);
        each(execution, basis, [=] VM_PLAN_FN(Index i) { route_row(i, input, route_rows, valid); });
        Index* route_order = arena.template get<Index>(basis);
        const Index count = thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                                            thrust::counting_iterator<Index>(basis), route_order,
                                            [=] VM_PLAN_FN(Index i) { return valid[i] != 0; }) -
                            route_order;
        thrust::sort(policy, route_order, route_order + count, RouteBefore{route_rows});
        Word* routes = arena.template get<Word>(count * route_words);
        each(execution, count * route_words, [=] VM_PLAN_FN(Index q) {
            routes[q] = route_rows[route_order[q / route_words] * route_words + q % route_words];
        });
        return std::pair<const Word*, Index>{routes, count};
    };
    const auto [routes, routes_count] = make_routes(in);
    StepInputs bra_input = in;
    bra_input.site_blocks = in.bra_blocks;
    bra_input.basis = in.bra_basis;
    bra_input.left_index = in.bra_left;
    bra_input.right_index = in.bra_right;
    const auto [bra_routes, bra_count] = in.identity_bra
                                             ? std::pair{sections[29].rows, sections[29].count}
                                         : rectangular ? make_routes(bra_input)
                                                       : std::pair{routes, routes_count};
    // 2. Kernels and their tasks.
    const Index kernel_count = in.groups.count + in.shape_only.count;
    auto* kernels = arena.template get<Kernel>(kernel_count);
    Word* kernel_full = arena.template get<Word>(kernel_count);
    each(execution, kernel_count,
         [=] VM_PLAN_FN(Index q) { make_kernel(q, in, kernels, kernel_full); });
    Word* task_count = arena.template get<Word>(kernel_count + 1);
    Word* task_base = arena.template get<Word>(kernel_count + 1);
    execution.zero(task_count + kernel_count, sizeof(Word));
    each(execution, kernel_count, [=] VM_PLAN_FN(Index q) {
        kernel_tasks(q, in, routes, routes_count, bra_routes, bra_count, kernels, false, nullptr,
                     task_count, nullptr);
    });
    thrust::exclusive_scan(policy, task_count, task_count + kernel_count + 1, task_base);
    const auto tasks_count = static_cast<Index>(read(task_base + kernel_count));
    Word* tasks = arena.template get<Word>(tasks_count * task_words);
    each(execution, kernel_count, [=] VM_PLAN_FN(Index q) {
        kernel_tasks(q, in, routes, routes_count, bra_routes, bra_count, kernels, true, task_base,
                     task_count, tasks);
    });
    out.tasks = tasks_count;
    // 3. Layouts: the full destination (every task's output block in its kernel's class), the kept
    // destination, the temporaries.
    const Index full_classes = in.full_classes.count, dest_classes = in.dest_classes.count;
    const Index a_items = in.phase_a.count;
    Word* full_members = arena.template get<Word>(full_classes);
    Word* dest_members = arena.template get<Word>(dest_classes);
    Word* kept_of = arena.template get<Word>(full_classes + 1);
    thrust::fill(policy, kept_of, kept_of + full_classes + 1, none);
    each(execution, full_classes,
         [=] VM_PLAN_FN(Index c) { full_members[c] = in.full_classes.rows[c * 2]; });
    each(execution, dest_classes, [=] VM_PLAN_FN(Index c) {
        dest_members[c] = in.dest_classes.rows[c * 2];
        kept_of[in.dest_classes.rows[c * 2 + 1]] = static_cast<Word>(c);
    });
    Word* full_entries = arena.template get<Word>(tasks_count * 5);
    Word* dest_entries = arena.template get<Word>(tasks_count * 5);
    each(execution, tasks_count, [=] VM_PLAN_FN(Index i) {
        const Word* t = tasks + i * task_words;
        const Word fc = kernel_full[t[0]], kept = kept_of[fc];
        Word* f = full_entries + i * 5;
        Word* d = dest_entries + i * 5;
        f[0] = fc;
        f[1] = t[6];
        f[2] = t[7];
        f[3] = t[8];
        f[4] = t[9];
        d[0] = kept == none ? 0U : kept; // left out: an empty extent
        d[1] = t[6];
        d[2] = t[7];
        d[3] = kept == none ? 0U : t[8];
        d[4] = t[9];
    });
    const LayoutTables full =
        build_layout(execution, full_entries, tasks_count, full_members, full_classes, arena);
    const LayoutTables dest = in.trimmed != 0U ? build_layout(execution, dest_entries, tasks_count,
                                                              dest_members, dest_classes, arena)
                                               : full;
    // Destination rounds: consecutive slabs starting in one cap-sized window (a round reaches at
    // most a cap plus its last slab); per slab its round, per round its first offset and end.
    const Index dest_slabs = dest.slab_count;
    Word* slab_round = arena.template get<Word>(dest_slabs);
    Word* round_begin = arena.template get<Word>(dest_slabs);
    Word* round_end = arena.template get<Word>(dest_slabs);
    {
        const Word* slabs = dest.slabs;
        const Word cap = std::max<Word>(round_cap, 1U);
        each(execution, dest_slabs, [=] VM_PLAN_FN(Index q) {
            slab_round[q] =
                q == 0 || slabs[q * 6 + 5] / cap != slabs[(q - 1) * 6 + 5] / cap ? 1U : 0U;
        });
        thrust::inclusive_scan(policy, slab_round, slab_round + dest_slabs, slab_round);
        out.rounds = dest_slabs > 0 ? static_cast<Index>(read(slab_round + dest_slabs - 1)) : 0;
        execution.zero(round_end, dest_slabs * static_cast<Index>(sizeof(Word)));
        each(execution, dest_slabs, [=] VM_PLAN_FN(Index q) {
            const Word r = slab_round[q] - 1U;
            const Word* slab = slabs + q * 6;
            if (q == 0 || slab_round[q - 1] != slab_round[q])
                round_begin[r] = slab[5];
            atomic_max(round_end + r, slab[5] + slab[2] * slab[3] * slab[4]);
        });
        each(execution, dest_slabs, [=] VM_PLAN_FN(Index q) { slab_round[q] -= 1U; });
        out.round_begin = execution.read(round_begin, out.rounds);
        out.round_end = execution.read(round_end, out.rounds);
        for (Index r = 0; r < out.rounds; ++r)
            out.round_extent =
                std::max(out.round_extent, out.round_end[static_cast<std::size_t>(r)] -
                                               out.round_begin[static_cast<std::size_t>(r)]);
    }
    // Temporaries: per phase A item (its temporary class) its source class's blocks.
    Word* temp_blocks = arena.template get<Word>(a_items + 1);
    Word* temp_base = arena.template get<Word>(a_items + 1);
    Word* temp_members = arena.template get<Word>(a_items);
    Word* temporary_class = arena.template get<Word>(in.source_classes.count);
    thrust::fill(policy, temporary_class, temporary_class + in.source_classes.count, none);
    execution.zero(temp_blocks + a_items, sizeof(Word));
    each(execution, a_items, [=] VM_PLAN_FN(Index a) {
        const Word* x = in.phase_a.rows + a * 7;
        temp_blocks[a] = in.source_classes.rows[x[0] * 4 + 3];
        temp_members[a] = x[6];
        temporary_class[x[0]] = static_cast<Word>(a);
    });
    thrust::exclusive_scan(policy, temp_blocks, temp_blocks + a_items + 1, temp_base);
    const auto temp_entry_count = static_cast<Index>(read(temp_base + a_items));
    Word* temp_entries = arena.template get<Word>(temp_entry_count * 5);
    each(execution, a_items, [=] VM_PLAN_FN(Index a) {
        const Word* c = in.source_classes.rows + in.phase_a.rows[a * 7] * 4;
        for (Word b = 0; b < c[3]; ++b) {
            const Word* slab = in.source_slabs.rows + in.source_blocks.rows[(c[2] + b) * 2] * 6;
            Word* o = temp_entries + (temp_base[a] + b) * 5;
            o[0] = static_cast<Word>(a);
            o[1] = slab[0];
            o[2] = slab[1];
            o[3] = slab[2];
            o[4] = slab[3];
        }
    });
    const LayoutTables temps =
        build_layout(execution, temp_entries, temp_entry_count, temp_members, a_items, arena);
    // 4. Entries.
    Word* source_classes = arena.template get<Word>(in.source_classes.count * 3);
    each(execution, in.source_classes.count, [=] VM_PLAN_FN(Index c) {
        source_classes[c * 3] = in.source_classes.rows[c * 4 + 1];
        source_classes[c * 3 + 1] = in.source_classes.rows[c * 4 + 2];
        source_classes[c * 3 + 2] = in.source_classes.rows[c * 4 + 3];
    });
    const Layout source_layout{source_classes, in.source_blocks.rows, in.source_slabs.rows,
                               in.source_classes.count};
    const Layout temporary_layout{temps.classes, temps.blocks, temps.slabs, temps.class_count,
                                  true};
    const Layout destination_layout{dest.classes, dest.blocks, dest.slabs, dest.class_count};
    Word* entries = arena.template get<Word>(tasks_count * entry_words);
    auto* keep = arena.template get<unsigned char>(tasks_count);
    each(execution, tasks_count, [=] VM_PLAN_FN(Index i) {
        make_entry(i, in, routes, bra_routes, kernels, tasks, source_layout, temporary_layout,
                   temporary_class, destination_layout, entries, keep);
    });
    Index* live = arena.template get<Index>(tasks_count);
    const Index lives = thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                                        thrust::counting_iterator<Index>(tasks_count), live,
                                        [=] VM_PLAN_FN(Index i) { return keep[i] != 0; }) -
                        live;
    out.entries = lives;
    const auto entry_slab = [=] VM_PLAN_FN(const Word* e) {
        return (e[1] != 0U ? temps.slabs : in.source_slabs.rows) + e[2] * 6;
    };
    // 5. Packs per (sector, depth): keys (order(sector), depth, sector) sorted, unique; each
    // entry's pack.
    Word* pack_key = arena.template get<Word>(lives * 5);
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        const Word* slab = entry_slab(entries + live[j] * entry_words);
        Word* o = pack_key + j * 5;
        o[0] = charge_order(slab[0]);
        o[1] = slab[2];
        o[2] = slab[0];
        o[3] = 0U;
        o[4] = 0U;
    });
    Index* pack_sorted = arena.template get<Index>(lives);
    thrust::sequence(policy, pack_sorted, pack_sorted + lives);
    thrust::sort(policy, pack_sorted, pack_sorted + lives, KeyBefore{pack_key});
    const Index packs =
        thrust::unique(policy, pack_sorted, pack_sorted + lives, SameKey{pack_key}) - pack_sorted;
    out.packs = packs;
    Word* pack_sector = arena.template get<Word>(packs);
    Word* pack_depth = arena.template get<Word>(packs);
    Word* entry_pack = arena.template get<Word>(tasks_count);
    each(execution, packs, [=] VM_PLAN_FN(Index p) {
        pack_sector[p] = pack_key[pack_sorted[p] * 5 + 2];
        pack_depth[p] = pack_key[pack_sorted[p] * 5 + 1];
    });
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        entry_pack[live[j]] =
            static_cast<Word>(find_key(pack_key, pack_sorted, packs, pack_key + j * 5));
    });
    Word* pack_rows_of = arena.template get<Word>(packs + 1);
    Word* pack_slices_of = arena.template get<Word>(packs + 1);
    Word* pack_size = arena.template get<Word>(packs + 1);
    Word* pack_offset = arena.template get<Word>(packs + 1);
    Word* slice_base = arena.template get<Word>(packs + 1);
    execution.zero(pack_rows_of + packs, sizeof(Word));
    execution.zero(pack_slices_of + packs, sizeof(Word));
    each(execution, packs, [=] VM_PLAN_FN(Index p) {
        pack_rows(p, in, pack_sector, pack_depth, pack_rows_of, pack_slices_of);
    });
    each(execution, packs + 1, [=] VM_PLAN_FN(Index p) {
        pack_size[p] = p < packs ? pack_rows_of[p] * pack_depth[p] : 0U;
    });
    thrust::exclusive_scan(policy, pack_size, pack_size + packs + 1, pack_offset);
    thrust::exclusive_scan(policy, pack_slices_of, pack_slices_of + packs + 1, slice_base);
    const auto slices_count = static_cast<Index>(read(slice_base + packs));
    out.pack_elements = read(pack_offset + packs);
    Word* slices = arena.template get<Word>(slices_count * 4);
    each(execution, packs, [=] VM_PLAN_FN(Index p) {
        pack_slices(p, in, pack_sector, pack_depth, slice_base, slices);
    });
    // 6. Operands per (bra block, first, alpha, k, n): sorted unique, offsets by scan.
    Word* operand_key = arena.template get<Word>(lives * 5);
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        const Word* e = entries + live[j] * entry_words;
        Word* o = operand_key + j * 5;
        o[0] = e[8];
        o[1] = e[9];
        o[2] = e[10];
        o[3] = entry_slab(e)[3];
        o[4] = dest.slabs[e[4] * 6 + 3];
    });
    Index* operand_sorted = arena.template get<Index>(lives);
    thrust::sequence(policy, operand_sorted, operand_sorted + lives);
    thrust::sort(policy, operand_sorted, operand_sorted + lives, KeyBefore{operand_key});
    const Index operands =
        thrust::unique(policy, operand_sorted, operand_sorted + lives, SameKey{operand_key}) -
        operand_sorted;
    out.operands = in.identity_bra ? 0 : operands;
    Word* operand_size = arena.template get<Word>(operands + 1);
    Word* operand_offset = arena.template get<Word>(operands + 1);
    Word* operand_rows = arena.template get<Word>(operands * 7);
    Word* entry_operand = arena.template get<Word>(tasks_count);
    execution.zero(operand_size + operands, sizeof(Word));
    each(execution, operands, [=] VM_PLAN_FN(Index o) {
        operand_size[o] = in.identity_bra ? 0U
                                          : operand_key[operand_sorted[o] * 5 + 3] *
                                                operand_key[operand_sorted[o] * 5 + 4];
    });
    thrust::exclusive_scan(policy, operand_size, operand_size + operands + 1, operand_offset);
    out.operand_elements = read(operand_offset + operands);
    each(execution, operands, [=] VM_PLAN_FN(Index o) {
        const Word* x = operand_key + operand_sorted[o] * 5;
        Word* y = operand_rows + o * 7;
        for (Index i = 0; i < 5; ++i)
            y[i] = x[i];
        y[5] = operand_offset[o];
        y[6] = 0U;
    });
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        entry_operand[live[j]] =
            static_cast<Word>(find_key(operand_key, operand_sorted, operands, operand_key + j * 5));
    });
    // Slab keys (temporary, slab) of the live entries, sorted unique; each key's pack.
    Word* entry_key = arena.template get<Word>(lives);
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        const Word* e = entries + live[j] * entry_words;
        entry_key[j] = e[1] << 63U | e[2];
    });
    // Every entry of a key reads the same pack: one per key, sorted with the keys.
    Word* keys = arena.template get<Word>(lives);
    Word* key_pack = arena.template get<Word>(lives);
    execution.copy(keys, entry_key, lives * static_cast<Index>(sizeof(Word)));
    each(execution, lives, [=] VM_PLAN_FN(Index j) { key_pack[j] = entry_pack[live[j]]; });
    thrust::sort_by_key(policy, keys, keys + lives, key_pack);
    const Index key_count =
        thrust::unique_by_key(policy, keys, keys + lives, key_pack).first - keys;
    const auto key_index = [=] VM_PLAN_FN(Word key) {
        return thrust::lower_bound(thrust::seq, keys, keys + key_count, key) - keys;
    };
    const auto key_slab = [=] VM_PLAN_FN(Word key) {
        const Word slab = key & ~(Word{1} << 63U);
        return ((key >> 63U) != 0U ? temps.slabs : in.source_slabs.rows) + slab * 6;
    };
    // 7a. Owners: per source class block (in storage order) its source members, then its temporary
    // blocks' members, each to the device holding its FLOP midpoint (stage 1 and the GEMMs on it).
    // A device owning a temporary member needs the whole source block for phase A. Slabs are split
    // per size class (FLOPs per member, by factors of 16): every device gets its share of each
    // class, so small GEMMs, slow beyond their FLOPs on any device, spread evenly (coarse classes:
    // fewer cuts through blocks, less source replication).
    const Index source_blocks = in.source_blocks.count, source_slabs = in.source_slabs.count;
    const auto member_base = [&](const Word* slabs, Index n) {
        Word* members = arena.template get<Word>(n + 1);
        Word* base = arena.template get<Word>(n + 1);
        execution.zero(members + n, sizeof(Word));
        each(execution, n, [=] VM_PLAN_FN(Index q) { members[q] = slabs[q * 6 + 4]; });
        thrust::exclusive_scan(policy, members, members + n + 1, base);
        return base;
    };
    Word* source_member_base = member_base(in.source_slabs.rows, source_slabs);
    Word* temporary_member_base = member_base(temps.slabs, temps.slab_count);
    const auto source_members = static_cast<Index>(read(source_member_base + source_slabs));
    const auto temporary_members =
        static_cast<Index>(read(temporary_member_base + temps.slab_count));
    // Per temporary member: its phase-A item (temporary class), block and target.
    Word* temporary_item = arena.template get<Word>(temporary_members);
    Word* temporary_block = arena.template get<Word>(temporary_members);
    Word* temporary_target = arena.template get<Word>(temporary_members);
    each(execution, a_items, [=] VM_PLAN_FN(Index a) {
        const Word* cls = temps.classes + a * 3;
        for (Word b = 0; b < cls[2]; ++b) {
            const Word* block = temps.blocks + (cls[1] + b) * 2;
            for (Word m = 0; m < cls[0]; ++m) {
                const Word i = temporary_member_base[block[0]] + block[1] + m;
                temporary_item[i] = static_cast<Word>(a);
                temporary_block[i] = b;
                temporary_target[i] = m;
            }
        }
    });
    auto* source_flops = arena.template get<double>(source_members);
    auto* temporary_flops = arena.template get<double>(temporary_members);
    execution.zero(source_flops, source_members * static_cast<Index>(sizeof(double)));
    execution.zero(temporary_flops, temporary_members * static_cast<Index>(sizeof(double)));
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        const Word* e = entries + live[j] * entry_words;
        const Word* slab = entry_slab(e);
        const Word* d = dest.slabs + e[4] * 6;
        double* f = e[1] != 0U ? temporary_flops + temporary_member_base[e[2]]
                               : source_flops + source_member_base[e[2]];
        const Word* g = in.groups.rows + e[0] * 7;
        for (Word q = 0; q < g[6]; ++q)
            atomic_add(f + e[3] + in.pairs.rows[(g[5] + q) * 2],
                       flops_per_multiply_add * static_cast<double>(d[2]) *
                           static_cast<double>(d[3]) * static_cast<double>(slab[3]));
    });
    each(execution, key_count, [=] VM_PLAN_FN(Index q) { // stage 1 per member, per slab key once
        const Word slab_index = keys[q] & ~(Word{1} << 63U);
        const Word* slab = key_slab(keys[q]);
        double* f = (keys[q] >> 63U) != 0U ? temporary_flops + temporary_member_base[slab_index]
                                           : source_flops + source_member_base[slab_index];
        const double per = flops_per_multiply_add * static_cast<double>(pack_rows_of[key_pack[q]]) *
                           static_cast<double>(slab[2]) * static_cast<double>(slab[3]);
        for (Word m = 0; m < slab[4]; ++m)
            f[m] += per;
    });
    Word* block_class = arena.template get<Word>(source_blocks);
    Word* block_key = arena.template get<Word>(source_blocks);
    Word* block_order = arena.template get<Word>(source_blocks);
    auto* block_weight = arena.template get<double>(source_blocks);
    auto* ordered_weight = arena.template get<double>(source_blocks);
    auto* weight_scan = arena.template get<double>(source_blocks);
    auto* block_start = arena.template get<double>(source_blocks);
    each(execution, in.source_classes.count, [=] VM_PLAN_FN(Index c) {
        const Word* cls = in.source_classes.rows + c * 4;
        for (Word b = cls[2]; b < cls[2] + cls[3]; ++b)
            block_class[b] = static_cast<Word>(c);
    });
    const auto block_member = [=] VM_PLAN_FN(Index b, Word m) {
        return source_member_base[in.source_blocks.rows[b * 2]] + in.source_blocks.rows[b * 2 + 1] +
               m;
    };
    each(execution, source_blocks, [=] VM_PLAN_FN(Index b) {
        double w = 0.0;
        for (Word m = 0; m < in.source_classes.rows[block_class[b] * 4 + 1]; ++m)
            w += source_flops[block_member(b, m)];
        block_weight[b] = w;
    });
    each(execution, a_items, [=] VM_PLAN_FN(Index a) {
        const Word c = in.phase_a.rows[a * 7];
        for (Word b = 0; b < in.source_classes.rows[c * 4 + 3]; ++b) {
            const Word* block = temps.blocks + (temps.classes[a * 3 + 1] + b) * 2;
            double w = 0.0;
            for (Word m = 0; m < temps.classes[a * 3]; ++m)
                w += temporary_flops[temporary_member_base[block[0]] + block[1] + m];
            atomic_add(block_weight + in.source_classes.rows[c * 4 + 2] + b, w);
        }
    });
    // Size classes: per slab, the base-16 exponent of its FLOPs per member; blocks ordered by
    // (class, slab, member), each class cut over the devices on its own.
    constexpr Word size_classes = 64U;
    auto* slab_weight = arena.template get<double>(source_slabs);
    Word* slab_class = arena.template get<Word>(source_slabs);
    auto* class_total = arena.template get<double>(static_cast<Index>(size_classes));
    execution.zero(slab_weight, source_slabs * static_cast<Index>(sizeof(double)));
    execution.zero(class_total, static_cast<Index>(size_classes * sizeof(double)));
    each(execution, source_blocks, [=] VM_PLAN_FN(Index b) {
        atomic_add(slab_weight + in.source_blocks.rows[b * 2], block_weight[b]);
    });
    each(execution, source_slabs, [=] VM_PLAN_FN(Index q) {
        const Word members = in.source_slabs.rows[q * 6 + 4];
        const double per = slab_weight[q] / static_cast<double>(members != 0U ? members : 1U);
        const int e = per >= 1.0 ? ilogb(per) / 4 : 0;
        slab_class[q] = static_cast<Word>(e < static_cast<int>(size_classes) ? e : 63);
    });
    if (source_slabs >= (Index{1} << 24U))
        throw std::length_error(
            "step planner: source slabs beyond the block key: " + vm::base::text(source_slabs) +
            " slabs, limit " + vm::base::text(Index{1} << 24U) + " (exclusive)");
    each(execution, source_blocks, [=] VM_PLAN_FN(Index b) {
        const Word slab = in.source_blocks.rows[b * 2];
        block_key[b] = slab_class[slab] << 56U | slab << 32U | in.source_blocks.rows[b * 2 + 1];
        block_order[b] = static_cast<Word>(b);
        atomic_add(class_total + slab_class[slab], block_weight[b]);
    });
    thrust::sort_by_key(policy, block_key, block_key + source_blocks, block_order);
    Word* ordered_class = arena.template get<Word>(source_blocks);
    each(execution, source_blocks, [=] VM_PLAN_FN(Index j) {
        ordered_weight[j] = block_weight[block_order[j]];
        ordered_class[j] = block_key[j] >> 56U;
    });
    thrust::inclusive_scan_by_key(policy, ordered_class, ordered_class + source_blocks,
                                  ordered_weight, weight_scan);
    each(execution, source_blocks, [=] VM_PLAN_FN(Index j) {
        block_start[block_order[j]] = weight_scan[j] - ordered_weight[j];
    });
    Word* source_owner = arena.template get<Word>(source_members);
    Word* temporary_owner = arena.template get<Word>(temporary_members);
    Word* source_need = arena.template get<Word>(source_members);
    thrust::fill(policy, source_owner, source_owner + source_members, none);
    thrust::fill(policy, temporary_owner, temporary_owner + temporary_members, none);
    each(execution, source_blocks, [=] VM_PLAN_FN(Index b) {
        const Word c = block_class[b], members = in.source_classes.rows[c * 4 + 1];
        const double weight = class_total[slab_class[in.source_blocks.rows[b * 2]]];
        const double total = weight > 1.0 ? weight : 1.0;
        double at = block_start[b];
        Word need_first = none, need_end = 0U; // the devices owning its temporary members
        const auto device = [&](double w) {
            const auto d = static_cast<Word>(static_cast<double>(G) * (at + 0.5 * w) / total);
            at += w;
            return d < G ? d : G - 1U;
        };
        for (Word m = 0; m < members; ++m)
            source_owner[block_member(b, m)] = device(source_flops[block_member(b, m)]);
        for (Index a = 0; a < a_items; ++a) {
            if (in.phase_a.rows[a * 7] != c)
                continue;
            const Word* block =
                temps.blocks + (temps.classes[a * 3 + 1] +
                                (static_cast<Word>(b) - in.source_classes.rows[c * 4 + 2])) *
                                   2;
            for (Word m = 0; m < temps.classes[a * 3]; ++m) {
                const Word i = temporary_member_base[block[0]] + block[1] + m;
                const Word d = device(temporary_flops[i]);
                temporary_owner[i] = d;
                need_first = d < need_first ? d : need_first; // devices rise along the items
                need_end = d + 1U;
            }
        }
        const Word need = need_end != 0U ? need_first << 32U | need_end : 0U;
        for (Word m = 0; m < members; ++m)
            source_need[block_member(b, m)] = need;
    });
    { // Per (device, source slab) the members it holds (owned or needed), consecutive by
      // construction.
        const Index ranges = static_cast<Index>(G) * source_slabs;
        Word* first = arena.template get<Word>(ranges);
        Word* last = arena.template get<Word>(ranges);
        Word* held = arena.template get<Word>(ranges);
        thrust::fill(policy, first, first + ranges, none);
        execution.zero(last, ranges * static_cast<Index>(sizeof(Word)));
        execution.zero(held, ranges * static_cast<Index>(sizeof(Word)));
        each(execution, source_slabs, [=] VM_PLAN_FN(Index q) {
            const Word* slab = in.source_slabs.rows + q * 6;
            for (Word m = 0; m < slab[4]; ++m) {
                const Word i = source_member_base[q] + m;
                const auto hold = [&](Word d) {
                    const auto at = static_cast<Index>(d) * source_slabs + q;
                    atomic_min(first + at, m);
                    atomic_max(last + at, m + 1U);
                    atomic_add(held + at, Word{1});
                };
                if (source_owner[i] != none)
                    hold(source_owner[i]);
                for (Word d = source_need[i] >> 32U; d < (source_need[i] & 0xffffffffU); ++d)
                    if (d != source_owner[i])
                        hold(d);
            }
        });
        out.source_first = execution.read(first, ranges);
        const auto ends = execution.read(last, ranges), counts = execution.read(held, ranges);
        out.source_count.assign(static_cast<std::size_t>(ranges), 0U);
        for (std::size_t r = 0; r < static_cast<std::size_t>(ranges); ++r) {
            if (counts[r] == 0U) {
                out.source_first[r] = 0U;
                continue;
            }
            if (counts[r] != ends[r] - out.source_first[r])
                throw std::logic_error(
                    "a device's source members of a slab are not consecutive: range " +
                    vm::base::text(r) + " holds " + vm::base::text(counts[r]) +
                    " members but spans " + vm::base::text(ends[r] - out.source_first[r]));
            out.source_count[r] = counts[r];
        }
        out.source_range_first = first;
        out.source_range_count = held;
    }
    // 7. Products: per slab key and member range at the scratch cap, cut where the owner or the
    // item changes.
    Word* key_products = arena.template get<Word>(key_count + 1);
    Word* key_product_base = arena.template get<Word>(key_count + 1);
    Word* key_range = arena.template get<Word>(key_count);
    execution.zero(key_products + key_count, sizeof(Word));
    const auto member_owner = [=] VM_PLAN_FN(Word key) {
        const Word slab = key & ~(Word{1} << 63U);
        return (key >> 63U) != 0U ? temporary_owner + temporary_member_base[slab]
                                  : source_owner + source_member_base[slab];
    };
    const auto member_item = [=] VM_PLAN_FN(Word key) -> const Word* {
        return (key >> 63U) != 0U ? temporary_item + temporary_member_base[key & ~(Word{1} << 63U)]
                                  : nullptr;
    };
    const Word cap = in.scratch_cap;
    each(execution, key_count, [=] VM_PLAN_FN(Index q) {
        const Word* slab = key_slab(keys[q]);
        const Word* owners = member_owner(keys[q]);
        const Word* items = member_item(keys[q]);
        const Word per = pack_rows_of[key_pack[q]] * slab[3];
        Word range = cap / (per != 0U ? per : 1U);
        range = range < 1U ? 1U : range > slab[4] ? slab[4] : range;
        Word n = 0U;
        for (Word m = 0, start = 0; m < slab[4]; ++m)
            if (m == 0U || m - start == range || owners[m] != owners[start] ||
                (items != nullptr && items[m] != items[start])) {
                ++n;
                start = m;
            }
        key_range[q] = range;
        key_products[q] = n;
    });
    thrust::exclusive_scan(policy, key_products, key_products + key_count + 1, key_product_base);
    const auto products_count = static_cast<Index>(read(key_product_base + key_count));
    Word* products = arena.template get<Word>(products_count * product_words);
    Word* owner = arena.template get<Word>(products_count);
    each(execution, key_count, [=] VM_PLAN_FN(Index q) {
        const Word slab_index = keys[q] & ~(Word{1} << 63U);
        const Word* slab = key_slab(keys[q]);
        const Word* owners = member_owner(keys[q]);
        const Word* items = member_item(keys[q]);
        Word j = key_product_base[q];
        for (Word first = 0; first < slab[4];) {
            Word n = 1U;
            while (first + n < slab[4] && n < key_range[q] && owners[first + n] == owners[first] &&
                   (items == nullptr || items[first + n] == items[first]))
                ++n;
            Word* x = products + j * product_words;
            x[0] = keys[q] >> 63U;
            const bool temporary = (keys[q] >> 63U) != 0U;
            x[1] = slab[5] + slab[2] * (temporary ? slab[3] * first : first);
            x[2] = pack_offset[key_pack[q]];
            x[3] = pack_rows_of[key_pack[q]];
            x[4] = slab[2];
            x[5] = slab[3];
            x[6] = slab_index;
            x[7] = first;
            x[8] = n;
            x[9] = pack_rows_of[key_pack[q]] * n * slab[3];
            x[10] = temporary ? slab[2] * slab[3] : slab[2]; // between members
            x[11] = temporary ? slab[2] : slab[2] * slab[4]; // between columns
            x[12] = x[13] = x[14] = x[15] = 0U;              // folds (step 10)
            owner[j++] = owners[first];
            first += n;
        }
    });
    // 8. Stage-2 GEMMs: per (entry, member pair), from its product's scratch, within its round.
    Word* gemm_count = arena.template get<Word>(lives + 1);
    Word* gemm_base = arena.template get<Word>(lives + 1);
    execution.zero(gemm_count + lives, sizeof(Word));
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        gemm_count[j] = in.groups.rows[entries[live[j] * entry_words] * 7 + 6];
    });
    thrust::exclusive_scan(policy, gemm_count, gemm_count + lives + 1, gemm_base);
    const auto gemms = static_cast<Index>(read(gemm_base + lives));
    out.gemms = gemms;
    auto* gemm_rows = arena.template get<StepGemm>(gemms);
    Word* gemm_product = arena.template get<Word>(gemms);
    Word* gemm_round = arena.template get<Word>(gemms);
    each(execution, lives, [=] VM_PLAN_FN(Index j) {
        const Word* e = entries + live[j] * entry_words;
        const Word* slab = entry_slab(e);
        const Word* d = dest.slabs + e[4] * 6;
        const Index key = key_index(entry_key[j]);
        const Word pack = entry_pack[live[j]], rows = pack_rows_of[pack];
        const Word row = pack_row(slices, slice_base[pack], slice_base[pack + 1], e[6], e[7],
                                  in.right != 0U && !in.identity_bra);
        const Word* g = in.groups.rows + e[0] * 7;
        for (Word q = 0; q < g[6]; ++q) {
            const Word* pair = in.pairs.rows + (g[5] + q) * 2;
            const Word member = e[3] + pair[0];
            Word a = key_product_base[key], z = key_product_base[key + 1];
            while (z - a > 1U) { // the key's product holding `member`
                const Word m = (a + z) / 2U;
                if (products[m * product_words + 7] <= member)
                    a = m;
                else
                    z = m;
            }
            const Word first = products[a * product_words + 7];
            const Word final_member = in.finals.rows[pair[1] * 4 + 3];
            const Word r = slab_round[e[4]];
            StepGemm x{};
            x.a = row + rows * (member - first);
            x.b = operand_rows[entry_operand[live[j]] * 7 + 5];
            x.c = d[5] + d[2] * (e[5] + final_member) - round_begin[r];
            x.ldc = d[2] * d[4];
            x.m = d[2];
            x.n = d[3];
            x.k = slab[3];
            x.alpha = as_word(1.0);
            if (in.identity_bra) {
                x.a = row;
                x.b = (member - first) * products[a * product_words + 10];
                x.c += x.ldc * e[9];
                x.n = slab[3];
                x.k = slab[2];
                x.alpha = e[10];
            }
            gemm_rows[gemm_base[j] + q] = x;
            gemm_product[gemm_base[j] + q] = a;
            gemm_round[gemm_base[j] + q] = r;
        }
    });
    // 9. FLOPs per product (stage 1 and its GEMMs): the devices' shares.
    auto* product_flops = arena.template get<double>(products_count);
    each(execution, products_count, [=] VM_PLAN_FN(Index p) {
        const Word* x = products + p * product_words;
        product_flops[p] = in.identity_bra
                               ? 0.0
                               : flops_per_multiply_add * static_cast<double>(x[3]) *
                                     static_cast<double>(x[4]) * static_cast<double>(x[8]) *
                                     static_cast<double>(x[5]);
    });
    each(execution, gemms, [=] VM_PLAN_FN(Index i) {
        atomic_add(product_flops + gemm_product[i],
                   flops_per_multiply_add * static_cast<double>(gemm_rows[i].m) *
                       static_cast<double>(gemm_rows[i].n) * static_cast<double>(gemm_rows[i].k));
    });
    // 10. Folds. Stage 1 runs per (round, product) piece over the pack rows the round's GEMMs read,
    // so a product's cost scales with its pieces' rows: on its temporaries (n targets) it is
    // rows cols n per piece row plus the item's phase A once (rows cols n sources per block); as
    // a fold, cols sources (rows + n). A dense item folds when that is cheaper over its products
    // and each product's fold scratch (pack rows x cols x sources) fits the scratch cap.
    Index folded_items = 0;
    if (gemms > 0 && a_items > 0 && !in.identity_bra) {
        auto* piece_rows = arena.template get<double>(products_count);
        execution.zero(piece_rows, products_count * static_cast<Index>(sizeof(double)));
        Index* order = arena.template get<Index>(gemms);
        Word* first_row = arena.template get<Word>(gemms);
        Word* reach = arena.template get<Word>(gemms);
        Word* segment = arena.template get<Word>(gemms);
        Word* end = arena.template get<Word>(gemms);
        each(execution, gemms, [=] VM_PLAN_FN(Index i) {
            first_row[i] = gemm_rows[i].a % products[gemm_product[i] * product_words + 3];
        });
        thrust::sequence(policy, order, order + gemms);
        thrust::sort(policy, order, order + gemms,
                     PieceBefore{gemm_product, gemm_round, first_row});
        each(execution, gemms, [=] VM_PLAN_FN(Index j) {
            segment[j] = gemm_product[order[j]] << 24U | gemm_round[order[j]];
            end[j] = first_row[order[j]] + gemm_rows[order[j]].m;
        });
        thrust::inclusive_scan_by_key(policy, segment, segment + gemms, end, reach,
                                      cuda::std::equal_to<Word>(), cuda::maximum<Word>());
        // A piece starts where a slice begins past the rows reached so far; it adds its rows when
        // it ends (the next slice starts a piece, or the segment changes).
        each(execution, gemms, [=] VM_PLAN_FN(Index j) {
            const bool last = j + 1 == gemms || segment[j + 1] != segment[j] ||
                              first_row[order[j + 1]] >= reach[j];
            if (!last)
                return;
            Index k = j; // back to the piece's first slice
            while (k > 0 && segment[k - 1] == segment[j] && first_row[order[k]] < reach[k - 1])
                --k;
            atomic_add(piece_rows + gemm_product[order[j]],
                       static_cast<double>(reach[j] - first_row[order[k]]));
        });
        auto* today = arena.template get<double>(a_items);
        auto* folded = arena.template get<double>(a_items);
        Word* unfit = arena.template get<Word>(a_items);
        execution.zero(today, a_items * static_cast<Index>(sizeof(double)));
        execution.zero(folded, a_items * static_cast<Index>(sizeof(double)));
        execution.zero(unfit, a_items * static_cast<Index>(sizeof(Word)));
        const Word cap = in.scratch_cap;
        each(execution, products_count, [=] VM_PLAN_FN(Index p) {
            const Word* x = products + p * product_words;
            if (x[0] == 0U)
                return;
            const Word a = temporary_item[temporary_member_base[x[6]] + x[7]];
            const Word* it = in.phase_a.rows + a * 7;
            if (it[1] == 0U)
                return;
            const double rows = static_cast<double>(x[4]), cols = static_cast<double>(x[5]),
                         n = static_cast<double>(x[8]), sources = static_cast<double>(it[3]);
            atomic_add(today + a, flops_per_multiply_add * piece_rows[p] * rows * cols * n);
            atomic_add(folded + a,
                       flops_per_multiply_add * piece_rows[p] * cols * sources * (rows + n));
            if (x[3] * x[5] * it[3] > cap)
                atomic_max(unfit + a, Word{1});
        });
        Word* fold = arena.template get<Word>(a_items + 1);
        Word* fold_count = arena.template get<Word>(a_items + 1);
        execution.zero(fold + a_items, sizeof(Word));
        each(execution, a_items, [=] VM_PLAN_FN(Index a) {
            const Word* it = in.phase_a.rows + a * 7;
            const Word* cls = temps.classes + a * 3;
            double once = 0.0; // phase A: per block, rows x cols per target and source
            for (Word b = 0; b < cls[2]; ++b) {
                const Word* slab = temps.slabs + temps.blocks[(cls[1] + b) * 2] * 6;
                once += flops_per_multiply_add * static_cast<double>(slab[2]) *
                        static_cast<double>(slab[3]) * static_cast<double>(cls[0]) *
                        static_cast<double>(it[3]);
            }
            fold[a] = it[1] != 0U && unfit[a] == 0U && today[a] > 0.0 &&
                              (fold_every_fit || folded[a] < today[a] + once)
                          ? 1U
                          : 0U;
        });
        thrust::exclusive_scan(policy, fold, fold + a_items + 1, fold_count);
        folded_items = static_cast<Index>(read(fold_count + a_items));
        // Folded items keep no temporaries (no owner: no phase A, no storage); their products
        // read the item's sources and weights.
        each(execution, temporary_members, [=] VM_PLAN_FN(Index i) {
            if (fold[temporary_item[i]] != 0U)
                temporary_owner[i] = none;
        });
        const Word* source_classes = in.source_classes.rows;
        const Word* source_blocks = in.source_blocks.rows;
        each(execution, products_count, [=] VM_PLAN_FN(Index p) {
            Word* x = products + p * product_words;
            if (x[0] == 0U)
                return;
            const Word i = temporary_member_base[x[6]] + x[7];
            const Word a = temporary_item[i];
            if (fold[a] == 0U)
                return;
            const Word* it = in.phase_a.rows + a * 7;
            const Word* block =
                source_blocks + (source_classes[it[0] * 4 + 2] + temporary_block[i]) * 2;
            x[10] = x[4]; // the sources: column-major, rows apart
            x[12] = it[3];
            x[13] = it[5] + it[3] * temporary_target[i];
            x[14] = block[0];
            x[15] = block[1] + it[2];
            product_flops[p] += flops_per_multiply_add * static_cast<double>(x[3]) *
                                static_cast<double>(x[5]) *
                                (static_cast<double>(it[3]) *
                                     (static_cast<double>(x[4]) + static_cast<double>(x[8])) -
                                 static_cast<double>(x[4]) * static_cast<double>(x[8]));
        });
    }
    // Site blocks' offsets, the source's extent, each slice's pack.
    const auto block_offsets = [&](const Table& blocks, Word& elements) {
        Word* size = arena.template get<Word>(blocks.count + 1);
        Word* at = arena.template get<Word>(blocks.count + 1);
        each(execution, blocks.count + 1, [=] VM_PLAN_FN(Index b) {
            size[b] = b < blocks.count ? blocks.rows[b * 4 + 2] * blocks.rows[b * 4 + 3] : 0U;
        });
        thrust::exclusive_scan(policy, size, size + blocks.count + 1, at);
        elements = read(at + blocks.count);
        return at;
    };
    Word* site_at = block_offsets(in.site_blocks, out.site_elements);
    out.bra_at = rectangular ? block_offsets(in.bra_blocks, out.bra_elements) : site_at;
    if (!rectangular)
        out.bra_elements = out.site_elements;
    if (in.identity_bra)
        out.bra_elements = 0U;
    out.source_elements = thrust::transform_reduce(
        policy, thrust::counting_iterator<Index>(0), thrust::counting_iterator<Index>(source_slabs),
        SlabEnd{in.source_slabs.rows}, Word{0}, cuda::maximum<Word>());
    Word* pack_of_slice = arena.template get<Word>(slices_count);
    each(execution, slices_count, [=] VM_PLAN_FN(Index s) {
        const Index lo = action_detail::owner(slice_base, packs, static_cast<Word>(s));
        pack_of_slice[s] = static_cast<Word>(lo);
    });
    // GEMMs grouped by product (stable: creation order within a product).
    Index* gemm_order = arena.template get<Index>(gemms);
    Word* gemm_key = arena.template get<Word>(gemms);
    execution.copy(gemm_key, gemm_product, gemms * static_cast<Index>(sizeof(Word)));
    thrust::sequence(policy, gemm_order, gemm_order + gemms);
    thrust::stable_sort_by_key(policy, gemm_key, gemm_key + gemms, gemm_order);
    auto* sorted_gemms = arena.template get<StepGemm>(gemms);
    Word* sorted_rounds = arena.template get<Word>(gemms);
    each(execution, gemms, [=] VM_PLAN_FN(Index i) {
        sorted_gemms[i] = gemm_rows[gemm_order[i]];
        sorted_rounds[i] = gemm_round[gemm_order[i]];
    });
    // Phase C, by round (it reads within a slab), its offsets within the round.
    out.phase_c = phase_lists(
        execution,
        Phase{true, in.phase_c, in.c_rows, in.c_terms, destination_layout, destination_layout},
        arena);
    {
        Word* combo_round = arena.template get<Word>(out.phase_c.combo_count);
        Word* dense_round = arena.template get<Word>(out.phase_c.dense_count);
        const Word* slabs = dest.slabs;
        const auto round_at = [=] VM_PLAN_FN(Word offset) {
            const Index lo = action_detail::owner(slabs + 5, dest_slabs, offset, 6);
            return slab_round[lo];
        };
        Word* combos = out.phase_c.combos;
        Word* terms = out.phase_c.terms;
        Word* dense = out.phase_c.dense;
        each(execution, out.phase_c.combo_count, [=] VM_PLAN_FN(Index i) {
            Word* x = combos + i * 6;
            const Word r = round_at(x[0]);
            combo_round[i] = r;
            x[0] -= round_begin[r];
            for (Word q = x[4]; q < x[5]; ++q)
                terms[q * 3] -= round_begin[r];
        });
        each(execution, out.phase_c.dense_count, [=] VM_PLAN_FN(Index i) {
            Word* x = dense + i * dense_words;
            const Word r = round_at(x[0]);
            dense_round[i] = r;
            x[0] -= round_begin[r];
            x[1] -= round_begin[r];
        });
        const auto by_round = [&](Word* rows, Index n, Index width, Word* round_of,
                                  std::vector<Index>& first) {
            Index* order = arena.template get<Index>(n);
            Word* moved = arena.template get<Word>(n * width);
            thrust::sequence(policy, order, order + n);
            thrust::stable_sort_by_key(policy, round_of, round_of + n, order);
            each(execution, n * width, [=] VM_PLAN_FN(Index q) {
                moved[q] = rows[order[q / width] * width + q % width];
            });
            execution.copy(rows, moved, n * width * static_cast<Index>(sizeof(Word)));
            Word* begin = arena.template get<Word>(out.rounds + 1);
            thrust::lower_bound(policy, round_of, round_of + n, thrust::counting_iterator<Word>(0),
                                thrust::counting_iterator<Word>(static_cast<Word>(out.rounds) + 1U),
                                begin);
            const auto starts = execution.read(begin, out.rounds + 1);
            first.assign(starts.begin(), starts.end());
        };
        by_round(combos, out.phase_c.combo_count, 6, combo_round, out.phase_c_combo_first);
        by_round(dense, out.phase_c.dense_count, dense_words, dense_round, out.phase_c_dense_first);
    }
    out.in = in;
    out.full = full;
    out.destination = dest;
    out.temporaries = temps;
    out.source_layout = source_layout;
    out.temporary_layout = temporary_layout;
    out.destination_layout = destination_layout;
    out.slices_count = slices_count;
    out.slices = slices;
    out.slice_base = slice_base;
    out.pack_rows = pack_rows_of;
    out.pack_depth = pack_depth;
    out.pack_offset = pack_offset;
    out.pack_of_slice = pack_of_slice;
    out.operand_rows = operand_rows;
    out.site_at = site_at;
    out.products_count = products_count;
    out.products = products;
    out.owner = owner;
    out.gemm_rows = sorted_gemms;
    out.gemm_product = gemm_key;
    out.gemm_round = sorted_rounds;
    out.product_flops = product_flops;
    out.source_owner = source_owner;
    out.source_need = source_need;
    out.source_member_base = source_member_base;
    out.temporary_owner = temporary_owner;
    out.folded_items = folded_items;
    out.temporary_member_base = temporary_member_base;
    out.source_members = source_members;
    out.temporary_members = temporary_members;
    return out;
}

} // namespace vibemaquis::plan

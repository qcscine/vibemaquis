#pragma once

#include "dmrg/plan/action_plan.hpp"

#include <cuda/functional>
#include <cuda/std/functional>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <algorithm>
#include <limits>
#include <vector>

// A planned action shared among devices and emitted as GEMM rows: the compiler's bind and emission
// (BatchedActionProgram) where the planner runs. Each device owns a contiguous range of storage
// positions (left members by flat ordinal, then right ones), cut at equal shares of an integer
// work prefix; a run splits into parts where its stage-side members change home. A device's parts
// fall into input groups (the record's group key) whose merged stage rows are the segments; groups
// into chunks by their scratch prefix (a chunk holds the groups starting in one cap window); its
// mix columns, merged per mix block, are combined once at preparation. Rows follow BatchedGemm,
// arenas numbered as BatchedArena; partials lie by (chunk, output), each output's stacked for its
// final with weights c F^T after the mixes' weights.
namespace vibemaquis::plan {

namespace action_detail {

constexpr Index part_words = 9, gemm_words = 20, diagonal_words = 11;
// Arenas, as BatchedArena numbers them.
constexpr Word input_arena = 0U, output_arena = 1U, left_arena = 2U, right_arena = 3U,
               partial_arena = 4U, stage_arena = 5U, weights_arena = 6U, mix_arena = 7U;
constexpr Word max_gemm_columns = 65535U; // batched_boundary.hpp

struct Dims {
    Word rows, cols, members, offset; // slab: rows, cols, members, offset
};
VM_PLAN_FN inline Dims slab_dims(const ActionPlan& plan, Word side, Word slab) {
    const Word* s = plan.slabs[side].rows + static_cast<Index>(slab) * slab_words;
    return {s[2], s[3], s[4], s[5]};
}
struct Super {
    Word rows, cols, offset, tiles;
    [[nodiscard]] VM_PLAN_FN Word elements() const { return rows * cols; }
};
VM_PLAN_FN inline Super super_dims(const ActionPlan& plan, Word super) {
    const Word* s = plan.supers.rows + static_cast<Index>(super) * super_words;
    return {s[2], s[3], s[4], s[6]};
}
// A part's (or run's) record fields.
struct RecordView {
    Word index;
    const Word* record;
    Word right_first, group;
    Super in, out;
    [[nodiscard]] VM_PLAN_FN Word stage_slab() const {
        return right_first != 0U ? record[3] : record[2];
    }
    [[nodiscard]] VM_PLAN_FN bool valid() const {
        return in.elements() != 0U && out.elements() != 0U;
    }
};
VM_PLAN_FN inline RecordView record_view(const ActionPlan& plan, Word r) {
    const Word* record = plan.records + static_cast<Index>(r) * 6;
    const Word* info = plan.run_info + static_cast<Index>(r) * 4;
    return {r, record, info[0], info[3], super_dims(plan, record[0]), super_dims(plan, record[1])};
}
// A run's stage row: right first, its right row; else its left one.
VM_PLAN_FN inline Word stage_row(Word right_first, const Word* run) {
    return right_first != 0U ? run[2] : run[0];
}
VM_PLAN_FN inline void put(Word* o, Word ta, Word m, Word n, Word k, Word beta, Word aa, Word a,
                           Word lda, Word sa, Word ba, Word b, Word ldb, Word sb, Word ca, Word c,
                           Word ldc, Word sc, Word batch, Word split, Word outer) {
    o[0] = ta;
    o[1] = m;
    o[2] = n;
    o[3] = k;
    o[4] = beta;
    o[5] = aa;
    o[6] = a;
    o[7] = lda;
    o[8] = sa;
    o[9] = ba;
    o[10] = b;
    o[11] = ldb;
    o[12] = sb;
    o[13] = ca;
    o[14] = c;
    o[15] = ldc;
    o[16] = sc;
    o[17] = batch;
    o[18] = split;
    o[19] = outer;
}
// Consecutive used-tile ranges of a record.
VM_PLAN_FN inline Word tile_ranges(const Word* tiles, const Word* record) {
    Word count = 0U;
    for (Word i = 0; i < record[5]; ++i)
        count += i == 0U || tiles[record[4] + i] != tiles[record[4] + i - 1U] + 1U ? 1U : 0U;
    return count;
}
// The flag at a sorted index: a new key, or (for intervals) a start past every earlier end.
VM_PLAN_FN inline Word starts(const Word* key, const Word* low, const Word* reach, Index j) {
    if (j == 0 || key[j] != key[j - 1])
        return 1U;
    return low != nullptr && low[j] > reach[j - 1] ? 1U : 0U;
}

} // namespace action_detail

// Arena bases, indexed as BatchedArena numbers them.
struct ActionArenas {
    double* base[8];
    VM_PLAN_FN double*& operator[](Word arena) { return base[arena]; }
    VM_PLAN_FN double* operator[](Word arena) const { return base[arena]; }
};

// Every device's parts (record, left, members, right row, flags, mix block, column, coefficient
// bits, device), each slab's first row among the positions (left slabs, then right ones), the
// work per position and each run's record.
struct ActionParts {
    Word* parts = nullptr;
    Index count = 0;
    Word *slab_position = nullptr, *work = nullptr, *run_record = nullptr;
};

// The cut: positions in order, an equal work prefix per device.
template <class Execution, class Arena>
ActionParts action_parts(const Execution& execution, const ActionPlan& plan, Word devices,
                         Arena& arena) {
    using namespace action_detail;
    const auto policy = execution.policy();
    const ActionPlan P = plan;
    ActionParts out;
    const Index left_slabs = plan.slabs[0].count, slabs = left_slabs + plan.slabs[1].count;
    Word* slab_members = arena.template get<Word>(slabs + 1);
    out.slab_position = arena.template get<Word>(slabs + 1);
    each(execution, slabs + 1, [=] VM_PLAN_FN(Index s) {
        slab_members[s] = s == slabs       ? 0U
                          : s < left_slabs ? slab_dims(P, 0U, Word(s)).members
                                           : slab_dims(P, 1U, Word(s - left_slabs)).members;
    });
    thrust::exclusive_scan(policy, slab_members, slab_members + slabs + 1, out.slab_position);
    const Word* slab_position = out.slab_position;
    const auto position = [=] VM_PLAN_FN(Word side, Word slab, Word row) {
        return P.positions[slab_position[side != 0U ? Word(left_slabs) + slab : slab] + row];
    };
    // Positions: every member (left by flat ordinal, then right), with slab rows or none.
    const Index records = plan.records_count, runs = plan.runs_count, positions = plan.members;
    Word* run_record = arena.template get<Word>(runs);
    out.run_record = run_record;
    each(execution, records, [=] VM_PLAN_FN(Index r) {
        const Word* info = P.run_info + r * 4;
        for (Word q = info[1]; q < info[1] + info[2]; ++q)
            run_record[q] = Word(r);
    });
    // Work per position: each run member its stage-2 GEMMs, the run's first its final share, and
    // each (group key, stage row) once its stage 1.
    Word* work = arena.template get<Word>(positions + 1);
    out.work = work;
    execution.zero(work, (positions + 1) * Index(sizeof(Word)));
    each(execution, runs, [=] VM_PLAN_FN(Index q) {
        const RecordView v = record_view(P, run_record[q]);
        if (!v.valid())
            return;
        const Word* run = P.runs + q * run_words;
        const Word inner = v.right_first != 0U ? v.in.rows : v.in.cols;
        const Word used = v.record[5], e = v.out.elements(), low = stage_row(v.right_first, run);
        for (Word m = 0; m < run[1]; ++m)
            atomic_add(work + position(v.right_first, v.stage_slab(), low + m),
                       2U * e * used * inner + (m == 0U ? 2U * e * used * v.out.tiles : 0U));
    });
    {
        Word* key = arena.template get<Word>(runs);
        Word* group = arena.template get<Word>(runs);
        Word* reach = arena.template get<Word>(runs);
        Word* end = arena.template get<Word>(runs);
        Index* order = arena.template get<Index>(runs);
        each(execution, runs, [=] VM_PLAN_FN(Index q) {
            const RecordView v = record_view(P, run_record[q]);
            const Word low = stage_row(v.right_first, P.runs + q * run_words);
            key[q] = v.group << 32U | low;
            order[q] = q;
        });
        thrust::sort_by_key(policy, key, key + runs, order);
        each(execution, runs, [=] VM_PLAN_FN(Index j) {
            group[j] = key[j] >> 32U;
            end[j] = (key[j] & 0xffffffffU) + P.runs[order[j] * run_words + 1];
        });
        thrust::inclusive_scan_by_key(policy, group, group + runs, end, reach,
                                      cuda::std::equal_to<Word>(), cuda::maximum<Word>());
        each(execution, runs, [=] VM_PLAN_FN(Index j) {
            const RecordView v = record_view(P, run_record[order[j]]);
            if (!v.valid())
                return;
            const Word low = key[j] & 0xffffffffU;
            Word from = low;
            if (j > 0 && group[j - 1] == group[j] && reach[j - 1] > from)
                from = reach[j - 1];
            const Word cols = slab_dims(P, v.right_first, v.stage_slab()).cols;
            const Word stage = 2U * v.in.tiles * v.in.rows * v.in.cols * cols;
            for (Word row = from; row < end[j]; ++row)
                atomic_add(work + position(v.right_first, v.stage_slab(), row), stage);
        });
    }
    Word* before = arena.template get<Word>(positions + 1);
    thrust::exclusive_scan(policy, work, work + positions + 1, before);
    const Word total = execution.read(before + positions);
    Word* device_of = arena.template get<Word>(positions);
    each(execution, positions, [=] VM_PLAN_FN(Index p) {
        Word d = 0U;
        if (total != 0U) {
            // The position's work midpoint (2 before + work, over 2 total) in device shares.
            const double middle =
                (2.0 * double(before[p]) + double(work[p])) * // numeric-literal: midpoint
                double(devices);
            d = Word(middle / (2.0 * double(total))); // numeric-literal: midpoint
        }
        device_of[p] = d < devices ? d : devices - 1U;
    });
    // Parts: a run split where its stage-side members change home.
    Word* count = arena.template get<Word>(runs + 1);
    Word* first = arena.template get<Word>(runs + 1);
    execution.zero(count + runs, Index(sizeof(Word)));
    const auto owner = [=] VM_PLAN_FN(Index q, Word m) {
        const RecordView v = record_view(P, run_record[q]);
        const Word* run = P.runs + q * run_words;
        return device_of[position(v.right_first, v.stage_slab(),
                                  stage_row(v.right_first, run) + m)];
    };
    each(execution, runs, [=] VM_PLAN_FN(Index q) {
        const Word members = P.runs[q * run_words + 1];
        Word n = members != 0U ? 1U : 0U;
        for (Word m = 1; m < members; ++m)
            n += owner(q, m) != owner(q, m - 1U) ? 1U : 0U;
        count[q] = n;
    });
    thrust::exclusive_scan(policy, count, count + runs + 1, first);
    out.count = Index(execution.read(first + runs));
    out.parts = arena.template get<Word>(out.count * part_words);
    Word* parts = out.parts;
    each(execution, runs, [=] VM_PLAN_FN(Index q) {
        const Word* run = P.runs + q * run_words;
        Word* x = parts + Index(first[q]) * part_words;
        for (Word m = 0; m < run[1];) {
            const Word d = owner(q, m);
            Word e = m + 1U;
            while (e < run[1] && owner(q, e) == d)
                ++e;
            const bool mixed = (run[3] & 1U) != 0U, left_mixed = (run[3] & 2U) != 0U;
            x[0] = run_record[q];
            x[1] = run[0] + m;
            x[2] = e - m;
            x[3] = mixed ? run[2] : run[2] + m;
            x[4] = run[3];
            x[5] = run[4];
            x[6] = mixed || left_mixed ? run[5] + m : run[5];
            x[7] = run[6];
            x[8] = d;
            x += part_words;
            m = e;
        }
    });
    return out;
}

// A device's share: its GEMM rows per phase (mixes, stage 1, stage 2, finals; the last three in
// chunk order, chunk c's rows of phase f at [chunk_first[f - 1][c], chunk_first[f - 1][c + 1])),
// diagonal terms (output, rows, cols, alpha bits, left arena, left, left ld, right arena, right,
// right ld, members: diagonal[output + j + cols i] += alpha sum_m L_m(i, i) R_m(j, j), member m of
// L at left + m rows, of R at right + m cols; ordered by output, the terms of output tile t at
// [diagonal_tiles[t], diagonal_tiles[t + 1])), weights (the mixes', then the finals') and arenas.
// Packed, its rows read the left and right states from packed copies of the slab member ranges
// they use: per block side, slab, first member, members and offset in its side's packed arena
// (column c of the block at offset + rows members c), sorted by (side, slab, first).
struct ActionShare {
    Word* gemms[4] = {};
    Index gemm_count[4] = {};
    const Word* call_labels = nullptr; // Optional (chunk, phase) labels per GEMM row.
    std::vector<Index> chunk_first[3];
    Index chunks = 0;
    double* weights = nullptr;
    Index weights_count = 0;
    Word *diagonal = nullptr, *diagonal_tiles = nullptr;
    Index diagonal_count = 0, diagonal_tile_count = 0;
    // The diagonal as tile GEMMs (diagonal_calls in planned_run.cuh): per term where its member
    // diagonals go (alpha L stack base, R stack base, member offset, tile depth K), per tile one
    // GEMM row, and the two scratch stacks' elements.
    Word *diagonal_gather = nullptr, *diagonal_gemms = nullptr;
    Word diagonal_scratch[2] = {0U, 0U};
    Word mix_elements = 0U, stage_elements = 0U, partial_elements = 0U;
    Word* packs = nullptr;
    Index pack_count = 0;
    Word packed_elements[2] = {0U, 0U};
    // The mix columns its parts read: per region block, first and last column, and its offset in
    // the mix arena (region r: rows x (last - first) x slab columns at mix_region_at[r]).
    Word *mix_regions = nullptr, *mix_region_at = nullptr;
    Index mix_region_count = 0;
};

// External mixes are reduced to their readers before applications, so this share has no
// mix-construction rows or packed mix sources. Host execution can form its mixes in place.
template <class Execution, class Arena>
ActionShare action_share(const Execution& execution, const ActionPlan& plan, const ActionParts& all,
                         Word device, Word chunk_cap, bool pack, Arena& arena,
                         bool distributed_mixes = false) {
    using namespace action_detail;
    const auto policy = execution.policy();
    const ActionPlan P = plan;
    const Word cap = chunk_cap != 0U ? chunk_cap : 1U;
    ActionShare share;
    // 1. This device's parts by (group key, stage row): j indexes them in that order.
    const Word* parts = all.parts;
    Index* pick = arena.template get<Index>(all.count);
    const Index n =
        thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                        thrust::counting_iterator<Index>(all.count), pick,
                        [=] VM_PLAN_FN(Index i) { return parts[i * part_words + 8] == device; }) -
        pick;
    const auto part = [=] VM_PLAN_FN(const Index* order, Index j) {
        return parts + order[j] * part_words;
    };
    Word* key = arena.template get<Word>(n);
    Word* group = arena.template get<Word>(n);
    Word* low = arena.template get<Word>(n);
    Word* end = arena.template get<Word>(n);
    Word* reach = arena.template get<Word>(n);
    each(execution, n, [=] VM_PLAN_FN(Index j) {
        const Word* x = parts + pick[j] * part_words;
        const RecordView v = record_view(P, x[0]);
        key[j] = v.group << 32U | (v.right_first != 0U ? x[3] : x[1]);
    });
    thrust::stable_sort_by_key(policy, key, key + n, pick);
    each(execution, n, [=] VM_PLAN_FN(Index j) {
        group[j] = key[j] >> 32U;
        low[j] = key[j] & 0xffffffffU;
        end[j] = low[j] + part(pick, j)[2];
    });
    thrust::inclusive_scan_by_key(policy, group, group + n, end, reach, cuda::std::equal_to<Word>(),
                                  cuda::maximum<Word>());
    // 2. Segments (merged stage rows of a group) and groups.
    Word* segment_of = arena.template get<Word>(n);
    Word* group_of = arena.template get<Word>(n);
    each(execution, n, [=] VM_PLAN_FN(Index j) {
        segment_of[j] = starts(group, low, reach, j);
        group_of[j] = starts(group, nullptr, reach, j);
    });
    thrust::inclusive_scan(policy, segment_of, segment_of + n, segment_of);
    thrust::inclusive_scan(policy, group_of, group_of + n, group_of);
    const Index segments = n > 0 ? Index(execution.read(segment_of + n - 1)) : 0;
    const Index groups = n > 0 ? Index(execution.read(group_of + n - 1)) : 0;
    // Per segment: low, high, group, a part's record, stage elements, rows (its tiles).
    Word* segment = arena.template get<Word>(segments * 4);
    Word* stage_size = arena.template get<Word>(segments + 1);
    Word* stage_at = arena.template get<Word>(segments + 1);
    Word* group_scratch = arena.template get<Word>(groups + 1);
    execution.zero(group_scratch, (groups + 1) * Index(sizeof(Word)));
    execution.zero(stage_size + segments, Index(sizeof(Word)));
    each(execution, n, [=] VM_PLAN_FN(Index j) {
        const Word s = segment_of[j] - 1U;
        if (j == 0 || segment_of[j - 1] != segment_of[j]) {
            segment[s * 4] = low[j];
            segment[s * 4 + 2] = group_of[j] - 1U;
            segment[s * 4 + 3] = part(pick, j)[0];
        }
        if (j == n - 1 || segment_of[j + 1] != segment_of[j])
            segment[s * 4 + 1] = reach[j];
        const Word* x = part(pick, j);
        const RecordView v = record_view(P, x[0]);
        if (v.valid())
            atomic_add(group_scratch + group_of[j] - 1U, v.out.elements() * v.record[5]);
    });
    each(execution, segments, [=] VM_PLAN_FN(Index s) {
        const Word* g = segment + s * 4;
        const RecordView v = record_view(P, g[3]);
        const Word inner = v.right_first != 0U ? v.in.rows : v.in.cols;
        const Word size =
            v.in.tiles * inner * (g[1] - g[0]) * slab_dims(P, v.right_first, v.stage_slab()).cols;
        stage_size[s] = size;
        atomic_add(group_scratch + g[2], size);
    });
    thrust::exclusive_scan(policy, stage_size, stage_size + segments + 1, stage_at);
    // 3. Chunks: the groups whose scratch prefix starts in one cap window.
    Word* scratch_at = arena.template get<Word>(groups + 1);
    Word* chunk_of = arena.template get<Word>(groups + 1);
    thrust::exclusive_scan(policy, group_scratch, group_scratch + groups + 1, scratch_at);
    each(execution, groups, [=] VM_PLAN_FN(Index g) {
        chunk_of[g] = g == 0 || scratch_at[g] / cap != scratch_at[g - 1] / cap ? 1U : 0U;
    });
    thrust::inclusive_scan(policy, chunk_of, chunk_of + groups, chunk_of);
    const Index chunks = groups > 0 ? Index(execution.read(chunk_of + groups - 1)) : 0;
    share.chunks = chunks;
    // Per chunk: first segment; per segment its stage offset in its chunk.
    Word* chunk_segment = arena.template get<Word>(chunks + 1);
    Word* stage_offset = arena.template get<Word>(segments);
    each(execution, segments, [=] VM_PLAN_FN(Index s) {
        const Word c = chunk_of[segment[s * 4 + 2]] - 1U;
        if (s == 0 || chunk_of[segment[(s - 1) * 4 + 2]] - 1U != c)
            chunk_segment[c] = Word(s);
    });
    {
        const Word last = Word(segments);
        execution.copy(chunk_segment + chunks, &last, Index(sizeof(Word)));
    }
    each(execution, segments, [=] VM_PLAN_FN(Index s) {
        stage_offset[s] = stage_at[s] - stage_at[chunk_segment[chunk_of[segment[s * 4 + 2]] - 1U]];
    });
    // 4. Partials by (chunk, output); finals per (chunk, output).
    Word* by_output = arena.template get<Word>(n);
    Index* order = arena.template get<Index>(n); // j of the i-th partial
    each(execution, n, [=] VM_PLAN_FN(Index j) {
        by_output[j] =
            (chunk_of[group_of[j] - 1U] - 1U) << 40U | record_view(P, part(pick, j)[0]).record[1];
        order[j] = j;
    });
    thrust::stable_sort_by_key(policy, by_output, by_output + n, order);
    Word* partial = arena.template get<Word>(n + 1);
    Word* partial_at = arena.template get<Word>(n + 1);
    Word* depth_at = arena.template get<Word>(n + 1); // used-tile row within its final
    Word* used = arena.template get<Word>(n + 1);
    Word* final_of = arena.template get<Word>(n + 1);
    execution.zero(partial + n, Index(sizeof(Word)));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const RecordView v = record_view(P, part(pick, order[i])[0]);
        used[i] = v.valid() ? v.record[5] : 0U;
        partial[i] = used[i] * v.out.elements();
        final_of[i] = starts(by_output, nullptr, nullptr, i);
    });
    thrust::exclusive_scan(policy, partial, partial + n + 1, partial_at);
    thrust::exclusive_scan_by_key(policy, by_output, by_output + n, used, depth_at);
    thrust::inclusive_scan(policy, final_of, final_of + n, final_of);
    const Index finals = n > 0 ? Index(execution.read(final_of + n - 1)) : 0;
    // Per chunk its first partial (i) and first final; per final its output, first partial (i),
    // depth and weights offset.
    Word* chunk_partial = arena.template get<Word>(chunks + 1);
    Word* chunk_final = arena.template get<Word>(chunks + 1);
    Word* final_row = arena.template get<Word>(finals * 3); // output, first i, depth
    Word* weight_size = arena.template get<Word>(finals + 1);
    Word* weight_at = arena.template get<Word>(finals + 1);
    execution.zero(weight_size + finals, Index(sizeof(Word)));
    execution.zero(final_row, finals * 3 * Index(sizeof(Word)));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const Word f = final_of[i] - 1U, c = by_output[i] >> 40U;
        if (i == 0 || by_output[i - 1] >> 40U != c) {
            chunk_partial[c] = Word(i);
            chunk_final[c] = f;
        }
        if (i == 0 || by_output[i - 1] != by_output[i]) {
            final_row[f * 3] = by_output[i] & ((Word{1} << 40U) - 1U);
            final_row[f * 3 + 1] = Word(i);
        }
        atomic_add(final_row + f * 3 + 2, used[i]);
    });
    {
        const Word nn = Word(n), nf = Word(finals);
        execution.copy(chunk_partial + chunks, &nn, Index(sizeof(Word)));
        execution.copy(chunk_final + chunks, &nf, Index(sizeof(Word)));
    }
    each(execution, finals, [=] VM_PLAN_FN(Index f) {
        weight_size[f] = final_row[f * 3 + 2] * super_dims(P, final_row[f * 3]).tiles;
    });
    thrust::exclusive_scan(policy, weight_size, weight_size + finals + 1, weight_at);
    // The mixes' weights first, when this share runs its mixes (distributed ones read the plan's).
    const Index mix_weight_count = distributed_mixes ? 0 : plan.weights_count;
    if (n && P.transition_stride > (std::numeric_limits<Index>::max() - mix_weight_count) / n)
        throw std::overflow_error("action weight upper bound exceeds the index range");
    share.weights_count = mix_weight_count + n * P.transition_stride;
    share.weights = reinterpret_cast<double*>(arena.template get<Word>(share.weights_count));
    execution.zero(share.weights, share.weights_count * Index(sizeof(double)));
    execution.copy(share.weights, plan.weights, mix_weight_count * Index(sizeof(double)));
    // 5. Mix regions: the mix columns this device's parts read, merged per block.
    Index* mixed = arena.template get<Index>(n); // j of the mixed parts
    const Index mixed_count =
        thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                        thrust::counting_iterator<Index>(n), mixed,
                        [=] VM_PLAN_FN(Index j) { return (part(pick, j)[4] & 3U) != 0U; }) -
        mixed;
    Word* region_key = arena.template get<Word>(mixed_count);
    Word* region_block = arena.template get<Word>(mixed_count);
    Word* region_low = arena.template get<Word>(mixed_count);
    Word* region_end = arena.template get<Word>(mixed_count);
    Word* region_reach = arena.template get<Word>(mixed_count);
    each(execution, mixed_count, [=] VM_PLAN_FN(Index k) {
        const Word* x = part(pick, mixed[k]);
        region_key[k] = x[5] << 32U | x[6];
    });
    thrust::stable_sort_by_key(policy, region_key, region_key + mixed_count, mixed);
    each(execution, mixed_count, [=] VM_PLAN_FN(Index k) {
        region_block[k] = region_key[k] >> 32U;
        region_low[k] = region_key[k] & 0xffffffffU;
        region_end[k] = region_low[k] + part(pick, mixed[k])[2];
    });
    thrust::inclusive_scan_by_key(policy, region_block, region_block + mixed_count, region_end,
                                  region_reach, cuda::std::equal_to<Word>(), cuda::maximum<Word>());
    Word* region_of = arena.template get<Word>(mixed_count);
    each(execution, mixed_count, [=] VM_PLAN_FN(Index k) {
        region_of[k] = starts(region_block, region_low, region_reach, k);
    });
    thrust::inclusive_scan(policy, region_of, region_of + mixed_count, region_of);
    const Index regions = mixed_count > 0 ? Index(execution.read(region_of + mixed_count - 1)) : 0;
    Word* region = arena.template get<Word>(regions * 3); // block, first, last
    Word* region_size = arena.template get<Word>(regions + 1);
    Word* region_at = arena.template get<Word>(regions + 1);
    Word* part_region = arena.template get<Word>(n);
    execution.zero(region_size + regions, Index(sizeof(Word)));
    const auto mix_slab = [=] VM_PLAN_FN(Word block) {
        const Word* b = P.mix_blocks + Index(block) * mix_block_words;
        return slab_dims(P, b[0] != 0U ? 0U : 1U, b[1]);
    };
    each(execution, mixed_count, [=] VM_PLAN_FN(Index k) {
        const Word r = region_of[k] - 1U;
        part_region[mixed[k]] = r;
        if (k == 0 || region_of[k - 1] != region_of[k]) {
            region[r * 3] = region_block[k];
            region[r * 3 + 1] = region_low[k];
        }
        if (k == mixed_count - 1 || region_of[k + 1] != region_of[k])
            region[r * 3 + 2] = region_reach[k];
    });
    each(execution, regions, [=] VM_PLAN_FN(Index r) {
        const Dims s = mix_slab(region[r * 3]);
        region_size[r] = s.rows * (region[r * 3 + 2] - region[r * 3 + 1]) * s.cols;
    });
    thrust::exclusive_scan(policy, region_size, region_size + regions + 1, region_at);
    share.mix_regions = region;
    share.mix_region_at = region_at;
    share.mix_region_count = regions;
    // 6. The arenas: the largest chunk's stage and partials.
    {
        auto* sizes = arena.template get<Word>(4);
        execution.zero(sizes, 4 * Index(sizeof(Word)));
        each(execution, chunks, [=] VM_PLAN_FN(Index c) {
            atomic_max(sizes, stage_at[chunk_segment[c + 1]] - stage_at[chunk_segment[c]]);
            atomic_max(sizes + 1, partial_at[chunk_partial[c + 1]] - partial_at[chunk_partial[c]]);
        });
        each(execution, 1, [=] VM_PLAN_FN(Index) {
            sizes[2] = weight_at[finals];
            sizes[3] = region_at[regions];
        });
        const auto maxima = execution.read(sizes, 4);
        share.stage_elements = maxima[0];
        share.partial_elements = maxima[1];
        share.weights_count = mix_weight_count + Index(maxima[2]);
        share.mix_elements = maxima[3];
    }
    // The combined members a mix region reads: rows [run + low, run + high] of its block's slab.
    const auto region_members = [=] VM_PLAN_FN(Index r, Word * low, Word * high) {
        const Word* b = P.mix_blocks + Index(region[r * 3]) * mix_block_words;
        Word lo = ~Word{0}, hi = 0U;
        for (Word c = region[r * 3 + 1]; c < region[r * 3 + 2]; ++c) {
            const Word* column = P.columns + Index(b[7] + c) * column_words;
            lo = column[1] < lo ? column[1] : lo;
            hi = column[2] > hi ? column[2] : hi;
        }
        low[0] = lo;
        high[0] = hi;
    };
    // 7. Packed operands: the slab member ranges the rows read (stage-1 segments, the parts'
    // other operands, the mixes' combined members), merged per (side, slab).
    Word* pack_key = nullptr;
    Index packs = 0;
    if (pack) {
        const Index items = segments + n + (distributed_mixes ? 0 : regions);
        Word* key = arena.template get<Word>(items);
        Word* end = arena.template get<Word>(items);
        each(execution, items, [=] VM_PLAN_FN(Index q) {
            Word side = 0U, slab = 0U, lo = 0U, hi = 0U;
            bool used = true;
            if (q < segments) {
                const Word* g = segment + q * 4;
                const RecordView v = record_view(P, g[3]);
                side = v.right_first;
                slab = v.stage_slab();
                lo = g[0];
                hi = g[1];
            } else if (q < segments + n) {
                const Word* x = part(pick, q - segments);
                const RecordView v = record_view(P, x[0]);
                side = v.right_first != 0U ? 0U : 1U; // the side the stage does not read
                used = (x[4] & (side == 0U ? 2U : 1U)) == 0U;
                slab = v.record[2 + side];
                lo = side == 0U ? x[1] : x[3];
                hi = lo + x[2];
            } else {
                const Index r = q - segments - n;
                const Word* b = P.mix_blocks + Index(region[r * 3]) * mix_block_words;
                Word low = 0U, high = 0U;
                region_members(r, &low, &high);
                side = b[0] != 0U ? 0U : 1U;
                slab = b[1];
                lo = b[4] + low;
                hi = b[4] + high + 1U;
            }
            key[q] = used ? side << 63U | slab << 32U | lo : ~Word{0};
            end[q] = used ? hi : 0U;
        });
        thrust::sort_by_key(policy, key, key + items, end);
        const Index valid = items - Index(thrust::count(policy, key, key + items, ~Word{0}));
        Word* owner = arena.template get<Word>(valid);
        Word* reach = arena.template get<Word>(valid);
        Word* block = arena.template get<Word>(valid);
        each(execution, valid, [=] VM_PLAN_FN(Index q) { owner[q] = key[q] >> 32U; });
        thrust::inclusive_scan_by_key(policy, owner, owner + valid, end, reach,
                                      cuda::std::equal_to<Word>(), cuda::maximum<Word>());
        Word* low_of = arena.template get<Word>(valid);
        each(execution, valid, [=] VM_PLAN_FN(Index q) {
            low_of[q] = key[q] & 0xffffffffU;
            block[q] = starts(owner, low_of, reach, q);
        });
        thrust::inclusive_scan(policy, block, block + valid, block);
        packs = valid > 0 ? Index(execution.read(block + valid - 1)) : 0;
        share.pack_count = packs;
        share.packs = arena.template get<Word>(packs * 5);
        pack_key = arena.template get<Word>(packs);
        Word* rows = share.packs;
        each(execution, valid, [=] VM_PLAN_FN(Index q) {
            const Word b = block[q] - 1U;
            if (q == 0 || block[q - 1] != block[q]) {
                rows[b * 5] = owner[q] >> 31U;
                rows[b * 5 + 1] = owner[q] & 0x7fffffffU;
                rows[b * 5 + 2] = low_of[q];
                pack_key[b] = key[q];
            }
            if (q == valid - 1 || block[q + 1] != block[q])
                rows[b * 5 + 3] = reach[q]; // the last member, until sized below
        });
        Word* size = arena.template get<Word>(packs + 1);
        Word* at = arena.template get<Word>(packs + 1);
        execution.zero(size + packs, Index(sizeof(Word)));
        each(execution, packs, [=] VM_PLAN_FN(Index b) {
            Word* x = rows + b * 5;
            x[3] -= x[2];
            const Dims d = slab_dims(P, x[0], x[1]);
            size[b] = d.rows * x[3] * d.cols;
        });
        thrust::exclusive_scan(policy, size, size + packs + 1, at);
        Word* left_count = arena.template get<Word>(1);
        execution.zero(left_count, Index(sizeof(Word)));
        each(execution, packs, [=] VM_PLAN_FN(Index b) {
            if (rows[b * 5] == 0U && (b + 1 == packs || rows[(b + 1) * 5] != 0U))
                left_count[0] = Word(b + 1);
        });
        const Word left_end = execution.read(at + Index(execution.read(left_count)));
        share.packed_elements[0] = left_end;
        share.packed_elements[1] = execution.read(at + packs) - left_end;
        each(execution, packs, [=] VM_PLAN_FN(Index b) {
            rows[b * 5 + 4] = at[b] - (rows[b * 5] != 0U ? left_end : 0U);
        });
    }
    // A slab member's operand address and leading dimension: canonical, or in its pack.
    const Word* pack_rows = share.packs;
    const auto place = [=] VM_PLAN_FN(Word side, Word slab, Word member, Word * ld) {
        const Dims s = slab_dims(P, side, slab);
        if (pack_key == nullptr) {
            ld[0] = s.rows * s.members;
            return s.offset + s.rows * member;
        }
        const Word want = side << 63U | slab << 32U | member;
        const Index lo = owner(pack_key, packs, want);
        const Word* b = pack_rows + lo * 5;
        ld[0] = s.rows * b[3];
        return b[4] + s.rows * (member - b[2]);
    };
    // 8. Rows. A part's operands: its slab rows, or its columns in the mix arena.
    const Word* weight_base = weight_at;
    const Word mix_weights = Word(mix_weight_count);
    const auto operand = [=] VM_PLAN_FN(const Word* x, Index j, Word side, Word* at, Word* ld) {
        const bool mixed_side = (x[4] & (side == 0U ? 2U : 1U)) != 0U;
        if (mixed_side) {
            const Word r = part_region[j];
            const Word rows = mix_slab(region[r * 3]).rows;
            at[0] = region_at[r] + rows * (x[6] - region[r * 3 + 1]);
            ld[0] = rows * (region[r * 3 + 2] - region[r * 3 + 1]);
            return mix_arena;
        }
        const RecordView v = record_view(P, x[0]);
        at[0] = place(side, v.record[2 + side], side == 0U ? x[1] : x[3], ld);
        return side == 0U ? left_arena : right_arena;
    };
    // Mixes: mix(:, j, c) = sum_q S(:, q, c) W(q, j) per slab column c over the region's columns.
    share.gemm_count[0] = distributed_mixes ? 0 : regions;
    share.gemms[0] = arena.template get<Word>(share.gemm_count[0] * gemm_words);
    if (!distributed_mixes) {
        Word* rows = share.gemms[0];
        each(execution, regions, [=] VM_PLAN_FN(Index r) {
            const Word* b = P.mix_blocks + Index(region[r * 3]) * mix_block_words;
            const Word first = region[r * 3 + 1], last = region[r * 3 + 2];
            Word lo = 0U, hi = 0U;
            region_members(r, &lo, &hi);
            const Dims s = mix_slab(region[r * 3]);
            Word ld = 0U;
            const Word a = place(b[0] != 0U ? 0U : 1U, b[1], b[4] + lo, &ld);
            put(rows + r * gemm_words, 0U, s.rows, last - first, hi - lo + 1U, 0U,
                b[0] != 0U ? left_arena : right_arena, a, s.rows, ld, weights_arena,
                b[6] + (lo - b[5]) + first * b[2], b[2], 0U, mix_arena, region_at[r], s.rows,
                s.rows * (last - first), s.cols, 0U, 0U);
        });
    }
    // Stage 1: per segment and input tile, Y_t = X_t L (left first) or Z_t = X_t^T R.
    Word* stage_count = arena.template get<Word>(segments + 1);
    Word* stage_first = arena.template get<Word>(segments + 1);
    execution.zero(stage_count + segments, Index(sizeof(Word)));
    each(execution, segments,
         [=] VM_PLAN_FN(Index s) { stage_count[s] = record_view(P, segment[s * 4 + 3]).in.tiles; });
    thrust::exclusive_scan(policy, stage_count, stage_count + segments + 1, stage_first);
    if (std::max(segments, n) && P.transition_stride > std::numeric_limits<Index>::max() /
                                                           gemm_words / std::max(segments, n))
        throw std::overflow_error("action GEMM upper bound exceeds the index range");
    share.gemm_count[1] = segments * P.transition_stride;
    share.gemms[1] = arena.template get<Word>(share.gemm_count[1] * gemm_words);
    {
        Word* rows = share.gemms[1];
        each(execution, segments, [=] VM_PLAN_FN(Index s) {
            const Word* g = segment + s * 4;
            const RecordView v = record_view(P, g[3]);
            const Word rf = v.right_first, length = g[1] - g[0];
            const Dims slab = slab_dims(P, rf, v.stage_slab());
            const Word inner = rf != 0U ? v.in.rows : v.in.cols;
            const Word split =
                length == slab.members && length * slab.cols <= max_gemm_columns ? 0U : length;
            Word ld = 0U;
            const Word b = place(rf, v.stage_slab(), g[0], &ld);
            for (Word t = 0; t < v.in.tiles; ++t)
                put(rows + Index(stage_first[s] + t) * gemm_words, rf, inner, length * slab.cols,
                    rf != 0U ? v.in.cols : v.in.rows, 0U, input_arena,
                    v.in.offset + t * v.in.elements(), v.in.cols, 0U,
                    rf != 0U ? right_arena : left_arena, b, slab.rows, 0U, stage_arena,
                    stage_offset[s] + t * inner * length * slab.cols, inner, 0U, 1U, split, ld);
        });
    }
    // Stage 2: per partial (i order) and consecutive used-tile range, into its partial slots.
    Word* second_count = arena.template get<Word>(n + 1);
    Word* second_first = arena.template get<Word>(n + 1);
    execution.zero(second_count + n, Index(sizeof(Word)));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const RecordView v = record_view(P, part(pick, order[i])[0]);
        second_count[i] = v.valid() ? tile_ranges(P.tiles, v.record) : 0U;
    });
    thrust::exclusive_scan(policy, second_count, second_count + n + 1, second_first);
    share.gemm_count[2] = n * P.transition_stride;
    share.gemms[2] = arena.template get<Word>(share.gemm_count[2] * gemm_words);
    {
        Word* rows = share.gemms[2];
        double* weights = share.weights;
        each(execution, n, [=] VM_PLAN_FN(Index i) {
            const Index j = order[i];
            const Word* x = part(pick, j);
            const RecordView v = record_view(P, x[0]);
            if (!v.valid())
                return;
            const Word* g = segment + Index(segment_of[j] - 1U) * 4;
            const Word base = stage_offset[segment_of[j] - 1U], length = g[1] - g[0];
            const Word rf = v.right_first, first_row = rf != 0U ? x[3] : x[1];
            const Word cols = slab_dims(P, rf, v.stage_slab()).cols, e = v.out.elements();
            const Word slot_base = partial_at[i] - partial_at[chunk_partial[by_output[i] >> 40U]];
            Word left_at = 0U, left_ld = 0U, right_at = 0U, right_ld = 0U;
            const Word left_side = operand(x, j, 0U, &left_at, &left_ld);
            const Word right_side = operand(x, j, 1U, &right_at, &right_ld);
            Word* o = rows + Index(second_first[i]) * gemm_words;
            const Word* tiles = P.tiles + v.record[4];
            for (Word u = 0; u < v.record[5];) {
                Word count = 1U;
                while (u + count < v.record[5] && tiles[u + count] == tiles[u] + count)
                    ++count;
                const Word c = slot_base + u * e;
                if (rf == 0U) // P (out cols x count out rows) = R_run^T [Y_t ...](run)
                    put(o, 1U, v.out.cols, count * v.out.rows, v.in.cols * x[2], 0U, right_side,
                        right_at, right_ld, 0U, stage_arena,
                        base + tiles[u] * v.in.cols * length * cols +
                            v.in.cols * (first_row - g[0]),
                        v.in.cols * length, 0U, partial_arena, c, v.out.cols, 0U, 1U, 0U, 0U);
                else // P_t (out cols x out rows) = Z_t(run)^T L_run, per tile
                    put(o, 1U, v.out.cols, v.out.rows, v.in.rows * x[2], 0U, stage_arena,
                        base + tiles[u] * v.in.rows * length * cols +
                            v.in.rows * (first_row - g[0]),
                        v.in.rows * length, v.in.rows * length * cols, left_side, left_at, left_ld,
                        0U, partial_arena, c, v.out.cols, e, count, 0U, 0U);
                o += gemm_words;
                u += count;
            }
            // W rows of this partial: c F^T over its used tiles.
            const Word f = final_of[i] - 1U, depth = final_row[f * 3 + 2], nout = v.out.tiles;
            const double coefficient = as_double(x[7]);
            const double* transition = P.transitions + Index(x[0]) * P.transition_stride;
            double* w = weights + mix_weights + weight_base[f];
            for (Word o2 = 0; o2 < nout; ++o2)
                for (Word u = 0; u < v.record[5]; ++u)
                    w[depth_at[i] + u + o2 * depth] =
                        product(coefficient, transition[o2 + tiles[u] * nout]);
        });
    }
    // Finals: out (E x nout) += [P ...] (E x depth) W (depth x nout).
    share.gemm_count[3] = finals;
    share.gemms[3] = arena.template get<Word>(finals * gemm_words);
    {
        Word* rows = share.gemms[3];
        each(execution, finals, [=] VM_PLAN_FN(Index f) {
            const Word* x = final_row + f * 3;
            const Super out = super_dims(P, x[0]);
            const Word i = x[1];
            const Word first = partial_at[i] - partial_at[chunk_partial[by_output[i] >> 40U]];
            put(rows + f * gemm_words, 0U, out.elements(), out.tiles, x[2], 1U, partial_arena,
                first, out.elements(), 0U, weights_arena, mix_weights + weight_base[f], x[2], 0U,
                output_arena, out.offset, out.elements(), 0U, 1U, 0U, 0U);
        });
    }
    // Diagonal: per partial whose input is its output, every tile with F(o, o) nonzero.
    Word* diagonal_count = arena.template get<Word>(n + 1);
    Word* diagonal_first = arena.template get<Word>(n + 1);
    execution.zero(diagonal_count + n, Index(sizeof(Word)));
    const auto self = [=] VM_PLAN_FN(const RecordView& v, Word o) {
        return P.transitions[Index(v.index) * P.transition_stride + Index(o + o * v.out.tiles)];
    };
    each(execution, n, [=] VM_PLAN_FN(Index j) {
        const RecordView v = record_view(P, part(pick, j)[0]);
        Word count = 0U;
        if (v.valid() && v.record[0] == v.record[1])
            for (Word o = 0; o < v.out.tiles; ++o)
                count += self(v, o) != 0.0 ? 1U : 0U;
        diagonal_count[j] = count;
    });
    thrust::exclusive_scan(policy, diagonal_count, diagonal_count + n + 1, diagonal_first);
    share.diagonal_count = Index(execution.read(diagonal_first + n));
    share.diagonal = arena.template get<Word>(share.diagonal_count * diagonal_words);
    {
        Word* rows = share.diagonal;
        each(execution, n, [=] VM_PLAN_FN(Index j) {
            const Word* x = part(pick, j);
            const RecordView v = record_view(P, x[0]);
            if (diagonal_count[j] == 0U)
                return;
            Word* d = rows + Index(diagonal_first[j]) * diagonal_words;
            for (Word o = 0; o < v.out.tiles; ++o) {
                const double factor = self(v, o);
                if (factor == 0.0)
                    continue;
                d[0] = v.out.offset + o * v.out.elements();
                d[1] = v.in.rows;
                d[2] = v.in.cols;
                d[3] = as_word(product(as_double(x[7]), factor));
                d[4] = operand(x, j, 0U, d + 5, d + 6);
                d[7] = operand(x, j, 1U, d + 8, d + 9);
                d[10] = x[2];
                d += diagonal_words;
            }
        });
    }
    auto* diagonal_sizes = arena.template get<Word>(2);
    { // Ordered by output tile (stable: each tile sums its terms in one order).
        const Index terms = share.diagonal_count;
        Word* output = arena.template get<Word>(terms);
        Index* by_output_tile = arena.template get<Index>(terms);
        const Word* rows = share.diagonal;
        each(execution, terms, [=] VM_PLAN_FN(Index t) {
            output[t] = rows[t * diagonal_words];
            by_output_tile[t] = t;
        });
        thrust::stable_sort_by_key(policy, output, output + terms, by_output_tile);
        Word* sorted = arena.template get<Word>(terms * diagonal_words);
        Word* head = arena.template get<Word>(terms + 1);
        each(execution, terms, [=] VM_PLAN_FN(Index t) {
            for (Index w = 0; w < diagonal_words; ++w)
                sorted[t * diagonal_words + w] = rows[by_output_tile[t] * diagonal_words + w];
            head[t] = starts(output, nullptr, nullptr, t);
        });
        share.diagonal = sorted;
        Index* tile = arena.template get<Index>(terms + 1);
        share.diagonal_tile_count =
            thrust::copy_if(policy, thrust::counting_iterator<Index>(0),
                            thrust::counting_iterator<Index>(terms), tile,
                            [=] VM_PLAN_FN(Index t) { return head[t] != 0U; }) -
            tile;
        execution.copy(tile + share.diagonal_tile_count, &terms, Index(sizeof(Index)));
        share.diagonal_tiles = reinterpret_cast<Word*>(tile);
        // As GEMMs: per tile, its terms' diagonals stacked along the members (K in all), alpha L
        // as K x rows (scratch 0) and R as cols x K (scratch 1); the tile's diagonal, cols x rows
        // column-major, += R^T-stack times the L-stack.
        const Index tiles = share.diagonal_tile_count;
        Word* tile_of = arena.template get<Word>(terms + 1);
        Word* members = arena.template get<Word>(terms + 1);
        Word* member_at = arena.template get<Word>(terms + 1);
        thrust::inclusive_scan(policy, head, head + terms, tile_of);
        each(execution, terms + 1, [=] VM_PLAN_FN(Index t) {
            members[t] = t < terms ? sorted[t * diagonal_words + 10] : 0U;
        });
        thrust::exclusive_scan(policy, members, members + terms + 1, member_at);
        Word* depth = arena.template get<Word>(tiles + 1);
        Word* a_size = arena.template get<Word>(tiles + 1);
        Word* b_size = arena.template get<Word>(tiles + 1);
        Word* a_at = arena.template get<Word>(tiles + 1);
        Word* b_at = arena.template get<Word>(tiles + 1);
        each(execution, tiles + 1, [=] VM_PLAN_FN(Index q) {
            if (q == tiles) {
                depth[q] = a_size[q] = b_size[q] = 0U;
                return;
            }
            const Word* d = sorted + tile[q] * diagonal_words;
            depth[q] = member_at[tile[q + 1]] - member_at[tile[q]];
            a_size[q] = depth[q] * d[1];
            b_size[q] = d[2] * depth[q];
        });
        thrust::exclusive_scan(policy, a_size, a_size + tiles + 1, a_at);
        thrust::exclusive_scan(policy, b_size, b_size + tiles + 1, b_at);
        each(execution, 1, [=] VM_PLAN_FN(Index) {
            diagonal_sizes[0] = a_at[tiles];
            diagonal_sizes[1] = b_at[tiles];
        });
        share.diagonal_gather = arena.template get<Word>(terms * 4);
        Word* gather = share.diagonal_gather;
        each(execution, terms, [=] VM_PLAN_FN(Index t) {
            const Index q = Index(tile_of[t]) - 1;
            gather[t * 4] = a_at[q];
            gather[t * 4 + 1] = b_at[q];
            gather[t * 4 + 2] = member_at[t] - member_at[tile[q]];
            gather[t * 4 + 3] = depth[q];
        });
        share.diagonal_gemms = arena.template get<Word>(tiles * gemm_words);
        Word* gemms = share.diagonal_gemms;
        each(execution, tiles, [=] VM_PLAN_FN(Index q) {
            const Word* d = sorted + tile[q] * diagonal_words;
            put(gemms + q * gemm_words, 0U, d[2], d[1], depth[q], 1U, left_arena, b_at[q], d[2], 0U,
                right_arena, a_at[q], depth[q], 0U, output_arena, d[0], d[2], 0U, 1U, 0U, 0U);
        });
    }
    // Per chunk its first rows of stage 1, stage 2 and finals.
    {
        auto* first = arena.template get<Word>(4 + 3 * (chunks + 1));
        each(execution, 1, [=] VM_PLAN_FN(Index) {
            first[0] = stage_first[segments];
            first[1] = second_first[n];
            first[2] = diagonal_sizes[0];
            first[3] = diagonal_sizes[1];
        });
        each(execution, chunks + 1, [=] VM_PLAN_FN(Index c) {
            first[4 + c] = stage_first[chunk_segment[c]];
            first[4 + chunks + 1 + c] = second_first[chunk_partial[c]];
            first[4 + 2 * (chunks + 1) + c] = chunk_final[c];
        });
        const auto rows = execution.read(first, 4 + 3 * (chunks + 1));
        share.gemm_count[1] = Index(rows[0]);
        share.gemm_count[2] = Index(rows[1]);
        share.diagonal_scratch[0] = rows[2];
        share.diagonal_scratch[1] = rows[3];
        for (Index phase = 0; phase < 3; ++phase)
            share.chunk_first[phase].assign(rows.begin() + 4 + phase * (chunks + 1),
                                            rows.begin() + 4 + (phase + 1) * (chunks + 1));
    }
    return share;
}

} // namespace vibemaquis::plan

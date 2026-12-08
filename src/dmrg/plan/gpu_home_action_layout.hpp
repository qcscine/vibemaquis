#pragma once
#include "dmrg/plan/gpu_home_action_order.hpp"
#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/gpu_home_tables.hpp"
#include <bit>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>

#if defined(__CUDACC__)
namespace vibemaquis::gpu_run {
struct Arena;
}
#endif

namespace vibemaquis::plan {
struct NativeActionView {
    ActionPlan action;
    ActionParts parts;
    GpuHomeLayoutView layout[2];
    const unsigned* kind[2] = {};
    const Word* tile_rows[2] = {};
    const Word *original_mix = nullptr, *mix_column_begin = nullptr, *mix_columns = nullptr;
    Word mix_count = 0;
};

template <class Execution, class Arena>
ActionPlan gpu_home_action_members(const Execution& execution, const ActionPlan& action,
                                   ActionParts& parts, Arena& arena) {
    if (parts.count < 0 || action.transition_stride < 1)
        throw std::invalid_argument("home plan matrix dispatch dimensions are invalid");
    Word maximum = 1;
    for (const auto& slab : action.slabs) {
        const auto* rows = slab.rows;
        maximum = std::max(maximum, thrust::transform_reduce(
                                        execution.policy(), thrust::counting_iterator<Index>(0),
                                        thrust::counting_iterator<Index>(slab.count),
                                        [=] VM_PLAN_FN(Index i) { return rows[i * 6 + 4]; },
                                        Word{1}, thrust::maximum<Word>{}));
    }
    auto* records = arena.template get<Word>(parts.count * 6);
    auto* infos = arena.template get<Word>(parts.count * 4);
    auto* transitions = arena.template get<double>(parts.count * action.transition_stride);
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    auto* input = parts.parts;
    each(execution, parts.count, [=] VM_PLAN_FN(Index i) {
        auto* part = input + i * action_detail::part_words;
        if (part[2] != 1) {
            atomic_max(error, Word{1});
            return;
        }
        const auto view = action_detail::record_view(action, part[0]);
        const Word member = view.right_first ? part[3] : part[1];
        constexpr Word max_key = Word{~std::uint32_t{0}};
        if (view.group > max_key / maximum || member > max_key - view.group * maximum) {
            atomic_max(error, Word{2});
            return;
        }
        for (unsigned w = 0; w < 6; ++w)
            records[i * 6 + w] = view.record[w];
        for (Index t = 0; t < action.transition_stride; ++t)
            transitions[i * action.transition_stride + t] =
                action.transitions[part[0] * action.transition_stride + t];
        for (unsigned w = 0; w < 4; ++w)
            infos[i * 4 + w] = action.run_info[part[0] * 4 + w];
        infos[i * 4 + 3] = view.group * maximum + member;
        part[0] = Word(i);
    });
    const auto failure = execution.read(error);
    if (failure == 1)
        throw std::invalid_argument("home plan matrix dispatch needs scalar-member parts");
    if (failure)
        throw std::overflow_error("home plan matrix group exceeds the action key");
    auto result = action;
    result.records = records;
    result.run_info = infos;
    result.transitions = transitions;
    result.records_count = parts.count;
    return result;
}
extern template ActionPlan gpu_home_action_members(const HostExecution&, const ActionPlan&,
                                                   ActionParts&, HostArena&);

namespace gpu_home_native_detail {
struct Key {
    Word w[8] = {};
};
struct PackedKey {
    Word high = 0, low = 0;
    VM_PLAN_FN void append(Word value, unsigned bits) {
        if (bits >= 64) {
            high = bits == 128 ? 0 : low << (bits - 64);
            low = value;
        } else if (bits) {
            high = (high << bits) | (low >> (64 - bits));
            low = (low << bits) | value;
        }
    }
};
struct KeyEncoding {
    Word blocks[2], members[2];
    unsigned record_bits, block_bits[2], member_bits[2], mix_bits, suffix_bits;
    KeyEncoding(const ActionPlan& action, GpuHomeLayoutView left, GpuHomeLayoutView right)
        : blocks{left.block_count, right.block_count},
          members{left.member_count, right.member_count},
          record_bits(unsigned(std::bit_width(Word(action.records_count)))),
          block_bits{unsigned(std::bit_width(blocks[0])), unsigned(std::bit_width(blocks[1]))},
          member_bits{unsigned(std::bit_width(members[0])), unsigned(std::bit_width(members[1]))},
          mix_bits(unsigned(std::bit_width(Word(action.mix_blocks_count)))) {
        suffix_bits = std::max({block_bits[0] + member_bits[0] + block_bits[1] + member_bits[1] + 1,
                                66U + std::max(block_bits[0], block_bits[1]), 64U + mix_bits});
        if (2U + record_bits + suffix_bits > 128U)
            throw std::overflow_error("home native ordering exceeds its two-word key");
    }
    VM_PLAN_FN PackedKey operator()(const Key& k) const {
        PackedKey result;
        result.append(k.w[0], 2);
        result.append(k.w[1], record_bits);
        unsigned used = 0;
        if (k.w[0] == 0) {
            result.append(k.w[2] == gpu_home_none ? blocks[0] : k.w[2], block_bits[0]);
            result.append(k.w[3] == gpu_home_none ? members[0] : k.w[3], member_bits[0]);
            result.append(k.w[4] == gpu_home_none ? blocks[1] : k.w[4], block_bits[1]);
            result.append(k.w[5] == gpu_home_none ? members[1] : k.w[5], member_bits[1]);
            result.append(k.w[6], 1);
            used = block_bits[0] + member_bits[0] + block_bits[1] + member_bits[1] + 1;
        } else if (k.w[0] == 1) {
            const unsigned bits = block_bits[0] > block_bits[1] ? block_bits[0] : block_bits[1];
            result.append(k.w[2], 1);
            result.append(k.w[3], bits);
            result.append(k.w[4], 64);
            result.append(k.w[5], 1);
            used = 66U + bits;
        } else {
            result.append(k.w[2], mix_bits);
            result.append(k.w[3], 64);
            used = 64U + mix_bits;
        }
        result.append(0, suffix_bits - used);
        return result;
    }
};
VM_PLAN_FN inline Key key(const ActionPlan& source, const Word* p,
                          const GpuHomeLayoutView* layouts) {
    const auto v = action_detail::record_view(source, p[0]);
    if (p[4])
        return {{2, p[0], p[5], p[7], 0, 0, 0, 0}};
    const auto l = layouts[0].member(v.record[2], p[1]);
    const auto r = layouts[1].member(v.record[3], p[3]);
    const bool lc = l.identity.family == OperatorFamily::pair_complement;
    const bool rc = r.identity.family == OperatorFamily::pair_complement;
    if (l.present && r.present && gpu_home_pair_family(Word(l.identity.family)) &&
        gpu_home_pair_family(Word(r.identity.family)) && lc != rc) {
        const Word second = lc ? 1 : 0;
        const auto view = second ? r : l;
        return {{1, p[0], second,
                 gpu_home_physical_block(layouts[second], v.record[2 + second], p[second ? 3 : 1])
                     .block,
                 p[7], Word(view.transposed), 0, 0}};
    }
    const auto lb = gpu_home_physical_block(layouts[0], v.record[2], p[1]),
               rb = gpu_home_physical_block(layouts[1], v.record[3], p[3]);
    const bool lt = l.present && !l.transposed && gpu_home_pair_family(Word(l.identity.family));
    const bool rt = r.present && !r.transposed && gpu_home_pair_family(Word(r.identity.family));
    return {{0, p[0], lb.block, lt ? gpu_home_none : p[1], rb.block, rt ? gpu_home_none : p[3],
             Word(v.right_first), 0}};
}
struct Group {
    Word first = 0, end = 0, original = 0, type = 0, second = 0, block = 0, count = 0,
         right_first = 0;
    Word column_begin = 0, column_end = 0, member_begin = 0;
};
struct Alias {
    Word slab = 0, mode = 0, kind = 0, tile_rows = 0, count = 0, block = 0, member = 0, begin = 0,
         source_member = 0;
};
struct Selection {
    Word* selected = nullptr;
    const Word *first = nullptr, *ids = nullptr;
    Word* errors = nullptr;
    Word count = 0, entries = 0;
};
struct Structure {
    Group* groups = nullptr;
    Alias* aliases = nullptr;
    Word *projection = nullptr, *selected = nullptr;
    Word count = 0, members = 0, entries = 0;
};
VM_PLAN_FN inline Word column_lower(Table columns, Word rank, Word block, Word column = 0) {
    Word lo = 0, hi = Word(columns.count);
    while (lo < hi) {
        const Word m = lo + (hi - lo) / 2;
        const auto* q = columns.rows + 3 * m;
        const bool less =
            q[0] < rank || (q[0] == rank && (q[1] < block || (q[1] == block && q[2] < column)));
        if (less)
            lo = m + 1;
        else
            hi = m;
    }
    return lo;
}
VM_PLAN_FN inline double work(const ActionPlan& source, Word original, Word second, Word members) {
    const auto v = action_detail::record_view(source, original);
    const Word first = 1 - second;
    const auto dims = action_detail::slab_dims(source, first, v.record[2 + first]);
    return double(members) *
           (double(v.in.elements()) * double(v.in.tiles) * double(dims.cols) +
            double(v.out.elements()) * double(v.record[5]) * double(first ? v.in.rows : v.in.cols));
}
VM_PLAN_FN inline MemberView alias_member(const Alias& a, Word m, GpuHomeLayoutView layout,
                                          const Word* projection) {
    if (a.mode == 3 || a.mode == 4)
        return layout.members[projection[a.begin + m]];
    auto view = layout.member(a.slab, a.source_member);
    if (a.mode == 1 || a.mode == 2) {
        const auto b = layout.blocks[a.block];
        view.offset = b.offset + ((a.mode == 2 ? a.member : 0) + m) * b.member_stride;
    }
    return view;
}
VM_PLAN_FN inline CallKey alias_key(const Alias& a, Word sequence) {
    return {{a.mode, a.slab, a.count, a.mode <= 2 ? a.block : 0,
             a.mode == 0   ? a.member
             : a.mode == 2 ? a.tile_rows
                           : 0,
             a.mode == 2 || a.mode == 3 ? Word(a.kind == 2 || a.kind == 3) : 0,
             a.mode == 2 ? a.member : 0, sequence, 0, 0, 0, 0}};
}
VM_PLAN_FN inline bool alias_sequence_before(const Alias& a, const Alias& b,
                                             GpuHomeLayoutView layout, const Word* projection) {
    if (a.mode != b.mode)
        return a.mode < b.mode;
    if (a.count != b.count)
        return a.count < b.count;
    for (Word m = 0; m < a.count; ++m) {
        const auto x = alias_member(a, m, layout, projection),
                   y = alias_member(b, m, layout, projection);
        if (x.present != y.present)
            return !x.present;
        if (a.mode == 3 && !x.present)
            continue;
        const Word xv[5] = {x.owner, x.offset, x.leading_dimension, Word(x.transposed),
                            as_word(x.scale)},
                   yv[5] = {y.owner, y.offset, y.leading_dimension, Word(y.transposed),
                            as_word(y.scale)};
        for (unsigned w = 0; w < 5; ++w)
            if (xv[w] != yv[w])
                return xv[w] < yv[w];
    }
    return false;
}
VM_PLAN_FN inline bool alias_sequence_equal(const Alias& a, const Alias& b,
                                            GpuHomeLayoutView layout, const Word* projection) {
    if (a.mode != b.mode || a.count != b.count)
        return false;
    for (Word m = 0; m < a.count; ++m) {
        const auto x = alias_member(a, m, layout, projection),
                   y = alias_member(b, m, layout, projection);
        if (x.present != y.present)
            return false;
        if (a.mode == 3 && !x.present)
            continue;
        if (x.owner != y.owner || x.offset != y.offset ||
            x.leading_dimension != y.leading_dimension || x.transposed != y.transposed ||
            as_word(x.scale) != as_word(y.scale))
            return false;
    }
    return true;
}
VM_PLAN_FN inline Word alias_fingerprint(const Alias& a, GpuHomeLayoutView layout,
                                         const Word* projection) {
    constexpr Word prime = 1099511628211ULL; // numeric-literal: FNV prime
    Word h = a.mode * prime ^ a.count;
    for (Word m = 0; m < a.count; ++m) {
        const auto v = alias_member(a, m, layout, projection);
        h = h * prime ^ Word(v.present);
        if (a.mode == 3 && !v.present)
            continue;
        const Word fields[5] = {v.owner, v.offset, v.leading_dimension, Word(v.transposed),
                                as_word(v.scale)};
        for (Word field : fields)
            h = h * prime ^ field;
    }
    return h;
}
// Fingerprints only bucket sequences: verify equality, refine collisions, then rank exact
// representatives.
template <class Execution, class Arena>
Word* alias_sequences(const Execution& execution, const Alias* aliases, const Word* candidates,
                      Word count, Word all_count, GpuHomeLayoutView layout, const Word* projection,
                      Arena& arena) {
    const auto policy = execution.policy();
    auto* labels = arena.template get<Word>(Index(all_count));
    execution.zero(labels, Index(all_count * sizeof(Word)));
    // Every intermediate is bounded by the ahead candidate list. Empty tail entries stay on
    // the device; no bucket, collision or representative count controls a host allocation.
    const Index n = Index(count);
    auto* order = arena.template get<Word>(n);
    auto* hashes = arena.template get<Word>(Index(all_count));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const Word a = candidates[i];
        order[i] = aliases[a].mode >= 3 ? a : gpu_home_none;
        hashes[a] = aliases[a].mode >= 3 ? alias_fingerprint(aliases[a], layout, projection) : 0;
    });
    thrust::stable_sort(policy, order, order + n, [=] VM_PLAN_FN(Word a, Word b) {
        if (a == gpu_home_none || b == gpu_home_none)
            return a != gpu_home_none && b == gpu_home_none;
        return hashes[a] < hashes[b];
    });
    auto* heads = arena.template get<Word>(n + 1);
    auto* ids = arena.template get<Word>(n + 1);
    execution.zero(heads, sizeof(Word));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        heads[i + 1] =
            order[i] != gpu_home_none && (!i || hashes[order[i]] != hashes[order[i - 1]]);
    });
    thrust::inclusive_scan(policy, heads, heads + n + 1, ids);
    auto* representative = arena.template get<Word>(n);
    auto* collision = arena.template get<Word>(n);
    execution.zero(collision, n * Index(sizeof(Word)));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (heads[i + 1])
            representative[ids[i + 1] - 1] = order[i];
    });
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (order[i] == gpu_home_none)
            return;
        const Word bucket = ids[i + 1] - 1;
        if (!alias_sequence_equal(aliases[order[i]], aliases[representative[bucket]], layout,
                                  projection))
            atomic_max(collision + bucket, Word{1});
    });
    auto* positions = arena.template get<Word>(n);
    auto* collision_heads = arena.template get<Word>(n + 1);
    auto* collision_ids = arena.template get<Word>(n + 1);
    execution.zero(collision_heads, sizeof(Word));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        collision_heads[i + 1] = order[i] != gpu_home_none && collision[ids[i + 1] - 1];
    });
    thrust::inclusive_scan(policy, collision_heads, collision_heads + n + 1, collision_ids);
    auto* refined = arena.template get<Word>(n);
    thrust::fill(policy, refined, refined + n, gpu_home_none);
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (collision_heads[i + 1]) {
            positions[collision_ids[i + 1] - 1] = Word(i);
            refined[collision_ids[i + 1] - 1] = order[i];
        }
    });
    thrust::sort(policy, refined, refined + n, [=] VM_PLAN_FN(Word a, Word b) {
        if (a == gpu_home_none || b == gpu_home_none)
            return a != gpu_home_none && b == gpu_home_none;
        return hashes[a] != hashes[b]
                   ? hashes[a] < hashes[b]
                   : alias_sequence_before(aliases[a], aliases[b], layout, projection);
    });
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (Word(i) < collision_ids[n])
            order[positions[i]] = refined[i];
    });
    auto* exact_heads = arena.template get<Word>(n + 1);
    auto* exact_ids = arena.template get<Word>(n + 1);
    execution.zero(exact_heads, sizeof(Word));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        exact_heads[i + 1] =
            order[i] != gpu_home_none &&
            (!i || hashes[order[i]] != hashes[order[i - 1]] ||
             (collision[ids[i + 1] - 1] &&
              alias_sequence_before(aliases[order[i - 1]], aliases[order[i]], layout, projection)));
    });
    thrust::inclusive_scan(policy, exact_heads, exact_heads + n + 1, exact_ids);
    auto* representatives = arena.template get<Word>(n);
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (exact_heads[i + 1])
            representatives[exact_ids[i + 1] - 1] = order[i];
    });
    auto* class_order = arena.template get<Word>(n);
    auto* class_rank = arena.template get<Word>(n);
    thrust::sequence(policy, class_order, class_order + n);
    thrust::sort(policy, class_order, class_order + n, [=] VM_PLAN_FN(Word a, Word b) {
        if (a >= exact_ids[n] || b >= exact_ids[n])
            return a < b;
        return alias_sequence_before(aliases[representatives[a]], aliases[representatives[b]],
                                     layout, projection);
    });
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (Word(i) < exact_ids[n])
            class_rank[class_order[i]] = Word(i);
    });
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (order[i] != gpu_home_none)
            labels[order[i]] = class_rank[exact_ids[i + 1] - 1];
    });
    return labels;
}
} // namespace gpu_home_native_detail

// Reader columns are unique rows sorted by (reader,block,column), at Execution's location.
template <class Execution, class Arena>
gpu_home_native_detail::Selection
gpu_home_native_selection(const Execution& execution, const ActionPlan& source,
                          const ActionParts& scalar, GpuHomeLayoutView left,
                          GpuHomeLayoutView right, Word rank, Table, Arena& arena) {
    using namespace gpu_home_native_detail;
    const auto policy = execution.policy();
    const GpuHomeLayoutView layouts[2] = {left, right};
    auto* selected = arena.template get<Word>(scalar.count);
    const auto* input = scalar.parts;
    const Index n = thrust::copy_if(policy, thrust::counting_iterator<Word>(0),
                                    thrust::counting_iterator<Word>(Word(scalar.count)), selected,
                                    [=] VM_PLAN_FN(Word i) {
                                        const auto* p = input + i * action_detail::part_words;
                                        if (p[8] != rank)
                                            return false;
                                        const auto v = action_detail::record_view(source, p[0]);
                                        if (p[4])
                                            return layouts[v.right_first]
                                                .member(v.stage_slab(), p[v.right_first ? 3 : 1])
                                                .present;
                                        return left.member(v.record[2], p[1]).present &&
                                               right.member(v.record[3], p[3]).present;
                                    }) -
                    selected;
    const KeyEncoding encoding(source, left, right);
    auto* keys = arena.template get<PackedKey>(scalar.count);
    auto* errors = arena.template get<Word>(1);
    execution.zero(errors, sizeof(Word));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const auto* p = input + selected[i] * action_detail::part_words;
        if (p[2] != 1)
            atomic_max(errors, Word{1});
        keys[selected[i]] = encoding(key(source, p, layouts));
    });
    auto* radix = arena.template get<Word>(n);
    each(execution, n, [=] VM_PLAN_FN(Index i) { radix[i] = keys[selected[i]].low; });
    thrust::stable_sort_by_key(policy, radix, radix + n, selected);
    each(execution, n, [=] VM_PLAN_FN(Index i) { radix[i] = keys[selected[i]].high; });
    thrust::stable_sort_by_key(policy, radix, radix + n, selected);
    auto* heads = arena.template get<Word>(n + 1);
    auto* ids = arena.template get<Word>(n + 1);
    execution.zero(heads, sizeof(Word));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        heads[i + 1] = i == 0 || keys[selected[i - 1]].high != keys[selected[i]].high ||
                               keys[selected[i - 1]].low != keys[selected[i]].low
                           ? 1
                           : 0;
    });
    thrust::inclusive_scan(policy, heads, heads + n + 1, ids);
    Word groups = execution.read(ids + n);
    auto* first = arena.template get<Word>(Index(groups + 1));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (heads[i + 1])
            first[ids[i + 1] - 1] = Word(i);
    });
    execution.copy(first + groups, &n, sizeof(Word));
    return {selected, first, ids, errors, groups, Word(n)};
}

template <class Execution, class Arena>
gpu_home_native_detail::Structure
gpu_home_native_spans(const Execution& execution, const ActionPlan& source,
                      const ActionParts& scalar, GpuHomeLayoutView left, GpuHomeLayoutView right,
                      Word rank, Table reader_columns, gpu_home_native_detail::Selection selection,
                      Arena& arena) {
    using namespace gpu_home_native_detail;
    const auto policy = execution.policy();
    const GpuHomeLayoutView layouts[2] = {left, right};
    const auto* input = scalar.parts;
    const Index n = Index(selection.entries);
    Word groups = selection.count;
    auto* selected = selection.selected;
    const auto* first = selection.first;
    const auto* ids = selection.ids;
    auto* errors = selection.errors;
    auto* radix = arena.template get<Word>(n);
    auto* descriptions = arena.template get<Group>(Index(groups));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto* p = input + selected[first[i]] * action_detail::part_words;
        const auto k = key(source, p, layouts);
        const auto v = action_detail::record_view(source, p[0]);
        Group g;
        g.first = first[i];
        g.end = first[i + 1];
        g.original = p[0];
        g.type = k.w[0];
        g.right_first = v.right_first;
        if (g.type == 1) {
            g.second = k.w[2];
            g.block = k.w[3];
            Word other_block = gpu_home_none;
            bool compatible = true, other_t = false;
            for (Word e = g.first; e < g.end; ++e) {
                const auto* q = input + selected[e] * action_detail::part_words;
                const Word side = 1 - g.second;
                const auto view = layouts[side].member(v.record[2 + side], q[side ? 3 : 1]);
                const Word b =
                    gpu_home_physical_block(layouts[side], v.record[2 + side], q[side ? 3 : 1])
                        .block;
                if (other_block == gpu_home_none) {
                    other_block = b;
                    other_t = view.transposed;
                } else
                    compatible = compatible && b == other_block && view.transposed == other_t;
            }
            if (g.block == gpu_home_none) {
                atomic_max(errors, Word{2});
                return;
            }
            const bool transposed =
                layouts[g.second].member(v.record[2 + g.second], p[g.second ? 3 : 1]).transposed;
            if (compatible && other_block != gpu_home_none &&
                ((transposed && !other_t) ||
                 (transposed == other_t && work(source, g.original, 1 - g.second,
                                                layouts[1 - g.second].blocks[other_block].members) <
                                               work(source, g.original, g.second,
                                                    layouts[g.second].blocks[g.block].members)))) {
                g.second = 1 - g.second;
                g.block = other_block;
            }
            g.count = layouts[g.second].blocks[g.block].members;
            g.right_first = 1 - g.second;
        } else if (g.type == 2) {
            g.column_begin = column_lower(reader_columns, rank, p[5]);
            g.column_end = column_lower(reader_columns, rank, p[5] + 1);
            g.count = g.column_end - g.column_begin;
            if (!g.count)
                atomic_max(errors, Word{3});
        }
        descriptions[i] = g;
    });
    if (execution.read(errors))
        throw std::logic_error("invalid home native span or reader columns");
    // Only consecutive, present partner members belong in one dense contraction.
    const Word stride = std::max({left.member_count, right.member_count, Word(n)}) + 1;
    if (!stride || (groups && stride > gpu_home_none / groups))
        throw std::overflow_error("home native span ordering exceeds one word");
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const Word id = ids[i + 1] - 1;
        const auto g = descriptions[id];
        const auto* p = input + selected[i] * action_detail::part_words;
        Word member = Word(i) - g.first;
        if (g.type == 1) {
            const auto v = action_detail::record_view(source, g.original);
            member = gpu_home_physical_block(layouts[g.second], v.record[2 + g.second],
                                             p[g.second ? 3 : 1])
                         .member;
        } else if (g.type == 2)
            member = column_lower(reader_columns, rank, p[5], p[6]) - g.column_begin;
        if (member >= stride) {
            atomic_max(errors, Word{1});
            member = 0;
        }
        radix[i] = id * stride + member;
    });
    thrust::stable_sort_by_key(policy, radix, radix + n, selected);
    auto* span_heads = arena.template get<Word>(n + 1);
    auto* span_ids = arena.template get<Word>(n + 1);
    execution.zero(span_heads, sizeof(Word));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        const Word id = ids[i + 1] - 1;
        const auto g = descriptions[id];
        const bool first = !i || ids[i] != ids[i + 1];
        if (!first && g.type && radix[i] == radix[i - 1])
            atomic_max(errors, Word{1});
        bool canonical_transpose = false;
        if (g.type == 1) {
            const auto* p = input + selected[i] * action_detail::part_words;
            const auto v = action_detail::record_view(source, g.original);
            canonical_transpose =
                layouts[g.second].member(v.record[2 + g.second], p[g.second ? 3 : 1]).transposed;
        }
        span_heads[i + 1] =
            first || canonical_transpose || (g.type && radix[i] != radix[i - 1] + 1);
    });
    thrust::inclusive_scan(policy, span_heads, span_heads + n + 1, span_ids);
    const Word spans = execution.read(span_ids + n);
    auto* span_first = arena.template get<Word>(Index(spans + 1));
    each(execution, n, [=] VM_PLAN_FN(Index i) {
        if (span_heads[i + 1])
            span_first[span_ids[i + 1] - 1] = Word(i);
    });
    execution.copy(span_first + spans, &n, sizeof(Word));
    auto* split = arena.template get<Group>(Index(spans));
    each(execution, Index(spans), [=] VM_PLAN_FN(Index i) {
        auto g = descriptions[ids[span_first[i] + 1] - 1];
        g.first = span_first[i];
        g.end = span_first[i + 1];
        if (g.type) {
            g.member_begin = radix[g.first] % stride;
            g.count = g.end - g.first;
            if (g.type == 2) {
                g.column_begin += g.member_begin;
                g.column_end = g.column_begin + g.count;
            }
        }
        split[i] = g;
    });
    groups = spans;
    descriptions = split;
    auto* aliases = arena.template get<Alias>(Index(2 * groups));
    auto* lengths = arena.template get<Word>(Index(2 * groups + 1));
    auto* positions = arena.template get<Word>(Index(2 * groups + 1));
    execution.zero(lengths, Index((2 * groups + 1) * sizeof(Word)));
    execution.zero(aliases, Index(2 * groups * sizeof(Alias)));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        if (*errors)
            return;
        const auto g = descriptions[i];
        const auto* p = input + selected[g.first] * action_detail::part_words;
        const auto v = action_detail::record_view(source, g.original);

        for (Word side = 0; side < 2; ++side) {
            Alias a;
            a.slab = v.record[2 + side];
            a.source_member = p[side ? 3 : 1];
            const auto view = layouts[side].member(a.slab, p[side ? 3 : 1]);
            if (g.type == 0) {
                a.block = gpu_home_physical_block(layouts[side], a.slab, p[side ? 3 : 1]).block;
                a.member = p[side ? 3 : 1];
                const bool together = view.present && !view.transposed &&
                                      gpu_home_pair_family(Word(view.identity.family));
                if (together && a.block == gpu_home_none) {
                    atomic_max(errors, Word{4});
                    return;
                }
                a.mode = together ? 1 : 0;
                a.kind = together ? 1 : 0;
                a.count = together ? layouts[side].blocks[a.block].members : 1;
            } else if (g.type == 1) {
                const auto second =
                    layouts[g.second].member(v.record[2 + g.second], p[g.second ? 3 : 1]);
                a.mode = side == g.second ? 2 : 3;
                a.member = side == g.second ? g.member_begin : 0;
                a.kind =
                    side == g.second ? (second.transposed ? 3 : 1) : (second.transposed ? 2 : 4);
                a.count = g.count;
                a.block = g.block;
                a.tile_rows = action_detail::slab_dims(source, 1 - side, v.record[3 - side]).cols;
            } else {
                a.mode = side == g.right_first ? 4 : 5;
                a.kind = side == g.right_first ? 4 : 0;
                a.count = side == g.right_first ? g.count : 0;
            }
            aliases[2 * i + side] = a;
            lengths[2 * i + side] = a.mode == 3 || a.mode == 4 ? a.count : 0;
        }
    });
    thrust::exclusive_scan(policy, lengths, lengths + 2 * groups + 1, positions);
    // Each selected scalar contributes at most one projected member.
    const Word members = Word(n);
    auto* projection = arena.template get<Word>(Index(members));
    each(execution, Index(members), [=] VM_PLAN_FN(Index i) { projection[i] = gpu_home_none; });
    each(execution, Index(2 * groups), [=] VM_PLAN_FN(Index i) {
        auto& a = aliases[i];
        a.begin = positions[i];
        const Word side = Word(i) % 2;
        const auto g = descriptions[i / 2];
        const auto v = action_detail::record_view(source, g.original);
        if (a.mode == 3 || a.mode == 4)
            for (Word e = g.first; e < g.end; ++e) {
                const auto* p = input + selected[e] * action_detail::part_words;
                Word m = 0;
                if (a.mode == 3) {
                    const auto location = gpu_home_physical_block(
                        layouts[g.second], v.record[2 + g.second], p[g.second ? 3 : 1]);
                    if (location.block != g.block) {
                        atomic_max(errors, Word{5});
                        continue;
                    }
                    m = location.member - g.member_begin;
                } else {
                    const Word at = column_lower(reader_columns, rank, p[5], p[6]);
                    if (at >= g.column_end || reader_columns.rows[3 * at + 2] != p[6]) {
                        atomic_max(errors, Word{6});
                        continue;
                    }
                    m = at - g.column_begin;
                }
                if (m >= a.count) {
                    atomic_max(errors, Word{7});
                    continue;
                }
                auto& target = projection[a.begin + m];
                if (target != gpu_home_none) {
                    atomic_max(errors, Word{8});
                    continue;
                }
                target = layouts[side].slab_begin[a.slab] + p[side ? 3 : 1];
            }
    });
    if (execution.read(errors))
        throw std::logic_error("invalid home native projection");
    return {descriptions, aliases, projection, selected, groups, members, Word(n)};
}

template <class Execution, class Arena>
NativeActionView gpu_home_native_resolve(const Execution& execution, const ActionPlan& source,
                                         const ActionParts& scalar, GpuHomeLayoutView left,
                                         GpuHomeLayoutView right, Word rank, Table reader_columns,
                                         gpu_home_native_detail::Structure structure,
                                         Arena& arena) {
    using namespace gpu_home_native_detail;
    const auto policy = execution.policy();
    const GpuHomeLayoutView layouts[2] = {left, right};
    const auto* input = scalar.parts;
    const auto groups = structure.count, members = structure.members;
    auto* descriptions = structure.groups;
    auto* aliases = structure.aliases;
    auto* projection = structure.projection;
    auto* selected = structure.selected;
    NativeActionView out;
    out.action = source;
    auto* alias_slab = arena.template get<Word>(Index(2 * groups));
    for (Word side = 0; side < 2; ++side) {
        auto* order = arena.template get<Word>(Index(groups));
        const Word candidates = groups;
        thrust::sequence(policy, order, order + candidates);
        each(execution, Index(candidates),
             [=] VM_PLAN_FN(Index i) { order[i] = 2 * order[i] + side; });
        const auto* sequences = alias_sequences(execution, aliases, order, candidates, 2 * groups,
                                                layouts[side], projection, arena);
        const auto* original_order = order;
        const auto prefix = gpu_home_call_detail::order(
            execution, Index(candidates),
            [=] VM_PLAN_FN(Index i) {
                const Word a = original_order[i];
                return aliases[a].mode == 5 ? CallKey{{gpu_home_none}}
                                            : alias_key(aliases[a], sequences[a]);
            },
            arena);
        order = arena.template get<Word>(Index(candidates));
        auto* sorted_order = order;
        each(execution, Index(candidates),
             [=] VM_PLAN_FN(Index i) { sorted_order[i] = original_order[prefix.indices[i]]; });
        auto* h = arena.template get<Word>(Index(candidates + 1));
        auto* u = arena.template get<Word>(Index(candidates + 1));
        execution.zero(h, sizeof(Word));
        each(execution, Index(candidates), [=] VM_PLAN_FN(Index i) {
            h[i + 1] = aliases[order[i]].mode != 5 &&
                       (i == 0 || !gpu_home_call_detail::equal(prefix.keys[prefix.indices[i - 1]],
                                                               prefix.keys[prefix.indices[i]]));
        });
        thrust::inclusive_scan(policy, h, h + candidates + 1, u);
        const Word unique = execution.read(u + candidates),
                   old_slabs = Word(source.slabs[side].count);
        auto* representatives = arena.template get<Word>(Index(unique));
        auto* sizes = arena.template get<Word>(Index(unique + 1));
        auto* element_sizes = arena.template get<Word>(Index(unique + 1));
        auto* starts = arena.template get<Word>(Index(unique + 1));
        auto* offsets = arena.template get<Word>(Index(unique + 1));
        execution.zero(sizes + unique, sizeof(Word));
        execution.zero(element_sizes + unique, sizeof(Word));
        each(execution, Index(candidates), [=] VM_PLAN_FN(Index i) {
            const Word a = order[i];
            if (aliases[a].mode == 5)
                return;
            const Word id = u[i + 1] - 1;
            alias_slab[a] = old_slabs + id;
            if (h[i + 1]) {
                representatives[id] = a;
                sizes[id] = aliases[a].count;
                const auto d = action_detail::slab_dims(source, side, aliases[a].slab);
                element_sizes[id] = d.rows * d.cols * aliases[a].count;
            }
        });
        thrust::exclusive_scan(policy, sizes, sizes + unique + 1, starts);
        thrust::exclusive_scan(policy, element_sizes, element_sizes + unique + 1, offsets);
        const Word appended = execution.read(starts + unique),
                   old_members = layouts[side].member_count;
        auto* member_spans = arena.template get<GpuHomeMemberSpan>(Index(unique));
        auto* slab_begin = arena.template get<Word>(Index(old_slabs + unique + 1));
        auto* slabs = arena.template get<Word>(Index((old_slabs + unique) * 6));
        auto* kinds = arena.template get<unsigned>(Index(old_slabs + unique));
        auto* tiles = arena.template get<Word>(Index(old_slabs + unique));
        execution.copy(slab_begin, layouts[side].slab_begin, Index((old_slabs + 1) * sizeof(Word)));
        execution.copy(slabs, source.slabs[side].rows, Index(old_slabs * 6 * sizeof(Word)));
        execution.zero(kinds, Index(old_slabs * sizeof(unsigned)));
        execution.zero(tiles, Index(old_slabs * sizeof(Word)));
        each(execution, Index(unique), [=] VM_PLAN_FN(Index i) {
            const auto a = aliases[representatives[i]];
            const auto* original = source.slabs[side].rows + a.slab * 6;
            const auto* last = source.slabs[side].rows + (old_slabs - 1) * 6;
            const Word base = old_slabs ? last[5] + last[2] * last[3] * last[4] : 0;
            const auto prototype = alias_member(a, 0, layouts[side], projection);
            Word uniform_home = prototype.owner;
            if (a.mode == 3 || a.mode == 4)
                for (Word j = 1; j < a.count; ++j)
                    if (alias_member(a, j, layouts[side], projection).owner != uniform_home) {
                        uniform_home = gpu_home_none;
                        break;
                    }
            member_spans[i] = {
                prototype, prototype.offset,
                a.mode == 1 || a.mode == 2 ? layouts[side].blocks[a.block].member_stride : 0,
                a.mode == 3 || a.mode == 4 ? a.begin : gpu_home_none, uniform_home};
            slab_begin[old_slabs + i + 1] = old_members + starts[i] + a.count;
            auto* dest = slabs + (old_slabs + Word(i)) * 6;
            for (unsigned w = 0; w < 4; ++w)
                dest[w] = original[w];
            dest[4] = a.count;
            dest[5] = base + offsets[i];
            kinds[old_slabs + i] = unsigned(a.kind);
            tiles[old_slabs + i] = a.tile_rows;
        });
        each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
            if (aliases[2 * i + side].mode == 5)
                alias_slab[2 * i + side] = aliases[2 * i + side].slab;
        });
        out.layout[side] = layouts[side];
        out.layout[side].aliases = member_spans;
        out.layout[side].alias_members = projection;
        out.layout[side].alias_slabs = old_slabs;
        out.layout[side].alias_count = unique;
        out.layout[side].alias_member_count = members;
        out.layout[side].slab_begin = slab_begin;
        out.layout[side].member_count = old_members + appended;
        out.layout[side].slabs = old_slabs + unique;
        out.action.slabs[side] = {slabs, Index(old_slabs + unique), 6};
        out.kind[side] = kinds;
        out.tile_rows[side] = tiles;
    }
    const Word old_mixes = Word(source.mix_blocks_count);
    auto* used = arena.template get<Word>(Index(old_mixes + 1));
    auto* mix_ids = arena.template get<Word>(Index(old_mixes + 1));
    execution.zero(used, Index((old_mixes + 1) * sizeof(Word)));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        if (descriptions[i].type == 2)
            atomic_max(used +
                           input[selected[descriptions[i].first] * action_detail::part_words + 5],
                       Word{1});
    });
    thrust::exclusive_scan(policy, used, used + old_mixes + 1, mix_ids);
    const Word local_mixes = execution.read(mix_ids + old_mixes);
    auto* mixed = arena.template get<Word>(Index(local_mixes));
    each(execution, Index(old_mixes), [=] VM_PLAN_FN(Index i) {
        if (used[i])
            mixed[mix_ids[i]] = Word(i);
    });
    auto* mix_blocks =
        arena.template get<Word>(Index((old_mixes + local_mixes) * action_detail::mix_block_words));
    execution.copy(mix_blocks, source.mix_blocks,
                   Index(old_mixes * action_detail::mix_block_words * sizeof(Word)));
    auto* original_mix = arena.template get<Word>(Index(old_mixes + local_mixes));
    auto* column_sizes = arena.template get<Word>(Index(old_mixes + local_mixes + 1));
    auto* column_begin = arena.template get<Word>(Index(old_mixes + local_mixes + 1));
    execution.zero(column_sizes, Index((old_mixes + local_mixes + 1) * sizeof(Word)));
    thrust::sequence(policy, original_mix, original_mix + old_mixes);
    each(execution, Index(local_mixes), [=] VM_PLAN_FN(Index i) {
        const Word b = mixed[i], n = column_lower(reader_columns, rank, b + 1) -
                                     column_lower(reader_columns, rank, b);
        original_mix[old_mixes + i] = b;
        column_sizes[old_mixes + i] = n;
        auto* dest = mix_blocks + (old_mixes + Word(i)) * action_detail::mix_block_words;
        const auto* src = source.mix_blocks + b * action_detail::mix_block_words;
        for (Index w = 0; w < action_detail::mix_block_words; ++w)
            dest[w] = src[w];
        dest[3] = n;
    });
    thrust::exclusive_scan(policy, column_sizes, column_sizes + old_mixes + local_mixes + 1,
                           column_begin);
    const Word column_count = Word(reader_columns.count);
    auto* columns = arena.template get<Word>(Index(column_count));
    each(execution, Index(local_mixes), [=] VM_PLAN_FN(Index i) {
        const Word b = mixed[i], start = column_lower(reader_columns, rank, b),
                   end = column_lower(reader_columns, rank, b + 1);
        for (Word j = start; j < end; ++j)
            columns[column_begin[old_mixes + i] + j - start] = reader_columns.rows[3 * j + 2];
    });
    out.action.mix_blocks = mix_blocks;
    out.action.mix_blocks_count = Index(old_mixes + local_mixes);
    out.original_mix = original_mix;
    out.mix_column_begin = column_begin;
    out.mix_columns = columns;
    out.mix_count = old_mixes + local_mixes;
    auto* records = arena.template get<Word>(Index(groups * 6));
    auto* infos = arena.template get<Word>(Index(groups * 4));
    auto* transitions = arena.template get<double>(Index(groups) * source.transition_stride);
    auto* part_sizes = arena.template get<Word>(Index(groups + 1));
    auto* part_first = arena.template get<Word>(Index(groups + 1));
    execution.zero(part_sizes + groups, sizeof(Word));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto g = descriptions[i];
        const auto v = action_detail::record_view(source, g.original);
        for (unsigned w = 0; w < 6; ++w)
            records[i * 6 + w] = v.record[w];
        records[i * 6 + 2] = alias_slab[2 * i];
        records[i * 6 + 3] = alias_slab[2 * i + 1];
        infos[i * 4] = g.right_first;
        infos[i * 4 + 1] = 0;
        infos[i * 4 + 2] = 0;
        infos[i * 4 + 3] = 0;
        for (Index t = 0; t < source.transition_stride; ++t)
            transitions[i * source.transition_stride + t] =
                source.transitions[g.original * source.transition_stride + t];
        part_sizes[i] = g.type == 0 ? g.end - g.first : 1;
    });
    thrust::exclusive_scan(policy, part_sizes, part_sizes + groups + 1, part_first);
    const Word part_count = structure.entries;
    const auto* actual_parts = part_first + groups;
    auto* parts = arena.template get<Word>(Index(part_count) * action_detail::part_words);
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const auto g = descriptions[i];
        const auto v = action_detail::record_view(source, g.original);
        for (Word e = 0; e < part_sizes[i]; ++e) {
            const auto* p = input + selected[g.first + e] * action_detail::part_words;
            auto* dest = parts + (part_first[i] + e) * action_detail::part_words;
            for (Index w = 0; w < action_detail::part_words; ++w)
                dest[w] = p[w];
            dest[0] = Word(i);
            if (g.type == 0)
                for (Word side = 0; side < 2; ++side) {
                    const auto a = aliases[2 * i + side];
                    dest[side ? 3 : 1] =
                        a.mode == 1 ? gpu_home_physical_block(layouts[side], v.record[2 + side],
                                                              p[side ? 3 : 1])
                                          .member
                                    : 0;
                }
            else {
                dest[1] = 0;
                dest[3] = 0;
                dest[2] = g.count;
                if (g.type == 2) {
                    Word lo = 0, hi = local_mixes;
                    while (lo < hi) {
                        const Word m = lo + (hi - lo) / 2;
                        if (mixed[m] < p[5])
                            lo = m + 1;
                        else
                            hi = m;
                    }
                    dest[5] = old_mixes + lo;
                    dest[6] = g.member_begin;
                }
            }
        }
    });
    // Input-stage reuse depends on the projected slab and input super, not its reader sector.
    auto* group_order = arena.template get<Word>(Index(groups));
    thrust::sequence(policy, group_order, group_order + groups);
    const Word slabs = std::max(out.layout[0].slabs, out.layout[1].slabs),
               supers = Word(source.supers.count);
    if (slabs && supers > gpu_home_none / slabs / 2)
        throw std::overflow_error("home stage reuse ordering exceeds one word");
    auto* group_keys = arena.template get<Word>(Index(groups));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index i) {
        const Word rf = infos[i * 4];
        group_keys[i] = (rf * slabs + records[i * 6 + 2 + rf]) * supers + records[i * 6];
    });
    thrust::stable_sort_by_key(policy, group_keys, group_keys + groups, group_order);
    auto* gh = arena.template get<Word>(Index(groups + 1));
    auto* gi = arena.template get<Word>(Index(groups + 1));
    execution.zero(gh, sizeof(Word));
    each(execution, Index(groups),
         [=] VM_PLAN_FN(Index i) { gh[i + 1] = i == 0 || group_keys[i - 1] != group_keys[i]; });
    thrust::inclusive_scan(policy, gh, gh + groups + 1, gi);
    each(execution, Index(groups),
         [=] VM_PLAN_FN(Index i) { infos[group_order[i] * 4 + 3] = gi[i + 1] - 1; });
    const auto ordered_parts = gpu_home_call_detail::order(
        execution, Index(part_count),
        [=] VM_PLAN_FN(Index i) {
            if (Word(i) >= *actual_parts)
                return CallKey{{gpu_home_none}};
            const auto* p = parts + i * action_detail::part_words;
            const Word rf = infos[p[0] * 4];
            return CallKey{
                {p[0], p[4], p[5], p[7], p[rf ? 3 : 1], p[rf ? 1 : 3], p[6], 0, 0, 0, 0, 0}};
        },
        arena);
    const auto* part_order = ordered_parts.indices;
    auto* ph = arena.template get<Word>(Index(part_count + 1));
    auto* pi = arena.template get<Word>(Index(part_count + 1));
    execution.zero(ph, sizeof(Word));
    each(execution, Index(part_count), [=] VM_PLAN_FN(Index i) {
        if (Word(i) >= *actual_parts) {
            ph[i + 1] = 0;
            return;
        }
        const auto* p = parts + part_order[i] * action_detail::part_words;
        bool merge = false;
        if (i) {
            const auto* q = parts + part_order[i - 1] * action_detail::part_words;
            merge = !p[4] && !q[4] && p[0] == q[0] && p[5] == q[5] && p[7] == q[7] &&
                    p[6] == q[6] && p[1] == q[1] + q[2] && p[3] == q[3] + q[2];
        }
        ph[i + 1] = !merge;
    });
    thrust::inclusive_scan(policy, ph, ph + part_count + 1, pi);
    const Word merged_count = execution.read(pi + part_count);
    auto* merged = arena.template get<Word>(Index(merged_count) * action_detail::part_words);
    execution.zero(merged, Index(merged_count) * action_detail::part_words * Index(sizeof(Word)));
    each(execution, Index(part_count), [=] VM_PLAN_FN(Index i) {
        if (Word(i) >= *actual_parts)
            return;
        const auto* p = parts + part_order[i] * action_detail::part_words;
        auto* dest = merged + (pi[i + 1] - 1) * action_detail::part_words;
        if (ph[i + 1])
            for (Index w = 0; w < action_detail::part_words; ++w)
                if (w != 2)
                    dest[w] = p[w];
        atomic_add(dest + 2, p[2]);
    });
    out.action.records = records;
    out.action.run_info = infos;
    out.action.transitions = transitions;
    out.action.records_count = Index(groups);
    out.parts.parts = merged;
    out.parts.count = Index(merged_count);
    return out;
}

template <class Execution, class Arena>
gpu_home_native_detail::Structure
gpu_home_native_structure(const Execution& execution, const ActionPlan& source,
                          const ActionParts& scalar, GpuHomeLayoutView left,
                          GpuHomeLayoutView right, Word rank, Table reader_columns, Arena& arena) {
    const auto selection = gpu_home_native_selection(execution, source, scalar, left, right, rank,
                                                     reader_columns, arena);
    return gpu_home_native_spans(execution, source, scalar, left, right, rank, reader_columns,
                                 selection, arena);
}

template <class Execution, class Arena>
NativeActionView native_action(const Execution& execution, const ActionPlan& source,
                               const ActionParts& scalar, GpuHomeLayoutView left,
                               GpuHomeLayoutView right, Word rank, Table reader_columns,
                               Arena& arena) {
    const auto structure = gpu_home_native_structure(execution, source, scalar, left, right, rank,
                                                     reader_columns, arena);
    return gpu_home_native_resolve(execution, source, scalar, left, right, rank, reader_columns,
                                   structure, arena);
}

extern template gpu_home_native_detail::Selection
gpu_home_native_selection(const HostExecution&, const ActionPlan&, const ActionParts&,
                          GpuHomeLayoutView, GpuHomeLayoutView, Word, Table, HostArena&);
extern template gpu_home_native_detail::Structure
gpu_home_native_spans(const HostExecution&, const ActionPlan&, const ActionParts&,
                      GpuHomeLayoutView, GpuHomeLayoutView, Word, Table,
                      gpu_home_native_detail::Selection, HostArena&);
extern template gpu_home_native_detail::Structure
gpu_home_native_structure(const HostExecution&, const ActionPlan&, const ActionParts&,
                          GpuHomeLayoutView, GpuHomeLayoutView, Word, Table, HostArena&);
extern template NativeActionView gpu_home_native_resolve(const HostExecution&, const ActionPlan&,
                                                         const ActionParts&, GpuHomeLayoutView,
                                                         GpuHomeLayoutView, Word, Table,
                                                         gpu_home_native_detail::Structure,
                                                         HostArena&);

extern template NativeActionView native_action(const HostExecution&, const ActionPlan&,
                                               const ActionParts&, GpuHomeLayoutView,
                                               GpuHomeLayoutView, Word, Table, HostArena&);

#if defined(__CUDACC__)
// One CUDA instantiation keeps NVCC's extended-lambda copy callbacks in their defining unit.
extern template NativeActionView native_action(const DeviceExecution&, const ActionPlan&,
                                               const ActionParts&, GpuHomeLayoutView,
                                               GpuHomeLayoutView, Word, Table, gpu_run::Arena&);
#endif

} // namespace vibemaquis::plan

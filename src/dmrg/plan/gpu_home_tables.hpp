#pragma once

#include "dmrg/plan/gpu_home_map54.hpp"
#include "dmrg/plan/gpu_home_plan.hpp"

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <limits>
#include <type_traits>

namespace vibemaquis::plan {
inline constexpr Word gpu_home_none = ~Word{0};

VM_PLAN_FN inline bool gpu_home_pair_family(Word family) {
    return family == Word(OperatorFamily::creation_pair) ||
           family == Word(OperatorFamily::annihilation_pair) ||
           family == Word(OperatorFamily::neutral_pair) ||
           family == Word(OperatorFamily::pair_complement);
}
VM_PLAN_FN inline bool gpu_home_single_family(Word family) {
    return family == Word(OperatorFamily::creation) ||
           family == Word(OperatorFamily::annihilation) ||
           family == Word(OperatorFamily::four_body_single) ||
           family == Word(OperatorFamily::one_body_single);
}
VM_PLAN_FN inline Word gpu_home_pair_ordinal(Word p, Word q, Word orbitals) {
    if (!orbitals || p >= orbitals || q >= orbitals)
        return gpu_home_none;
    p = p < orbitals - 1 - p ? p : orbitals - 1 - p;
    q = q < orbitals - 1 - q ? q : orbitals - 1 - q;
    const Word m = p > q ? p : q, n = p < q ? p : q;
    if (m == n)
        return m;
    if (m && m - 1 > gpu_home_none / m)
        return gpu_home_none;
    const Word triangular = m * (m - 1) / 2;
    return n > gpu_home_none - triangular ? gpu_home_none : triangular + n;
}
VM_PLAN_FN inline Word gpu_home_index(Word family, Word p, Word q, Word orbitals, Word devices) {
    if (!devices || !orbitals || family > Word(OperatorFamily::rdm_string))
        return gpu_home_none;
    if (family == Word(OperatorFamily::normal_scalar) ||
        family == Word(OperatorFamily::scalar_complement))
        return 0;
    if (family == Word(OperatorFamily::rdm_string))
        return p % devices;
    if (p >= orbitals)
        return gpu_home_none;
    if (orbitals == 54 && devices == 4 &&
        (gpu_home_pair_family(family) || family == Word(OperatorFamily::one_body_single) ||
         family == Word(OperatorFamily::four_body_single))) {
        if (gpu_home_pair_family(family) && q >= orbitals)
            return gpu_home_none;
        const Word a = gpu_home_physical54_at(unsigned(p));
        const Word b = gpu_home_physical54_at(unsigned(q));
        return gpu_home_optimized54(unsigned(
            gpu_home_pair_family(family) ? 54 + (a < b ? a : b) * 54 + (a > b ? a : b) : a));
    }
    if (!gpu_home_pair_family(family))
        return devices - 1 - p % devices;
    const Word ordinal = gpu_home_pair_ordinal(p, q, orbitals);
    return ordinal == gpu_home_none ? gpu_home_none : ordinal % devices;
}

struct GpuHomeBlockView {
    Word owner = 0, cls = 0, block = 0, offset = 0, rows = 0, cols = 0, member_begin = 0,
         members = 0, member_stride = 0, column_stride = 0;
};
struct GpuHomeMemberSpan {
    MemberView prototype;
    Word offset = 0, stride = 0, projection = gpu_home_none, uniform_home = gpu_home_none;
};
struct GpuHomeBlockLocation;
struct GpuHomeLayoutView {
    const Word *elements = nullptr, *slab_begin = nullptr, *block_members = nullptr,
               *block_order = nullptr, *gpu_home_block_begin = nullptr;
    const MemberView* members = nullptr;
    const GpuHomeBlockView* blocks = nullptr;
    Word devices = 0, slabs = 0, member_count = 0, block_count = 0, block_member_count = 0;
    const GpuHomeMemberSpan* aliases = nullptr;
    const Word* alias_members = nullptr;
    Word alias_slabs = 0, alias_count = 0, alias_member_count = 0;
    const GpuHomeBlockLocation* locations = nullptr;
    // Native slabs describe spans of canonical matrices rather than expanded member copies.
    VM_PLAN_FN MemberView member(Word slab, Word row) const {
        if (aliases && slab >= alias_slabs) {
            const auto a = aliases[slab - alias_slabs];
            if (a.projection != gpu_home_none)
                return members[alias_members[a.projection + row]];
            auto v = a.prototype;
            v.offset = a.offset + row * a.stride;
            return v;
        }
        return members[slab_begin[slab] + row];
    }
};
struct GpuHomeBlockLocation {
    Word block = gpu_home_none, member = 0;
};
// Logical aliases replace only member/slab lookups; the physical block tables stay shared.
template <class Execution, class Arena>
GpuHomeLayoutView retain_gpu_home_aliases(const Execution& execution, GpuHomeLayoutView logical,
                                          GpuHomeLayoutView physical, GpuHomeLayoutView retained,
                                          Arena& arena) {
    if (logical.members == physical.members && logical.slab_begin == physical.slab_begin)
        return retained;
    auto* first = arena.template get<Word>(Index(logical.slabs + 1));
    execution.copy(first, logical.slab_begin, Index((logical.slabs + 1) * sizeof(Word)));
    if (logical.aliases) {
        auto* spans = arena.template get<GpuHomeMemberSpan>(Index(logical.alias_count));
        auto* projection = arena.template get<Word>(Index(logical.alias_member_count));
        execution.copy(spans, logical.aliases,
                       Index(logical.alias_count * sizeof(GpuHomeMemberSpan)));
        execution.copy(projection, logical.alias_members,
                       Index(logical.alias_member_count * sizeof(Word)));
        retained.aliases = spans;
        retained.alias_members = projection;
        retained.alias_slabs = logical.alias_slabs;
        retained.alias_count = logical.alias_count;
        retained.alias_member_count = logical.alias_member_count;
    } else {
        auto* members = arena.template get<MemberView>(Index(logical.member_count));
        execution.copy(members, logical.members, Index(logical.member_count * sizeof(MemberView)));
        retained.members = members;
    }
    retained.slab_begin = first;
    retained.slabs = logical.slabs;
    retained.member_count = logical.member_count;
    return retained;
}
// Retain only the resulting metadata after the planner's sort/scan scratch is released.
template <class Execution, class Arena>
GpuHomeLayoutView retain_gpu_home_layout(const Execution& execution, GpuHomeLayoutView source,
                                         Arena& arena) {
    const auto copy = [&]<class T>(const T* data, Word count) {
        auto* out = arena.template get<T>(Index(count));
        execution.copy(out, data, Index(count * sizeof(T)));
        return out;
    };
    auto result = source;
    result.elements = copy(source.elements, source.devices);
    result.slab_begin = copy(source.slab_begin, source.slabs + 1);
    result.members = copy(source.members, source.member_count);
    result.blocks = copy(source.blocks, source.block_count);
    result.block_members = copy(source.block_members, source.block_member_count);
    result.block_order = copy(source.block_order, source.block_count);
    result.gpu_home_block_begin = copy(source.gpu_home_block_begin, source.devices + 1);
    return result;
}
VM_PLAN_FN inline GpuHomeBlockLocation gpu_home_physical_block(GpuHomeLayoutView layout,
                                                               const MemberView& view) {
    if (!view.present || view.owner >= layout.devices)
        return {};
    Word lo = layout.gpu_home_block_begin[view.owner],
         hi = layout.gpu_home_block_begin[view.owner + 1];
    const Word first = lo;
    while (lo < hi) {
        const Word middle = lo + (hi - lo) / 2;
        if (layout.blocks[layout.block_order[middle]].offset <= view.offset)
            lo = middle + 1;
        else
            hi = middle;
    }
    if (lo == first)
        return {};
    const Word index = layout.block_order[lo - 1];
    const auto& block = layout.blocks[index];
    const Word delta = view.offset - block.offset;
    if (block.rows != view.rows || block.cols != view.cols ||
        block.column_stride != view.leading_dimension || !block.member_stride ||
        delta % block.member_stride || delta / block.member_stride >= block.members)
        return {};
    return {index, delta / block.member_stride};
}

// Original logical members can share the same physical lookup across many contractions.
VM_PLAN_FN inline GpuHomeBlockLocation gpu_home_physical_block(GpuHomeLayoutView layout, Word slab,
                                                               Word member) {
    if (layout.locations && (!layout.aliases || slab < layout.alias_slabs))
        return layout.locations[layout.slab_begin[slab] + member];
    return gpu_home_physical_block(layout, layout.member(slab, member));
}

// Metadata upload only; the execution's sort/scan builds the physical-block lookup.
template <class Execution, class Arena>
GpuHomeLayoutView copy_gpu_home_layout(const Execution& execution, const GpuHomeLayout& source,
                                       Arena& arena) {
    static_assert(std::is_trivially_copyable_v<MemberView>);
    GpuHomeLayoutView result;
    result.devices = Word(source.elements.size());
    result.slabs = source.slab_begin.empty() ? 0 : Word(source.slab_begin.size() - 1);
    result.member_count = Word(source.members.size());
    result.block_count = Word(source.blocks.size());
    std::vector<GpuHomeBlockView> blocks;
    std::vector<Word> members;
    for (const auto& block : source.blocks) {
        if (block.owner >= result.devices)
            throw std::invalid_argument("home block has an invalid device");
        blocks.push_back({block.owner, block.cls, block.block, block.offset, block.rows, block.cols,
                          Word(members.size()), Word(block.members.size()), block.member_stride,
                          block.column_stride});
        members.insert(members.end(), block.members.begin(), block.members.end());
    }
    result.block_member_count = Word(members.size());
    const auto copy = [&](const auto& values) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        auto* out = arena.template get<T>(Index(values.size()));
        execution.copy(out, values.data(), Index(values.size() * sizeof(T)));
        return out;
    };
    result.elements = copy(source.elements);
    result.slab_begin = copy(source.slab_begin);
    if (source.slab_begin.empty())
        execution.zero(const_cast<Word*>(result.slab_begin), sizeof(Word));
    result.members = copy(source.members);
    result.blocks = copy(blocks);
    result.block_members = copy(members);
    auto* order = arena.template get<Word>(Index(result.block_count));
    auto* first = arena.template get<Word>(Index(result.devices + 1));
    execution.zero(first, Index((result.devices + 1) * sizeof(Word)));
    thrust::sequence(execution.policy(), order, order + result.block_count);
    const auto* rows = result.blocks;
    thrust::sort(execution.policy(), order, order + result.block_count,
                 [=] VM_PLAN_FN(Word a, Word b) {
                     return rows[a].owner < rows[b].owner ||
                            (rows[a].owner == rows[b].owner && rows[a].offset < rows[b].offset);
                 });
    each(execution, Index(result.block_count),
         [=] VM_PLAN_FN(Index i) { atomic_add(first + rows[i].owner, Word{1}); });
    thrust::exclusive_scan(execution.policy(), first, first + result.devices + 1, first);
    result.block_order = order;
    result.gpu_home_block_begin = first;
    execution.sync(); // Temporary host upload buffers end here.
    return result;
}

struct GpuHomeMemberGroup {
    Word cls = 0, owner = 0, pairs = 0, self_adjoint = 0, first = 0, count = 0;
};
struct GpuHomeMemberPlan {
    const Word *owners = nullptr, *order = nullptr, *class_begin = nullptr;
    const GpuHomeMemberGroup* groups = nullptr;
    Word classes = 0, members = 0, group_count = 0;
};
namespace gpu_home_detail {
struct MemberKey {
    Word cls = 0, owner = 0, pairs = 0, self = 0;
};
VM_PLAN_FN inline bool group_less(MemberKey a, MemberKey b) {
    if (a.cls != b.cls)
        return a.cls < b.cls;
    if (a.owner != b.owner)
        return a.owner < b.owner;
    if (a.pairs != b.pairs)
        return a.pairs < b.pairs;
    return a.self < b.self;
}
VM_PLAN_FN inline MemberKey member_key(Word i, Table ids, const Word* first, Word classes,
                                       const Word* owners) {
    const auto* id = ids.rows + i * 5;
    const bool self =
        id[1] == id[2] && (id[0] == Word(OperatorFamily::neutral_pair) ||
                           (id[0] == Word(OperatorFamily::pair_complement) && id[4] == 0));
    return {Word(action_detail::owner(first, Index(classes), i)), owners[i],
            Word(gpu_home_pair_family(id[0])), Word(self)};
}
struct MemberLess {
    Table ids;
    const Word *first, *owners;
    Word classes, orbitals;
    VM_PLAN_FN bool operator()(Word a, Word b) const {
        const auto ka = member_key(a, ids, first, classes, owners),
                   kb = member_key(b, ids, first, classes, owners);
        if (group_less(ka, kb))
            return true;
        if (group_less(kb, ka))
            return false;
        if (!ka.pairs)
            return a < b;
        const auto *x = ids.rows + a * 5, *y = ids.rows + b * 5;
        const Word xo = gpu_home_pair_ordinal(x[1], x[2], orbitals),
                   yo = gpu_home_pair_ordinal(y[1], y[2], orbitals);
        if (xo != yo)
            return xo < yo;
        const Word xmin = x[1] < x[2] ? x[1] : x[2], ymin = y[1] < y[2] ? y[1] : y[2],
                   xmax = x[1] > x[2] ? x[1] : x[2], ymax = y[1] > y[2] ? y[1] : y[2];
        if (xmin != ymin)
            return xmin < ymin;
        if (xmax != ymax)
            return xmax < ymax;
        for (Word i = 0; i < 5; ++i)
            if (x[i] != y[i])
                return i < 3 ? x[i] < y[i] : Index(x[i]) < Index(y[i]);
        return false;
    }
};
} // namespace gpu_home_detail

// Member-only pass: the caller supplies class-member prefix offsets and five-word identities
// where this execution runs. It can run ahead independently of all sector dimensions.
template <class Execution, class Arena>
GpuHomeMemberPlan gpu_home_member_plan(const Execution& execution, Table identities,
                                       const Word* class_begin, Word classes, Word orbitals,
                                       Word devices, Arena& arena) {
    if (identities.width != 5 || identities.count < 0 || !orbitals || !devices || !class_begin ||
        (!classes && identities.count))
        throw std::invalid_argument("home member plan has inconsistent dimensions");
    const Word n = Word(identities.count);
    auto* owners = arena.template get<Word>(Index(n));
    auto* order = arena.template get<Word>(Index(n));
    each(execution, identities.count, [=] VM_PLAN_FN(Index i) {
        const auto* id = identities.rows + i * 5;
        owners[i] = gpu_home_index(id[0], id[1], id[2], orbitals, devices);
    });
    if (thrust::count(execution.policy(), owners, owners + n, gpu_home_none))
        throw std::invalid_argument("home member index exceeds active space or arithmetic range");
    if (execution.read(class_begin + classes) != n)
        throw std::invalid_argument("home member class extent differs");
    if (thrust::count_if(execution.policy(), thrust::counting_iterator<Word>(0),
                         thrust::counting_iterator<Word>(classes + 1), [=] VM_PLAN_FN(Word i) {
                             return class_begin[i] > n ||
                                    (i ? class_begin[i] < class_begin[i - 1] : class_begin[i] != 0);
                         }))
        throw std::invalid_argument("home member class offsets are not a valid prefix");
    thrust::sequence(execution.policy(), order, order + n);
    thrust::sort(execution.policy(), order, order + n,
                 gpu_home_detail::MemberLess{identities, class_begin, owners, classes, orbitals});
    auto* first = arena.template get<Word>(Index(n + 1));
    const auto end = thrust::copy_if(
        execution.policy(), thrust::counting_iterator<Word>(0), thrust::counting_iterator<Word>(n),
        first, [=] VM_PLAN_FN(Word i) {
            if (!i)
                return true;
            const auto a = gpu_home_detail::member_key(order[i - 1], identities, class_begin,
                                                       classes, owners),
                       b = gpu_home_detail::member_key(order[i], identities, class_begin, classes,
                                                       owners);
            return gpu_home_detail::group_less(a, b) || gpu_home_detail::group_less(b, a);
        });
    const Word groups = Word(end - first);
    execution.copy(first + groups, &n, sizeof(Word));
    auto* output = arena.template get<GpuHomeMemberGroup>(Index(groups));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index g) {
        const auto key =
            gpu_home_detail::member_key(order[first[g]], identities, class_begin, classes, owners);
        output[g] = {key.cls, key.owner, key.pairs, key.self, first[g], first[g + 1] - first[g]};
    });
    execution.sync(); // The sentinel upload reads the local scalar n.
    return {owners, order, class_begin, output, classes, n, groups};
}

namespace gpu_home_detail {
VM_PLAN_FN inline Word action_reader(const ActionPlan& action, GpuHomeLayoutView left,
                                     GpuHomeLayoutView right, Word record, const Word* run,
                                     Word m) {
    using namespace action_detail;
    const auto v = record_view(action, record);
    if (!v.valid())
        return gpu_home_none;
    const bool mixed = (run[3] & 3U) != 0;
    if (mixed) {
        const auto& stage = (v.right_first ? right : left)
                                .member(v.stage_slab(), stage_row(v.right_first, run) + m);
        if (stage.identity.family != OperatorFamily::normal_scalar)
            return stage.owner;
        const Word* block = action.mix_blocks + run[4] * mix_block_words;
        const Word* column = action.columns + (block[7] + run[5] + m) * column_words;
        Word common = gpu_home_none;
        for (Word raw = column[1]; raw <= column[2]; ++raw) {
            const Word next = (v.right_first ? left : right).member(block[1], block[4] + raw).owner;
            if (common != gpu_home_none && common != next)
                return 0;
            common = next;
        }
        return common == gpu_home_none ? 0 : common;
    }
    const auto& l = left.member(v.record[2], run[0] + m);
    const auto& r = right.member(v.record[3], run[2] + m);
    const bool lp = gpu_home_pair_family(Word(l.identity.family)),
               rp = gpu_home_pair_family(Word(r.identity.family));
    if (lp && rp && l.owner != r.owner)
        return gpu_home_none;
    if (lp)
        return l.owner;
    if (rp)
        return r.owner;
    if (l.identity.family == OperatorFamily::normal_scalar)
        return r.owner;
    if (r.identity.family == OperatorFamily::normal_scalar)
        return l.owner;
    return v.right_first ? r.owner : l.owner;
}
} // namespace gpu_home_detail

// Dimension-dependent run dispatch, using the release planner's common run/work attribution.
template <class Execution, class Arena>
ActionParts gpu_home_action_parts(const Execution& execution, const ActionPlan& action,
                                  GpuHomeLayoutView left, GpuHomeLayoutView right, Arena& arena) {
    using namespace action_detail;
    if (!left.devices || left.devices != right.devices || action.runs_count < 0)
        throw std::invalid_argument("home action dispatch has inconsistent dimensions");
    ActionParts result;
    const Index runs = action.runs_count;
    result.run_record = arena.template get<Word>(runs);
    auto* records = result.run_record;
    each(execution, action.records_count, [=] VM_PLAN_FN(Index i) {
        const auto* info = action.run_info + i * 4;
        for (Word q = info[1]; q < info[1] + info[2]; ++q)
            records[q] = Word(i);
    });
    auto* counts = arena.template get<Word>(runs + 1);
    auto* first = arena.template get<Word>(runs + 1);
    execution.zero(counts + runs, sizeof(Word));
    each(execution, runs, [=] VM_PLAN_FN(Index q) { counts[q] = action.runs[q * run_words + 1]; });
    thrust::exclusive_scan(execution.policy(), counts, counts + runs + 1, first);
    const Word entries = execution.read(first + runs);
    if (entries > Word(std::numeric_limits<Index>::max() / part_words))
        throw std::overflow_error("home action dispatch size overflow");
    auto* rows = arena.template get<Word>(Index(entries) * part_words);
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    each(execution, runs, [=] VM_PLAN_FN(Index q) {
        const Word* run = action.runs + q * run_words;
        for (Word m = 0; m < run[1]; ++m) {
            const Word owner =
                gpu_home_detail::action_reader(action, left, right, records[q], run, m);
            if (owner >= left.devices)
                atomic_max(error, Word{1});
            Word* p = rows + (first[q] + m) * part_words;
            p[0] = records[q];
            p[1] = run[0] + m;
            p[2] = 1;
            p[3] = (run[3] & 1U) ? run[2] : run[2] + m;
            p[4] = run[3];
            p[5] = run[4];
            p[6] = (run[3] & 3U) ? run[5] + m : run[5];
            p[7] = run[6];
            p[8] = owner;
        }
    });
    if (execution.read(error))
        throw std::invalid_argument("home plan direct pair product is not co-owned");
    result.parts = rows;
    result.count = Index(entries);
    return result;
}
extern template GpuHomeLayoutView copy_gpu_home_layout(const HostExecution&, const GpuHomeLayout&,
                                                       HostArena&);
extern template GpuHomeMemberPlan gpu_home_member_plan(const HostExecution&, Table, const Word*,
                                                       Word, Word, Word, HostArena&);
extern template ActionParts gpu_home_action_parts(const HostExecution&, const ActionPlan&,
                                                  GpuHomeLayoutView, GpuHomeLayoutView, HostArena&);
} // namespace vibemaquis::plan

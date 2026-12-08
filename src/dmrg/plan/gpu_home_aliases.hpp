#pragma once

#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"

namespace vibemaquis::plan {
struct GpuHomeAliasMember {
    Word cls = 0, member = 0;
    bool transposed = false;
    double scale = 1;
};

// Family adjoints are symbolic member metadata and can be serialized ahead of dimensions.
inline std::vector<Word> gpu_home_alias_key_words(const BatchedLayout& logical) {
    std::vector<Word> words;
    for (const auto& cls : logical.classes())
        for (const auto& id : cls.members) {
            const auto key = adjoint_key(id);
            const auto canonical = key.stored;
            words.insert(words.end(), {Word(canonical.family), canonical.first, canonical.second,
                                       Word(Index(canonical.two_rank)),
                                       Word(Index(canonical.external_particle_delta)),
                                       Word(key.transposed), as_word(key.scale)});
        }
    return words;
}
template <class Execution, class Arena>
Table copy_gpu_home_alias_keys(const Execution& execution, const BatchedLayout& logical,
                               Arena& arena) {
    const auto words = gpu_home_alias_key_words(logical);
    auto* data = arena.template get<Word>(Index(words.size()));
    execution.copy(data, words.data(), Index(words.size() * sizeof(Word)));
    execution.sync();
    return {data, Index(words.size() / 7), 7};
}
namespace gpu_home_alias_detail {
VM_PLAN_FN inline bool before(const Word* a, const Word* b) {
    for (unsigned i = 0; i < 5; ++i)
        if (a[i] != b[i])
            return i < 3 ? a[i] < b[i] : Index(a[i]) < Index(b[i]);
    return false;
}
VM_PLAN_FN inline Word find(Table ids, const Word* order, const Word* key) {
    Word lo = 0, hi = Word(ids.count);
    while (lo < hi) {
        const Word mid = lo + (hi - lo) / 2;
        if (before(ids.rows + order[mid] * 5, key))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < Word(ids.count) && !before(key, ids.rows + order[lo] * 5) ? order[lo]
                                                                          : gpu_home_none;
}
} // namespace gpu_home_alias_detail

// Exact stored identities take precedence: rectangular transition amplitudes retain
// their own values, even when a square boundary could instead use an adjoint view.
template <class Execution, class Arena>
const GpuHomeAliasMember* gpu_home_alias_members(const Execution& execution,
                                                 GpuHomeShapeView stored, GpuHomeShapeView logical,
                                                 Table keys, Arena& arena) {
    if (stored.identities.width != 5 || logical.identities.width != 5 || keys.width != 7 ||
        keys.count != logical.identities.count)
        throw std::invalid_argument("home aliases have inconsistent member metadata");
    const auto policy = execution.policy();
    auto* order = arena.template get<Word>(stored.identities.count);
    thrust::sequence(policy, order, order + stored.identities.count);
    thrust::sort(policy, order, order + stored.identities.count, [=] VM_PLAN_FN(Word a, Word b) {
        return gpu_home_alias_detail::before(stored.identities.rows + a * 5,
                                             stored.identities.rows + b * 5);
    });
    auto* aliases = arena.template get<GpuHomeAliasMember>(logical.identities.count);
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    each(execution, logical.identities.count, [=] VM_PLAN_FN(Index i) {
        if (keys.rows[i * 7 + 5] > 1 || !::isfinite(as_double(keys.rows[i * 7 + 6]))) {
            atomic_max(error, Word{1});
            return;
        }
        Word found =
            gpu_home_alias_detail::find(stored.identities, order, logical.identities.rows + i * 5);
        const bool transposed = found == gpu_home_none;
        if (transposed)
            found = gpu_home_alias_detail::find(stored.identities, order, keys.rows + i * 7);
        if (found == gpu_home_none) {
            atomic_max(error, Word{1});
            return;
        }
        const Word cls =
            Word(action_detail::owner(stored.class_begin, stored.classes.count, found));
        aliases[i] = {cls, found - stored.class_begin[cls], transposed,
                      transposed ? as_double(keys.rows[i * 7 + 6]) : 1.0};
    });
    if (execution.read(error))
        throw std::invalid_argument("home plan canonical operator or adjoint key is invalid");
    return aliases;
}

template <class Execution, class Arena>
GpuHomeLayoutView gpu_home_logical_layout(const Execution& execution, GpuHomeShapeView stored,
                                          GpuHomeShapeView logical, GpuHomeLayoutView physical,
                                          const GpuHomeAliasMember* aliases, bool right,
                                          Word orbitals, Arena& arena) {
    if (!physical.devices || stored.classes.width != 4 || logical.classes.width != 4 ||
        stored.blocks.width != 2 || logical.blocks.width != 2 || stored.slabs.width != 6 ||
        logical.slabs.width != 6)
        throw std::invalid_argument("home logical geometry has inconsistent shape metadata");
    const auto policy = execution.policy();
    const Word slabs = Word(logical.slabs.count), classes = Word(logical.classes.count);
    auto* sizes = arena.template get<Word>(Index(slabs + 1));
    auto* first = arena.template get<Word>(Index(slabs + 1));
    execution.zero(sizes + slabs, sizeof(Word));
    each(execution, Index(slabs),
         [=] VM_PLAN_FN(Index i) { sizes[i] = logical.slabs.rows[i * 6 + 4]; });
    thrust::exclusive_scan(policy, sizes, sizes + slabs + 1, first);
    const Word members = execution.read(first + slabs);
    auto* output = arena.template get<MemberView>(Index(members));
    auto* class_sizes = arena.template get<Word>(Index(classes + 1));
    auto* class_first = arena.template get<Word>(Index(classes + 1));
    execution.zero(class_sizes + classes, sizeof(Word));
    each(execution, Index(classes), [=] VM_PLAN_FN(Index i) {
        const auto* c = logical.classes.rows + i * 4;
        class_sizes[i] = c[2] * c[3];
    });
    thrust::exclusive_scan(policy, class_sizes, class_sizes + classes + 1, class_first);
    const Word matrices = members;
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    each(execution, Index(matrices), [=] VM_PLAN_FN(Index i) {
        const Word cls = Word(action_detail::owner(class_first, Index(classes), Word(i)));
        const auto* c = logical.classes.rows + cls * 4;
        const Word member = (Word(i) - class_first[cls]) % c[3],
                   block = (Word(i) - class_first[cls]) / c[3];
        const auto* b = logical.blocks.rows + (c[1] + block) * 2;
        const auto* slab = logical.slabs.rows + b[0] * 6;
        const Word ordinal = logical.class_begin[cls] + member;
        const auto* id = logical.identities.rows + ordinal * 5;
        const OperatorIdentity identity{OperatorFamily(id[0]), id[1], id[2], int(Index(id[3])),
                                        int(Index(id[4]))};
        const Word owner = gpu_home_index(id[0], id[1], id[2], orbitals, physical.devices);
        if (owner == gpu_home_none) {
            atomic_max(error, Word{1});
            return;
        }
        MemberView view{owner, 0, slab[2], slab[3], slab[2], false, 1, false, identity};
        const auto alias = aliases[ordinal];
        // Compact output bindings can explicitly omit a full-plan operator. Source alias
        // construction remains strict; only its caller can supply this absent sentinel.
        if (alias.cls == gpu_home_none) {
            output[first[b[0]] + b[1] + member] = view;
            return;
        }
        if (alias.cls >= Word(stored.classes.count) ||
            alias.member >= stored.classes.rows[alias.cls * 4 + 3]) {
            atomic_max(error, Word{1});
            return;
        }
        if (!slab[2] || !slab[3]) {
            output[first[b[0]] + b[1] + member] = view;
            return;
        }
        const auto* source_cls = stored.classes.rows + alias.cls * 4;
        for (Word j = 0; j < source_cls[2]; ++j) {
            const auto* sb = stored.blocks.rows + (source_cls[1] + j) * 2;
            const auto* shape = stored.slabs.rows + sb[0] * 6;
            if (shape[0] != slab[alias.transposed ? 1 : 0] ||
                shape[1] != slab[alias.transposed ? 0 : 1])
                continue;
            view = physical.member(sb[0], sb[1] + alias.member);
            if (view.rows != slab[alias.transposed ? 3 : 2] ||
                view.cols != slab[alias.transposed ? 2 : 3])
                atomic_max(error, Word{1});
            view.identity = identity;
            view.transposed = alias.transposed;
            view.scale = alias.scale;
            if (alias.transposed)
                view.scale *= reduced_adjoint_factor(int(Index(c[0])), int(shape[0] & 65535U),
                                                     int(shape[1] & 65535U), right);
            break;
        }
        output[first[b[0]] + b[1] + member] = view;
    });
    if (execution.read(error))
        throw std::invalid_argument("home plan adjoint block shape or identity differs");
    physical.slab_begin = first;
    physical.members = output;
    physical.slabs = slabs;
    physical.member_count = members;
    return physical;
}
template <class Execution, class Arena>
GpuHomeStoragePlan gpu_home_layout(const Execution& execution, const BatchedLayout& stored,
                                   const BatchedLayout& logical, bool right, Word orbitals,
                                   Word devices, std::span<const Word> prepared, Arena& arena) {
    const auto source = copy_gpu_home_shape(execution, stored, arena);
    const auto members =
        gpu_home_prepared_members(execution, source, prepared, orbitals, devices, arena);
    auto result = gpu_home_storage_plan(execution, source, members, devices, arena);
    result.canonical = result.layout;
    if (&stored != &logical) {
        const auto target = copy_gpu_home_shape(execution, logical, arena);
        const auto aliases = gpu_home_alias_members(
            execution, source, target, copy_gpu_home_alias_keys(execution, logical, arena), arena);
        result.layout = gpu_home_logical_layout(execution, source, target, result.layout, aliases,
                                                right, orbitals, arena);
    }
    return result;
}
extern template GpuHomeStoragePlan gpu_home_layout(const HostExecution&, const BatchedLayout&,
                                                   const BatchedLayout&, bool, Word, Word,
                                                   std::span<const Word>, HostArena&);
extern template Table copy_gpu_home_alias_keys(const HostExecution&, const BatchedLayout&,
                                               HostArena&);
extern template const GpuHomeAliasMember*
gpu_home_alias_members(const HostExecution&, GpuHomeShapeView, GpuHomeShapeView, Table, HostArena&);
extern template GpuHomeLayoutView gpu_home_logical_layout(const HostExecution&, GpuHomeShapeView,
                                                          GpuHomeShapeView, GpuHomeLayoutView,
                                                          const GpuHomeAliasMember*, bool, Word,
                                                          HostArena&);
} // namespace vibemaquis::plan

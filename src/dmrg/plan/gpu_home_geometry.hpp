#pragma once

#include "dmrg/plan/gpu_home_tables.hpp"

#include <thrust/binary_search.h>

namespace vibemaquis::plan {
// Same class/block/slab/identity format as action words8..13,21..22.
struct GpuHomeShapeView {
    Table classes, blocks, slabs, identities;
    const Word* class_begin = nullptr;
};
struct GpuHomeStoragePlan {
    GpuHomeLayoutView layout;
    const GpuHomeCopy* copies = nullptr;
    Word copy_count = 0;
    GpuHomeLayoutView canonical{};
};

// Serialization of boundary metadata, not an ownership or placement calculation.
template <class Execution, class Arena>
GpuHomeShapeView copy_gpu_home_shape(const Execution& execution, const BatchedLayout& shape,
                                     Arena& arena) {
    const auto words = batched_layout_words(shape);
    const auto copy = [&](const std::vector<Word>& values) {
        auto* p = arena.template get<Word>(Index(values.size()));
        execution.copy(p, values.data(), Index(values.size() * sizeof(Word)));
        return p;
    };
    GpuHomeShapeView result{{copy(words.classes), Index(words.classes.size() / 4), 4},
                            {copy(words.blocks), Index(words.blocks.size() / 2), 2},
                            {copy(words.slabs), Index(words.slabs.size() / 6), 6},
                            {copy(words.identities), Index(words.identities.size() / 5), 5},
                            copy(words.class_begin)};
    execution.sync();
    return result;
}

// Sector dimensions enter here. Member groups contain only identities and fixed homes and can
// be prepared ahead; all geometry, per-home offsets and copy/view tables follow this execution.
template <class Execution, class Arena>
GpuHomeStoragePlan gpu_home_storage_plan(const Execution& execution, GpuHomeShapeView shape,
                                         GpuHomeMemberPlan members, Word devices, Arena& arena) {
    if (!devices || shape.classes.width != 4 || shape.blocks.width != 2 || shape.slabs.width != 6 ||
        shape.identities.width != 5 || shape.classes.count != Index(members.classes) ||
        shape.identities.count != Index(members.members))
        throw std::invalid_argument("home geometry has inconsistent shape/member dimensions");
    const Word groups = members.group_count;
    auto* block_counts = arena.template get<Word>(Index(groups + 1));
    auto* block_first = arena.template get<Word>(Index(groups + 1));
    auto* matrix_counts = arena.template get<Word>(Index(groups + 1));
    auto* matrix_first = arena.template get<Word>(Index(groups + 1));
    auto* error = arena.template get<Word>(1);
    execution.zero(error, sizeof(Word));
    execution.zero(block_counts + groups, sizeof(Word));
    execution.zero(matrix_counts + groups, sizeof(Word));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index g) {
        const auto group = members.groups[g];
        const Word count = shape.classes.rows[group.cls * 4 + 2];
        block_counts[g] = count;
        matrix_counts[g] = count * group.count;
        if (group.owner >= devices)
            atomic_max(error, Word{1});
    });
    thrust::exclusive_scan(execution.policy(), block_counts, block_counts + groups + 1,
                           block_first);
    thrust::exclusive_scan(execution.policy(), matrix_counts, matrix_counts + groups + 1,
                           matrix_first);
    const Word blocks = execution.read(block_first + groups),
               matrices = execution.read(matrix_first + groups);
    if (execution.read(error))
        throw std::invalid_argument("home geometry member group has an invalid device");
    auto* output = arena.template get<GpuHomeBlockView>(Index(blocks));
    auto* order = arena.template get<Word>(Index(blocks));
    auto* keys = arena.template get<Word>(Index(blocks));
    auto* sizes = arena.template get<Word>(Index(blocks));
    auto* offsets = arena.template get<Word>(Index(blocks));
    auto* elements = arena.template get<Word>(Index(devices));
    auto* gpu_home_first = arena.template get<Word>(Index(devices + 1));
    execution.zero(elements, Index(devices * sizeof(Word)));
    each(execution, Index(blocks), [=] VM_PLAN_FN(Index i) {
        const Word g = Word(action_detail::owner(block_first, Index(groups), Word(i)));
        const auto group = members.groups[g];
        const Word b = Word(i) - block_first[g], sb = shape.classes.rows[group.cls * 4 + 1] + b;
        const auto* slab = shape.slabs.rows + shape.blocks.rows[sb * 2] * 6;
        const bool overflow = slab[2] && slab[3] > gpu_home_none / slab[2];
        const Word area = overflow ? 0 : slab[2] * slab[3];
        if (overflow || (area && group.count > gpu_home_none / area))
            atomic_max(error, Word{1});
        output[i] = {group.owner,
                     group.cls,
                     b,
                     0,
                     slab[2],
                     slab[3],
                     matrix_first[g] + b * group.count,
                     group.count,
                     group.pairs ? slab[2] : area,
                     group.pairs ? slab[2] * group.count : slab[2]};
    });
    if (execution.read(error))
        throw std::overflow_error("home geometry matrix extent overflow");
    thrust::sequence(execution.policy(), order, order + blocks);
    thrust::sort(execution.policy(), order, order + blocks, [=] VM_PLAN_FN(Word a, Word b) {
        return output[a].owner < output[b].owner || (output[a].owner == output[b].owner && a < b);
    });
    each(execution, Index(blocks), [=] VM_PLAN_FN(Index i) {
        const auto block = output[order[i]];
        keys[i] = block.owner;
        sizes[i] = block.rows * block.cols * block.members;
    });
    thrust::exclusive_scan_by_key(execution.policy(), keys, keys + blocks, sizes, offsets);
    each(execution, Index(blocks), [=] VM_PLAN_FN(Index i) {
        auto& block = output[order[i]];
        block.offset = offsets[i];
        if (sizes[i] > gpu_home_none - offsets[i])
            atomic_max(error, Word{1});
        if (i + 1 == Index(blocks) || keys[i + 1] != keys[i])
            elements[block.owner] = offsets[i] + sizes[i];
    });
    if (execution.read(error))
        throw std::overflow_error("home geometry total extent overflow");
    thrust::lower_bound(execution.policy(), keys, keys + blocks, thrust::counting_iterator<Word>(0),
                        thrust::counting_iterator<Word>(devices + 1), gpu_home_first);
    const Word slabs = Word(shape.slabs.count);
    auto* slab_counts = arena.template get<Word>(Index(slabs + 1));
    auto* slab_first = arena.template get<Word>(Index(slabs + 1));
    execution.zero(slab_counts + slabs, sizeof(Word));
    each(execution, Index(slabs),
         [=] VM_PLAN_FN(Index s) { slab_counts[s] = shape.slabs.rows[s * 6 + 4]; });
    thrust::exclusive_scan(execution.policy(), slab_counts, slab_counts + slabs + 1, slab_first);
    if (execution.read(slab_first + slabs) != matrices)
        throw std::invalid_argument("home geometry slab/class member extents differ");
    auto* views = arena.template get<MemberView>(Index(matrices));
    auto* copies = arena.template get<GpuHomeCopy>(Index(matrices));
    auto* local_members = arena.template get<Word>(Index(matrices));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index g) {
        const auto group = members.groups[g];
        for (Word b = block_first[g]; b < block_first[g + 1]; ++b) {
            const auto block = output[b];
            const Word source_block = shape.classes.rows[group.cls * 4 + 1] + block.block;
            const auto* source = shape.blocks.rows + source_block * 2;
            const auto* slab = shape.slabs.rows + source[0] * 6;
            for (Word m = 0; m < group.count; ++m) {
                const Word id = members.order[group.first + m],
                           member = id - members.class_begin[group.cls],
                           at = block.member_begin + m,
                           destination = block.offset + m * block.member_stride;
                const auto* label = shape.identities.rows + id * 5;
                MemberView view;
                view.owner = group.owner;
                view.offset = destination;
                view.rows = block.rows;
                view.cols = block.cols;
                view.leading_dimension = block.column_stride;
                view.present = true;
                view.identity.family = OperatorFamily(label[0]);
                view.identity.first = label[1];
                view.identity.second = label[2];
                view.identity.two_rank = int(Index(label[3]));
                view.identity.external_particle_delta = int(Index(label[4]));
                views[slab_first[source[0]] + source[1] + member] = view;
                local_members[at] = member;
                copies[at] = {group.owner,        slab[5] + slab[2] * (source[1] + member),
                              destination,        block.rows,
                              block.cols,         slab[2] * slab[4],
                              block.column_stride};
            }
        }
    });
    return {{elements, slab_first, local_members, order, gpu_home_first, views, output, devices,
             slabs, matrices, blocks, matrices},
            copies,
            matrices};
}

// Only metadata crosses back for host/file tickets and telemetry; no placement is recalculated.
template <class Execution>
GpuHomeLayout read_gpu_home_layout(const Execution& execution, GpuHomeStoragePlan plan) {
    const auto view = plan.layout;
    GpuHomeLayout result;
    result.elements = execution.read(view.elements, Index(view.devices));
    result.slab_begin = execution.read(view.slab_begin, Index(view.slabs + 1));
    result.members = execution.read(view.members, Index(view.member_count));
    result.copies = execution.read(plan.copies, Index(plan.copy_count));
    const auto blocks = execution.read(view.blocks, Index(view.block_count));
    const auto members = execution.read(view.block_members, Index(view.block_member_count));
    for (const auto& b : blocks)
        result.blocks.push_back({b.owner,
                                 b.cls,
                                 b.block,
                                 b.offset,
                                 b.rows,
                                 b.cols,
                                 {members.begin() + Index(b.member_begin),
                                  members.begin() + Index(b.member_begin + b.members)},
                                 b.member_stride,
                                 b.column_stride});
    return result;
}
extern template GpuHomeShapeView copy_gpu_home_shape(const HostExecution&, const BatchedLayout&,
                                                     HostArena&);
extern template GpuHomeStoragePlan gpu_home_storage_plan(const HostExecution&, GpuHomeShapeView,
                                                         GpuHomeMemberPlan, Word, HostArena&);
} // namespace vibemaquis::plan

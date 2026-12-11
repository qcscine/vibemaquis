#pragma once

#include "dmrg/plan/gpu_home_aliases.hpp"
#include "dmrg/plan/gpu_home_step.hpp"

namespace vibemaquis::plan {

// Serialized table binding only: no dimension-dependent planner runs for plain linear sums.
template <class Execution, class Arena>
StepPlan gpu_home_step_metadata(const Execution& execution, std::span<const Word> words,
                                Arena& arena) {
    auto result = decode_step_sections(execution, words, arena);
    execution.sync();
    return result;
}

struct GpuHomeStepDestinationSnapshot {
    BatchedLayout kept;
    std::vector<Word> classes, blocks, slabs;
};

// Decode already planned shapes; the Host implementation is the same metadata snapshot.
template <class Execution>
GpuHomeStepDestinationSnapshot gpu_home_step_destination_snapshot(const Execution& execution,
                                                                  const StepPlan& source) {
    auto p = source;
    const auto classes =
        execution.read(source.destination.classes, source.destination.class_count * 3);
    const auto blocks =
        execution.read(source.destination.blocks, source.destination.block_count * 2);
    const auto slabs = execution.read(source.destination.slabs, source.destination.slab_count * 6);
    const auto finals = execution.read(source.in.finals.rows, source.in.finals.count * 4);
    const auto ids =
        execution.read(source.final_identities.rows, source.final_identities.count * 5);
    const auto quantum = execution.read(source.full_quantum.rows, source.full_quantum.count * 3);
    const auto kept = execution.read(source.in.dest_classes.rows, source.in.dest_classes.count * 2);
    p.destination.classes = const_cast<Word*>(classes.data());
    p.destination.blocks = const_cast<Word*>(blocks.data());
    p.destination.slabs = const_cast<Word*>(slabs.data());
    p.in.finals.rows = finals.data();
    p.final_identities.rows = ids.data();
    p.full_quantum.rows = quantum.data();
    p.in.dest_classes.rows = kept.data();
    GpuHomeStepDestinationSnapshot result;
    result.kept = gpu_home_step_destination(p);
    const auto& full = source.in.trimmed ? source.full : source.destination;
    result.classes = execution.read(full.classes, full.class_count * 3);
    result.blocks = execution.read(full.blocks, full.block_count * 2);
    result.slabs = execution.read(full.slabs, full.slab_count * 6);
    return result;
}

// Compact switch outputs deliberately omit PQ; all included operators use the strict resolver.
template <class Execution, class Arena>
GpuHomeLayoutView gpu_home_step_logical_layout(const Execution& execution, GpuHomeShapeView stored,
                                               GpuHomeShapeView logical, GpuHomeLayoutView physical,
                                               Table keys, bool right, Word orbitals,
                                               bool omit_pairs, Arena& arena) {
    auto* included = arena.template get<Word>(logical.identities.count);
    const auto ids = logical.identities;
    const Word count =
        Word(thrust::copy_if(execution.policy(), thrust::counting_iterator<Word>(0),
                             thrust::counting_iterator<Word>(Word(ids.count)), included,
                             [=] VM_PLAN_FN(Word i) {
                                 return !omit_pairs || !gpu_home_pair_family(ids.rows[i * 5]);
                             }) -
             included);
    auto* selected_ids = arena.template get<Word>(Index(count * 5));
    auto* selected_keys = arena.template get<Word>(Index(count * 7));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        for (Word k = 0; k < 5; ++k)
            selected_ids[i * 5 + k] = ids.rows[included[i] * 5 + k];
        for (Word k = 0; k < 7; ++k)
            selected_keys[i * 7 + k] = keys.rows[included[i] * 7 + k];
    });
    auto selected = logical;
    selected.identities = {selected_ids, Index(count), 5};
    const auto* aliases = gpu_home_alias_members(execution, stored, selected,
                                                 {selected_keys, Index(count), 7}, arena);
    auto* expanded = arena.template get<GpuHomeAliasMember>(logical.identities.count);
    each(execution, logical.identities.count,
         [=] VM_PLAN_FN(Index i) { expanded[i] = {gpu_home_none, 0, false, 1.}; });
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) { expanded[included[i]] = aliases[i]; });
    return gpu_home_logical_layout(execution, stored, logical, physical, expanded, right, orbitals,
                                   arena);
}
} // namespace vibemaquis::plan

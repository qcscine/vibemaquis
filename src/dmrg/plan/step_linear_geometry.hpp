#pragma once
#include "dmrg/plan/step_reuse.hpp"
namespace vibemaquis::plan {
// Plain completed-operator sums share the numerical emitter with renormalisation packets.
template <class Execution, class Arena>
StepGeometry step_linear_geometry(const Execution& execution, const StepPlan& metadata,
                                  GpuHomeShapeView source_shape, GpuHomeShapeView destination_shape,
                                  GpuHomeLayoutView source, GpuHomeLayoutView destination,
                                  bool crossover, Word orbitals, Word rank, Word cap,
                                  StepCompleteOutputs& shared_outputs, Arena& arena) {
    StepLinearGeometry data;
    data.kind = crossover ? 1 : 2;
    data.source_count = Word(metadata.crossover_bare.count);
    data.source_shape = source_shape;
    data.destination_shape = destination_shape;
    data.input = metadata.in;
    if (crossover) {
        data.conversion = gpu_home_step_conversion_members(
            execution, metadata.final_identities, metadata.crossover_bare, metadata.crossover_terms,
            orbitals, source.devices, arena);

        auto* order = arena.template get<Word>(source_shape.identities.count);
        thrust::sequence(execution.policy(), order, order + source_shape.identities.count);
        thrust::sort(execution.policy(), order, order + source_shape.identities.count,
                     [=] VM_PLAN_FN(Word a, Word b) {
                         return gpu_home_alias_detail::before(source_shape.identities.rows + a * 5,
                                                              source_shape.identities.rows + b * 5);
                     });
        auto* classes = arena.template get<Word>(metadata.crossover_bare.count);
        auto* members = arena.template get<Word>(metadata.crossover_bare.count);
        const auto bare = metadata.crossover_bare;
        each(execution, bare.count, [=] VM_PLAN_FN(Index b) {
            const Word member =
                gpu_home_alias_detail::find(source_shape.identities, order, bare.rows + b * 6);
            if (member == gpu_home_none) {
                classes[b] = gpu_home_none;
                members[b] = 0;
                return;
            }
            const Word cls = Word(
                action_detail::owner(source_shape.class_begin, source_shape.classes.count, member));
            classes[b] = cls;
            members[b] = member - source_shape.class_begin[cls];
        });
        if (thrust::count_if(execution.policy(), data.conversion.terms,
                             data.conversion.terms + data.conversion.term_count,
                             [=] VM_PLAN_FN(GpuHomeStepConversionTerm term) {
                                 return classes[term.source] == gpu_home_none;
                             }))
            throw std::invalid_argument("home step converted AB identity is absent");
        data.source_class = classes;
        data.source_member = members;

    } else
        data.completion = gpu_home_step_completion_members(
            execution, metadata.in, metadata.final_identities, orbitals, source.devices, arena);
    auto* member_base =
        arena.template get<Word>(source_shape.classes.count * source_shape.slabs.count);
    thrust::fill(execution.policy(), member_base,
                 member_base + source_shape.classes.count * source_shape.slabs.count,
                 gpu_home_none);
    each(execution, source_shape.classes.count, [=] VM_PLAN_FN(Index c) {
        const auto* cls = source_shape.classes.rows + c * 4;
        for (Word b = cls[1]; b < cls[1] + cls[2]; ++b) {
            const auto* block = source_shape.blocks.rows + b * 2;
            member_base[c * source_shape.slabs.count + block[0]] = block[1];
        }
    });
    data.source_member_base = member_base;
    const auto final_identities = metadata.final_identities;
    const Word coefficient_rows =
        crossover ? data.conversion.target_count : data.completion.combinations.row_count;
    auto* target_order = arena.template get<Word>(destination_shape.identities.count);
    thrust::sequence(execution.policy(), target_order,
                     target_order + destination_shape.identities.count);
    thrust::sort(execution.policy(), target_order,
                 target_order + destination_shape.identities.count, [=] VM_PLAN_FN(Word a, Word b) {
                     return gpu_home_alias_detail::before(destination_shape.identities.rows + a * 5,
                                                          destination_shape.identities.rows +
                                                              b * 5);
                 });
    auto* coefficients = arena.template get<Word>(destination_shape.identities.count);
    thrust::fill(execution.policy(), coefficients,
                 coefficients + destination_shape.identities.count, gpu_home_none);
    each(execution, Index(coefficient_rows), [=] VM_PLAN_FN(Index c) {
        Word position = gpu_home_none;
        if (crossover) {
            const Word final = data.conversion.terms[data.conversion.first[c]].target;
            position = gpu_home_alias_detail::find(destination_shape.identities, target_order,
                                                   final_identities.rows + final * 5);
        } else {
            const auto row = data.completion.combinations.rows[c];
            const Word cls = data.input.phase_c.rows[row.item * 8];
            position = destination_shape.class_begin[cls] + data.completion.targets[c];
        }
        if (position != gpu_home_none)
            coefficients[position] = Word(c);
    });

    auto* source_slabs = arena.template get<Word>(destination_shape.slabs.count);
    each(execution, destination_shape.slabs.count, [=] VM_PLAN_FN(Index q) {
        const auto* target = destination_shape.slabs.rows + q * 6;
        Word found = gpu_home_none;
        for (Word source = 0; source < Word(source_shape.slabs.count); ++source) {
            const auto* input = source_shape.slabs.rows + source * 6;
            if (input[0] == target[0] && input[1] == target[1] && input[2] == target[2] &&
                input[3] == target[3]) {
                found = source;
                break;
            }
        }
        source_slabs[q] = found;
    });

    const Word classes = Word(destination_shape.classes.count);
    auto* matrix_first = arena.template get<Word>(Index(classes + 1));
    execution.zero(matrix_first + classes, sizeof(Word));
    each(execution, Index(classes), [=] VM_PLAN_FN(Index c) {
        const auto* cls = destination_shape.classes.rows + c * 4;
        matrix_first[c] = cls[2] * cls[3];
    });
    thrust::exclusive_scan(execution.policy(), matrix_first, matrix_first + classes + 1,
                           matrix_first);
    const Word matrices = execution.read(matrix_first + classes);
    auto* candidates = arena.template get<StepGeometryColumn>(Index(matrices));
    auto* valid = arena.template get<unsigned char>(Index(matrices));
    each(execution, Index(matrices), [=] VM_PLAN_FN(Index i) {
        const Word cls = Word(action_detail::owner(matrix_first, Index(classes), Word(i)));
        const auto* shape = destination_shape.classes.rows + cls * 4;
        const Word m = (Word(i) - matrix_first[cls]) % shape[3];
        const Word b = (Word(i) - matrix_first[cls]) / shape[3];
        const auto* block = destination_shape.blocks.rows + (shape[1] + b) * 2;
        const auto& target = destination.member(block[0], block[1] + m);
        const Word row = coefficients[destination_shape.class_begin[cls] + m];
        valid[i] = row != gpu_home_none && target.present && !target.transposed &&
                   source_slabs[block[0]] != gpu_home_none;
        candidates[i] = {
            block[0] * destination.devices + target.owner,  row, 0, gpu_home_none, target,
            destination.slab_begin[block[0]] + block[1] + m};
    });
    auto* columns = arena.template get<StepGeometryColumn>(Index(matrices));
    const Word shared_count =
        Word(thrust::copy_if(execution.policy(), candidates, candidates + matrices, valid, columns,
                             [] VM_PLAN_FN(unsigned char v) { return v != 0; }) -
             columns);

    auto* wire_groups = arena.template get<StepGeometryGroup>(Index(shared_count));
    auto* wire_columns = arena.template get<StepGeometryColumn>(Index(shared_count));
    each(execution, Index(shared_count), [=] VM_PLAN_FN(Index c) {
        const Word q = columns[c].group / destination.devices;
        const auto* input = source_shape.slabs.rows + source_slabs[q] * 6;
        const auto* target = destination_shape.slabs.rows + q * 6;
        StepGeometryGroup group;
        group.first = Word(c);
        group.count = 1;
        group.source_slab = source_slabs[q];
        group.reader = columns[c].target.owner;
        group.pairs = 2;
        group.family = Word(columns[c].target.identity.family);
        group.input_rows = input[2];
        group.input_cols = input[3];
        group.rows = target[2];
        group.cols = target[3];
        group.operation = 1;
        wire_groups[c] = group;
        wire_columns[c] = columns[c];
        wire_columns[c].group = Word(c);
    });
    StepGeometry wire;
    wire.source = source;
    wire.destination = destination;
    wire.groups = wire_groups;
    wire.columns = wire_columns;
    wire.group_count = wire.column_count = shared_count;
    wire.linear = data;
    shared_outputs = step_complete_outputs(execution, wire, cap, arena);
    auto* selected = arena.template get<Word>(Index(shared_count));
    const Word count = Word(thrust::copy_if(execution.policy(), thrust::counting_iterator<Word>(0),
                                            thrust::counting_iterator<Word>(shared_count), selected,
                                            [=] VM_PLAN_FN(Word c) {
                                                step_reuse_detail::RankColumn visitor{rank};
                                                step_reuse_detail::visit_column(wire, c, visitor);
                                                return visitor.found;
                                            }) -
                            selected);
    auto* local = arena.template get<StepGeometryColumn>(Index(count));
    auto* output_index = arena.template get<Word>(Index(destination.member_count));
    const auto outputs = shared_outputs;
    each(execution, Index(count), [=] VM_PLAN_FN(Index c) {
        local[c] = columns[selected[c]];
        output_index[local[c].target_index] = outputs.columns[selected[c]];
    });
    columns = local;
    auto* local_wire_columns = arena.template get<StepGeometryColumn>(Index(count));
    each(execution, Index(count),
         [=] VM_PLAN_FN(Index c) { local_wire_columns[c] = wire_columns[selected[c]]; });
    wire.columns = local_wire_columns;
    wire.column_count = count;
    const auto spans = step_local_source_spans(execution, wire, rank, arena);

    thrust::sort(execution.policy(), columns, columns + count,
                 [] VM_PLAN_FN(const StepGeometryColumn& a, const StepGeometryColumn& b) {
                     return a.group != b.group ? a.group < b.group
                                               : a.target.offset < b.target.offset;
                 });
    auto* first = arena.template get<Word>(Index(count + 1));
    const Word groups =
        Word(thrust::copy_if(execution.policy(), thrust::counting_iterator<Word>(0),
                             thrust::counting_iterator<Word>(count), first,
                             [=] VM_PLAN_FN(Word i) {
                                 return !i || columns[i - 1].group != columns[i].group;
                             }) -
             first);
    execution.copy(first + groups, &count, sizeof(Word));
    auto* output = arena.template get<StepGeometryGroup>(Index(groups));
    each(execution, Index(groups), [=] VM_PLAN_FN(Index g) {
        const Word key = columns[first[g]].group, q = key / destination.devices;
        const auto* input = source_shape.slabs.rows + source_slabs[q] * 6;
        const auto* target = destination_shape.slabs.rows + q * 6;
        StepGeometryGroup group;
        group.first = first[g];
        group.count = first[g + 1] - first[g];
        group.source_slab = source_slabs[q];
        group.reader = key % destination.devices;
        group.pairs = 2;
        group.family = Word(columns[first[g]].target.identity.family);
        group.input_rows = input[2];
        group.input_cols = input[3];
        group.rows = target[2];
        group.cols = target[3];
        group.operation = 1;
        output[g] = group;
        for (Word c = first[g]; c < first[g + 1]; ++c)
            columns[c].group = Word(g);
    });
    execution.sync();

    StepGeometry result;
    result.source = source;
    result.destination = destination;
    result.groups = output;
    result.columns = columns;
    result.span_begin = spans.first;
    result.spans = spans.rows;
    result.source_locations = spans.locations;
    result.group_count = groups;
    result.column_count = count;
    result.span_count = spans.count;
    result.linear = data;
    auto* output_columns = arena.template get<Word>(Index(count));
    each(execution, Index(count),
         [=] VM_PLAN_FN(Index c) { output_columns[c] = output_index[columns[c].target_index]; });
    shared_outputs.columns = output_columns;
    return result;
}
} // namespace vibemaquis::plan

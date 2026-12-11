#pragma once

#include "dmrg/plan/gpu_home_tables.hpp"
#include "dmrg/plan/memory.hpp"
#include "dmrg/plan/step_plan.hpp"

#include <thrust/iterator/constant_iterator.h>
#include <thrust/unique.h>

namespace vibemaquis::plan {

struct GpuHomeStepMixTerm {
    Word member = 0, owner = 0, pairs = 0;
    double coefficient = 0;
    bool operator==(const GpuHomeStepMixTerm&) const = default;
};
struct GpuHomeStepMixRow {
    Word item = 0, member = 0, first = 0, count = 0;
    bool operator==(const GpuHomeStepMixRow&) const = default;
};
struct GpuHomeStepMembers {
    const Word *class_begin = nullptr, *mix_begin = nullptr;
    const GpuHomeStepMixRow* rows = nullptr;
    const GpuHomeStepMixTerm* terms = nullptr;
    Word row_count = 0, term_count = 0;
};
struct GpuHomeStepConversionTerm {
    Word target = 0, source = 0, reader = 0, owner = 0;
    double coefficient = 0;
    bool operator==(const GpuHomeStepConversionTerm&) const = default;
};
struct GpuHomeStepConversionMembers {
    const GpuHomeStepConversionTerm* terms = nullptr;
    const Word* first = nullptr;
    Word term_count = 0, target_count = 0;
};
struct GpuHomeStepCompletionMembers {
    GpuHomeStepMembers combinations;
    const Word* targets = nullptr;
};
namespace gpu_home_step_detail {
VM_PLAN_FN inline GpuHomeStepMixTerm mix_term(const step_detail::StepInputs& in, Word item,
                                              Word member, Word j, const Word* class_begin,
                                              Table identities, Word orbitals, Word owners) {
    const auto* a = in.phase_a.rows + item * 7;
    Word source = 0;
    double weight = 0;
    if (a[1]) {
        source = a[2] + j;
        weight = as_double(in.weights.rows[a[5] + a[3] * member + j]);
    } else {
        const auto* row = in.a_rows.rows + (a[5] + member) * 2;
        source = in.a_terms.rows[(row[0] + j) * 2];
        weight = as_double(in.a_terms.rows[(row[0] + j) * 2 + 1]);
    }
    const auto* id = identities.rows + (class_begin[a[0]] + source) * 5;
    return {source, gpu_home_index(id[0], id[1], id[2], orbitals, owners),
            Word(gpu_home_pair_family(id[0])), weight};
}
VM_PLAN_FN inline Word term_count(const step_detail::StepInputs& in, Word item, Word member) {
    const auto* a = in.phase_a.rows + item * 7;
    return a[1] ? a[3] : in.a_rows.rows[(a[5] + member) * 2 + 1];
}
} // namespace gpu_home_step_detail

// Member-only CSR: independent of sector shapes and site values, so it can run ahead.
// Dense coefficient holes are pruned once, before any expansion over charge sectors/routes.
template <class Execution, class Arena>
GpuHomeStepMembers gpu_home_step_members(const Execution& execution,
                                         const step_detail::StepInputs& in, Table identities,
                                         Word orbitals, Word owners, Arena& arena) {
    if (!orbitals || !owners || identities.width != 5 || in.phase_a.width != 7 ||
        in.source_classes.width != 4)
        throw std::invalid_argument("home step member metadata is incomplete");
    const Word classes = Word(in.source_classes.count), items = Word(in.phase_a.count);
    auto* class_begin = arena.template get<Word>(Index(classes + 1));
    auto* mix_begin = arena.template get<Word>(Index(items + 1));
    execution.zero(class_begin + classes, sizeof(Word));
    execution.zero(mix_begin + items, sizeof(Word));
    each(execution, Index(classes),
         [=] VM_PLAN_FN(Index c) { class_begin[c] = in.source_classes.rows[c * 4 + 1]; });
    each(execution, Index(items),
         [=] VM_PLAN_FN(Index a) { mix_begin[a] = in.phase_a.rows[a * 7 + 6]; });
    thrust::exclusive_scan(execution.policy(), class_begin, class_begin + classes + 1, class_begin);
    thrust::exclusive_scan(execution.policy(), mix_begin, mix_begin + items + 1, mix_begin);
    if (execution.read(class_begin + classes) != Word(identities.count))
        throw std::invalid_argument("home step source identity extent differs");
    const Word rows = execution.read(mix_begin + items);
    auto* counts = arena.template get<Word>(Index(rows + 1));
    auto* first = arena.template get<Word>(Index(rows + 1));
    execution.zero(counts + rows, sizeof(Word));
    each(execution, Index(rows), [=] VM_PLAN_FN(Index r) {
        const Word item = Word(action_detail::owner(mix_begin, Index(items), Word(r)));
        const Word member = Word(r) - mix_begin[item];
        Word count = 0;
        for (Word j = 0; j < gpu_home_step_detail::term_count(in, item, member); ++j)
            count += gpu_home_step_detail::mix_term(in, item, member, j, class_begin, identities,
                                                    orbitals, owners)
                         .coefficient != 0;
        counts[r] = count;
    });
    thrust::exclusive_scan(execution.policy(), counts, counts + rows + 1, first);
    const Word terms = execution.read(first + rows);
    auto* output = arena.template get<GpuHomeStepMixRow>(Index(rows));
    auto* values = arena.template get<GpuHomeStepMixTerm>(Index(terms));
    each(execution, Index(rows), [=] VM_PLAN_FN(Index r) {
        const Word item = Word(action_detail::owner(mix_begin, Index(items), Word(r)));
        const Word member = Word(r) - mix_begin[item];
        output[r] = {item, member, first[r], counts[r]};
        Word at = first[r];
        for (Word j = 0; j < gpu_home_step_detail::term_count(in, item, member); ++j) {
            const auto value = gpu_home_step_detail::mix_term(in, item, member, j, class_begin,
                                                              identities, orbitals, owners);
            if (value.coefficient != 0)
                values[at++] = value;
        }
    });
    if (thrust::count_if(execution.policy(), values, values + terms,
                         [] VM_PLAN_FN(GpuHomeStepMixTerm t) { return t.owner == gpu_home_none; }))
        throw std::invalid_argument("home step source member home is invalid");
    return {class_begin, mix_begin, output, values, rows, terms};
}

// Phase C reuses phase A's coefficient planner through a recorded-table adapter.
template <class Execution, class Arena>
GpuHomeStepCompletionMembers
gpu_home_step_completion_members(const Execution& execution, const step_detail::StepInputs& in,
                                 Table final_identities, Word orbitals, Word owners, Arena& arena) {
    const Word classes = Word(in.dest_classes.count), items = Word(in.phase_c.count);
    if (!items) {
        GpuHomeStepMembers empty;
        empty.rows = arena.template get<GpuHomeStepMixRow>(0);
        empty.terms = arena.template get<GpuHomeStepMixTerm>(0);
        return {empty, arena.template get<Word>(0)};
    }
    if (in.phase_c.width != 8 || in.dest_classes.width != 2 || in.finals.width != 4 ||
        final_identities.width != 5 || final_identities.count != in.finals.count)
        throw std::invalid_argument("home step completion metadata is incomplete");
    auto* classes_out = arena.template get<Word>(Index(classes * 4));
    auto* class_begin = arena.template get<Word>(Index(classes + 1));
    execution.zero(classes_out, Index(classes * 4 * sizeof(Word)));
    execution.zero(class_begin + classes, sizeof(Word));
    each(execution, Index(classes), [=] VM_PLAN_FN(Index c) {
        classes_out[c * 4 + 1] = in.dest_classes.rows[c * 2];
        class_begin[c] = in.dest_classes.rows[c * 2];
    });
    thrust::exclusive_scan(execution.policy(), class_begin, class_begin + classes + 1, class_begin);
    const Word n = execution.read(class_begin + classes);
    auto* identities = arena.template get<Word>(Index(n * 5));
    each(execution, in.finals.count, [=] VM_PLAN_FN(Index f) {
        const auto* where = in.finals.rows + f * 4;
        if (where[2] == step_detail::none)
            return;
        const Word to = class_begin[where[2]] + where[3];
        for (Word k = 0; k < 5; ++k)
            identities[to * 5 + k] = final_identities.rows[f * 5 + k];
    });
    auto* phase = arena.template get<Word>(Index(items * 7));
    each(execution, Index(items), [=] VM_PLAN_FN(Index a) {
        const auto* item = in.phase_c.rows + a * 8;
        auto* to = phase + a * 7;
        to[0] = item[0];
        to[1] = item[1];
        to[2] = item[3];
        to[3] = item[4];
        to[4] = 0;
        to[5] = item[1] ? item[6] : item[2];
        to[6] = item[1] ? item[5] : item[3];
    });
    auto* sparse = arena.template get<Word>(in.c_rows.count * 2);
    each(execution, in.c_rows.count, [=] VM_PLAN_FN(Index r) {
        sparse[r * 2] = in.c_rows.rows[r * 3 + 1];
        sparse[r * 2 + 1] = in.c_rows.rows[r * 3 + 2];
    });
    auto adapted = in;
    adapted.source_classes = {classes_out, Index(classes), 4};
    adapted.phase_a = {phase, Index(items), 7};
    adapted.a_rows = {sparse, in.c_rows.count, 2};
    adapted.a_terms = in.c_terms;
    const auto result = gpu_home_step_members(execution, adapted, {identities, Index(n), 5},
                                              orbitals, owners, arena);
    auto* targets = arena.template get<Word>(Index(result.row_count));
    each(execution, Index(result.row_count), [=] VM_PLAN_FN(Index r) {
        const auto& row = result.rows[r];
        const auto* item = in.phase_c.rows + row.item * 8;
        targets[r] = item[1] ? item[2] + row.member : in.c_rows.rows[(item[2] + row.member) * 3];
    });
    return {result, targets};
}

// D2's member-only coefficients. Bind sectors only after complete AB renormalisation.
template <class Execution, class Arena>
GpuHomeStepConversionMembers
gpu_home_step_conversion_members(const Execution& execution, Table finals, Table bare,
                                 Table coefficients, Word orbitals, Word owners, Arena& arena) {
    if (!orbitals || !owners ||
        (coefficients.count && (coefficients.width != 3 || finals.width != 5 || bare.width != 6)))
        throw std::invalid_argument("home step conversion metadata is incomplete");
    if (thrust::count_if(execution.policy(), thrust::counting_iterator<Index>(0),
                         thrust::counting_iterator<Index>(coefficients.count),
                         [=] VM_PLAN_FN(Index i) {
                             const auto* row = coefficients.rows + i * 3;
                             return row[0] >= Word(finals.count) || row[1] >= Word(bare.count);
                         }))
        throw std::invalid_argument("home step conversion index exceeds its identity table");
    auto* indices = arena.template get<Word>(coefficients.count);
    const auto end = thrust::copy_if(
        execution.policy(), thrust::counting_iterator<Word>(0),
        thrust::counting_iterator<Word>(Word(coefficients.count)), indices,
        [=] VM_PLAN_FN(Word i) { return as_double(coefficients.rows[i * 3 + 2]) != 0; });
    const Word count = Word(end - indices);
    auto* terms = arena.template get<GpuHomeStepConversionTerm>(Index(count));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        const auto* row = coefficients.rows + indices[i] * 3;
        const auto *target = finals.rows + row[0] * 5, *source = bare.rows + row[1] * 6;
        terms[i] = {
            row[0], row[1], gpu_home_index(target[0], target[1], target[2], orbitals, owners),
            gpu_home_index(source[0], source[1], source[2], orbitals, owners), as_double(row[2])};
    });
    if (thrust::count_if(execution.policy(), terms, terms + count,
                         [] VM_PLAN_FN(GpuHomeStepConversionTerm t) {
                             return t.owner == gpu_home_none || t.reader == gpu_home_none;
                         }))
        throw std::invalid_argument("home step conversion home is invalid");
    thrust::sort(execution.policy(), terms, terms + count,
                 [] VM_PLAN_FN(GpuHomeStepConversionTerm a, GpuHomeStepConversionTerm b) {
                     if (a.reader != b.reader)
                         return a.reader < b.reader;
                     if (a.target != b.target)
                         return a.target < b.target;
                     if (a.owner != b.owner)
                         return a.owner < b.owner;
                     return a.source < b.source;
                 });
    auto* first = arena.template get<Word>(Index(count + 1));
    const auto last =
        thrust::copy_if(execution.policy(), thrust::counting_iterator<Word>(0),
                        thrust::counting_iterator<Word>(count), first, [=] VM_PLAN_FN(Word i) {
                            return !i || terms[i - 1].target != terms[i].target;
                        });
    const Word targets = Word(last - first);
    execution.copy(first + targets, &count, sizeof(Word));
    execution.sync();
    return {terms, first, count, targets};
}

struct GpuHomeStepDispatchRow {
    Word gemm = 0, target_slab = 0, target_member = 0, target_home = 0;
    Word source_slab = 0, source_begin = 0, mix_row = gpu_home_none, pairs = 0;
    Word source_block = gpu_home_none, source_home = gpu_home_none, output_column = 0;
    bool operator==(const GpuHomeStepDispatchRow&) const = default;
};
struct GpuHomeStepSingleRead {
    Word reader = 0, sender = 0, block = 0, member = 0, offset = 0, elements = 0;
    bool operator==(const GpuHomeStepSingleRead&) const = default;
};
struct GpuHomeStepSingleBatch {
    Word reader = 0, sender = 0, block = 0, first = 0, count = 0;
    Word offset = 0, elements = 0, cache_offset = 0;
    bool operator==(const GpuHomeStepSingleBatch&) const = default;
};
struct GpuHomeStepDispatch {
    const GpuHomeStepDispatchRow* rows = nullptr;
    const GpuHomeStepSingleRead* reads = nullptr;
    const GpuHomeStepSingleBatch* batches = nullptr;
    Word row_count = 0, read_count = 0, batch_count = 0;
};
namespace gpu_home_step_detail {
struct Geometry {
    step_detail::StepInputs in;
    LayoutTables temporaries, destination;
    const Word *products, *gemm_product, *gemm_round, *round_begin;
    const StepGemm* gemms;
};
VM_PLAN_FN inline GpuHomeStepSingleRead single_read(GpuHomeLayoutView source, Word logical,
                                                    Word reader) {
    const auto& view = source.members[logical];
    const auto at = gpu_home_physical_block(source, view);
    return {reader, view.owner, at.block, at.member, view.offset, view.rows * view.cols};
}
struct ReadLess {
    VM_PLAN_FN bool operator()(GpuHomeStepSingleRead a, GpuHomeStepSingleRead b) const {
        if (a.reader != b.reader)
            return a.reader < b.reader;
        if (a.sender != b.sender)
            return a.sender < b.sender;
        if (a.block != b.block)
            return a.block < b.block;
        return a.member < b.member;
    }
};
VM_PLAN_FN inline bool same_batch(GpuHomeStepSingleRead a, GpuHomeStepSingleRead b, Word cap) {
    if (a.reader != b.reader || a.sender != b.sender || a.block != b.block)
        return false;
    const Word members = matrix_batch_capacity(cap, a.elements);
    return a.member / members == b.member / members;
}
struct SingleKeys {
    Word* keys;
    Word count = 0;
    VM_PLAN_FN void add(GpuHomeLayoutView source, const GpuHomeStepDispatchRow& row, Word member) {
        const Word logical = source.slab_begin[row.source_slab] + member;
        const auto& input = source.members[logical];
        if (input.present && input.owner != row.target_home) {
            if (keys)
                keys[count] = row.target_home * source.member_count + logical;
            ++count;
        }
    }
};
VM_PLAN_FN inline void single_keys(SingleKeys& out, GpuHomeLayoutView source,
                                   GpuHomeLayoutView destination, GpuHomeStepMembers members,
                                   const GpuHomeStepDispatchRow& row) {
    if (row.pairs || !gpu_home_pair_family(Word(
                         destination.member(row.target_slab, row.target_member).identity.family)))
        return;
    if (row.mix_row == gpu_home_none)
        out.add(source, row, row.source_begin);
    else {
        const auto mix = members.rows[row.mix_row];
        for (Word t = mix.first; t < mix.first + mix.count; ++t)
            if (!members.terms[t].pairs)
                out.add(source, row, row.source_begin + members.terms[t].member);
    }
}
} // namespace gpu_home_step_detail

// Shape-dependent pass on the execution's stream. No operator values are read or copied.
// Raw pairs never become stream dependencies. Partial S/H work stays at each source home.
template <class Execution, class Arena>
GpuHomeStepDispatch gpu_home_step_dispatch(const Execution& execution, const StepPlan& step,
                                           GpuHomeStepMembers members, GpuHomeLayoutView source,
                                           GpuHomeLayoutView destination, Word batch_elements,
                                           Arena& arena) {
    if (!batch_elements || !source.devices || source.devices != destination.devices ||
        source.slabs != Word(step.in.source_slabs.count) ||
        destination.slabs != Word(step.destination.slab_count))
        throw std::invalid_argument("home step dispatch geometry is inconsistent");
    if (source.member_count > gpu_home_none / source.devices)
        throw std::overflow_error("home step source dependency table overflows");
    auto* round_begin = arena.template get<Word>(step.rounds);
    execution.copy(round_begin, step.round_begin.data(), step.rounds * Index(sizeof(Word)));
    const gpu_home_step_detail::Geometry shape{step.in,       step.temporaries,  step.destination,
                                               step.products, step.gemm_product, step.gemm_round,
                                               round_begin,   step.gemm_rows};
    auto* rows = arena.template get<GpuHomeStepDispatchRow>(2 * step.gemms);
    auto* valid = arena.template get<unsigned char>(2 * step.gemms);
    auto* bad = arena.template get<Word>(1);
    execution.zero(bad, sizeof(Word));
    each(execution, 2 * step.gemms, [=] VM_PLAN_FN(Index index) {
        const Word i = Word(index) / 2, pairs = Word(index) % 2;
        valid[index] = 0;
        const auto& g = shape.gemms[i];
        const auto* p = shape.products + shape.gemm_product[i] * 16;
        const Word at = g.c + shape.round_begin[shape.gemm_round[i]];
        Word slab = 0;
        while (slab + 1 < Word(shape.destination.slab_count) &&
               shape.destination.slabs[(slab + 1) * 6 + 5] <= at)
            ++slab;
        const auto* s = shape.destination.slabs + slab * 6;
        const Word target = (at - s[5]) / s[2] % s[4];
        const auto& view = destination.member(slab, target);
        if (!view.present || view.transposed ||
            (shape.in.crossover && view.identity.family == OperatorFamily::pair_complement))
            return;
        GpuHomeStepDispatchRow row;
        row.gemm = i;
        row.target_slab = slab;
        row.target_member = target;
        row.target_home = view.owner;
        row.output_column = (at - s[5]) / s[2] / s[4];
        row.pairs = pairs;
        const Word source_member = p[7] + (g.a / p[3]);
        if (!p[0]) {
            const auto& input = source.member(p[6], source_member);
            if (!input.present || Word(gpu_home_pair_family(Word(input.identity.family))) != pairs)
                return;
            row.source_slab = p[6];
            row.source_begin = source_member;
            row.source_block = gpu_home_physical_block(source, input).block;
            row.source_home = input.owner;
            if (row.source_block == gpu_home_none) {
                atomic_max(bad, Word{1});
                return;
            }
        } else {
            bool found = false;
            for (Word item = 0; item < Word(shape.in.phase_a.count) && !found; ++item) {
                const auto* cls = shape.temporaries.classes + item * 3;
                for (Word b = 0; b < cls[2]; ++b) {
                    const auto* block = shape.temporaries.blocks + (cls[1] + b) * 2;
                    if (block[0] != p[6] || source_member < block[1] ||
                        source_member - block[1] >= cls[0])
                        continue;
                    const Word source_class = shape.in.phase_a.rows[item * 7];
                    const auto* source_cls = shape.in.source_classes.rows + source_class * 4;
                    const auto* source_block =
                        shape.in.source_blocks.rows + (source_cls[2] + b) * 2;
                    row.source_slab = source_block[0];
                    row.source_begin = source_block[1];
                    row.mix_row = members.mix_begin[item] + source_member - block[1];
                    found = true;
                    break;
                }
            }
            if (!found) {
                atomic_max(bad, Word{1});
                return;
            }
            bool selected = false;
            const auto& mix = members.rows[row.mix_row];
            for (Word t = mix.first; t < mix.first + mix.count; ++t)
                selected |= members.terms[t].pairs == pairs;
            if (!selected)
                return;
        }
        rows[index] = row;
        valid[index] = 1;
    });
    if (execution.read(bad))
        throw std::invalid_argument("home step raw or temporary source is absent");
    auto* output = arena.template get<GpuHomeStepDispatchRow>(2 * step.gemms);
    const auto end = thrust::copy_if(execution.policy(), rows, rows + 2 * step.gemms, valid, output,
                                     [] VM_PLAN_FN(unsigned char v) { return v != 0; });
    const Word count = Word(end - output), n = source.member_count;
    auto* sizes_in = arena.template get<Word>(Index(count + 1));
    auto* first_in = arena.template get<Word>(Index(count + 1));
    execution.zero(sizes_in + count, sizeof(Word));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        gpu_home_step_detail::SingleKeys keys{nullptr};
        gpu_home_step_detail::single_keys(keys, source, destination, members, output[i]);
        sizes_in[i] = keys.count;
    });
    thrust::exclusive_scan(execution.policy(), sizes_in, sizes_in + count + 1, first_in);
    const Word candidates = execution.read(first_in + count);
    auto* indices = arena.template get<Word>(Index(candidates));
    each(execution, Index(count), [=] VM_PLAN_FN(Index i) {
        gpu_home_step_detail::SingleKeys keys{indices + first_in[i]};
        gpu_home_step_detail::single_keys(keys, source, destination, members, output[i]);
    });
    thrust::sort(execution.policy(), indices, indices + candidates);
    Word reads = Word(thrust::unique(execution.policy(), indices, indices + candidates) - indices);
    auto* inputs = arena.template get<GpuHomeStepSingleRead>(Index(reads));
    each(execution, Index(reads), [=] VM_PLAN_FN(Index i) {
        inputs[i] = gpu_home_step_detail::single_read(source, indices[i] % n, indices[i] / n);
    });
    if (thrust::count_if(execution.policy(), inputs, inputs + reads,
                         [=] VM_PLAN_FN(GpuHomeStepSingleRead r) {
                             return !r.elements || r.block == gpu_home_none;
                         }))
        throw std::invalid_argument("invalid home step single matrix");
    thrust::sort(execution.policy(), inputs, inputs + reads, gpu_home_step_detail::ReadLess{});
    const auto unique =
        thrust::unique(execution.policy(), inputs, inputs + reads,
                       [] VM_PLAN_FN(GpuHomeStepSingleRead a, GpuHomeStepSingleRead b) {
                           const gpu_home_step_detail::ReadLess less;
                           return !less(a, b) && !less(b, a);
                       });
    reads = Word(unique - inputs);
    auto* first = arena.template get<Word>(Index(reads + 1));
    const auto first_end =
        thrust::copy_if(execution.policy(), thrust::counting_iterator<Word>(0),
                        thrust::counting_iterator<Word>(reads), first, [=] VM_PLAN_FN(Word i) {
                            return !i || !gpu_home_step_detail::same_batch(inputs[i - 1], inputs[i],
                                                                           batch_elements);
                        });
    const Word batches = Word(first_end - first);
    execution.copy(first + batches, &reads, sizeof(Word));
    auto* reader = arena.template get<Word>(Index(batches));
    auto* sizes = arena.template get<Word>(Index(batches));
    auto* cache_offsets = arena.template get<Word>(Index(batches));
    each(execution, Index(batches), [=] VM_PLAN_FN(Index b) {
        const auto a = inputs[first[b]], z = inputs[first[b + 1] - 1];
        reader[b] = a.reader;
        sizes[b] = z.offset - a.offset + a.elements;
    });
    thrust::exclusive_scan_by_key(execution.policy(), reader, reader + batches, sizes,
                                  cache_offsets);
    auto* streams = arena.template get<GpuHomeStepSingleBatch>(Index(batches));
    each(execution, Index(batches), [=] VM_PLAN_FN(Index b) {
        const auto a = inputs[first[b]];
        streams[b] = {a.reader, a.sender, a.block,         first[b], first[b + 1] - first[b],
                      a.offset, sizes[b], cache_offsets[b]};
    });
    execution.sync(); // round offsets and the terminal read count are host upload scalars.
    return {output, inputs, streams, count, reads, batches};
}

extern template GpuHomeStepMembers gpu_home_step_members(const HostExecution&,
                                                         const step_detail::StepInputs&, Table,
                                                         Word, Word, HostArena&);
extern template GpuHomeStepConversionMembers
gpu_home_step_conversion_members(const HostExecution&, Table, Table, Table, Word, Word, HostArena&);
extern template GpuHomeStepDispatch gpu_home_step_dispatch(const HostExecution&, const StepPlan&,
                                                           GpuHomeStepMembers, GpuHomeLayoutView,
                                                           GpuHomeLayoutView, Word, HostArena&);
extern template GpuHomeStepCompletionMembers
gpu_home_step_completion_members(const HostExecution&, const step_detail::StepInputs&, Table, Word,
                                 Word, HostArena&);
} // namespace vibemaquis::plan

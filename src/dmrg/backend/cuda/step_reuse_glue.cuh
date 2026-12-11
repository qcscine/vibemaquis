#pragma once
#include "dmrg/plan/step_reuse_glue.hpp"

namespace vibemaquis::gpu_run {
// Bind symbolic buffer offsets only after construction storage has been released.
template <class T>
__device__ T* reuse_bound(T* p, plan::StepEmitBindings bindings) {
    const Word bits = reinterpret_cast<Word>(p), tag = (bits >> 48U) - 1;
    return bindings.base[tag / 2][tag % 2] + (bits & ((Word{1} << 48U) - 1)) / sizeof(double);
}
__global__ inline void bind_reuse_calls(const double** a, const double** b, double** c, Word count,
                                        plan::StepEmitBindings bindings) {
    const Word i = Word(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    a[i] = reuse_bound(a[i], bindings);
    b[i] = reuse_bound(b[i], bindings);
    c[i] = reuse_bound(c[i], bindings);
}
template <class Row>
__global__ void bind_reuse_glue(Row* rows, Word count, plan::StepEmitBindings bindings) {
    const Word i = Word(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto& r = rows[i];
    if constexpr (std::is_same_v<Row, plan::ReuseClear> || std::is_same_v<Row, plan::ReuseWeight>)
        r.out = reuse_bound(r.out, bindings);
    else if constexpr (std::is_same_v<Row, plan::ReuseTranspose>) {
        r.in = reuse_bound(r.in, bindings);
        r.out = reuse_bound(r.out, bindings);
    } else
        r.in = reuse_bound(r.in, bindings);
}
__global__ inline void reuse_clear(const plan::ReuseClear* rows, Word count, Word tiles) {
    const Word r = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    if (r >= count)
        return;
    const auto row = rows[r];
    for (Word i = tile * blockDim.x + threadIdx.x; i < row.elements; i += tiles * blockDim.x)
        row.out[i] = 0;
}
__device__ inline void reuse_weight_term(plan::StepRuntimeGeometry geometry,
                                         plan::StepSourceSpan span, Word first, Word count,
                                         Word slab, Word member, double coefficient, double* out) {
    const auto view = geometry.source.member(slab, member);
    if (!view.present || Word(view.transposed) != span.transposed)
        return;
    const auto at = geometry.locations[geometry.source.slab_begin[slab] + member];
    if (at.block != span.block || at.member < first || at.member - first >= count)
        return;
    out[at.member - first] =
        plan::sum(out[at.member - first], plan::product(view.scale, coefficient));
}
__global__ inline void reuse_weights(const plan::ReuseWeight* rows, Word count,
                                     plan::StepRuntimeGeometry geometry,
                                     plan::StepReuseTables tables,
                                     plan::GpuHomeStepMembers coefficients) {
    const Word r = blockIdx.x;
    if (r >= count)
        return;
    const auto weight = rows[r];
    const auto unit = tables.rows[weight.unit];
    const auto group = geometry.groups[unit.input];
    const auto span = geometry.spans[weight.span];
    const auto block = geometry.source.blocks[span.block];
    const bool cached = unit.cached;
    const Word first = cached ? unit.source_first : 0, ns = cached ? unit.sources : block.members;
    for (Word c = threadIdx.x; c < unit.consumer_count; c += blockDim.x) {
        auto* out = weight.out + ns * c;
        for (Word j = 0; j < ns; ++j)
            out[j] = 0;
        const auto consumer = tables.consumers[unit.consumer_first + c];
        if (geometry.linear_kind) {
            const auto coeff = coefficients.rows[consumer.coefficient];
            for (Word t = coeff.first; t < coeff.first + coeff.count; ++t) {
                const auto term = coefficients.terms[t];
                const Word cls = geometry.linear_kind == 1
                                     ? geometry.source_class[term.member]
                                     : geometry.completion_class[consumer.coefficient];
                const Word member =
                    geometry.linear_kind == 1 ? geometry.source_member[term.member] : term.member;
                const Word base =
                    geometry.source_member_base[cls * geometry.source.slabs + group.source_slab];
                if (base != plan::gpu_home_none)
                    reuse_weight_term(geometry, span, first, ns, group.source_slab, base + member,
                                      term.coefficient, out);
            }
            continue;
        }
        for (Word i = geometry.column_begin[consumer.coefficient];
             i < geometry.column_begin[consumer.coefficient + 1]; ++i) {
            const auto row = geometry.weights[i];
            if (row.mix == plan::gpu_home_none)
                reuse_weight_term(geometry, span, first, ns, row.slab, row.first, 1., out);
            else {
                const auto mix = coefficients.rows[row.mix];
                for (Word t = mix.first; t < mix.first + mix.count; ++t) {
                    const auto term = coefficients.terms[t];
                    if (term.pairs == group.pairs)
                        reuse_weight_term(geometry, span, first, ns, row.slab,
                                          row.first + term.member, term.coefficient, out);
                }
            }
        }
    }
}
__global__ inline void reuse_transpose(const plan::ReuseTranspose* rows, Word count, Word tiles,
                                       plan::StepRuntimeGeometry geometry,
                                       plan::StepReuseTables tables) {
    const Word r = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    if (r >= count)
        return;
    const auto row = rows[r];
    const auto unit = tables.rows[row.unit];
    const auto group = geometry.groups[unit.input];
    const Word area = group.input_rows * group.input_cols;
    for (Word i = tile * blockDim.x + threadIdx.x; i < area * unit.consumer_count;
         i += tiles * blockDim.x) {
        const Word within = i % area;
        row.out[i] += row.in[(i / area) * area + within / group.input_rows +
                             group.input_cols * (within % group.input_rows)];
    }
}
__global__ inline void reuse_scatter(const plan::ReuseScatter* rows, Word count, Word tiles,
                                     plan::StepRuntimeGeometry geometry,
                                     plan::StepReuseTables tables,
                                     plan::StepOutputSchedule reductions, double* destination,
                                     double* p0, double* p1) {
    const Word r = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    if (r >= count)
        return;
    const auto row = rows[r];
    const auto unit = tables.rows[row.unit];
    const auto group = geometry.groups[unit.input];
    const Word area = group.rows * group.cols;
    for (Word i = tile * blockDim.x + threadIdx.x; i < area * unit.consumer_count;
         i += tiles * blockDim.x) {
        const Word column = i / area, within = i % area;
        const auto c = tables.consumers[unit.consumer_first + column];
        const auto target = geometry.destination.members[c.target];
        const Word source_column =
            group.direct_block != plan::gpu_home_none ? c.transformed_column : column;
        const Word from = row.member_stride * source_column + within % group.rows +
                          (within / group.rows) * row.column_stride;
        double* output = destination;
        Word to = target.offset + within % group.rows +
                  (c.column + within / group.rows) * target.leading_dimension;
        const Word output_id = geometry.output_by_member[c.target];
        if (output_id && reductions.round[output_id - 1] != plan::gpu_home_none) {
            const Word id = output_id - 1, round = reductions.round[id];
            output = round % 2 ? p1 : p0;
            to = reductions.offset[id] + c.column * target.rows + within;
        }
        atomicAdd(output + to, row.in[from]);
    }
}
} // namespace vibemaquis::gpu_run

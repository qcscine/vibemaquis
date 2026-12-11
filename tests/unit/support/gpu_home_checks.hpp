#pragma once
#include "dmrg/plan/gpu_home_action_input.hpp"
#include "dmrg/plan/step_reuse.hpp"

namespace vibemaquis_test {
inline std::array<vibemaquis::plan::Word, 13> member_words(vibemaquis::plan::MemberView m) {
    using namespace vibemaquis::plan;
    return {m.owner,
            m.offset,
            m.rows,
            m.cols,
            m.leading_dimension,
            Word(m.transposed),
            as_word(m.scale),
            Word(m.present),
            Word(m.identity.family),
            m.identity.first,
            m.identity.second,
            Word(Index(m.identity.two_rank)),
            Word(Index(m.identity.external_particle_delta))};
}
template <class Execution, class Arena>
std::vector<vibemaquis::plan::Word>
action_input_snapshot(const Execution& x, const vibemaquis::plan::GpuHomeActionInput& input,
                      vibemaquis::plan::Word rank, Arena& arena) {
    using namespace vibemaquis::plan;
    GpuHomeProgramBuilder result;
    const auto native = native_action(x, input.action, input.parts, input.layouts[0],
                                      input.layouts[1], rank, input.mixes.reader_columns, arena);
    result.add(x.read(native.action.records, native.action.records_count * 6));
    result.add(x.read(native.parts.parts, native.parts.count * action_detail::part_words));
    for (const auto& layout : input.layouts) {
        std::vector<Word> values;
        for (const auto& m : x.read(layout.members, Index(layout.member_count))) {
            const auto row = member_words(m);
            values.insert(values.end(), row.begin(), row.end());
        }
        result.add(values);
    }
    const auto mixes = input.mixes;
    result.add(x.read(mixes.elements, Index(mixes.devices)));
    result.add_objects<GpuHomeMixColumnView>(x.read(mixes.columns, Index(mixes.column_count)));
    result.add_objects<GpuHomeMixTermView>(x.read(mixes.terms, Index(mixes.term_count)));
    result.add(x.read(mixes.reader_columns.rows, Index(mixes.column_count * 3)));
    result.add(x.read(mixes.mixed_columns.rows, Index(mixes.column_count * 5)));
    return result.finish();
}
template <class Execution, class Arena>
std::vector<vibemaquis::plan::Word>
step_local_snapshot(const Execution& x, const vibemaquis::plan::StepPlan& step,
                    vibemaquis::plan::GpuHomeLayoutView source,
                    vibemaquis::plan::GpuHomeLayoutView destination,
                    vibemaquis::plan::Word orbitals, Arena& arena) {
    using namespace vibemaquis::plan;
    GpuHomeProgramBuilder result;
    for (Word rank = 0; rank < source.devices; ++rank) {
        const auto local = step_local_geometry(x, step, source, destination, orbitals, rank,
                                               (16U << 20U) / 8, arena, arena);
        const auto g = local.geometry;
        const auto tiles = step_consumer_tiles(x, g, (16U << 20U) / 8, local.outputs, arena);
        result.add_objects<GpuHomeStepDispatchRow>(
            x.read(g.dispatch.rows, Index(g.dispatch.row_count)));
        result.add_objects<GpuHomeStepMixRow>(x.read(g.members.rows, Index(g.members.row_count)));
        result.add_objects<GpuHomeStepMixTerm>(
            x.read(g.members.terms, Index(g.members.term_count)));
        result.add_objects<StepConsumerTile>(x.read(tiles.rows, Index(tiles.count)));
        result.add(x.read(tiles.sources, Index(tiles.source_count)));
        result.add(x.read(local.outputs.columns, Index(g.column_count)));
        result.add(x.read(local.outputs.active, Index(local.outputs.active_words)));
    }
    return result.finish();
}
} // namespace vibemaquis_test

#include "dmrg/backend/cuda/gpu_home_step_bond.hpp"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/backend/cuda/step_assembly.cuh"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/plan/gpu_home_action_input.hpp"
#include "dmrg/plan/gpu_home_aliases.hpp"
#include "dmrg/plan/gpu_home_geometry.hpp"
#include "dmrg/plan/gpu_home_mixes.hpp"
#include "dmrg/plan/gpu_home_step.hpp"
#include "dmrg/plan/gpu_home_step_census.hpp"
#include "gpu_home_checks.hpp"
#include "gpu_home_step_probe.hpp"

namespace vibemaquis_test {
namespace {
using namespace vibemaquis;
using namespace vibemaquis::gpu_run;
struct Device {
    Node node{{0}, nullptr};
    Workers workers{node};
};
BatchedLayout canonical(const BatchedLayout& input) {
    std::vector<OperatorIdentity> kept;
    for (const auto& member : input.members())
        if (const auto& a = adjoint_key(member.identity).stored;
            std::tie(a.family, a.first, a.second, a.two_rank, a.external_particle_delta) ==
            std::tie(member.identity.family, member.identity.first, member.identity.second,
                     member.identity.two_rank, member.identity.external_particle_delta))
            kept.push_back(member.identity);
    std::sort(kept.begin(), kept.end());
    return trim_batched_layout(input, kept);
}
Device& test_device() {
    static Device device;
    return device;
}
template <class T>
T* upload(plan::DeviceExecution x, Arena& arena, const T* source, Index count) {
    auto* out = arena.get<T>(count);
    x.copy(out, source, count * Index(sizeof(T)));
    return out;
}
template <class T>
T* snapshot(plan::DeviceExecution x, plan::HostArena& arena, const T* values, Index count) {
    auto* result = arena.get<T>(count);
    x.copy(result, values, count * Index(sizeof(T)));
    x.sync();
    return result;
}
template <class F>
auto with_source(const BatchedState& source, std::size_t orbitals, F&& consume) {
    auto& device = test_device();
    auto& gpu = device.workers.gpu(0);
    const auto stored = canonical(source.layout);
    const auto input_layout = plan::gpu_home_layout(stored, stored, source.right, orbitals, 1);
    Arena source_arena(gpu.stream);
    std::vector<double> packed(input_layout.elements[0]);
    for (const auto& block : input_layout.blocks) {
        const auto& cls = stored.classes()[block.cls];
        const auto& slab = stored.slab(block.cls, block.block);
        for (std::size_t m = 0; m < block.members.size(); ++m) {
            const auto found = source.layout.find(cls.members[block.members[m]]).value();
            const auto b = source.layout.find_block(found.first, slab.source, slab.target);
            const auto offset = source.layout.offset(found.first, b, found.second);
            const auto ld = source.layout.leading_dimension(found.first, b);
            for (std::size_t col = 0; col < block.cols; ++col)
                std::copy_n(source.values.data() + offset + col * ld, block.rows,
                            packed.data() + block.offset + m * block.member_stride +
                                col * block.column_stride);
        }
    }
    std::vector<double*> input_values{source_arena.get<double>(plan::Index(packed.size()))};
    cuda_detail::check(cudaMemcpyAsync(input_values[0], packed.data(), packed.size() * 8,
                                       cudaMemcpyHostToDevice, gpu.stream),
                       "home probe input");
    cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home probe upload");
    return consume(device, gpu, stored, input_layout, source_arena, input_values);
}
} // namespace
std::vector<plan::MemberView>
gpu_home_sparse_alias_probe(const BatchedLayout& stored, const BatchedLayout& logical,
                            std::span<const plan::GpuHomeAliasMember> aliases) {
    auto& gpu = test_device().workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    const auto source = plan::copy_gpu_home_shape(execution, stored, arena),
               target = plan::copy_gpu_home_shape(execution, logical, arena);
    const auto members = plan::gpu_home_member_plan(
        execution, source.identities, source.class_begin, Word(source.classes.count), 54, 4, arena);
    const auto physical = plan::gpu_home_storage_plan(execution, source, members, 4, arena);
    auto* table = arena.get<plan::GpuHomeAliasMember>(Index(aliases.size()));
    execution.copy(table, aliases.data(), Index(aliases.size_bytes()));
    const auto result = plan::gpu_home_logical_layout(execution, source, target, physical.layout,
                                                      table, false, 54, arena);
    return execution.read(result.members, Index(result.member_count));
}
plan::GpuHomeLayout gpu_home_layout_probe(const BatchedLayout& stored, const BatchedLayout& logical,
                                          bool right, std::size_t orbitals, Word devices,
                                          std::span<const Word> prepared) {
    auto& gpu = test_device().workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena retained(gpu.stream);
    plan::GpuHomeLayoutView view, physical;
    std::vector<plan::GpuHomeCopy> copies;
    {
        Arena scratch(gpu.stream);
        const auto planned = plan::gpu_home_layout(execution, stored, logical, right, orbitals,
                                                   devices, prepared, scratch);
        copies = execution.read(planned.copies, Index(planned.copy_count));
        physical = plan::retain_gpu_home_layout(execution, planned.canonical, retained);
        view = plan::retain_gpu_home_aliases(execution, planned.layout, planned.canonical, physical,
                                             retained);
    }
    if (execution.read(physical.elements, Index(physical.devices)) !=
            execution.read(view.elements, Index(view.devices)) ||
        physical.blocks != view.blocks || physical.block_members != view.block_members)
        throw std::logic_error("retained canonical and logical views lost their shared storage");
    for (const auto& member : execution.read(physical.members, Index(physical.member_count)))
        if (!member.present || member.transposed || member.scale != 1)
            throw std::logic_error("retained canonical view contains a logical adjoint alias");
    auto result = plan::read_gpu_home_layout(execution, {view, nullptr, 0});
    result.copies = std::move(copies);
    return result;
}

std::vector<plan::GpuHomeMixBatchView>
gpu_home_mix_batch_probe(const plan::ActionPlan& action, plan::GpuHomeMixPlanView mixes,
                         const plan::GpuHomeLayout& left, const plan::GpuHomeLayout& right,
                         Word begin, Word batch_bytes, plan::HostArena& result) {
    auto& gpu = test_device().workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    mixes.columns = upload(execution, arena, mixes.columns, Index(mixes.column_count));
    mixes.terms = upload(execution, arena, mixes.terms, Index(mixes.term_count));
    auto a = action;
    a.mix_blocks = upload(execution, arena, action.mix_blocks, action.mix_blocks_count * 8);
    const auto l = plan::copy_gpu_home_layout(execution, left, arena),
               r = plan::copy_gpu_home_layout(execution, right, arena);
    std::vector<plan::GpuHomeMixBatchView> batches;
    for (Word rank = 0; rank < mixes.devices; ++rank) {
        auto batch =
            plan::gpu_home_mix_batch(execution, a, mixes, l, r, begin, rank, arena, batch_bytes);
        batch.shapes = snapshot(execution, result, batch.shapes, Index(batch.shape_count));
        batch.weights = snapshot(execution, result, batch.weights, Index(batch.weight_count));
        batch.work = snapshot(execution, result, batch.work, Index(batch.work_count));
        batches.push_back(batch);
    }
    return batches;
}

plan::GpuHomeMixPlanView
gpu_home_mixes_probe(const plan::ActionPlan& action, const plan::ActionParts& parts,
                     const plan::GpuHomeLayout& left, const plan::GpuHomeLayout& right,
                     std::span<const Word> nodes, plan::HostArena& result) {
    auto& gpu = test_device().workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    auto a = action;
    a.mix_blocks = upload(execution, arena, action.mix_blocks, action.mix_blocks_count * 8);
    Word columns = 0;
    for (Index i = 0; i < action.mix_blocks_count; ++i)
        columns = std::max(columns, action.mix_blocks[i * 8 + 7] + action.mix_blocks[i * 8 + 3]);
    a.columns = upload(execution, arena, action.columns, Index(columns * 3));
    a.weights = upload(execution, arena, action.weights, action.weights_count);
    for (unsigned side = 0; side < 2; ++side)
        a.slabs[side].rows =
            upload(execution, arena, action.slabs[side].rows, action.slabs[side].count * 6);
    auto p = parts;
    p.parts = upload(execution, arena, parts.parts, parts.count * plan::action_detail::part_words);
    auto l = plan::copy_gpu_home_layout(execution, left, arena),
         r = plan::copy_gpu_home_layout(execution, right, arena);
    if (left.elements.empty())
        l.devices = Word(nodes.size());
    if (right.elements.empty())
        r.devices = Word(nodes.size());
    auto flat = plan::gpu_home_mixes(execution, a, p, l, r,
                                     upload(execution, arena, nodes.data(), Index(nodes.size())),
                                     Word(nodes.size()), arena);
    flat.elements = snapshot(execution, result, flat.elements, Index(flat.devices));
    flat.columns = snapshot(execution, result, flat.columns, Index(flat.column_count));
    flat.terms = snapshot(execution, result, flat.terms, Index(flat.term_count));
    flat.transfers = snapshot(execution, result, flat.transfers, Index(flat.transfer_count));
    flat.reader_columns = flat.mixed_columns = {};
    return flat;
}

plan::GpuHomeActionScheduleView gpu_home_cache_probe(plan::NativeActionView native,
                                                     std::span<const plan::GpuHomeGemm> calls,
                                                     const plan::ActionArenas& pointers, Word rank,
                                                     plan::HostArena& result) {
    auto& gpu = test_device().workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    plan::NativeActionView view;
    view.action = native.action;
    for (unsigned side = 0; side < 2; ++side) {
        const auto table = native.action.slabs[side];
        auto* rows = arena.get<Word>(table.count * table.width);
        execution.copy(rows, table.rows, table.count * table.width * Index(sizeof(Word)));
        view.action.slabs[side].rows = rows;
        auto layout = native.layout[side];
        auto* first = arena.get<Word>(Index(layout.slabs + 1));
        execution.copy(first, layout.slab_begin, Index((layout.slabs + 1) * sizeof(Word)));
        auto* members = arena.get<plan::MemberView>(Index(layout.member_count));
        execution.copy(members, layout.members, Index(layout.member_count * sizeof(*members)));
        layout.slab_begin = first;
        layout.members = members;
        view.layout[side] = layout;
    }
    std::vector<plan::GpuHomeCallBlock> blocks;
    std::vector<Word> first;
    std::vector<Index> row_of;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        blocks.push_back({calls[i], 1});
        first.push_back(Word(i));
        row_of.push_back(Index(i));
    }
    first.push_back(Word(calls.size()));
    auto* db = arena.get<plan::GpuHomeCallBlock>(Index(blocks.size()));
    auto* df = arena.get<Word>(Index(first.size()));
    auto* dr = arena.get<Index>(Index(row_of.size()));
    execution.copy(db, blocks.data(), Index(blocks.size() * sizeof(blocks.front())));
    execution.copy(df, first.data(), Index(first.size() * sizeof(Word)));
    execution.copy(dr, row_of.data(), Index(row_of.size() * sizeof(Index)));
    plan::each(execution, Index(calls.size()), [=] VM_PLAN_FN(Index i) {
        db[i] = plan::gpu_home_decode_block(db[i], view, pointers);
    });
    auto flat = plan::gpu_home_action_schedule(
        execution, view, {db, df, dr, Index(calls.size()), Index(calls.size())}, pointers, rank,
        arena);
    flat.remotes = snapshot(execution, result, flat.remotes, Index(flat.remote_count));
    flat.placements_a = snapshot(execution, result, flat.placements_a, Index(flat.calls));
    flat.placements_b = snapshot(execution, result, flat.placements_b, Index(flat.calls));
    return flat;
}

GpuHomeTablesSnapshot gpu_home_tables_probe(const BatchedLayout& stored,
                                            const plan::GpuHomeLayout& layout,
                                            std::span<const plan::Word> identities,
                                            std::span<const plan::Word> class_begin,
                                            std::size_t orbitals) {
    if (class_begin.empty() || identities.size() % 5)
        throw std::invalid_argument("invalid home table probe input");
    auto& device = test_device();
    auto& gpu = device.workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    auto* ids = arena.get<Word>(Index(identities.size()));
    auto* first = arena.get<Word>(Index(class_begin.size()));
    execution.copy(ids, identities.data(), Index(identities.size_bytes()));
    execution.copy(first, class_begin.data(), Index(class_begin.size_bytes()));
    const auto members = plan::gpu_home_member_plan(
        execution, plan::Table{ids, Index(identities.size() / 5), 5}, first,
        Word(class_begin.size() - 1), orbitals, Word(layout.elements.size()), arena);
    const auto shape = plan::copy_gpu_home_shape(execution, stored, arena);
    const auto geometry =
        plan::gpu_home_storage_plan(execution, shape, members, Word(layout.elements.size()), arena);
    const auto views = geometry.layout;
    auto* locations = arena.get<plan::GpuHomeBlockLocation>(Index(views.member_count));
    plan::each(execution, Index(views.member_count), [=] VM_PLAN_FN(Index i) {
        locations[i] = plan::gpu_home_physical_block(views, views.members[i]);
    });
    GpuHomeTablesSnapshot result;
    result.owners = execution.read(members.owners, Index(members.members));
    result.order = execution.read(members.order, Index(members.members));
    result.block_order = execution.read(views.block_order, Index(views.block_count));
    result.gpu_home_block_begin =
        execution.read(views.gpu_home_block_begin, Index(views.devices + 1));
    result.groups = execution.read(members.groups, Index(members.group_count));
    result.locations = execution.read(locations, Index(views.member_count));
    result.elements = execution.read(views.elements, Index(views.devices));
    result.slab_begin = execution.read(views.slab_begin, Index(views.slabs + 1));
    result.block_members = execution.read(views.block_members, Index(views.block_member_count));
    result.blocks = execution.read(views.blocks, Index(views.block_count));
    result.copies = execution.read(geometry.copies, Index(geometry.copy_count));
    result.members = execution.read(views.members, Index(views.member_count));
    return result;
}
std::vector<Word> gpu_home_dispatch_probe(std::span<const Word> words,
                                          const plan::GpuHomeLayout& left,
                                          const plan::GpuHomeLayout& right) {
    auto& device = test_device();
    auto& gpu = device.workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    const auto l = plan::copy_gpu_home_layout(execution, left, arena),
               r = plan::copy_gpu_home_layout(execution, right, arena);
    const auto action = plan::plan_action(execution, words.data(), Index(words.size()), arena);
    const auto parts = plan::gpu_home_action_parts(execution, action, l, r, arena);
    return execution.read(parts.parts, parts.count * plan::action_detail::part_words);
}
std::vector<Word> gpu_home_action_input_probe(std::span<const Word> words,
                                              const plan::GpuHomeLayout& left,
                                              const plan::GpuHomeLayout& right, Word rank) {
    auto& gpu = test_device().workers.gpu(0);
    const plan::DeviceExecution x{gpu.stream};
    Arena arena(gpu.stream);
    const auto l = plan::copy_gpu_home_layout(x, left, arena),
               r = plan::copy_gpu_home_layout(x, right, arena);
    const std::vector<Word> nodes(left.elements.size());
    const auto input = plan::gpu_home_action_input(x, words, l, r, nodes, arena);
    return action_input_snapshot(x, input, rank, arena);
}
GpuHomeStepDispatchSnapshot gpu_home_step_dispatch_probe(std::span<const std::uint64_t> words,
                                                         const plan::GpuHomeLayout& source,
                                                         const plan::GpuHomeLayout& destination,
                                                         std::size_t orbitals) {
    auto& device = test_device();
    auto& gpu = device.workers.gpu(0);
    const plan::DeviceExecution execution{gpu.stream};
    Arena arena(gpu.stream);
    const auto step = plan::plan_step(execution, words.data(), Index(words.size()), 1,
                                      plan::step_batch_cap, arena, true);
    const auto members = plan::gpu_home_step_members(execution, step.in, step.source_identities,
                                                     orbitals, source.elements.size(), arena);
    const auto conversion = plan::gpu_home_step_conversion_members(
        execution, step.final_identities, step.crossover_bare, step.crossover_terms, orbitals,
        source.elements.size(), arena);
    const auto completion = plan::gpu_home_step_completion_members(
        execution, step.in, step.final_identities, orbitals, source.elements.size(), arena);
    const auto source_view = plan::copy_gpu_home_layout(execution, source, arena);
    const auto destination_view = plan::copy_gpu_home_layout(execution, destination, arena);
    const auto dispatch =
        plan::gpu_home_step_dispatch(execution, step, members, source_view, destination_view,
                                     (16U << 20U) / sizeof(double), arena);
    return {
        execution.read(members.rows, Index(members.row_count)),
        execution.read(members.terms, Index(members.term_count)),
        execution.read(dispatch.rows, Index(dispatch.row_count)),
        execution.read(dispatch.reads, Index(dispatch.read_count)),
        execution.read(dispatch.batches, Index(dispatch.batch_count)),
        execution.read(conversion.terms, Index(conversion.term_count)),
        execution.read(conversion.first, Index(conversion.target_count + 1)),
        execution.read(completion.combinations.rows, Index(completion.combinations.row_count)),
        execution.read(completion.combinations.terms, Index(completion.combinations.term_count)),
        execution.read(completion.targets, Index(completion.combinations.row_count)),
        step_local_snapshot(execution, step, source_view, destination_view, Word(orbitals), arena)};
}
std::vector<double> gpu_home_step_probe(std::span<const std::uint64_t> words,
                                        std::span<const double> site, std::span<const double> bra,
                                        const vibemaquis::BatchedState& source,
                                        std::size_t orbitals) {
    return with_source(
        source, orbitals,
        [&](auto& device, auto& gpu, const auto& stored, const auto& input_layout,
            auto& source_arena, const auto& input_values) {
            const plan::GpuHomeStepProgram planned(words, stored);
            const auto output = !bra.empty() ? planned.destination : canonical(planned.destination);
            for (const Word owners : {1U, 3U, 4U}) {
                const auto input =
                    plan::gpu_home_layout(stored, planned.source, source.right, orbitals, owners);
                const auto target = plan::gpu_home_layout(output, planned.destination, source.right,
                                                          orbitals, owners);
                plan::HostArena scratch;
                const auto members = plan::gpu_home_step_members(
                    plan::HostExecution{}, planned.step.in, planned.step.source_identities,
                    orbitals, owners, scratch);
                const auto conversion = plan::gpu_home_step_conversion_members(
                    plan::HostExecution{}, planned.step.final_identities,
                    planned.step.crossover_bare, planned.step.crossover_terms, orbitals, owners,
                    scratch);
                const auto completion = plan::gpu_home_step_completion_members(
                    plan::HostExecution{}, planned.step.in, planned.step.final_identities, orbitals,
                    owners, scratch);
                using Term = std::tuple<Word, Word, Word, double>;
                std::vector<Term> actual, expected;
                for (Word r = 0; r < completion.combinations.row_count; ++r) {
                    const auto& row = completion.combinations.rows[r];
                    const Word cls = planned.step.in.phase_c.rows[row.item * 8];
                    const auto* shape = planned.step.destination.classes + cls * 3;
                    for (Word b = shape[1]; b < shape[1] + shape[2]; ++b) {
                        const auto* block = planned.step.destination.blocks + b * 2;
                        for (Word t = row.first; t < row.first + row.count; ++t) {
                            const auto& term = completion.combinations.terms[t];
                            actual.emplace_back(block[0], block[1] + completion.targets[r],
                                                block[1] + term.member, term.coefficient);
                        }
                    }
                }
                for (const auto& row : plan::gpu_home_step_output_combinations(planned.step))
                    for (const auto& [source, weight] : row.terms)
                        expected.emplace_back(row.target.first, row.target.second, source.second,
                                              weight);
                std::sort(actual.begin(), actual.end());
                std::sort(expected.begin(), expected.end());
                if (actual != expected)
                    throw std::logic_error("home step member phase C differs from release");
                const auto a = plan::copy_gpu_home_layout(plan::HostExecution{}, input, scratch);
                const auto b = plan::copy_gpu_home_layout(plan::HostExecution{}, target, scratch);
                const auto dispatch = plan::gpu_home_step_dispatch(
                    plan::HostExecution{}, planned.step, members, a, b, (16U << 20U) / 8U, scratch);
                const auto device = gpu_home_step_dispatch_probe(words, input, target, orbitals);
                if (device.local != step_local_snapshot(plan::HostExecution{}, planned.step, a, b,
                                                        Word(orbitals), scratch))
                    throw std::logic_error("home step Host/Device local planning differs");
                if (device.mixtures !=
                        std::vector(members.rows, members.rows + members.row_count) ||
                    device.terms !=
                        std::vector(members.terms, members.terms + members.term_count) ||
                    device.rows != std::vector(dispatch.rows, dispatch.rows + dispatch.row_count) ||
                    device.reads !=
                        std::vector(dispatch.reads, dispatch.reads + dispatch.read_count) ||
                    device.batches !=
                        std::vector(dispatch.batches, dispatch.batches + dispatch.batch_count) ||
                    device.conversion !=
                        std::vector(conversion.terms, conversion.terms + conversion.term_count) ||
                    device.conversion_first !=
                        std::vector(conversion.first,
                                    conversion.first + conversion.target_count + 1) ||
                    device.completion_rows != std::vector(completion.combinations.rows,
                                                          completion.combinations.rows +
                                                              completion.combinations.row_count) ||
                    device.completion_terms !=
                        std::vector(completion.combinations.terms,
                                    completion.combinations.terms +
                                        completion.combinations.term_count) ||
                    device.completion_targets !=
                        std::vector(completion.targets,
                                    completion.targets + completion.combinations.row_count))
                    throw std::logic_error("home step Host/Device dispatch differs");
            }
            const auto output_layout =
                plan::gpu_home_layout(output, output, source.right, orbitals, 1);
            Arena output_arena(gpu.stream);
            bool source_released = false;
            std::vector<double*> output_values;
            Arena metadata_arena(gpu.stream);
            const plan::DeviceExecution layout_execution{gpu.stream};
            const std::array input_views{
                plan::copy_gpu_home_layout(layout_execution, input_layout, metadata_arena)};
            const std::array output_views{
                plan::copy_gpu_home_layout(layout_execution, output_layout, metadata_arena)};
            const auto counts = gpu_home_step(
                device.node, device.workers, words, site, bra, stored, input_layout, input_views,
                input_values, orbitals,
                [&] {
                    for (auto* pointer : source_arena.blocks)
                        cuda_detail::check(cudaFreeAsync(pointer, gpu.stream),
                                           "home probe release");
                    source_arena.blocks.clear();
                    source_released = true;
                },
                [&](const GpuHomeStepFinal& final) {
                    if (final.canonical.elements() != output.elements() ||
                        final.cut != planned.step.in.site + !source.right)
                        throw std::logic_error("home probe device final shape differs");
                    return GpuHomeStepLayout{output_layout, {output_views[0]}};
                },
                [&] {
                    const auto& layout = output_layout;
                    if (planned.step.in.crossover && planned.step.crossover_terms.count &&
                        !source_released)
                        throw std::logic_error("home probe allocated PQ before releasing source");
                    output_values = {output_arena.get<double>(plan::Index(layout.elements[0]))};
                    cuda_detail::check(
                        cudaMemsetAsync(output_values[0], 0, layout.elements[0] * 8, gpu.stream),
                        "home probe final");
                    return output_values;
                });
            if (!source_released || counts.size() != 1)
                throw std::logic_error("home probe did not complete the source lifetime");
            const auto census =
                plan::gpu_home_step_census(words, stored, input_layout, orbitals, !bra.empty());
            Word expected_peak = 0;
            std::array<double, 3> expected_flops{};
            for (const auto& phase : census.phases) {
                const bool final_live = !census.crossover ||
                                        phase.phase == plan::GpuHomeStepPhase::conversion ||
                                        phase.phase == plan::GpuHomeStepPhase::completion;
                const Word external =
                    final_live ? std::max<Word>(output_layout.elements[0], 1) * 8 : 0;
                expected_peak = std::max(expected_peak, phase.devices[0].payload_bytes - external);
                for (unsigned stage = 0; stage < 3; ++stage)
                    expected_flops[stage] += phase.devices[0].flops[stage];
            }
            if (expected_flops != counts[0].gemm_flops ||
                expected_peak != counts[0].transient_bytes)
                throw std::logic_error("home step census differs: expected arena " +
                                       std::to_string(expected_peak) + ", actual " +
                                       std::to_string(counts[0].transient_bytes));
            std::vector<double> physical(output_layout.elements[0]);
            cuda_detail::check(cudaMemcpyAsync(physical.data(), output_values[0],
                                               physical.size() * 8, cudaMemcpyDeviceToHost,
                                               gpu.stream),
                               "home probe download");
            cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home probe complete");
            const auto logical =
                plan::gpu_home_layout(output, planned.destination, source.right, orbitals, 1);
            std::vector<double> result(planned.destination.elements());
            for (std::size_t c = 0; c < planned.destination.classes().size(); ++c) {
                const auto& cls = planned.destination.classes()[c];
                for (std::size_t b = 0; b < cls.blocks.size(); ++b) {
                    const auto& slab = planned.destination.slab(c, b);
                    for (std::size_t m = 0; m < cls.members.size(); ++m) {
                        const auto& view =
                            logical.member(cls.blocks[b].slab, cls.blocks[b].run + m);
                        if (!view.present || view.transposed)
                            continue;
                        const auto offset = planned.destination.offset(c, b, m);
                        const auto ld = planned.destination.leading_dimension(c, b);
                        for (std::size_t col = 0; col < slab.cols; ++col)
                            for (std::size_t row = 0; row < slab.rows; ++row)
                                result[offset + row + col * ld] =
                                    view.scale *
                                    physical[view.offset +
                                             (view.transposed
                                                  ? col + row * view.leading_dimension
                                                  : row + col * view.leading_dimension)];
                    }
                }
            }
            return result;
        });
}
} // namespace vibemaquis_test

#include "dmrg/backend/cuda/gpu_home_step_bond.hpp"
#include "dmrg/backend/cuda/step_assembly.cuh"
#include "dmrg/plan/gpu_home_ahead.hpp"

namespace vibemaquis::gpu_run {
namespace {
using namespace gpu_home_step_detail;
plan::GpuHomeStepDestinationSnapshot snapshot_destination(StepAssembly& program, int rank) {
    auto& context = *program.contexts[std::size_t(rank)];
    context.enter();
    return plan::gpu_home_step_destination_snapshot(plan::DeviceExecution{context.stream},
                                                    program.plans[std::size_t(rank)]);
}
std::unique_ptr<State> temporary_state(StepAssembly& program, const BatchedLayout& stored,
                                       const BatchedLayout& logical,
                                       std::span<const plan::GpuHomeLayoutView> views, int rank) {
    auto& root = *program.contexts[std::size_t(rank)];
    root.enter();
    auto layout = plan::read_gpu_home_layout(plan::DeviceExecution{root.stream},
                                             {views[std::size_t(rank)], nullptr, 0});
    std::vector<double*> values(program.contexts.size());
    program.each_home([&](Word owner) {
        auto& c = *program.contexts[owner];
        values[owner] = c.allocate<double>(layout.elements[owner]);
        ck(cudaMemsetAsync(values[owner], 0, layout.elements[owner] * sizeof(double), c.stream));
    });
    return std::make_unique<State>(stored, logical, std::move(layout), values);
}
void copy_nonpairs(Workers& workers, const State& from, const State& to) {
    workers.run([&](Gpu& gpu) {
        for (Word slab = 0; slab + 1 < to.layout.slab_begin.size(); ++slab)
            for (Word row = 0; row < to.layout.slab_begin[slab + 1] - to.layout.slab_begin[slab];
                 ++row) {
                const auto& target = to.layout.member(slab, row);
                if (!target.present || target.owner != Word(gpu.rank) || target.transposed ||
                    plan::pair_operator(target.identity.family))
                    continue;
                const auto found = from.stored.find(target.identity);
                if (!found)
                    throw std::logic_error("home step compact nonpair operator is absent");
                const auto& target_slab = to.stored.slabs()[slab];
                const auto b =
                    from.stored.find_block(found->first, target_slab.source, target_slab.target);
                if (b == BatchedLayout::npos)
                    throw std::logic_error("home step compact nonpair sector is absent");
                const auto& block = from.stored.classes()[found->first].blocks[b];
                const auto& source = from.layout.member(block.slab, block.run + found->second);
                if (!source.present || source.owner != target.owner || source.rows != target.rows ||
                    source.cols != target.cols || source.transposed)
                    throw std::logic_error("home step compact nonpair output geometry differs");
                ck(cudaMemcpy2DAsync(
                    to.data[target.owner] + target.offset, target.leading_dimension * 8,
                    from.data[source.owner] + source.offset, source.leading_dimension * 8,
                    target.rows * 8, target.cols, cudaMemcpyDeviceToDevice, gpu.stream));
            }
        ck(cudaStreamSynchronize(gpu.stream));
    });
}
} // namespace

std::vector<GpuHomeStepCounts>
gpu_home_step(Node& node, Workers& workers, std::span<const plan::Word> words,
              std::span<const double> site, std::span<const double> bra,
              const BatchedLayout& source_stored, const plan::GpuHomeLayout& source_layout,
              std::span<const plan::GpuHomeLayoutView> source_views,
              std::span<double* const> source_values, plan::Word orbitals,
              const std::function<void()>& release_source,
              const std::function<GpuHomeStepLayout(const GpuHomeStepFinal&)>& plan_final,
              const std::function<std::vector<double*>()>& allocate_final) {
    if (!orbitals || source_values.size() != std::size_t(node.R) ||
        source_views.size() != std::size_t(node.G) || !plan_final || !allocate_final)
        throw std::invalid_argument("home step requires home bases, device layouts and callbacks");
    workers.run([](Gpu& gpu) { gpu.enter(PhaseClock::step_layout); });
    plan::HostArena headers;
    const auto metadata = plan::gpu_home_step_metadata(plan::HostExecution{}, words, headers);
    const auto logical_source = plan::gpu_home_step_source(metadata, source_stored);
    const bool crossover = metadata.in.crossover && metadata.crossover_terms.count;
    if (crossover && (!metadata.crossover_words.count || !release_source))
        throw std::invalid_argument("home step crossover requires embedded AB and source release");
    std::vector<std::unique_ptr<Context>> contexts(std::size_t(node.R));
    for (auto& context : contexts)
        context = std::make_unique<Context>();
    workers.run([&](Gpu& gpu) {
        contexts[std::size_t(gpu.rank)] =
            std::make_unique<Context>(gpu, node.devices[std::size_t(gpu.local)]);
    });
    std::vector<plan::GpuHomeLayoutView> input_views(std::size_t(node.R));
    for (int local = 0; local < node.G; ++local)
        input_views[std::size_t(node.first + local)] = source_views[std::size_t(local)];
    State source(source_stored, logical_source, source_layout, source_values);
    StepAssembly main(contexts, workers, node);
    main.plan(words);
    workers.run([](Gpu& gpu) { gpu.enter(PhaseClock::step_layout); });
    auto snapshot = snapshot_destination(main, node.first);
    const auto& p = main.plans[std::size_t(node.first)];
    if (site.size() != p.site_elements || (!bra.empty() && bra.size() != p.bra_elements))
        throw std::invalid_argument("home step site or bra extent differs");
    GpuHomeStepFinal final;
    final.canonical = !bra.empty() ? snapshot.kept : plan::gpu_home_canonical_layout(snapshot.kept);
    final.cut = p.in.site + Word(!p.in.right);
    final.right = p.in.right != 0;
    final.classes = std::move(snapshot.classes);
    final.blocks = std::move(snapshot.blocks);
    final.slabs = std::move(snapshot.slabs);
    const auto final_layout = plan_final(final);
    workers.run([](Gpu& gpu) { gpu.enter(PhaseClock::wait); });
    if (final_layout.device.size() != std::size_t(node.G))
        throw std::invalid_argument("home step final layout returned a wrong local home count");
    std::vector<plan::GpuHomeLayoutView> output_views(std::size_t(node.R));
    for (int local = 0; local < node.G; ++local)
        output_views[std::size_t(node.first + local)] = final_layout.device[std::size_t(local)];
    std::vector<OperatorIdentity> nonpairs;
    for (const auto& member : final.canonical.members())
        if (!plan::pair_operator(member.identity.family))
            nonpairs.push_back(member.identity);
    std::sort(nonpairs.begin(), nonpairs.end());
    const auto compact =
        crossover ? trim_batched_layout(final.canonical, nonpairs) : BatchedLayout{};
    std::vector<double*> final_values;
    std::unique_ptr<State> destination;
    std::vector<plan::GpuHomeLayoutView> compact_views;
    if (crossover) {
        compact_views = main.physical_views(compact, orbitals);
        destination = temporary_state(main, compact, snapshot.kept, compact_views, node.first);
    } else {
        final_values = allocate_final();
        if (final_values.size() != contexts.size())
            throw std::invalid_argument("home step final allocator returned a wrong home count");
        destination = std::make_unique<State>(final.canonical, snapshot.kept, final_layout.host,
                                              final_values);
    }
    main.bind(site, bra, source, *destination, orbitals, input_views,
              crossover ? compact_views : output_views, crossover);
    main.run(source);
    double planning_seconds = main.planning_seconds;
    main.retire();
    BatchedLayout bare_stored, bare_logical;
    std::unique_ptr<State> bare_destination;
    if (crossover) {
        StepAssembly bare(contexts, workers, node);
        bare.plan(std::span(
            metadata.crossover_words.rows,
            std::size_t(metadata.crossover_words.count * metadata.crossover_words.width)));
        bare_logical = snapshot_destination(bare, node.first).kept;
        bare_stored = !bra.empty() ? bare_logical : plan::gpu_home_canonical_layout(bare_logical);
        const auto bare_views = bare.physical_views(bare_stored, orbitals);
        bare_destination = temporary_state(bare, bare_stored, bare_logical, bare_views, node.first);
        bare.bind(site, bra, source, *bare_destination, orbitals, input_views, bare_views);
        bare.run(source);
        planning_seconds += bare.planning_seconds;
        bare.retire();
    }
    if (release_source)
        release_source();
    if (crossover) {
        final_values = allocate_final();
        if (final_values.size() != contexts.size())
            throw std::invalid_argument("home step final allocator returned a wrong home count");
        State completed(final.canonical, snapshot.kept, final_layout.host, final_values);
        copy_nonpairs(workers, *destination, completed);
        destination->release(contexts);
        const auto conversion_logical = plan::gpu_home_step_bare_layout(bare_stored, metadata);
        State bare_source(bare_stored, conversion_logical, bare_destination->layout,
                          bare_destination->data);
        StepAssembly conversion(contexts, workers, node, StepOperation::conversion);
        conversion.plan(words);
        const auto bare_views = conversion.physical_views(bare_stored, orbitals);
        conversion.bind({}, {}, bare_source, completed, orbitals, bare_views, output_views);
        conversion.run(bare_source);
        planning_seconds += conversion.planning_seconds;
        conversion.retire();
        bare_destination->release(contexts);
        destination = std::make_unique<State>(final.canonical, snapshot.kept, final_layout.host,
                                              final_values);
    }
    if (metadata.in.phase_c.count) {
        StepAssembly completion(contexts, workers, node, StepOperation::completion);
        completion.plan(words);
        completion.bind({}, {}, *destination, *destination, orbitals, output_views, output_views);
        completion.run(*destination);
        planning_seconds += completion.planning_seconds;
        completion.retire();
    }
    std::vector<GpuHomeStepCounts> counts(std::size_t(node.G));
    for (int local = 0; local < node.G; ++local) {
        auto& context = *contexts[std::size_t(node.first + local)];
        for (Word stage = 0; stage < 3; ++stage)
            counts[std::size_t(local)].gemm_flops[stage] = double(context.gemm_flops[stage]);
        counts[std::size_t(local)].transient_bytes = std::size_t(context.peak);
        counts[std::size_t(local)].planning_seconds = planning_seconds;
        const auto live = context.program_memory;
        counts[std::size_t(local)].program_memory_bytes = {std::size_t(live.device_used),
                                                           std::size_t(live.pool_used),
                                                           std::size_t(live.pool_reserved)};
    }
    return counts;
}
} // namespace vibemaquis::gpu_run

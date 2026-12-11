#include "dmrg/backend/action_counts.hpp"
#include "dmrg/backend/cuda/gpu_bonds.hpp"
#include "dmrg/backend/cuda/gpu_home_device_action.cuh"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/plan/gpu_home_action_census.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <nvtx3/nvtx3.hpp>
#include <set>
#include <tuple>

namespace vibemaquis::gpu_run {
namespace gpu_home_action_detail {
struct Runtime {
    Node& node;
    Workers& workers;
    Word ranks;
    TransferClass kind = TransferClass::action_mix;
    PhaseClock::Phase phase = PhaseClock::mix_groups;
    std::vector<Context> contexts;
    std::vector<cudaStream_t> compute_streams, exchange_streams;
    Runtime(Node& n, Workers& w)
        : node(n), workers(w), ranks(Word(n.R)), contexts(n.G), compute_streams(n.G),
          exchange_streams(n.G) {
        workers.run([&](Gpu& gpu) {
            contexts[gpu.local] = {gpu.rank, gpu.stream, gpu.blas, &gpu.lanes, gpu.comm, &gpu};
            compute_streams[gpu.local] = gpu.stream;
            exchange_streams[gpu.local] = gpu.comm_stream;
        });
    }
    template <class F>
    void run(F&& f) {
        workers.run([&](Gpu& gpu) { f(contexts[gpu.local]); });
    }
    void synchronize() {
        run([&](Context& c) {
            cuda_detail::check(cudaStreamSynchronize(c.stream), "home synchronize");
            cuda_detail::check(cudaStreamSynchronize(exchange_streams[c.gpu->local]),
                               "home exchange synchronize");
        });
    }
    struct Copy {
        Word source, destination, elements;
        const double* from;
        double* to;
    };
    void allgather(std::span<const Word* const> from, std::span<Word* const> to, Word count) {
        if (!count)
            return;
        run([&](Context& c) {
            if (ranks == 1) {
                const plan::DeviceExecution x{c.stream};
                x.copy(to[c.rank], from[c.rank], Index(count * sizeof(Word)));
            } else {
                nc(ncclAllGather(from[c.rank], to[c.rank], count, ncclUint64, c.comm, c.stream),
                   "home planning key all-gather");
                c.gpu->transfer(TransferClass::action_mix)
                    .collective(Word(c.rank), c.gpu->physical_nodes, count, ranks);
            }
        });
    }
    void copy(std::span<const Copy> copies, std::span<const cudaStream_t> streams) {
        if (streams.size() != std::size_t(node.G))
            throw std::invalid_argument("home copy stream count differs");
        if (copies.empty())
            return;
        run([&](Context& c) {
            const auto stream = streams[c.gpu->local];
            if (stream == c.stream)
                c.gpu->enter(phase);

            nc(ncclGroupStart(), "home copies");
            for (const auto& p : copies) {
                if (!p.elements || p.source == p.destination)
                    continue;
                if (p.source == Word(c.rank)) {
                    c.gpu->transfer(kind).peer(p.source, p.destination, c.gpu->physical_nodes,
                                               p.elements * sizeof(double), 0);
                    nc(ncclSend(p.from, p.elements, ncclDouble, int(p.destination), c.comm, stream),
                       "home send");
                }
                if (p.destination == Word(c.rank)) {
                    c.gpu->transfer(kind).peer(p.destination, p.source, c.gpu->physical_nodes, 0,
                                               p.elements * sizeof(double));
                    nc(ncclRecv(p.to, p.elements, ncclDouble, int(p.source), c.comm, stream),
                       "home receive");
                }
            }
            nc(ncclGroupEnd(), "home copies end");
            if (stream == c.stream)
                c.gpu->enter(PhaseClock::wait);
        });
    }
};

} // namespace gpu_home_action_detail

std::vector<std::unique_ptr<ActionBond>>
prepare_actions(Node& node, Workers& workers, std::span<const Word> words,
                std::span<const plan::GpuHomeLayoutView> left,
                std::span<const plan::GpuHomeLayoutView> right,
                std::span<double* const> left_values, std::span<double* const> right_values,
                Word size, Word chunk) {
    using gpu_home_action_detail::Context;
    gpu_home_action_detail::Runtime runtime(node, workers);
    std::vector<std::unique_ptr<ActionBond>> states(runtime.ranks);
    if (!size || !chunk || words.empty() || left_values.size() != runtime.ranks ||
        right_values.size() != runtime.ranks || left.size() != std::size_t(runtime.node.G) ||
        right.size() != std::size_t(runtime.node.G))
        throw std::invalid_argument("home H.v has invalid vector or boundary extents");
    try {
        const plan::GpuHomeProgramView program(
            plan::gpu_home_word_section(words, plan::gpu_home_input_section));
        const auto header = program.table(0);
        if (header.size() != 5 || header[0] != runtime.ranks || header[1] != size ||
            header[2] != chunk)
            throw std::invalid_argument("home action input geometry differs");
        runtime.run([&](Context& c) {
            auto& state = states[c.rank];
            state = std::make_unique<ActionBond>(node, *c.gpu);
            state->storage[0] = left_values[c.rank];
            state->storage[1] = right_values[c.rank];
            gpu_home_action_detail::prepare_source(*state, words, left[c.gpu->local],
                                                   right[c.gpu->local], c);
        });
        gpu_home_action_detail::prepare_device_routes(runtime, states);
        runtime.run(
            [&](Context& c) { gpu_home_action_detail::capture_device_calls(*states[c.rank], c); });
        {
            const nvtx3::scoped_range phase{"gpu_home_action_cache"};
            gpu_home_action_detail::populate_device_caches(runtime, states);
        }
        {
            const nvtx3::scoped_range phase{"gpu_home_action_mixes"};
            gpu_home_action_detail::form_device_mixes(runtime, states);
        }
        {
            const nvtx3::scoped_range phase{"gpu_home_action_diagonal"};
            gpu_home_action_detail::prepare_device_diagonal(runtime, states);
        }
        runtime.run([&](Context& c) { states[c.rank]->source.reset(); });
    } catch (...) {
        runtime.synchronize();
        runtime.run([&](Context& c) { states[c.rank].reset(); });
        throw;
    }
    return states;
}
void ActionBond::apply() {
    cuda_detail::check(cudaMemsetAsync(output, 0, extent * sizeof(double), gpu.stream),
                       "clear H.v output");
    gpu.flops[PhaseClock::stage1] += flops[1];
    gpu.flops[PhaseClock::stage2] += flops[2];
    gpu.flops[PhaseClock::finals] += flops[3];
    graphs.launch(gpu.stream, [&](Word phase) {
        constexpr std::array<PhaseClock::Phase, 4> phases{PhaseClock::mixes, PhaseClock::stage1,
                                                          PhaseClock::stage2, PhaseClock::finals};
        gpu.enter(phases.at(phase));
    });
}
PlannedActionCounts ActionBond::counts() const {
    return share_counts(calls);
}
} // namespace vibemaquis::gpu_run

namespace vibemaquis::plan {
template NativeActionView native_action(const DeviceExecution&, const ActionPlan&,
                                        const ActionParts&, GpuHomeLayoutView, GpuHomeLayoutView,
                                        Word, Table, gpu_run::Arena&);
} // namespace vibemaquis::plan

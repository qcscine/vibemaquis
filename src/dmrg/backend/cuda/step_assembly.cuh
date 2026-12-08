#pragma once

#include "dmrg/backend/cuda/step_bond.cuh"
#include "dmrg/plan/gpu_home_step_layout.hpp"
#include "dmrg/plan/step_linear_geometry.hpp"
#include <chrono>

namespace vibemaquis::gpu_run::gpu_home_step_detail {

using Clock = std::chrono::steady_clock;

enum class StepOperation { renormalize, conversion, completion };

// Assembly owns bindings and arenas for the single native reuse executor.
struct StepAssembly {
    std::vector<std::unique_ptr<Context>>& contexts;
    Workers& workers;
    Node& node;
    StepOperation operation;
    std::vector<std::unique_ptr<StepArena>> tables, values, retained;
    std::vector<plan::StepPlan> plans;
    std::vector<std::unique_ptr<StepBond>> devices;
    double planning_seconds = 0;
    StepAssembly(std::vector<std::unique_ptr<Context>>& c, Workers& pool, Node& machine,
                 StepOperation kind = StepOperation::renormalize)
        : contexts(c), workers(pool), node(machine), operation(kind), tables(c.size()),
          values(c.size()), retained(c.size()), plans(c.size()), devices(c.size()) {}
    template <class F>
    void each_home(F&& f) {
        workers.run([&](Gpu& gpu) { f(Word(gpu.rank)); });
    }
    void plan(std::span<const Word> words) {
        const auto start = Clock::now();
        each_home([&](Word rank) {
            auto& c = *contexts[rank];
            c.enter();
            if (c.runtime_gpu)
                c.runtime_gpu->enter(PhaseClock::step_plan);
            tables[rank] = std::make_unique<StepArena>(c);
            values[rank] = std::make_unique<StepArena>(c);
            retained[rank] = std::make_unique<StepArena>(c);
            const plan::DeviceExecution x{c.stream};
            plans[rank] = operation == StepOperation::renormalize
                              ? plan::plan_step(x, words.data(), Index(words.size()), 1,
                                                plan::step_batch_cap, *tables[rank], true)
                              : plan::gpu_home_step_metadata(x, words, *tables[rank]);
            devices[rank] = std::make_unique<StepBond>(c, rank, Word(contexts.size()), plans[rank]);
            if (c.runtime_gpu)
                c.runtime_gpu->enter(PhaseClock::wait);
        });
        planning_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::vector<plan::GpuHomeLayoutView> physical_views(const BatchedLayout& stored,
                                                        Word orbitals) {
        std::vector<plan::GpuHomeLayoutView> result(contexts.size());
        each_home([&](Word rank) {
            const auto& c = *contexts[rank];
            c.enter();
            result[rank] = plan::gpu_home_layout(plan::DeviceExecution{c.stream}, stored, stored,
                                                 plans[rank].in.right != 0, orbitals,
                                                 Word(contexts.size()), {}, *tables[rank])
                               .layout;
        });
        return result;
    }
    void bind(std::span<const double> site, std::span<const double> bra, const State& source,
              const State& destination, Word orbitals,
              std::span<const plan::GpuHomeLayoutView> input = {},
              std::span<const plan::GpuHomeLayoutView> output = {}, bool compact = false) {
        const auto start = Clock::now();
        std::vector<plan::GpuHomeLayoutView> made_input, made_output;
        if (input.empty()) {
            made_input = physical_views(source.stored, orbitals);
            input = made_input;
        }
        if (output.empty()) {
            made_output = physical_views(destination.stored, orbitals);
            output = made_output;
        }
        each_home([&](Word rank) {
            auto& c = *contexts[rank];
            c.enter();
            const plan::DeviceExecution x{c.stream};
            if (c.runtime_gpu)
                c.runtime_gpu->enter(PhaseClock::step_prepare);
            auto& arena = *tables[rank];
            const auto& p = plans[rank];
            const auto stored_input = plan::copy_gpu_home_shape(x, source.stored, arena);
            const auto logical_input = plan::copy_gpu_home_shape(x, source.logical, arena);
            const auto in = plan::gpu_home_step_logical_layout(
                x, stored_input, logical_input, input[rank],
                plan::copy_gpu_home_alias_keys(x, source.logical, arena), p.in.right != 0, orbitals,
                false, arena);
            const auto stored_output = plan::copy_gpu_home_shape(x, destination.stored, arena);
            const auto logical_output = plan::copy_gpu_home_shape(x, destination.logical, arena);
            const auto out = plan::gpu_home_step_logical_layout(
                x, stored_output, logical_output, output[rank],
                plan::copy_gpu_home_alias_keys(x, destination.logical, arena), p.in.right != 0,
                orbitals, compact, arena);
            if (operation == StepOperation::renormalize) {
                StepArena scratch(c);
                const auto local = plan::step_local_geometry(
                    x, p, in, out, orbitals, rank, batch_elements, scratch, *retained[rank]);
                const auto& geometry = local.geometry;
                const auto& dispatch = geometry.dispatch;
                const auto& coefficients = geometry.members;
                const auto tiles =
                    plan::step_consumer_tiles(x, geometry, batch_elements, local.outputs, scratch);
                auto& step = *devices[rank];
                step.prepare_cache(dispatch, *values[rank]);
                step.prepare_reuse(coefficients, geometry, tiles, site, bra, source,
                                   destination.data[rank], scratch, *retained[rank], *values[rank]);
                plans[rank].rounds = step.p.rounds;
            } else {
                StepArena scratch(c);
                plan::StepCompleteOutputs outputs;
                const auto geometry =
                    plan::step_linear_geometry(x, p, logical_input, logical_output, in, out,
                                               operation == StepOperation::conversion, orbitals,
                                               rank, batch_elements, outputs, scratch);
                const auto members =
                    plan::step_linear_coefficients(x, geometry, rank, *retained[rank]);
                const auto tiles =
                    plan::step_consumer_tiles(x, geometry, batch_elements, outputs, scratch);
                auto& step = *devices[rank];
                step.cache = values[rank]->get<double>(0);
                step.prepare_reuse(members, geometry, tiles, {}, {}, source, destination.data[rank],
                                   scratch, *retained[rank], *values[rank]);
                plans[rank].rounds = step.p.rounds;
                step.transfer_kind = operation == StepOperation::conversion
                                         ? TransferClass::step_switch
                                         : TransferClass::step_complete;
            }
            {
                tables[rank].reset();
                devices[rank]->bind_values(*values[rank]);
            }
            if (c.runtime_gpu)
                c.runtime_gpu->enter(PhaseClock::wait);
        });
        planning_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }
    void run(const State& source) {
        // Gather, prefix, local rounds and drain must not allocate timing events during NCCL.
        each_home([&](Word rank) {
            auto& step = *devices[rank];
            step.gpu.enter();
            step.gpu.runtime_gpu->clock.reserve(step.exchange.rounds.size() + 3);
            step.gpu.runtime_gpu->exchange_clock.reserve(2);
        });
        // This cache exchange is pure NCCL/copies and completes before any cuBLAS submission.
        each_home([&](Word rank) { devices[rank]->gather_source(source); });
        each_home([&](Word rank) {
            auto& step = *devices[rank];
            step.gpu.enter();
            step.phase_a();
        });
        const auto local_round = [&](Word rank, Word frame) -> const plan::StepReductionRound* {
            const auto& rounds = devices[rank]->exchange.rounds;
            const auto at = std::lower_bound(rounds.begin(), rounds.end(), frame,
                                             [](const auto& r, Word f) { return r.frame < f; });
            return at != rounds.end() && at->frame == frame ? &*at : nullptr;
        };
        for (Word frame = 0; frame < Word(plans[std::size_t(node.first)].rounds); ++frame) {
            // Join so blocking CUDA calls see only NCCL work with every local peer posted.
            each_home([&](Word rank) {
                if (const auto* round = local_round(rank, frame)) {
                    devices[rank]->gpu.enter();
                    devices[rank]->issue_round(*round);
                }
            });
            each_home([&](Word rank) {
                if (const auto* round = local_round(rank, frame)) {
                    devices[rank]->gpu.enter();
                    devices[rank]->reduce_round(*round);
                }
            });
        }
        each_home([&](Word rank) {
            devices[rank]->gpu.enter();
            devices[rank]->drain();
        });
        State::sync(contexts);
    }
    void retire() {
        each_home([&](Word rank) {
            auto& c = *contexts[rank];
            c.enter();
            if (c.runtime_gpu)
                c.runtime_gpu->enter(PhaseClock::step_cleanup);
            devices[rank].reset();
            values[rank].reset();
            tables[rank].reset();
            retained[rank].reset();
            if (c.runtime_gpu)
                c.runtime_gpu->enter(PhaseClock::wait);
        });
    }
};
} // namespace vibemaquis::gpu_run::gpu_home_step_detail

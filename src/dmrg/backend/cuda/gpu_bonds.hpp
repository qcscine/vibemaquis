// One bond's action and step on one rank (plan, place, assemble, apply; plan, gather, compute) over
// states cut at slab-column starts across the ranks.
#pragma once

#include "base/text.hpp"
#include "dmrg/backend/action_counts.hpp"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/backend/cuda/gpu_tier.hpp"
#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/action_plan.hpp"
#include "dmrg/plan/action_share.hpp"
#include "dmrg/plan/home_routes.hpp"
#include "dmrg/plan/mix_plan.hpp"
#include "dmrg/plan/operand_homes.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_plan.hpp"
#include "dmrg/plan/step_share.hpp"

namespace vibemaquis::gpu_run {

// One bond's action on one rank. The constructor plans (tables only: the share, the slices, which
// pieces of both states the packed operands read from which rank, the distributed mix groups);
// premix() reads the incoming slices; move_operands() installs their work homes;
// place_homes() builds the calls and diagonal. Assembly-only buffers (a
// mix group's out arena, staging) share one transient region with the apply's vectors and scratch
// and the diagonal stacks.
struct ActionBond {
    Node& node;
    Gpu& gpu;
    plan::DeviceExecution x;
    Arena tables, values, transient;
    Word size = 0, state[2] = {0, 0}, slice[2] = {0, 0};
    Word extent = 0; // `size` rounded up to whole rank segments: what the collectives move
    std::vector<Word> cuts[2];
    std::array<plan::OperandHomes, 2> homes;
    bool homed = false;
    plan::ActionPlan planned;
    plan::ActionShare share;
    std::vector<plan::MixGroup> groups;
    std::vector<std::vector<Word>> need[2],
        needed_from_me[2]; // [side][rank]: pieces read, pieces given
    plan::ActionArenas arenas{};
    plan::Calls calls, diagonal_calls;
    double *own[2] = {nullptr, nullptr}, *packed[2] = {nullptr, nullptr}, *mix = nullptr,
           *diagonal = nullptr, *region = nullptr;
    Exchange packs_of[2];
    std::unique_ptr<Arena> move_stage, home_scratch;
    std::array<plan::HomeDeviceView, 2> device_homes;
    plan_gpu::ActionGraphs graphs;
    PlannedActionCounts counts; // this rank's work per apply

    // The action `words` plan on pair vectors of `vector_size` elements; its states lie over the
    // ranks at the slab-column cuts of the plan's slabs (cuts).
    // How a state is cut over the ranks: rule(side, slab rows, elements); none: plan::column_cuts.
    using CutRule = std::function<std::vector<Word>(int, const std::vector<Word>&, Word)>;
    ActionBond(Node& n, Gpu& d, std::span<const Word> words, Word vector_size,
               Pinned& planning_host, StorageTelemetry& telemetry, const CutRule& rule = {},
               int moving_side = 0)
        : node(n), gpu(d), x{d.stream}, tables(d.stream), values(d.stream), transient(d.stream),
          size(vector_size), extent((vector_size + Word(n.R) - 1) / Word(n.R) * Word(n.R)) {
        const int rank = gpu.rank, R = node.R;
        homed = R > 1;
        planned = plan::plan_action(x, words.data(), Index(words.size()), tables);
        const auto parts = plan::action_parts(x, planned, Word(R), tables);
        home_scratch = std::make_unique<Arena>(gpu.stream);
        plan::HomeDownloads home_downloads;
        const auto pinned = [&](Index bytes) -> void* {
            if (bytes == 0)
                return nullptr;
            const Word need = (Word(bytes) + sizeof(double) - 1) / sizeof(double);
            const Word reserve = Word(bytes) > planning_host.bytes
                                     ? std::max(need, planning_host.bytes / sizeof(double) * 2)
                                     : need;
            return planning_host.at_least(reserve, telemetry);
        };
        if (homed) {
            gpu.enter(PhaseClock::home_plan);
            homes = plan::work_homes(x, words, planned, parts, Word(R), moving_side, *home_scratch,
                                     &device_homes, &home_downloads);
            home_downloads.queue(x, pinned(home_downloads.bytes));
            gpu.enter(PhaseClock::plan);
        }
        share = plan::action_share(x, planned, parts, Word(rank), gpu.chunk, R > 1, tables, R > 1);
        if (homed) {
            home_downloads.finish();
            for (auto& h : homes) {
                h.blocks.resize(std::size_t(h.block_first.back()));
                h.run_end.resize(h.blocks.size());
            }
        }
        auto t = plan::mix_tables(x, planned);
        for (int s = 0; s < 2; ++s) {
            for (std::size_t q = 0; q + 6 <= t.slabs[s].size(); q += 6)
                state[s] =
                    std::max(state[s], t.slabs[s][q + 5] + t.slabs[s][q + 2] * t.slabs[s][q + 3] *
                                                               t.slabs[s][q + 4]);
            cuts[s] = rule ? rule(s, t.slabs[s], state[s])
                           : plan::column_cuts(t.slabs[s], state[s], Word(R));
            slice[s] = cuts[s][rank + 1] - cuts[s][rank];
        }
        // This rank's pack needs: per pack and slab column a contiguous range of its side's state.
        for (auto& n_ : need)
            n_.assign(R, {});
        const auto packs = x.read(share.packs, share.pack_count * 5);
        for (Index q = 0; q < share.pack_count; ++q) {
            const Word* p = packs.data() + q * 5;
            const Word side = p[0];
            const Word* sl = t.slabs[side].data() + p[1] * 6;
            const Word len = sl[2] * p[3];
            for (Word c = 0; c < sl[3]; ++c)
                split_by_owner(cuts[side], sl[5] + sl[2] * (p[2] + sl[4] * c), len, p[4] + len * c,
                               need[side]);
        }
        // Every rank's mix regions and needs.
        gpu.enter(PhaseClock::plan_exchange);
        std::vector<std::vector<Word>> mine{
            x.read(share.mix_regions, share.mix_region_count * 3),
            x.read(share.mix_region_at, share.mix_region_count + 1)};
        for (int s = 0; s < 2; ++s)
            mine.insert(mine.end(), need[s].begin(), need[s].end());
        const auto all = node.gather(gpu.local, flatten(mine));
        for (auto& g : needed_from_me)
            g.assign(R, {});
        for (int e = 0; e < R; ++e) {
            auto theirs = unflatten(all[e]);
            t.regions.push_back(std::move(theirs[0]));
            t.region_at.push_back(std::move(theirs[1]));
            for (int s = 0; s < 2; ++s)
                needed_from_me[s][e] =
                    std::move(theirs[2 + std::size_t(s) * R + std::size_t(rank)]);
        }
        gpu.enter(PhaseClock::plan_exchange);
        if (R > 1) // one rank's share computes its mixes itself
            groups = plan::mix_plan(t, cuts, Word(rank), plan::mix_group_cap);
    }

    // Mixes still read the incoming column slices; their scratch dies before relocation.
    void premix(double* left, double* right) {
        own[0] = left;
        own[1] = right;
        mix = values.get<double>(Index(plan::aligned(share.mix_elements) + extent));
        diagonal = mix + plan::aligned(share.mix_elements);
        if (node.R == 1)
            return;
        Arena stage(gpu.stream);
        Word out = 0;
        for (const auto& g : groups)
            out = std::max(out, g.out_elements);
        std::vector<Exchange> exchanges(groups.size());
        for (std::size_t k = 0; k < groups.size(); ++k) {
            const auto& g = groups[k];
            exchanges[k].build_device(gpu.rank, node.R, g.send, g.receive, plan::exchange_stage_cap,
                                      std::max(g.out_elements, share.mix_elements), nullptr,
                                      nullptr, values, x, TransferClass::action_mix);
        }
        double* buffer = stage.get<double>(Index(out + plan::exchange_staging(Word(node.R), 2U)));
        for (std::size_t k = 0; k < groups.size(); ++k) {
            const auto& g = groups[k];
            auto* rows = values.get<Word>(Index(g.gemms.size()));
            x.copy(rows, g.gemms.data(), Index(g.gemms.size() * sizeof(Word)));
            auto c = plan::mix_group_calls(x, rows,
                                           Index(g.gemms.size() / plan::action_detail::gemm_words),
                                           left, right, planned.weights, buffer, tables);
            auto& exchange = exchanges[k];
            exchange.sendbuf = buffer + out;
            exchange.recvbuf = buffer + out + plan::exchange_peer_slots * plan::exchange_stage_cap;
            const auto n = node.agree(gpu.local, exchange.batches.size());
            gpu.enter(PhaseClock::mix_groups);
            plan_gpu::fan_out(c, gpu.lanes, 0U, 0U);
            exchange.copy_self(buffer, mix, gpu.stream);
            run_batches(
                n, {&exchange}, [&](std::size_t) { return buffer; },
                [&](std::size_t) { return mix; }, gpu, node.R);
        }
        x.sync();
    }

    void plan_moves() {
        gpu.enter(PhaseClock::home_move_plan);
        move_stage = std::make_unique<Arena>(gpu.stream);
        for (int s = 0; s < 2; ++s) {
            Arena routing(gpu.stream);
            const auto lists = plan::exchange_lists(x, needed_from_me[s], need[s], routing);
            const auto read = plan::ExchangeListRoutes{lists}.pieces(x, routing);
            const auto* bounds = plan::route_table(x, cuts[s], routing);
            const auto unread =
                plan::UnreadHomeRoutes{device_homes[s], bounds, Index(homes[s].blocks.size()),
                                       Word(gpu.rank), Word(node.R)}
                    .pieces(x, routing);
            packs_of[s].build_routes(
                gpu.rank, node.R, plan::JoinedExchangeRoutes{read, unread, Word(node.R)},
                plan::exchange_stage_cap, state[s], nullptr, nullptr, values, x,
                s == 0 ? TransferClass::action_pack_left : TransferClass::action_pack_right);
        }
        home_scratch.reset();
        auto* buffer = move_stage->get<double>(Index(plan::exchange_staging(Word(node.R), 2U)));
        for (auto& exchange : packs_of) {
            exchange.sendbuf = buffer;
            exchange.recvbuf = buffer + plan::exchange_peer_slots * plan::exchange_stage_cap;
        }
    }

    void move_operands(double* left, double* right) {
        packed[0] = left;
        packed[1] = right;
        gpu.enter(PhaseClock::packs);
        for (int s = 0; s < 2; ++s) {
            const auto n = node.agree(gpu.local, packs_of[s].batches.size());
            packs_of[s].copy_self(own[s], packed[s], gpu.stream);
            run_batches(
                n, {&packs_of[s]}, [&](std::size_t) { return own[s]; },
                [&](std::size_t) { return packed[s]; }, gpu, node.R);
        }
        x.sync();
        move_stage.reset();
    }

    void place_homes() {
        const auto sizes = plan::action_buffers(share, extent);
        region = transient.get<double>(Index(sizes.transient));
        arenas = plan::ActionArenas{region,
                                    region + extent,
                                    packed[0],
                                    packed[1],
                                    region + 2 * extent,
                                    region + 2 * extent + share.partial_elements,
                                    share.weights,
                                    mix};
        calls = plan::action_calls(x, share, arenas, tables);
        counts = share_counts(calls);
        diagonal_calls = plan::diagonal_calls(x, share, region, region + share.diagonal_scratch[0],
                                              diagonal, tables);
        gpu.enter(PhaseClock::mixes);
        cuda_detail::check(cudaMemsetAsync(diagonal, 0, extent * sizeof(double), gpu.stream),
                           "clear");
        plan_gpu::prepare_action(share, calls, arenas, diagonal_calls, region,
                                 region + share.diagonal_scratch[0], gpu.lanes);
    }

    void capture() { graphs.capture(share, calls, gpu.lanes); }
    // The apply reads the whole input vector at input() and adds this rank's partial sums into the
    // whole output().
    [[nodiscard]] double* input() const { return arenas[plan::action_detail::input_arena]; }
    [[nodiscard]] double* output() const { return arenas[plan::action_detail::output_arena]; }
    void apply() {
        cuda_detail::check(cudaMemsetAsync(output(), 0, extent * sizeof(double), gpu.stream),
                           "clear output");
        constexpr std::array<PhaseClock::Phase, 4> stages{PhaseClock::idle, PhaseClock::stage1,
                                                          PhaseClock::stage2, PhaseClock::finals};
        graphs.launch(gpu.stream, [&](Word phase) { gpu.enter(stages[phase]); });
        // Once per apply, not per chunk.
        gpu.flops[PhaseClock::stage1] += counts.stage1;
        gpu.flops[PhaseClock::stage2] += counts.stage2;
        gpu.flops[PhaseClock::finals] += counts.finals;
    }
};

// One bond's step on one rank, in three calls so the source slice can go before the step's own
// buffers exist: the constructor plans (tables, the gathered source's buffer and staging),
// gather() moves the source sub-slabs this rank reads from the ranks holding the source (the
// moving state, in slices at `source_cuts`) through a bounded Exchange, prepare() places the
// step's buffers and lists its calls, compute() runs phase A and the destination rounds,
// double-buffered: round r computes while round r - 1's partial reduces to the destination's
// owners (one ncclReduce per owner) on the comm stream. The destination is a state in stored
// (canonical) form: its owners' slices are `destination_cuts` (cuts of the full state it expands
// to) scaled to its extent. Empty cuts: equal segments.
struct StepBond {
    Node& node;
    Gpu& gpu;
    plan::DeviceExecution x;
    Arena tables, values;
    plan::StepPlan p;
    plan::StepShare share;
    plan::StepCalls calls[2];
    std::vector<Word> a_dense, c_dense, cuts, dcuts;
    Word source = 0;
    double *site = nullptr, *bra = nullptr, *packs = nullptr, *operands = nullptr, *local = nullptr,
           *temporaries = nullptr, *partial[2] = {nullptr, nullptr};
    Exchange gather;
    std::size_t batches = 0;
    cudaEvent_t computed[2] = {}, reduced[2] = {};

    static std::vector<Word> equal_cuts(Word elements, int R) {
        std::vector<Word> c(R + 1, elements);
        for (int e = 0; e < R; ++e)
            c[e] = std::min(elements, Word(e) * ((elements + R - 1) / R));
        return c;
    }

    // `source_rule(slab rows, extent)`: the source's cuts when `source_cuts` is empty (none: equal
    // segments). `fold_every_fit`: fold every dense phase-A item that fits (small cases).
    StepBond(
        Node& n, Gpu& d, std::span<const Word> words, std::vector<Word> source_cuts,
        std::vector<Word> destination_cuts,
        const std::function<std::vector<Word>(const std::vector<Word>&, Word)>& source_rule = {},
        bool fold_every_fit = false, bool local_outputs = false,
        const plan::OperandHomes* homes = nullptr)
        : node(n), gpu(d), x{d.stream}, tables(d.stream), values(d.stream),
          cuts(std::move(source_cuts)), dcuts(std::move(destination_cuts)) {
        const int rank = gpu.rank, R = node.R;
        p = plan::plan_step(x, words.data(), Index(words.size()), Word(local_outputs ? 1 : R),
                            plan::step_round_cap, tables, fold_every_fit);
        share = plan::step_share(x, p, Word(local_outputs ? 0 : rank), tables);
        const auto slabs = x.read(p.in.source_slabs.rows, p.in.source_slabs.count * 6);
        for (Index q = 0; q < p.in.source_slabs.count; ++q) {
            const Word* sl = slabs.data() + q * 6;
            source = std::max(source, sl[5] + sl[2] * sl[4] * sl[3]);
        }
        if (cuts.empty())
            cuts = source_rule ? source_rule(slabs, source) : equal_cuts(source, R);
        if (cuts.back() < source)
            throw std::runtime_error("step source extent " + std::to_string(source) +
                                     " beyond the source state's " + std::to_string(cuts.back()));
        if (dcuts.empty())
            dcuts = equal_cuts(p.destination.elements, R);
        const double scale =
            double(p.destination.elements) / double(std::max<Word>(dcuts.back(), 1));
        for (auto& c : dcuts)
            c = Word(double(c) * scale);
        dcuts.back() = p.destination.elements;
        if (homes != nullptr && !homes->empty()) {
            Arena routing(gpu.stream);
            plan::SourceHomeRoutes routes;
            routes.homes = plan::place_homes(x, *homes, routing);
            routes.slabs = p.in.source_slabs.rows;
            routes.slab_count = p.in.source_slabs.count;
            routes.first = p.source_range_first;
            routes.count = p.source_range_count;
            routes.rank = Word(rank);
            routes.ranks = Word(R);
            if (local_outputs) {
                const auto sub = x.read(share.source_sub, p.in.source_slabs.count * 3);
                const auto all = node.gather(gpu.local, sub);
                std::vector<Word> flat;
                for (const auto& list : all)
                    flat.insert(flat.end(), list.begin(), list.end());
                routes.sub = plan::route_table(x, flat, routing);
            }
            gpu.enter(PhaseClock::step_exchange);
            gather.build_routes(rank, R, routes, plan::exchange_stage_cap, source, nullptr, nullptr,
                                values, x, TransferClass::step_source);
        } else {
            const auto sub = x.read(share.source_sub, p.in.source_slabs.count * 3);
            std::vector<std::vector<Word>> mine(R);
            for (Index q = 0; q < p.in.source_slabs.count; ++q) {
                const Word* sl = slabs.data() + q * 6;
                const Word* s = sub.data() + q * 3;
                const Word height = sl[2] * s[2];
                if (height != 0U)
                    for (Word c = 0; c < sl[3]; ++c)
                        copy_plan::split_by_owner(cuts, sl[5] + sl[2] * (s[1] + sl[4] * c), height,
                                                  s[0] + height * c, mine);
            }
            gpu.enter(PhaseClock::step_exchange);
            const auto all = node.gather(gpu.local, flatten(mine));
            std::vector<std::vector<Word>> send(R);
            for (int e = 0; e < R; ++e)
                if (e != rank)
                    send[e] = unflatten(all[e])[rank];
            gather.build(rank, R, send, mine, plan::exchange_stage_cap, nullptr, nullptr, values, x,
                         TransferClass::step_source);
            x.sync();
        }
        // Route-planning scratch is gone before the gathered values are allocated.
        local = values.get<double>(Index(plan::step_buffers(p, share, Word(R), false).gathered));
        double* stage = local + plan::aligned(share.source_elements);
        gather.sendbuf = R > 1 ? stage : nullptr;
        gather.recvbuf =
            R > 1 ? stage + plan::exchange_peer_slots * plan::exchange_stage_cap : nullptr;
        for (int i = 0; i < 2; ++i) {
            cuda_detail::check(cudaEventCreateWithFlags(&computed[i], cudaEventDisableTiming),
                               "event");
            cuda_detail::check(cudaEventCreateWithFlags(&reduced[i], cudaEventDisableTiming),
                               "event");
        }
        a_dense =
            x.read(share.phase_a.dense, share.phase_a.dense_count * plan::step_detail::dense_words);
        c_dense = x.read(p.phase_c.dense, p.phase_c.dense_count * plan::step_detail::dense_words);
        batches = node.agree(gpu.local, gather.batches.size());
    }
    StepBond(const StepBond&) = delete;
    StepBond& operator=(const StepBond&) = delete;
    ~StepBond() {
        (void)cudaStreamSynchronize(gpu.comm_stream);
        for (int i = 0; i < 2; ++i) {
            (void)cudaEventDestroy(computed[i]);
            (void)cudaEventDestroy(reduced[i]);
        }
    }
    [[nodiscard]] Word destination_slice() const { return dcuts[gpu.rank + 1] - dcuts[gpu.rank]; }
    // The destination's owners' slices exactly (before compute).
    void set_destination(std::vector<Word> destination_cuts) {
        dcuts = std::move(destination_cuts);
    }

    // The source sub-slabs this rank reads, from `own` (its source slice) and the other ranks';
    // `own` is free for reuse once this is enqueued (stream order).
    void gather_source(const double* own) {
        gather.copy_self(own, local, gpu.stream);
        run_batches(
            batches, {&gather}, [&](std::size_t) { return own; },
            [&](std::size_t) { return local; }, gpu, node.R);
    }
    // The step's buffers (site, packs, operands, temporaries, two round partials) and calls, on the
    // site's blocks (`site`, concatenated column-major) and, for a transition's stage 2, the bra's
    // (`bra`; empty: the site's).
    void prepare(std::span<const double> site_values, std::span<const double> bra_values) {
        if (bra_values.empty() && p.in.bra_blocks.rows != p.in.site_blocks.rows)
            throw std::invalid_argument("rectangular step requires bra values: the bra block list "
                                        "differs from the site block list (" +
                                        vm::base::text(p.in.site_blocks.count) + " site blocks, " +
                                        vm::base::text(p.in.bra_blocks.count) +
                                        " bra blocks) (GPU step)");
        if (site_values.size() != p.site_elements ||
            (!bra_values.empty() && bra_values.size() != p.bra_elements))
            throw std::logic_error("planned step site values have the wrong size: got " +
                                   vm::base::text(site_values.size()) + " site values (expected " +
                                   vm::base::text(p.site_elements) + ") and " +
                                   vm::base::text(bra_values.size()) + " bra values (expected " +
                                   vm::base::text(p.bra_elements) + " or none)");
        if (site != nullptr) {
            x.copy(site, site_values.data(), Index(site_values.size_bytes()));
            if (!bra_values.empty())
                x.copy(bra, bra_values.data(), Index(bra_values.size_bytes()));
            plan_gpu::step_values(p, site, bra, packs, operands, gpu.stream);
            return;
        }
        // Prepared as plan::step_buffers sizes it.
        const bool transition = !bra_values.empty();
        double* next = values.get<double>(
            Index(plan::step_buffers(p, share, Word(node.R), transition).prepared));
        const auto take = [&](Word elements) {
            return std::exchange(next, next + plan::aligned(elements));
        };
        const auto upload =
            [&](std::span<const double> v) { // pageable: staged before the call returns
                double* d = take(v.size());
                cuda_detail::check(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(double),
                                                   cudaMemcpyHostToDevice, gpu.stream),
                                   "upload site");
                return d;
            };
        site = upload(site_values);
        bra = transition ? upload(bra_values) : site;
        packs = take(p.pack_elements);
        operands = take(p.operand_elements);
        temporaries = take(share.temporary_elements);
        for (auto& pt : partial)
            pt = take(p.round_extent);
        plan_gpu::step_values(p, site, bra, packs, operands, gpu.stream);
        for (int b = 0; b < 2; ++b)
            calls[b] = plan::step_calls(x, share, packs, operands, local, temporaries, partial[b],
                                        plan::step_batch_cap, tables);
    }
    // Phase A and the rounds into `out` (this rank's destination slice).
    void compute(double* out,
                 const std::function<void(Index, const double*, Word, Word)>& consume = {}) {
        const int R = node.R;
        const auto stream = gpu.stream;
        gpu.enter(consume ? PhaseClock::white : PhaseClock::step_phase_a);
        // Destination elements no round covers stay zero; the comm stream sees the clear first.
        if (!consume) {
            cuda_detail::check(
                cudaMemsetAsync(out, 0, destination_slice() * sizeof(double), stream), "clear");
            cuda_detail::check(cudaEventRecord(reduced[1], stream), "record");
            cuda_detail::check(cudaStreamWaitEvent(gpu.comm_stream, reduced[1], 0), "wait");
        }
        const auto* weights = reinterpret_cast<const double*>(p.in.weights.rows);
        cuda_detail::check(cudaMemsetAsync(temporaries, 0, share.temporary_elements * 8, stream),
                           "clear");
        if (share.phase_a.combo_count != 0)
            plan_gpu::combine<<<plan_gpu::blocks(share.phase_a.combo_count), 128, 0, stream>>>(
                share.phase_a.combos, share.phase_a.terms, local, temporaries, false);
        plan_gpu::dense_gemms(a_dense, 0, share.phase_a.dense_count, weights, local, temporaries,
                              gpu.blas);
        gpu.enter(consume ? PhaseClock::white : PhaseClock::step_rounds);
        for (Index r = 0; r < p.rounds; ++r) {
            const int b = int(r % 2);
            const auto round = std::size_t(r);
            const Word begin = p.round_begin[round], elements = p.round_end[round] - begin;
            if (r >= 2 && !consume)
                cuda_detail::check(cudaStreamWaitEvent(stream, reduced[b], 0), "wait");
            cuda_detail::check(cudaMemsetAsync(partial[b], 0, elements * 8, stream), "clear");
            plan_gpu::launch_step(calls[b], gpu.blas, Word(r));
            const Index d0 = p.phase_c_dense_first[round], c0 = p.phase_c_combo_first[round];
            plan_gpu::dense_gemms(c_dense, d0, p.phase_c_dense_first[round + 1] - d0, weights,
                                  partial[b], partial[b], gpu.blas);
            if (const Index combos = p.phase_c_combo_first[round + 1] - c0)
                plan_gpu::combine<<<plan_gpu::blocks(combos), 128, 0, stream>>>(
                    p.phase_c.combos + c0 * 6, p.phase_c.terms, partial[b], partial[b], true);
            if (consume) {
                consume(r, partial[b], begin, elements);
                continue;
            }
            cuda_detail::check(cudaEventRecord(computed[b], stream), "record");
            cuda_detail::check(cudaStreamWaitEvent(gpu.comm_stream, computed[b], 0), "wait");
            gpu.reduction_clock.mark(gpu.comm_stream, PhaseClock::reduce);
            nc(ncclGroupStart(), "group");
            for (int e = 0; e < R; ++e) {
                const Word lo = std::max(begin, dcuts[e]),
                           hi = std::min(begin + elements, dcuts[e + 1]);
                if (lo < hi) {
                    gpu.transfer(TransferClass::step_reduce)
                        .collective(std::size_t(gpu.rank), gpu.physical_nodes, hi - lo,
                                    std::size_t(e));
                    nc(ncclReduce(partial[b] + (lo - begin), out + (lo - dcuts[e]), hi - lo,
                                  ncclDouble, ncclSum, e, gpu.comm, gpu.comm_stream),
                       "reduce");
                }
            }
            nc(ncclGroupEnd(), "group end");
            gpu.reduction_clock.mark(gpu.comm_stream, PhaseClock::idle);
            cuda_detail::check(cudaEventRecord(reduced[b], gpu.comm_stream), "record");
        }
        gpu.enter(consume ? PhaseClock::white : PhaseClock::step_drain);
        if (!consume)
            for (int b = 0; b < 2; ++b)
                cuda_detail::check(cudaStreamWaitEvent(stream, reduced[b], 0), "wait");
    }
};

} // namespace vibemaquis::gpu_run

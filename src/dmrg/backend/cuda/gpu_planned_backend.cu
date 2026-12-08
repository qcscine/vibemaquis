#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"

#include "base/cuda_check.hpp"
#include "dmrg/backend/action_counts.hpp"
#include "dmrg/backend/cuda/device_davidson.hpp"
#include "dmrg/backend/cuda/gpu_bonds.hpp"
#include "dmrg/backend/cuda/gpu_copies.hpp"
#include "dmrg/backend/cuda/gpu_factorization.hpp"
#include "dmrg/backend/cuda/gpu_tier.hpp"
#include "dmrg/backend/member_products.hpp"
#include "dmrg/backend/step_density.hpp"
#include "dmrg/backend/stored_states.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/batched_cut_plan.hpp"

#include <source_location>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>

namespace vibemaquis {
namespace {

using namespace gpu_run;

// Waits for a background copy whose outcome no longer matters (its state was dropped, or the
// engine is ending); its error, if any, is discarded rather than thrown from a destructor.
void settle(std::future<void>& copy) noexcept {
    if (!copy.valid())
        return;
    try {
        copy.get();
    } catch (...) {
    }
}

class Engine;

// A state's values: on the host (load), in slices on the GPUs at `cuts`, (kept) in the tiers, or
// pending: an expansion of another state's slices (`blocks`), copied when a consumer cuts it.
// Layouts derived from a full layout (trimmed, canonical, read) inherit its ownership: each slab
// column lies where the full layout's same slab column lies (`full_rows` cut at `full_cuts`).
// What an inner product's copies received from other ranks.
struct CopyTally {
    Word elements = 0, pieces = 0;
};

struct Values final : PlannedValues, std::enable_shared_from_this<Values> {
    Engine* backend = nullptr;
    Word elements = 0;
    plan::OperandHomes homes;
    std::vector<Word> cuts;
    std::vector<double*> slice; // per local GPU
    std::vector<double> host;
    std::vector<Word> full_rows, full_cuts;
    Word full_elements = 0;
    std::shared_ptr<Values> pending; // the expanded state's source
    std::vector<Word> blocks;
    bool kept = false;       // in every GPU's store (`tickets`, one per local GPU) until read
    bool ahead = false;      // kept and being read ahead: its slices come into every GPU's `ahead`
    std::uint64_t order = 0; // the keeps' order (a sweep reads the newest unread first)
    std::vector<StoredStates::Ticket> tickets;
    ~Values() override;
};

Values& values_of(const PlannedValues& v) {
    return const_cast<Values&>(static_cast<const Values&>(v));
}

// The planned work on the GPUs of every process: one thread per local GPU, NCCL between all ranks'
// GPUs; states in slices at slab-column cuts, distributed mixes, bounded staging, stored states in
// host memory and files; the local solve in device Davidson over the ranks' row segments.
class Engine {
public:
    Engine(const std::vector<std::size_t>& devices, vm::execution::Communicator* ranks,
           std::size_t host_budget, std::size_t chunk_elements, bool fold_every_fit,
           const std::filesystem::path& scratch_dir)
        : node_(devices, ranks), workers_(node_), local_(std::size_t(node_.G)),
          fold_every_fit_(fold_every_fit) {
        std::optional<dmrg_detail::Timeline::Scope> timing(std::in_place,
                                                           dmrg_detail::Segment::device_handles);
        // Each GPU's stored slices: its share of the host budget, then files.
        const auto host = host_budget / std::size_t(node_.G);
        for (auto& g : local_)
            g.tier = std::make_unique<StoredStates>(host, scratch_dir);
        try {
            chunk_ = ~Word{0};
            workers_.run([&](Gpu& gpu) {
                auto& g = local_[std::size_t(gpu.local)];
                cuda_detail::check(cublasCreate(&g.vectors), "create vector handle");
                cuda_detail::check(cublasSetStream(g.vectors, gpu.stream), "vector stream");
                const std::lock_guard<std::mutex> hold(lock_);
                chunk_ = std::min(chunk_, gpu.chunk);
            });
            if (chunk_elements != 0U)
                chunk_ = chunk_elements;
            workers_.run(
                [&](Gpu& gpu) { gpu.chunk = chunk_; }); // the planner's chunk, on every GPU
            timing.emplace(dmrg_detail::Segment::device_factorizations);
            for (std::size_t lane = 0; lane < device_factorizations_per_gpu; ++lane)
                for (const auto ordinal : devices) {
                    factorizations_.push_back(std::make_unique<GpuFactorization>(int(ordinal)));
                    providers_.push_back(factorizations_.back().get());
                }
            timing.emplace(dmrg_detail::Segment::device_capacity);
            capacity_.resize(std::size_t(node_.R));
            workers_.run([&](Gpu& gpu) {
                cuda_detail::check(cudaDeviceSynchronize(), "capacity synchronize");
                std::size_t free = 0U, total = 0U;
                cuda_detail::check(cudaMemGetInfo(&free, &total), "device capacity");
                const auto all = node_.gather(gpu.local, {Word(free)});
                if (gpu.local == 0)
                    for (std::size_t d = 0; d < all.size(); ++d)
                        capacity_[d] = all[d][0];
            });
        } catch (...) { // the vector handles made so far; the members release the rest
            try {
                workers_.run([&](Gpu& gpu) {
                    auto& g = local_[std::size_t(gpu.local)];
                    if (g.vectors != nullptr)
                        (void)cublasDestroy(g.vectors);
                    g.vectors = nullptr;
                });
            } catch (...) {
            }
            throw;
        }
    }
    ~Engine() {
        std::optional<dmrg_detail::OperationRegion> timing(std::in_place,
                                                           OperationDetail::cleanup_gpu_work);
        const cuda_detail::CurrentDevice restore;
        held_[0] = held_[1] = nullptr;
        workers_.run([&](Gpu& gpu) {
            auto& g = local_[std::size_t(gpu.local)];
            g.action.reset();
            g.scratch.reset();
            g.segments.reset();
            settle(g.storing);
            settle(g.prefetching);
            (void)cublasDestroy(g.vectors);
            (void)cudaStreamSynchronize(gpu.stream);
        });
        timing.emplace(OperationDetail::cleanup_factorizations);
        factorizations_.clear();
        timing.emplace(OperationDetail::cleanup_host);
        (void)cudaFreeHost(dot_results_);
        vector_.reset();
        local_.clear();
    }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void release(Values& v);

    PlannedHandle load(std::vector<double> values) {
        auto v = make(Word(values.size()), {});
        v->host = std::move(values);
        return v;
    }
    PlannedStepResult step(std::span<const std::uint64_t> words, std::span<const double> site,
                           PlannedHandle source, std::span<const double> bra);
    ReducedBlockMatrix step_density(std::span<const std::vector<std::uint64_t>> words,
                                    std::span<const std::vector<double>> sites,
                                    std::span<const double> weights, std::span<const double> bra,
                                    PlannedHandle source, ReducedBlockMatrix density, double noise);
    PlannedHandle trim(const PlannedValues& values, const BatchedLayout& from,
                       const BatchedLayout& to);
    void keep(const PlannedHandle& stored);
    PlannedHandle expand(const PlannedValues& stored, const BatchedAdjointExpansion& expansion);
    void prefetch_before(std::uint64_t order);
    std::vector<double> inner_products(const PlannedValues& left, const BatchedLayout& left_layout,
                                       const PlannedValues& right,
                                       const BatchedLayout& right_layout,
                                       std::span<const MemberPair> pairs);
    void prepare(std::span<const std::uint64_t> words, PlannedHandle left, PlannedHandle right,
                 const Su2PairCoupledBasis& basis, int moving_side);
    BatchedSolve solve(std::span<const std::vector<double>> initial,
                       std::span<const std::vector<double>> constraints,
                       const solver::EigensolverConfiguration& configuration,
                       const std::function<void(const std::function<void()>&)>& account_apply);
    void apply(std::span<const double> input, std::span<double> output);
    std::vector<double> diagonal();
    PlannedActionCounts counts() const { return counts_; }
    // Disk traffic: this process's so far, plus the other processes' at the last take_report
    // (a collective).
    PlannedStatistics statistics() const {
        auto out = statistics_;
        out.disk_spilled_bytes = others_written_;
        out.disk_read_bytes = others_read_;
        for (const auto& g : local_) {
            const auto [written, read] = g.tier->disk_totals();
            out.disk_spilled_bytes += written;
            out.disk_read_bytes += read;
        }
        return out;
    }
    PlannedReport take_report();
    const std::vector<std::size_t>& capacities() const { return capacity_; }
    void release_free_memory() {
        workers_.run([](Gpu& gpu) {
            cuda_detail::check(cudaDeviceSynchronize(), "pool synchronize");
            cuda_detail::check(cudaMemPoolTrimTo(gpu.pool, 0U), "trim pool");
        });
    }
    std::span<const DenseFactorizationProvider* const> providers() const { return providers_; }
    std::size_t devices() const { return std::size_t(node_.R); }
    std::size_t chunk_elements() const { return chunk_; }
    // Ends a call: every GPU outside the engine until the next.
    void leave() {
        workers_.run([](Gpu& gpu) { gpu.enter(PhaseClock::idle); });
    }
    void synchronize() {
        workers_.run(
            [](Gpu& gpu) { cuda_detail::check(cudaStreamSynchronize(gpu.stream), "synchronize"); });
    }

private:
    std::vector<std::size_t> capacity_;
    struct Local {
        std::unique_ptr<StoredStates> tier; // this GPU's slices of the kept states
        Pinned out;                         // a kept slice's download, kept in the tier from there
        Pinned planning_host;               // reused metadata downloads piggyback planner reads
        Pinned in;                          // a read slice (or one read ahead), uploaded from there
        std::future<void> storing;          // that keep
        std::future<void> prefetching;      // a read ahead into `in`
        StorageTelemetry spill; // worker waits and staging growth since the previous report
        std::size_t storing_bytes = 0U, prefetch_bytes = 0U;
        std::unique_ptr<ActionBond> action;
        std::unique_ptr<Arena> segments; // the prepared action's diagonal segment
        std::unique_ptr<Arena> scratch;  // one solve's or apply's vectors, replaced by the next
        double* diagonal = nullptr;
        cublasHandle_t vectors = nullptr;
        // The largest action, step and solve allocations since the last report (bytes).
        std::size_t action_bytes = 0, step_bytes = 0, solve_bytes = 0;
    };
    // `v`'s slices on the GPUs at `cuts` (moving them if they lie elsewhere); on worker `gpu`.
    double* at_cuts(Gpu& gpu, Values& v, const std::vector<Word>& cuts);
    // This rank's slice, at `cuts`, of `blocks` (words) copied out of `source` (all ranks call).
    // With `tally` (the inner products'), it marks the pair_* phases and adds what it received
    // from other ranks: elements and exchange pieces.
    double* copy_part(Gpu& gpu, const Values& source, const std::vector<Word>& blocks,
                      const std::vector<Word>& cuts,
                      TransferClass transfer = TransferClass::boundary_expand,
                      CopyTally* tally = nullptr);
    void release_mine(Values& v, Gpu& gpu) { // on that GPU's worker
        if (v.slice[std::size_t(gpu.local)] != nullptr)
            cuda_detail::check(cudaFreeAsync(v.slice[std::size_t(gpu.local)], gpu.stream), "free");
        v.slice[std::size_t(gpu.local)] = nullptr;
    }
    std::shared_ptr<Values> make(Word elements, std::vector<Word> cuts) {
        auto v = std::make_shared<Values>();
        v->backend = this;
        v->elements = elements;
        v->cuts = std::move(cuts);
        v->slice.assign(std::size_t(node_.G), nullptr);
        return v;
    }
    // The prepared action's row segment of this rank: [lo, hi) of the pair vector.
    [[nodiscard]] std::pair<Word, Word> segment(int rank) const {
        return {std::min<Word>(size_, Word(rank) * segment_),
                std::min<Word>(size_, Word(rank + 1) * segment_)};
    }
    // A pair vector in batched order from every rank's segment (`parts[l]`, this process's).
    std::vector<double> whole(const std::vector<const double*>& parts);

    Node node_;
    Workers workers_;
    std::vector<Local> local_;
    std::mutex lock_;
    bool fold_every_fit_ = false;
    Word chunk_ = 0;
    std::vector<std::unique_ptr<GpuFactorization>> factorizations_;
    std::vector<const DenseFactorizationProvider*> providers_;
    std::unique_ptr<BatchedPairVector> vector_; // the prepared action's pair vector
    PlannedHandle held_[2];                     // one rank: the states its applies read in place
    Word size_ = 0, segment_ = 0;
    double* dot_results_ = nullptr;
    std::size_t dot_capacity_ = 0;
    PlannedActionCounts counts_;
    PlannedStatistics statistics_;
    double apply_flops_ = 0.0; // the prepared action's per apply, over the ranks
    std::size_t others_written_ = 0, others_read_ = 0; // other processes' files, at the last report
    std::uint64_t kept_count_ = 0;
    std::vector<std::weak_ptr<Values>> kept_; // the kept states, in order
    std::weak_ptr<Values> ahead_;             // the one read ahead

    friend struct Values;
};

Values::~Values() {
    if (backend != nullptr) {
        backend->release(*this); // its tickets free what is still stored
    }
}

void Engine::release(Values& v) { // from any thread: its current device is kept
    const cuda_detail::CurrentDevice restore;
    for (int l = 0; l < node_.G; ++l)
        if (v.slice[std::size_t(l)] != nullptr) {
            cuda_detail::check(cudaSetDevice(node_.devices[std::size_t(l)]), "select device");
            (void)cudaFreeAsync(v.slice[std::size_t(l)], workers_.gpu(l).stream);
            v.slice[std::size_t(l)] = nullptr;
        }
}

double* Engine::at_cuts(Gpu& gpu, Values& v, const std::vector<Word>& cuts) {
    if (!v.homes.empty()) {
        std::vector<Word> blocks;
        for (std::size_t q = 0; q < v.homes.slabs.size(); q += 6) {
            const auto* sl = v.homes.slabs.data() + q;
            blocks.insert(blocks.end(), {sl[5], sl[5], sl[2] * sl[4], sl[2] * sl[4], sl[2] * sl[4],
                                         sl[3], 0U, plan::as_word(1.0), 1U});
        }
        auto* out = copy_part(gpu, v, blocks, cuts, TransferClass::placement);
        release_mine(v, gpu);
        v.slice[std::size_t(gpu.local)] = out;
        node_.sync->arrive_and_wait();
        if (gpu.local == 0) {
            v.homes = {};
            v.cuts = cuts;
        }
        node_.sync->arrive_and_wait();
        return out;
    }
    const int l = gpu.local, r = gpu.rank;
    const auto lu = std::size_t(l);
    const Word n = cuts[std::size_t(r) + 1] - cuts[std::size_t(r)];
    if (v.pending) { // a pending expansion: copied into these cuts, its source read once
        double* p = copy_part(gpu, *v.pending, v.blocks, cuts);
        release_mine(*v.pending, gpu); // read once
        node_.sync->arrive_and_wait();
        v.slice[lu] = p;
        if (l == 0) {
            v.cuts = cuts;
            v.pending.reset();
            v.blocks.clear();
        }
        node_.sync->arrive_and_wait();
        return p;
    }
    if (v.cuts.empty()) { // loaded on the host: this rank's range
        double* p = gpu_run::allocate(n, gpu.stream);
        const Word from = cuts[std::size_t(r)];
        const Word have = from < v.host.size() ? std::min<Word>(n, v.host.size() - from) : 0;
        cuda_detail::check(cudaMemsetAsync(p, 0, n * sizeof(double), gpu.stream), "clear");
        if (have != 0U)
            cuda_detail::check(cudaMemcpyAsync(p, v.host.data() + from, have * sizeof(double),
                                               cudaMemcpyHostToDevice, gpu.stream),
                               "load");
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
        node_.sync->arrive_and_wait();
        if (l == 0)
            v.cuts = cuts;
        v.slice[lu] = p;
        node_.sync->arrive_and_wait();
        if (l == 0)
            v.host.clear();
        return p;
    }
    if (v.cuts == cuts)
        return v.slice[lu];
    // Elsewhere: every rank sends the ranges of its slice the new cuts give to others.
    const int R = node_.R;
    std::vector<std::vector<Word>> send(static_cast<std::size_t>(R)),
        receive(static_cast<std::size_t>(R));
    for (int e = 0; e < R; ++e) {
        const auto eu = std::size_t(e), ru = std::size_t(r);
        const Word a = std::max(v.cuts[ru], cuts[eu]), b = std::min(v.cuts[ru + 1], cuts[eu + 1]);
        if (a < b)
            send[eu] = {a - v.cuts[ru], b - a, a - cuts[eu]};
        const Word c = std::max(v.cuts[eu], cuts[ru]), d = std::min(v.cuts[eu + 1], cuts[ru + 1]);
        if (c < d)
            receive[eu] = {c - v.cuts[eu], d - c, c - cuts[ru]};
    }
    Arena staging(gpu.stream);
    Exchange x;
    double* stage = staging.get<double>(Index(plan::exchange_staging(Word(R), 2U)));
    x.build(r, R, send, receive, plan::exchange_stage_cap, stage,
            R > 1 ? stage + plan::exchange_peer_slots * plan::exchange_stage_cap : nullptr, staging,
            plan::DeviceExecution{gpu.stream}, TransferClass::placement);
    const auto batches = node_.agree(l, x.batches.size());
    double* out = gpu_run::allocate(n, gpu.stream);
    x.copy_self(v.slice[lu], out, gpu.stream);
    run_batches(
        batches, {&x}, [&](std::size_t) { return v.slice[lu]; }, [&](std::size_t) { return out; },
        gpu, R);
    cuda_detail::check(cudaFreeAsync(v.slice[lu], gpu.stream), "free");
    node_.sync->arrive_and_wait();
    v.slice[lu] = out;
    if (l == 0)
        v.cuts = cuts;
    node_.sync->arrive_and_wait();
    return out;
}

double* Engine::copy_part(Gpu& gpu, const Values& source, const std::vector<Word>& blocks,
                          const std::vector<Word>& cuts, TransferClass transfer, CopyTally* tally) {
    const int l = gpu.local, r = gpu.rank, R = node_.R;
    const auto ru = std::size_t(r);
    const auto enter = [&](PhaseClock::Phase phase) {
        if (tally != nullptr)
            gpu.enter(phase);
    };
    enter(PhaseClock::pair_copy_plan);
    if (!source.homes.empty()) {
        const plan::DeviceExecution x{gpu.stream};
        Arena work(gpu.stream);
        Exchange exchange;
        {
            Arena routing(gpu.stream);
            const auto h = plan::place_homes(x, source.homes, routing);
            const auto rows = plan::route_table(x, blocks, routing);
            const auto target = plan::route_table(x, cuts, routing);
            const plan::TrimHomeRoutes routes{h,      rows,    Index(blocks.size() / block_words),
                                              target, Word(r), Word(R)};
            exchange.build_routes(r, R, routes, plan::exchange_stage_cap, cuts.back(), nullptr,
                                  nullptr, work, x, transfer);
        }
        if (tally != nullptr) {
            tally->elements += exchange.moved;
            tally->pieces += exchange.peer_received_pieces;
        }
        auto* stage = work.get<double>(Index(plan::exchange_staging(Word(R), 2U)));
        exchange.sendbuf = stage;
        exchange.recvbuf = stage + plan::exchange_peer_slots * plan::exchange_stage_cap;
        const Word n = cuts[ru + 1] - cuts[ru];
        auto* out = gpu_run::allocate(n, gpu.stream);
        x.zero(out, Index(n * sizeof(double)));
        exchange.copy_self(source.slice[std::size_t(l)], out, gpu.stream);
        const auto batches = node_.agree(l, exchange.batches.size());
        enter(PhaseClock::pair_exchange);
        run_batches(
            batches, {&exchange}, [&](std::size_t) { return source.slice[std::size_t(l)]; },
            [&](std::size_t) { return out; }, gpu, R);
        return out; // planning's metadata read replaces the old trailing synchronization
    }
    const std::vector<Word> S = source.cuts;
    const double* mine = source.slice[std::size_t(l)];
    const auto cp = plan_copy(blocks, S, cuts, r);
    const Word n = cuts[ru + 1] - cuts[ru];
    Arena work(gpu.stream);
    double* staging = work.get<double>(Index(cp.staging));
    double* stage = work.get<double>(Index(plan::exchange_staging(Word(R), 2U)));
    enter(PhaseClock::pair_pack);
    double* p = gpu_run::allocate(n, gpu.stream);
    cuda_detail::check(cudaMemsetAsync(p, 0, n * sizeof(double), gpu.stream), "clear");
    copy_plan::CopyTables descriptors(cp, r, R);
    if (tally != nullptr) {
        tally->elements += descriptors.received_elements;
        tally->pieces += descriptors.received_pieces;
        gpu.clock.reserve(2U * descriptors.chunks.size());
    }
    copy_chunks(descriptors, mine, p, staging, stage, cuts[ru], cuts[ru + 1], work, node_, gpu,
                local_[std::size_t(l)].spill, transfer, enter);
    return p;
}

PlannedHandle Engine::trim(const PlannedValues& values, const BatchedLayout& from,
                           const BatchedLayout& to) {
    // Every member block of `to` from `from` (production's trim table).
    std::vector<Word> blocks;
    for (std::size_t c = 0U; c < to.classes().size(); ++c) {
        const auto& cls = to.classes()[c];
        for (std::size_t b = 0U; b < cls.blocks.size(); ++b) {
            const auto& slab = to.slab(c, b);
            for (std::size_t member = 0U; member < cls.members.size(); ++member) {
                const auto found = from.find(cls.members[member]);
                if (!found)
                    throw std::logic_error("trim source lacks a member: class " +
                                           vm::base::text(c) + " member " + vm::base::text(member) +
                                           vm::base::call_site(std::source_location::current()));
                const auto fb = from.find_block(found->first, slab.source, slab.target);
                if (fb == BatchedLayout::npos)
                    continue;
                blocks.insert(blocks.end(),
                              {from.offset(found->first, fb, found->second),
                               to.offset(c, b, member), from.leading_dimension(found->first, fb),
                               slab.leading_dimension(), slab.rows, slab.cols, 0U,
                               plan::as_word(1.0), 1U});
            }
        }
    }
    auto& v = values_of(values);
    const auto full = slab_rows(from);
    const auto fcuts = plan::column_cuts(full, from.elements(), Word(node_.R));
    if (v.homes.empty() &&
        v.cuts != fcuts) // a loaded state (or one cut otherwise): to the full layout's cuts
        workers_.run([&](Gpu& gpu) {
            gpu.enter(PhaseClock::trim);
            (void)at_cuts(gpu, v, fcuts);
        });
    const auto cuts = plan::derived_cuts(slab_rows(to), to.elements(), full, fcuts);
    auto out = make(to.elements(), cuts);
    workers_.run([&](Gpu& gpu) {
        gpu.enter(PhaseClock::trim);
        out->slice[std::size_t(gpu.local)] =
            copy_part(gpu, v, blocks, cuts, TransferClass::storage_trim);
        gpu.enter(PhaseClock::wait);
    });
    out->full_rows = full;
    out->full_cuts = fcuts;
    out->full_elements = from.elements();
    leave();
    return out;
}

void Engine::keep(const PlannedHandle& stored) {
    auto& v = values_of(*stored);
    if (v.kept)
        throw std::logic_error("planned GPU values kept twice: keep order " +
                               vm::base::text(v.order) + " of " + vm::base::text(kept_count_));
    v.kept = true;
    v.order = ++kept_count_;
    v.tickets.resize(std::size_t(node_.G));
    kept_.push_back(v.weak_from_this());
    workers_.run([&](Gpu& gpu) {
        const int l = gpu.local, r = gpu.rank;
        auto& g = local_[std::size_t(l)];
        const Word n = v.cuts[std::size_t(r) + 1] - v.cuts[std::size_t(r)];
        gpu.enter(PhaseClock::store);
        if (g.storing.valid())
            g.spill.measure(StorageTelemetry::store_wait, g.storing_bytes,
                            [&] { g.storing.get(); }); // the previous slot is free
        double* slot = g.out.at_least(n, g.spill);
        cuda_detail::check(cudaMemcpyAsync(slot, v.slice[std::size_t(l)], n * sizeof(double),
                                           cudaMemcpyDeviceToHost, gpu.stream),
                           "store");
        cuda_detail::check(cudaFreeAsync(v.slice[std::size_t(l)], gpu.stream), "free");
        v.slice[std::size_t(l)] = nullptr;
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
        gpu.enter(PhaseClock::wait);
        g.storing_bytes = std::size_t(n) * sizeof(double);
        // In the background; the state lives until its ticket is in it.
        g.storing =
            std::async(std::launch::async, [&g, self = v.shared_from_this(), l, n]() mutable {
                self->tickets[std::size_t(l)] =
                    g.tier->keep(std::span<const double>(static_cast<const double*>(g.out.p), n));
                self.reset();
            });
    });
    statistics_.host_spilled_bytes += std::size_t(v.elements) * sizeof(double);
    leave();
}

PlannedHandle Engine::expand(const PlannedValues& stored,
                             const BatchedAdjointExpansion& expansion) {
    auto& v = values_of(stored);
    if (v.kept) { // back from the stores into the GPUs, read once
        // Another state read ahead and not read yet keeps `in`: this one (out of the sweep's
        // order) goes through ordinary host memory.
        const auto waiting = ahead_.lock();
        const bool in_taken = !v.ahead && waiting && waiting->kept;
        workers_.run([&](Gpu& gpu) {
            const int l = gpu.local, r = gpu.rank;
            auto& g = local_[std::size_t(l)];
            const Word n = v.cuts[std::size_t(r) + 1] - v.cuts[std::size_t(r)];
            gpu.enter(PhaseClock::fetch);
            double* in = nullptr;
            std::vector<double> unordered;
            if (v.ahead) { // read ahead
                g.spill.measure(StorageTelemetry::fetch_wait, g.prefetch_bytes,
                                [&] { g.prefetching.get(); });
                in = static_cast<double*>(g.in.p);
            } else {
                if (g.storing.valid())
                    g.spill.measure(StorageTelemetry::fetch_wait, g.storing_bytes,
                                    [&] { g.storing.get(); }); // its ticket is in place
                if (in_taken) {
                    g.spill.measure(StorageTelemetry::fetch_wait, std::size_t(n) * sizeof(double),
                                    [&] { unordered = v.tickets[std::size_t(l)].take(); });
                    in = unordered.data();
                } else {
                    if (g.prefetching.valid())
                        g.spill.measure(StorageTelemetry::fetch_wait, g.prefetch_bytes,
                                        [&] { g.prefetching.get(); }); // dropped read ahead
                    in = g.in.at_least(n, g.spill);
                    g.spill.measure(
                        StorageTelemetry::fetch_wait, std::size_t(n) * sizeof(double),
                        [&] { v.tickets[std::size_t(l)].take_into(std::span<double>(in, n)); });
                }
            }
            double* p = gpu_run::allocate(n, gpu.stream);
            cuda_detail::check(
                cudaMemcpyAsync(p, in, n * sizeof(double), cudaMemcpyHostToDevice, gpu.stream),
                "fetch");
            cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
            gpu.enter(PhaseClock::wait);
            v.slice[std::size_t(l)] = p;
        });
        v.kept = v.ahead = false;
        v.tickets.clear();
        prefetch_before(v.order);
        leave();
    }
    std::vector<Word> blocks;
    blocks.reserve(expansion.blocks.size() * block_words);
    for (const auto& b : expansion.blocks)
        blocks.insert(blocks.end(),
                      {b.source, b.destination, b.source_ld, b.destination_ld, b.rows, b.cols,
                       b.transposed ? 1U : 0U, plan::as_word(b.scale), b.batch});
    if (v.full_rows.empty())
        throw std::logic_error("expand: a state without its full layout: expanding to " +
                               vm::base::text(expansion.full_elements) + " elements from " +
                               vm::base::text(expansion.blocks.size()) + " blocks");
    auto out = make(expansion.full_elements, {});
    out->pending = v.shared_from_this();
    out->blocks = std::move(blocks);
    out->full_rows = v.full_rows;
    out->full_cuts = v.full_cuts;
    out->full_elements = v.full_elements;
    return out;
}

// Reads ahead, on every GPU in the background, the state a sweep reads next: the newest kept before
// `order` and not read yet. One at a time: not while the last one read ahead waits to be read.
void Engine::prefetch_before(std::uint64_t order) {
    if (const auto last = ahead_.lock(); last && last->kept)
        return;
    std::erase_if(kept_, [](const std::weak_ptr<Values>& w) {
        const auto s = w.lock();
        return !s || !s->kept;
    });
    std::shared_ptr<Values> next;
    for (const auto& w : kept_)
        if (const auto s = w.lock(); s && s->order < order && (!next || s->order > next->order))
            next = s;
    if (!next)
        return;
    next->ahead = true;
    ahead_ = next;
    workers_.run([&](Gpu& gpu) {
        const int l = gpu.local, r = gpu.rank;
        auto& g = local_[std::size_t(l)];
        const Word n = next->cuts[std::size_t(r) + 1] - next->cuts[std::size_t(r)];
        if (g.prefetching.valid())
            g.spill.measure(StorageTelemetry::fetch_wait, g.prefetch_bytes,
                            [&] { g.prefetching.get(); }); // dropped read ahead
        double* to = g.in.at_least(n, g.spill);            // free: the last read's upload is done
        g.prefetch_bytes = std::size_t(n) * sizeof(double);
        // Its keep finished before the later ones began: its ticket is in place.
        g.prefetching = std::async(std::launch::async,
                                   [ticket = std::move(next->tickets[std::size_t(l)]), to,
                                    n]() mutable { ticket.take_into(std::span<double>(to, n)); });
    });
}

PlannedStepResult Engine::step(std::span<const std::uint64_t> words, std::span<const double> site,
                               PlannedHandle source, std::span<const double> bra) {
    auto& v = values_of(*source);
    held_[0] = held_[1] = nullptr; // a step ends the prepared action
    vector_.reset();
    counts_ = {};
    apply_flops_ = 0.0;
    const bool handed_over = source.use_count() == 1; // the step may free it once read
    PlannedStepResult result;
    std::shared_ptr<Values> out;
    std::vector<Word> dcuts, full_cuts, full_rows;
    Word full_elements = 0, destination_elements = 0;
    double flops = 0.0;
    std::mutex once;
    workers_.run([&](Gpu& gpu) {
        const int l = gpu.local, R = node_.R;
        auto& g = local_[std::size_t(l)];
        g.action.reset();
        g.scratch.reset();
        g.segments.reset();
        gpu.enter(PhaseClock::step_plan);
        // The source as it lies, or (pending or loaded) as its ownership gives it.
        StepBond s(
            node_, gpu, std::span<const Word>(words.data(), words.size()), {}, {},
            [&](const std::vector<Word>& slabs, Word extent) {
                if (!v.cuts.empty() && v.cuts.back() == extent)
                    return v.cuts;
                if (!v.full_rows.empty())
                    return plan::derived_cuts(slabs, extent, v.full_rows, v.full_cuts);
                return plan::column_cuts(slabs, extent, Word(R));
            },
            fold_every_fit_, false, &v.homes);
        gpu.enter(PhaseClock::step_place);
        double* own = v.homes.empty() ? at_cuts(gpu, v, s.cuts) : v.slice[std::size_t(l)];
        const plan::DeviceExecution x{gpu.stream};
        const auto& full = s.p.in.trimmed != 0U ? s.p.full : s.p.destination;
        const auto full_slabs = x.read(full.slabs, full.slab_count * 6);
        const auto fcuts = plan::column_cuts(full_slabs, full.elements, Word(R));
        const auto kept_rows = x.read(s.p.destination.slabs, s.p.destination.slab_count * 6);
        const auto kept =
            s.p.in.trimmed != 0U
                ? plan::derived_cuts(kept_rows, s.p.destination.elements, full_slabs, fcuts)
                : fcuts;
        s.set_destination(kept);
        gpu.enter(PhaseClock::step_gather);
        s.gather_source(own);
        if (handed_over)
            release_mine(v, gpu);
        gpu.enter(PhaseClock::step_prepare);
        s.prepare(site, bra);
        double* p = gpu_run::allocate(s.destination_slice(), gpu.stream);
        s.compute(p);
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
        gpu.enter(PhaseClock::wait);
        g.step_bytes = std::max(g.step_bytes, s.tables.bytes + s.values.bytes);
        const std::lock_guard<std::mutex> hold(once);
        if (l == 0) {
            result.classes = x.read(full.classes, full.class_count * 3);
            result.blocks = x.read(full.blocks, full.block_count * 2);
            result.slabs = full_slabs;
            dcuts = kept;
            full_cuts = fcuts;
            full_rows = full_slabs;
            full_elements = full.elements;
            destination_elements = s.p.destination.elements;
            flops = thrust::reduce(thrust::cuda::par.on(gpu.stream), s.p.product_flops,
                                   s.p.product_flops + s.p.products_count, 0.0);
        }
        if (!out)
            out = make(0, {});
        out->slice[std::size_t(l)] = p;
    });
    out->elements = destination_elements;
    out->cuts = dcuts;
    out->full_cuts = full_cuts;
    out->full_rows = full_rows;
    out->full_elements = full_elements;
    result.values = out;
    ++statistics_.steps;
    statistics_.step_flops += flops;
    leave();
    return result;
}

ReducedBlockMatrix Engine::step_density(std::span<const std::vector<std::uint64_t>> words,
                                        std::span<const std::vector<double>> sites,
                                        std::span<const double> weights,
                                        std::span<const double> bra, PlannedHandle source,
                                        ReducedBlockMatrix density, double noise) {
    if (words.size() != devices() || sites.size() != weights.size())
        throw std::invalid_argument(
            "step density input counts differ: " + vm::base::text(words.size()) +
            " word lists for " + vm::base::text(devices()) + " devices, " +
            vm::base::text(sites.size()) + " sites, " + vm::base::text(weights.size()) +
            " weights" + vm::base::call_site(std::source_location::current()));
    auto& v = values_of(*source);
    held_[0] = held_[1] = nullptr;
    vector_.reset();
    counts_ = {};
    apply_flops_ = 0.0;
    StepDensity packed(density);
    workers_.run([&](Gpu& gpu) {
        auto& g = local_[std::size_t(gpu.local)];
        g.action.reset();
        g.scratch.reset();
        g.segments.reset();
        StepBond step(
            node_, gpu, words[std::size_t(gpu.rank)], {}, {},
            [&](const std::vector<Word>& slabs, Word extent) {
                if (!v.cuts.empty() && v.cuts.back() == extent)
                    return v.cuts;
                return v.full_rows.empty()
                           ? plan::column_cuts(slabs, extent, Word(node_.R))
                           : plan::derived_cuts(slabs, extent, v.full_rows, v.full_cuts);
            },
            fold_every_fit_, true, &v.homes);
        step.gather_source(v.homes.empty() ? at_cuts(gpu, v, step.cuts)
                                           : v.slice[std::size_t(gpu.local)]);
        const plan::DeviceExecution x{gpu.stream};
        const auto grams = step_grams(x, step.p, packed);
        const auto base = gpu.rank == 0 ? base_grams(x, step.p, packed) : std::vector<StepGram>{};
        double flops = thrust::reduce(thrust::cuda::par.on(gpu.stream), step.p.product_flops,
                                      step.p.product_flops + step.p.products_count, 0.0);
        for (const auto& gram : grams)
            flops += 2.0 * double(gram.n) * double(gram.n) * double(gram.k);
        for (const auto& gram : base)
            flops += 2.0 * double(gram.n) * double(gram.n) * double(gram.k);
        gpu.flops[PhaseClock::white] += double(sites.size()) * flops;
        gpu.enter(PhaseClock::white);
        Arena buffer(gpu.stream);
        auto* rho = buffer.get<double>(Index(packed.values.size()));
        if (gpu.rank == 0)
            x.copy(rho, packed.values.data(), Index(packed.values.size() * sizeof(double)));
        else
            x.zero(rho, Index(packed.values.size() * sizeof(double)));
        for (std::size_t root = 0; root < sites.size(); ++root) {
            step.prepare(sites[root], bra);
            const auto accumulate = [&](const StepGram& gram, const double* data, double weight) {
                const double alpha = weight * gram.weight, beta = 1.0;
                plan_gpu::gemm(gpu.blas, gram.transpose, gram.n, gram.n, gram.k, &alpha,
                               data + gram.a, gram.lda, data + gram.a, gram.lda, &beta,
                               rho + gram.c, gram.n, "step density Gram", !gram.transpose);
            };
            for (const auto& gram : base)
                accumulate(gram, step.site, weights[root]);
            step.compute(nullptr, [&](Index round, const double* partial, Word, Word) {
                for (const auto& gram : grams)
                    if (gram.round == Word(round)) {
                        accumulate(gram, partial, weights[root] * noise);
                    }
            });
        }
        nc(ncclReduce(rho, rho, packed.values.size(), ncclDouble, ncclSum, 0, gpu.comm, gpu.stream),
           "reduce step density");
        if (gpu.rank == 0)
            x.copy(packed.values.data(), rho, Index(packed.values.size() * sizeof(double)));
        x.sync();
        g.step_bytes = std::max(g.step_bytes, step.tables.bytes + step.values.bytes + buffer.bytes);
    });
    if (node_.ranks != nullptr) {
        constexpr std::size_t chunk = std::size_t{1U} << 27U; // MPI byte counts are int
        for (std::size_t first = 0U; first < packed.values.size(); first += chunk)
            node_.ranks->broadcast(
                std::as_writable_bytes(
                    std::span(packed.values)
                        .subspan(first, std::min(chunk, packed.values.size() - first))),
                0U);
    }
    packed.unpack(density);
    leave();
    return density;
}

// Every rank calls; every rank gets the sums. Each right block's column range is computed on the
// rank holding it (plan_member_gram): the right state's needed members copied side by side there,
// the left's matching columns brought there (copy_part), one GEMM per (class pair, block, rank)
// into the class-pair matrices, and a pair's entry added up over the GPUs and processes.
std::vector<double> Engine::inner_products(const PlannedValues& left,
                                           const BatchedLayout& left_layout,
                                           const PlannedValues& right,
                                           const BatchedLayout& right_layout,
                                           std::span<const MemberPair> pairs) {
    const int R = node_.R;
    std::vector<double> out(pairs.size(), 0.0);
    if (pairs.empty())
        return out;
    auto& vl = values_of(left);
    auto& vr = values_of(right);
    for (auto* v : {&vl, &vr}) // a loaded or expanded state: to its full layout's cuts first
        if (v->cuts.empty() || v->pending) {
            const auto& layout = v == &vl ? left_layout : right_layout;
            const auto cuts = plan::column_cuts(slab_rows(layout), layout.elements(), Word(R));
            workers_.run([&](Gpu& gpu) {
                gpu.enter(PhaseClock::pair_place);
                (void)at_cuts(gpu, *v, cuts);
            });
        }
    workers_.run([](Gpu& gpu) { gpu.enter(PhaseClock::pair_plan); });
    const auto gram = plan_member_gram(left_layout, pairs, right_layout, vr.cuts);
    // Rank-major destinations and cuts of one side's copies (production's block words).
    const auto words = [&](const std::vector<MemberGram::Part>& parts, std::vector<Word>& cuts,
                           std::vector<Word>& blocks) {
        cuts.assign(std::size_t(R) + 1, 0);
        Word at = 0;
        for (int r = 0; r < R; ++r) {
            cuts[std::size_t(r)] = at;
            for (const auto& c : parts[std::size_t(r)].copies)
                blocks.insert(blocks.end(), {c.from, at + c.to, c.ld, c.rows, c.rows, c.cols, 0U,
                                             plan::as_word(1.0), 1U});
            at += parts[std::size_t(r)].elements;
        }
        cuts.back() = at;
    };
    std::vector<Word> left_cuts, left_blocks, right_cuts, right_blocks;
    words(gram.left, left_cuts, left_blocks);
    words(gram.right, right_cuts, right_blocks);
    std::vector<std::vector<double>> partial(std::size_t(node_.G));
    std::vector<CopyTally> received(std::size_t(node_.G));
    workers_.run([&](Gpu& gpu) {
        const auto local = std::size_t(gpu.local);
        double* x = copy_part(gpu, vl, left_blocks, left_cuts, TransferClass::pair_pack_left,
                              &received[local]);
        double* y = copy_part(gpu, vr, right_blocks, right_cuts, TransferClass::pair_pack_right,
                              &received[local]);
        gpu.enter(PhaseClock::pair_products);
        Arena arena(gpu.stream);
        double* sums = arena.get<double>(Index(std::max<Word>(gram.gram_elements, 1)));
        cuda_detail::check(
            cudaMemsetAsync(sums, 0, gram.gram_elements * sizeof(double), gpu.stream), "clear");
        const auto handle = local_[local].vectors;
        cuda_detail::check(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST), "host scalars");
        const double one = 1.0;
        for (const auto& p : gram.products[std::size_t(gpu.rank)]) {
            plan_gpu::gemm(handle, true, p.na, p.nb, p.e, &one, x + p.a, p.e, y + p.b, p.e, &one,
                           sums + p.gram, p.ldc, "member products");
            gpu.flops[PhaseClock::pair_products] += 2.0 * double(p.e) * double(p.na) * double(p.nb);
        }
        gpu.enter(PhaseClock::pair_read);
        auto& host = partial[local];
        host.resize(gram.gram_elements);
        cuda_detail::check(cudaMemcpyAsync(host.data(), sums, gram.gram_elements * sizeof(double),
                                           cudaMemcpyDeviceToHost, gpu.stream),
                           "download products");
        cuda_detail::check(cudaFreeAsync(x, gpu.stream), "free");
        cuda_detail::check(cudaFreeAsync(y, gpu.stream), "free");
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "inner products");
        gpu.enter(PhaseClock::pair_sum);
    });
    for (const auto& mine : partial)
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] += mine[gram.pair_entry[i]];
    if (node_.ranks != nullptr && node_.nodes > 1)
        node_.ranks->sum(out);
    ++statistics_.inner_products;
    for (const auto& tally : received) {
        statistics_.pair_received_bytes += std::size_t(tally.elements) * sizeof(double);
        statistics_.pair_pieces += std::size_t(tally.pieces);
    }
    leave();
    return out;
}

void Engine::prepare(std::span<const std::uint64_t> words, PlannedHandle left, PlannedHandle right,
                     const Su2PairCoupledBasis& basis, int moving_side) {
    vector_ = std::make_unique<BatchedPairVector>(basis);
    size_ = vector_->size();
    segment_ = (size_ + Word(node_.R) - 1) / Word(node_.R);
    auto& lv = values_of(*left);
    auto& rv = values_of(*right);
    PlannedActionCounts counts;
    workers_.run([&](Gpu& gpu) {
        const int l = gpu.local;
        auto& g = local_[std::size_t(l)];
        g.action.reset();
        g.scratch.reset();
        g.segments.reset();
        gpu.enter(PhaseClock::plan);
        const auto rule = [&](int side, const std::vector<Word>& slabs, Word extent) {
            const Values& h = side == 0 ? lv : rv;
            if (!h.cuts.empty() && h.cuts.back() == extent)
                return h.cuts;
            if (!h.full_rows.empty())
                return plan::derived_cuts(slabs, extent, h.full_rows, h.full_cuts);
            return plan::column_cuts(slabs, extent, Word(node_.R));
        };
        g.action = std::make_unique<ActionBond>(node_, gpu,
                                                std::span<const Word>(words.data(), words.size()),
                                                size_, g.planning_host, g.spill, rule, moving_side);
        auto& a = *g.action;
        gpu.enter(PhaseClock::place);
        double* states[2] = {at_cuts(gpu, lv, a.cuts[0]), at_cuts(gpu, rv, a.cuts[1])};
        gpu.enter(PhaseClock::tables);
        a.premix(states[0], states[1]);
        if (a.homed) {
            a.plan_moves();
            Arena target(gpu.stream);
            double* home[2] = {
                target.get<double>(Index(a.homes[0].elements[std::size_t(gpu.rank)])),
                target.get<double>(Index(a.homes[1].elements[std::size_t(gpu.rank)]))};
            a.move_operands(home[0], home[1]);
            release_mine(lv, gpu);
            release_mine(rv, gpu);
            lv.slice[std::size_t(l)] = home[0];
            rv.slice[std::size_t(l)] = home[1];
            target.blocks.clear(); // Values now own both allocations.
            node_.sync->arrive_and_wait();
            if (l == 0) {
                lv.homes = a.homes[0];
                rv.homes = a.homes[1];
            }
            node_.sync->arrive_and_wait();
        } else {
            a.packed[0] = states[0];
            a.packed[1] = states[1];
        }
        a.place_homes();
        gpu.enter(PhaseClock::capture);
        a.capture();
        // The diagonal's segments for the preconditioner (each rank holds its share's terms).
        gpu.enter(PhaseClock::diagonal);
        g.action_bytes =
            std::max(g.action_bytes, a.tables.bytes + a.values.bytes + a.transient.bytes);
        g.segments = std::make_unique<Arena>(gpu.stream);
        g.diagonal = g.segments->get<double>(Index(segment_));
        gpu.transfer(TransferClass::diagonal_reduce_scatter)
            .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_,
                        gpu.physical_nodes.size());
        nc(ncclReduceScatter(a.diagonal, g.diagonal, segment_, ncclDouble, ncclSum, gpu.comm,
                             gpu.stream),
           "diagonal");
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
        gpu.enter(PhaseClock::wait);
        const std::lock_guard<std::mutex> hold(lock_);
        merge_counts(counts, a.counts);
    });
    held_[0] = std::move(left);
    held_[1] = std::move(right);
    if (node_.ranks != nullptr) { // every process's shares: work sums, the largest are maxima
        double sums[4]{counts.stage1, counts.stage2, counts.finals, double(counts.outputs)};
        node_.ranks->sum(sums);
        // Nonnegative doubles order like their bit patterns.
        std::uint64_t largest[2]{plan::as_word(counts.largest_chunk),
                                 plan::as_word(counts.largest_device)};
        node_.ranks->max(largest);
        counts = {sums[0],
                  sums[1],
                  sums[2],
                  std::size_t(sums[3]),
                  plan::as_double(largest[0]),
                  plan::as_double(largest[1])};
    }
    counts_ = counts;
    apply_flops_ = counts.stage1 + counts.stage2 + counts.finals;
    leave();
}

BatchedSolve Engine::solve(std::span<const std::vector<double>> initial,
                           std::span<const std::vector<double>> constraints,
                           const solver::EigensolverConfiguration& configuration,
                           const std::function<void(const std::function<void()>&)>& account_apply) {
    if (!vector_)
        throw std::logic_error("planned GPU backend has no prepared action: solve called first");
    if (initial.empty())
        throw std::invalid_argument("planned solve needs initial vectors: got none (" +
                                    vm::base::text(constraints.size()) + " constraints)" +
                                    vm::base::call_site(std::source_location::current()));
    const cuda_detail::CurrentDevice restore;
    const int G = node_.G;
    const DavidsonArena shape({initial.size(), constraints.size()}, size_);
    const auto fixed = shape.fixed(), slots = shape.slots(shape.capacity(configuration));
    const auto capacity = fixed + slots;
    if (capacity * std::size_t(G) > dot_capacity_) {
        (void)cudaFreeHost(dot_results_);
        cuda_detail::check_pinned(cudaMallocHost(reinterpret_cast<void**>(&dot_results_),
                                                 capacity * std::size_t(G) * sizeof(double)),
                                  "pin dot results", capacity * std::size_t(G) * sizeof(double));
        dot_capacity_ = capacity * std::size_t(G);
    }
    std::vector<double*> storage(capacity * std::size_t(G));
    std::vector<cuda_detail::LocalVectorOps> local(static_cast<std::size_t>(G));
    workers_.run([&](Gpu& gpu) {
        const int l = gpu.local;
        const auto lu = std::size_t(l);
        auto& g = local_[lu];
        gpu.enter(PhaseClock::solve_setup);
        // Slots of a whole segment (the collectives move whole segments; the last rank's tail is
        // padding).
        g.scratch = std::make_unique<Arena>(gpu.stream);
        double* base = g.scratch->get<double>(Index(capacity * segment_));
        for (std::size_t s = 0; s < capacity; ++s)
            storage[s * std::size_t(G) + lu] = base + s * segment_;
        auto& lo = local[lu];
        const auto [first, last] = segment(gpu.rank);
        lo.device = node_.devices[lu];
        lo.handle = g.vectors;
        lo.stream = gpu.stream;
        lo.offset = first;
        lo.size = last - first;
        lo.diagonal = g.diagonal;
        lo.dots.capacity = capacity;
        lo.dots.results = g.scratch->get<double>(Index(capacity));
        g.solve_bytes = std::max(g.solve_bytes, g.segments->bytes + g.scratch->bytes);
        lo.dots.host_results = dot_results_ + lu * capacity;
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
        gpu.enter(PhaseClock::davidson);
    });
    std::size_t applied = 0;
    cuda_detail::DeviceDavidson davidson(
        {.storage = storage,
         .vector_size = size_,
         .slots = slots,
         .workspace_bytes = std::nullopt,
         .local = local,
         .across = node_.nodes > 1 ? node_.ranks : nullptr,
         .vector = vector_.get(),
         .apply = [&](const cuda_detail::DeviceVector& in, cuda_detail::DeviceVector& out) {
             // Per rank: the whole input from every rank's segment, its share's partial sums,
             // the sums of its segment back. Each GPU's thread enqueues its own.
             workers_.run([&](Gpu& gpu) {
                 const auto lu = std::size_t(gpu.local);
                 auto& a = *local_[lu].action;
                 gpu.enter(PhaseClock::gather);
                 gpu.transfer(TransferClass::apply_allgather)
                     .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_,
                                 gpu.physical_nodes.size());
                 nc(ncclAllGather(in.parts[lu], a.input(), segment_, ncclDouble, gpu.comm,
                                  gpu.stream),
                    "all-gather");
                 a.apply();
                 gpu.enter(PhaseClock::reduce);
                 gpu.transfer(TransferClass::apply_reduce_scatter)
                     .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_,
                                 gpu.physical_nodes.size());
                 nc(ncclReduceScatter(a.output(), out.parts[lu], segment_, ncclDouble, ncclSum,
                                      gpu.comm, gpu.stream),
                    "reduce-scatter");
                 gpu.enter(PhaseClock::davidson);
             });
             ++applied;
         }});
    auto result = davidson.solve(initial, constraints, configuration, account_apply);
    workers_.run([](Gpu& gpu) {
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "synchronize");
        gpu.enter(PhaseClock::idle);
    });
    ++statistics_.solves;
    statistics_.applies += applied;
    statistics_.action_flops += apply_flops_ * double(applied);
    return result;
}

std::vector<double> Engine::whole(const std::vector<const double*>& parts) {
    std::vector<double> batched(size_, 0.0);
    workers_.run([&](Gpu& gpu) {
        const auto [first, last] = segment(gpu.rank);
        if (last > first)
            cuda_detail::check(cudaMemcpyAsync(batched.data() + first,
                                               parts[std::size_t(gpu.local)],
                                               (last - first) * sizeof(double),
                                               cudaMemcpyDeviceToHost, gpu.stream),
                               "download segment");
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
    });
    if (node_.ranks != nullptr && node_.nodes > 1)
        node_.ranks->sum(batched); // the other processes' segments (zero here)
    return batched;
}

void Engine::apply(std::span<const double> input, std::span<double> output) {
    if (!vector_)
        throw std::logic_error("planned GPU backend has no prepared action: apply called first");
    const cuda_detail::CurrentDevice restore;
    std::vector<double> batched(size_);
    vector_->gather(input, batched);
    std::vector<const double*> parts(std::size_t(node_.G));
    workers_.run([&](Gpu& gpu) {
        const auto lu = std::size_t(gpu.local);
        auto& g = local_[lu];
        auto& a = *g.action;
        const auto [first, last] = segment(gpu.rank);
        gpu.enter(PhaseClock::gather);
        g.scratch = std::make_unique<Arena>(gpu.stream);
        double* x = g.scratch->get<double>(Index(segment_));
        double* y = g.scratch->get<double>(Index(segment_));
        cuda_detail::check(cudaMemsetAsync(x, 0, segment_ * sizeof(double), gpu.stream), "clear");
        if (last > first)
            cuda_detail::check(cudaMemcpyAsync(x, batched.data() + first,
                                               (last - first) * sizeof(double),
                                               cudaMemcpyHostToDevice, gpu.stream),
                               "upload segment");
        gpu.transfer(TransferClass::apply_allgather)
            .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_,
                        gpu.physical_nodes.size());
        nc(ncclAllGather(x, a.input(), segment_, ncclDouble, gpu.comm, gpu.stream), "all-gather");
        a.apply();
        gpu.enter(PhaseClock::reduce);
        gpu.transfer(TransferClass::apply_reduce_scatter)
            .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_,
                        gpu.physical_nodes.size());
        nc(ncclReduceScatter(a.output(), y, segment_, ncclDouble, ncclSum, gpu.comm, gpu.stream),
           "reduce-scatter");
        parts[lu] = y;
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "sync");
        gpu.enter(PhaseClock::wait);
    });
    vector_->scatter(whole(parts), output);
    ++statistics_.applies;
    statistics_.action_flops += apply_flops_;
    leave();
}

std::vector<double> Engine::diagonal() {
    if (!vector_)
        throw std::logic_error(
            "planned GPU backend has no prepared action: diagonal requested first");
    const cuda_detail::CurrentDevice restore;
    std::vector<const double*> parts;
    for (const auto& g : local_)
        parts.push_back(g.diagonal);
    std::vector<double> out(size_);
    vector_->scatter(whole(parts), out);
    return out;
}

PlannedReport Engine::take_report() {
    const cuda_detail::CurrentDevice restore;
    constexpr auto P = std::size_t(PhaseClock::count);
    constexpr std::array<const char*, 5> memory{"peak", "pool_reserved", "action", "step", "solve"};
    std::vector<std::vector<Word>> all;
    workers_.run([&](Gpu& gpu) {
        auto& g = local_[std::size_t(gpu.local)];
        const auto [host, stream] = gpu.clock.take();
        const auto flops = std::exchange(gpu.flops, {});
        std::vector<Word> mine;
        for (const auto* phases : {&host, &stream, &flops})
            for (const double x : *phases)
                mine.push_back(plan::as_word(x));
        for (const auto bytes : {std::size_t(gpu.high()), std::size_t(gpu.reserved_high()),
                                 g.action_bytes, g.step_bytes, g.solve_bytes})
            mine.push_back(plan::as_word(double(bytes)));
        const auto [written, read] = g.tier->disk_totals();
        mine.push_back(written);
        mine.push_back(read);
        for (const auto id : {std::uint64_t(node_.node), node_.gpu_nodes[std::size_t(gpu.rank)],
                              std::uint64_t(node_.devices[std::size_t(gpu.local)])})
            mine.push_back(plan::as_word(double(id)));
        const auto traffic = std::exchange(gpu.traffic, {});
        for (const auto& c : traffic) {
            for (const auto* fields : {&c.bytes, &c.messages})
                for (const auto value : *fields)
                    mine.push_back(plan::as_word(double(value)));
            for (const auto value : {c.batches, c.scheduled_batches, c.collectives})
                mine.push_back(plan::as_word(double(value)));
        }
        const auto exchange = gpu.exchange_clock.take().second;
        const auto reduction = gpu.reduction_clock.take().second;
        for (const double value : exchange)
            mine.push_back(plan::as_word(value));
        mine.push_back(plan::as_word(reduction[PhaseClock::reduce]));
        const auto worker = std::exchange(g.spill, {});
        const auto tier = g.tier->take_telemetry();
        for (std::size_t i = 0; i < StorageTelemetry::count; ++i) {
            const auto& sample = (i < StorageTelemetry::file_write ? worker : tier).samples[i];
            for (const double value :
                 {sample.sum, sample.maximum, double(sample.bytes), double(sample.operations)})
                mine.push_back(plan::as_word(value));
        }
        gpu.reset_high();
        g.action_bytes = g.step_bytes = g.solve_bytes = 0;
        auto gathered = node_.gather(gpu.local, std::move(mine)); // every rank's, in rank order
        if (gpu.local == 0)
            all = std::move(gathered);
    });
    // Row `name` from word `at` of every rank's list; all-zero phase rows are left out.
    const auto row = [&](DeviceTable& table, const char* name, std::size_t at, bool always) {
        std::vector<double> values;
        for (const auto& words : all)
            values.push_back(plan::as_double(words[at]));
        if (always || std::any_of(values.begin(), values.end(), [](double x) { return x != 0.0; }))
            table.emplace_back(name, std::move(values));
    };
    const auto others = other_processes_disk(all, std::size_t(node_.G), std::size_t(node_.node),
                                             3 * P + memory.size());
    others_written_ = others.first;
    others_read_ = others.second;
    PlannedReport out;
    for (std::size_t p = 0; p < P; ++p) {
        row(out.host_seconds, PhaseClock::names[p], p, false);
        row(out.stream_seconds, PhaseClock::names[p], P + p, false);
        row(out.flops, PhaseClock::names[p], 2 * P + p, false);
    }
    for (std::size_t m = 0; m < memory.size(); ++m)
        row(out.bytes, memory[m], 3 * P + m, true);
    std::size_t at = 3 * P + memory.size() + 2;
    for (const auto* name : {"mpi_rank", "node_root", "cuda_ordinal"})
        row(out.devices, name, at++, true);
    constexpr std::array directions{"intra_send", "intra_receive", "inter_send", "inter_receive"};
    for (const auto* name : transfer_names) {
        for (const auto* direction : directions)
            row(out.transfer_bytes, (std::string(name) + "." + direction).c_str(), at++, false);
        for (const auto* direction : directions)
            row(out.transfer_counts, (std::string(name) + "." + direction + "_messages").c_str(),
                at++, false);
        for (const auto* count : {"batches", "scheduled_batches", "collectives"})
            row(out.transfer_counts, (std::string(name) + "." + count).c_str(), at++, false);
    }
    for (std::size_t p = 0; p < P; ++p)
        if (p != PhaseClock::idle)
            row(out.exchange_stream_seconds, PhaseClock::names[p], at + p, false);
    row(out.exchange_stream_seconds, "step_reduce", at + P, false);
    at += P + 1;
    for (std::size_t i = 0; i < StorageTelemetry::count; ++i) {
        const std::string name = StorageTelemetry::names[i];
        if (i < StorageTelemetry::host_store) {
            row(out.spill_seconds, (name + ".sum").c_str(), at, true);
            row(out.spill_seconds, (name + ".max").c_str(), at + 1, true);
        }
        row(out.spill_bytes, name.c_str(), at + 2, true);
        row(out.spill_counts, name.c_str(), at + 3, true);
        at += 4;
    }
    // The busiest device's apply phases.
    double gather = 0.0, graphs = 0.0, reduce = 0.0;
    for (const auto& words : all) {
        const auto at = [&](PhaseClock::Phase p) { return plan::as_double(words[P + p]); };
        gather = std::max(gather, at(PhaseClock::gather));
        graphs = std::max(graphs,
                          at(PhaseClock::stage1) + at(PhaseClock::stage2) + at(PhaseClock::finals));
        reduce = std::max(reduce, at(PhaseClock::reduce));
    }
    statistics_.apply_gather_seconds += gather;
    statistics_.apply_graph_seconds += graphs;
    statistics_.apply_reduce_seconds += reduce;
    return out;
}

} // namespace

struct GpuPlannedBackend::Impl {
    Impl(const std::vector<std::size_t>& devices, vm::execution::Communicator* ranks,
         std::size_t host_budget, std::size_t chunk_elements, bool fold_every_fit,
         const std::filesystem::path& scratch_dir)
        : engine(devices, ranks, host_budget, chunk_elements, fold_every_fit, scratch_dir) {}
    Engine engine;
};

GpuPlannedBackend::GpuPlannedBackend(const std::vector<std::size_t>& devices,
                                     vm::execution::Communicator* ranks, std::size_t host_budget,
                                     std::size_t chunk_elements, bool step_fold_every_fit,
                                     std::filesystem::path scratch_dir) {
    if (devices.empty())
        throw std::invalid_argument("the planned GPU backend needs a device");
    const cuda_detail::CurrentDevice restore;
    impl_ = std::make_unique<Impl>(devices, ranks, host_budget, chunk_elements, step_fold_every_fit,
                                   scratch_dir);
}
GpuPlannedBackend::~GpuPlannedBackend() = default;

PlannedHandle GpuPlannedBackend::load(std::vector<double> values) {
    return impl_->engine.load(std::move(values));
}
PlannedStepResult GpuPlannedBackend::step(std::span<const std::uint64_t> words,
                                          std::span<const double> site, PlannedHandle source,
                                          std::span<const double> bra) {
    const cuda_detail::CurrentDevice restore;
    return impl_->engine.step(words, site, std::move(source), bra);
}
ReducedBlockMatrix
GpuPlannedBackend::step_density(std::span<const std::vector<std::uint64_t>> words,
                                std::span<const std::vector<double>> sites,
                                std::span<const double> weights, std::span<const double> bra,
                                PlannedHandle source, ReducedBlockMatrix density, double noise) {
    const cuda_detail::CurrentDevice restore;
    return impl_->engine.step_density(words, sites, weights, bra, std::move(source),
                                      std::move(density), noise);
}
PlannedHandle GpuPlannedBackend::keep(const PlannedValues& values, const BatchedLayout& from,
                                      const BatchedLayout& to) {
    const cuda_detail::CurrentDevice restore;
    auto stored = impl_->engine.trim(values, from, to);
    impl_->engine.keep(stored);
    return stored;
}
PlannedHandle GpuPlannedBackend::expand(const PlannedValues& stored,
                                        const BatchedAdjointExpansion& expansion) {
    const cuda_detail::CurrentDevice restore;
    return impl_->engine.expand(stored, expansion);
}
std::vector<double> GpuPlannedBackend::inner_products(const PlannedValues& left,
                                                      const BatchedLayout& left_layout,
                                                      const PlannedValues& right,
                                                      const BatchedLayout& right_layout,
                                                      std::span<const MemberPair> pairs) {
    const cuda_detail::CurrentDevice restore;
    return impl_->engine.inner_products(left, left_layout, right, right_layout, pairs);
}
void GpuPlannedBackend::prepare(std::span<const std::uint64_t> words, PlannedHandle left,
                                PlannedHandle right, const Su2PairCoupledBasis& basis,
                                int moving_side) {
    const cuda_detail::CurrentDevice restore;
    impl_->engine.prepare(words, std::move(left), std::move(right), basis, moving_side);
}
BatchedSolve
GpuPlannedBackend::solve(std::span<const std::vector<double>> initial,
                         std::span<const std::vector<double>> constraints,
                         const solver::EigensolverConfiguration& configuration,
                         const std::function<void(const std::function<void()>&)>& account_apply) {
    return impl_->engine.solve(initial, constraints, configuration, account_apply);
}
void GpuPlannedBackend::apply(std::span<const double> input, std::span<double> output) {
    impl_->engine.apply(input, output);
}
PlannedActionCounts GpuPlannedBackend::counts() const {
    return impl_->engine.counts();
}
PlannedStatistics GpuPlannedBackend::statistics() const {
    return impl_->engine.statistics();
}
PlannedReport GpuPlannedBackend::take_report() {
    return impl_->engine.take_report();
}
std::span<const DenseFactorizationProvider* const>
GpuPlannedBackend::factorization_providers() const {
    return impl_->engine.providers();
}
std::size_t GpuPlannedBackend::devices() const {
    return impl_->engine.devices();
}
std::size_t GpuPlannedBackend::chunk_elements() const {
    return impl_->engine.chunk_elements();
}
void GpuPlannedBackend::synchronize() {
    const cuda_detail::CurrentDevice restore;
    impl_->engine.synchronize();
}
std::vector<std::size_t> GpuPlannedBackend::capacities() const {
    return impl_->engine.capacities();
}
void GpuPlannedBackend::release_free_memory() {
    const cuda_detail::CurrentDevice restore;
    impl_->engine.release_free_memory();
}
std::vector<double> GpuPlannedBackend::diagonal() const {
    return impl_->engine.diagonal();
}

} // namespace vibemaquis

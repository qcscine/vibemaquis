#include "dmrg/backend/cuda/gpu_home_states.hpp"

#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/backend/cuda/gpu_tier.hpp"
#include "dmrg/backend/stored_states.hpp"
#include "dmrg/plan/gpu_home_aliases.hpp"

#include <future>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace vibemaquis::gpu_run {
struct GpuHomeLayoutTables {
    struct Local {
        int device = 0;
        std::unique_ptr<Arena> arena;
        plan::GpuHomeLayoutView view, canonical;
    };
    std::vector<Local> local;
    ~GpuHomeLayoutTables() {
        const cuda_detail::CurrentDevice restore;
        for (auto& item : local)
            if (item.arena) {
                (void)cudaSetDevice(item.device);
                item.arena.reset();
            }
    }
};
struct GpuHomeBacking {
    struct Allocation {
        int device = 0;
        cudaStream_t stream = nullptr;
        double* data = nullptr;
    };
    struct Ticket {
        Word owner = 0;
        StoredStates::Ticket values;
    };
    BatchedLayout canonical;
    plan::GpuHomeLayout physical;
    std::vector<Allocation> allocations;
    std::vector<Ticket> tickets;
    bool resident = false, kept = false, ahead = false;
    Word order = 0;
    ~GpuHomeBacking() {
        const cuda_detail::CurrentDevice restore;
        for (auto& allocation : allocations)
            if (allocation.data) {
                (void)cudaSetDevice(allocation.device);
                (void)cudaFreeAsync(allocation.data, allocation.stream);
            }
    }
};
namespace {
const GpuHomeValues& state_of(const PlannedValues& state) {
    return static_cast<const GpuHomeValues&>(state);
}
void settle(std::future<void>& work) noexcept {
    if (work.valid())
        try {
            work.get();
        } catch (...) {
        }
}
} // namespace
struct GpuHomeStates::Impl {
    struct Local {
        std::unique_ptr<StoredStates> tier;
        Pinned out, in;
        std::future<void> storing, prefetching;
        StorageTelemetry telemetry;
        std::size_t storing_bytes = 0, prefetch_bytes = 0;
    };
    Node& node;
    Workers& workers;
    std::vector<std::unique_ptr<Local>> local;
    std::vector<std::weak_ptr<GpuHomeBacking>> live, kept;
    std::vector<std::weak_ptr<GpuHomeLayoutTables>> layouts;
    std::weak_ptr<GpuHomeBacking> ahead;
    Word order = 0;
    std::size_t stored_bytes = 0;
    Impl(Node& n, Workers& w, std::size_t host_budget, const std::filesystem::path& scratch_dir)
        : node(n), workers(w) {
        const auto per_gpu = host_budget / std::size_t(node.G);
        for (int i = 0; i < node.G; ++i) {
            auto context = std::make_unique<Local>();
            context->tier = std::make_unique<StoredStates>(per_gpu, scratch_dir);
            local.push_back(std::move(context));
        }
    }
    ~Impl() {
        for (auto& context : local) {
            settle(context->storing);
            settle(context->prefetching);
        }
        // Handles may outlive the backend; detach their device allocations before streams end.
        workers.run([&](Gpu& gpu) {
            for (const auto& weak : live)
                if (const auto state = weak.lock())
                    release_mine(*state, gpu);
            for (const auto& weak : layouts)
                if (const auto tables = weak.lock()) {
                    auto& item = tables->local[std::size_t(gpu.local)];
                    item.arena.reset();
                    item.view = {};
                }
            cuda_detail::check(cudaStreamSynchronize(gpu.stream), "release home states");
        });
    }
    static void release_mine(GpuHomeBacking& state, Gpu& gpu) {
        auto& allocation = state.allocations.at(std::size_t(gpu.local));
        if (allocation.data) {
            cuda_detail::check(cudaFreeAsync(allocation.data, gpu.stream), "free home array");
            allocation.data = nullptr;
        }
    }
    GpuHomeLayoutPlan layout(const BatchedLayout& stored, const BatchedLayout& logical, bool right,
                             Word orbitals, std::span<const Word> prepared) {
        GpuHomeLayoutPlan result;
        result.tables = std::make_shared<GpuHomeLayoutTables>();
        result.tables->local.resize(std::size_t(node.G));
        layouts.push_back(result.tables);
        std::erase_if(layouts, [](const auto& weak) { return weak.expired(); });
        workers.run([&](Gpu& gpu) {
            const plan::DeviceExecution execution{gpu.stream};
            Arena arena(gpu.stream);
            const auto planned = plan::gpu_home_layout(execution, stored, logical, right, orbitals,
                                                       Word(node.R), prepared, arena);
            auto& item = result.tables->local[std::size_t(gpu.local)];
            item.device = node.devices[std::size_t(gpu.local)];
            item.arena = std::make_unique<Arena>(gpu.stream);
            item.canonical =
                plan::retain_gpu_home_layout(execution, planned.canonical, *item.arena);
            item.view = plan::retain_gpu_home_aliases(execution, planned.layout, planned.canonical,
                                                      item.canonical, *item.arena);
            if (gpu.local == 0)
                result.host = plan::read_gpu_home_layout(execution, planned);
        });
        return result;
    }
    std::vector<plan::GpuHomeLayoutView>
    views(const std::shared_ptr<GpuHomeLayoutTables>& tables) const {
        if (!tables || tables->local.size() != std::size_t(node.G))
            throw std::invalid_argument("home layout tables belong to another GPU topology");
        std::vector<plan::GpuHomeLayoutView> result;
        for (const auto& item : tables->local)
            result.push_back(item.view);
        return result;
    }
    std::shared_ptr<GpuHomeValues> make(BatchedLayout canonical, Word orbitals, Word cut,
                                        bool right, GpuHomeLayoutPlan planned) {
        if (!orbitals || cut > orbitals)
            throw std::invalid_argument("home state has invalid orbital/cut metadata");
        auto backing = std::make_shared<GpuHomeBacking>();
        backing->canonical = std::move(canonical);
        if (planned.host.elements.size() != std::size_t(node.R) ||
            std::accumulate(planned.host.elements.begin(), planned.host.elements.end(), Word{0}) !=
                backing->canonical.elements())
            throw std::invalid_argument("home allocation geometry differs from canonical state");
        backing->physical = std::move(planned.host);
        backing->allocations.resize(std::size_t(node.G));
        backing->tickets.resize(std::size_t(node.G));
        for (int l = 0; l < node.G; ++l) {
            backing->allocations[std::size_t(l)] = {int(node.devices[std::size_t(l)]),
                                                    workers.gpu(l).stream, nullptr};
            backing->tickets[std::size_t(l)].owner = Word(node.first + l);
        }
        live.push_back(backing);
        std::erase_if(live, [](const auto& item) { return item.expired(); });
        auto result = std::make_shared<GpuHomeValues>();
        result->orbitals = orbitals;
        result->cut = cut;
        result->right = right;
        result->logical = backing->canonical;
        result->layout = backing->physical;
        result->tables = std::move(planned.tables);
        result->backing = std::move(backing);
        return result;
    }
    void allocate(GpuHomeBacking& backing) {
        workers.run([&](Gpu& gpu) {
            gpu.enter(PhaseClock::step_place);
            const Word n = backing.physical.elements[std::size_t(gpu.rank)];
            auto& allocation = backing.allocations[std::size_t(gpu.local)];
            allocation.data = gpu_run::allocate(n, gpu.stream);
            cuda_detail::check(cudaMemsetAsync(allocation.data, 0, n * sizeof(double), gpu.stream),
                               "clear home array");
        });
        backing.resident = true;
    }
    void fetch(GpuHomeBacking& state) {
        if (state.resident)
            return;
        if (!state.kept)
            throw std::logic_error("home boundary was consumed before this read");
        const auto waiting = ahead.lock();
        const bool input_taken = !state.ahead && waiting && waiting->kept;
        workers.run([&](Gpu& gpu) {
            const auto l = std::size_t(gpu.local);
            auto& context = *local[l];
            auto& ticket = state.tickets[l];
            if (ticket.owner != Word(gpu.rank))
                throw std::logic_error("stored home ticket changed devices");
            const Word n = state.physical.elements[std::size_t(gpu.rank)];
            gpu.enter(PhaseClock::fetch);
            double* input = nullptr;
            std::vector<double> unordered;
            if (state.ahead) {
                context.telemetry.measure(StorageTelemetry::fetch_wait, context.prefetch_bytes,
                                          [&] { context.prefetching.get(); });
                input = static_cast<double*>(context.in.p);
            } else {
                if (context.storing.valid())
                    context.telemetry.measure(StorageTelemetry::fetch_wait, context.storing_bytes,
                                              [&] { context.storing.get(); });
                if (input_taken) {
                    context.telemetry.measure(StorageTelemetry::fetch_wait, n * sizeof(double),
                                              [&] { unordered = ticket.values.take(); });
                    input = unordered.data();
                } else {
                    if (context.prefetching.valid())
                        context.telemetry.measure(StorageTelemetry::fetch_wait,
                                                  context.prefetch_bytes,
                                                  [&] { context.prefetching.get(); });
                    input = context.in.at_least(n, context.telemetry);
                    context.telemetry.measure(
                        StorageTelemetry::fetch_wait, n * sizeof(double),
                        [&] { ticket.values.take_into(std::span<double>(input, n)); });
                }
            }
            auto& allocation = state.allocations[l];
            allocation.data = gpu_run::allocate(n, gpu.stream);
            cuda_detail::check(cudaMemcpyAsync(allocation.data, input, n * sizeof(double),
                                               cudaMemcpyHostToDevice, gpu.stream),
                               "fetch home array");
            cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home fetch complete");
            gpu.enter(PhaseClock::wait);
        });
        state.resident = true;
        state.kept = state.ahead = false;
        prefetch_before(state.order);
    }
    void prefetch_before(Word before) {
        if (const auto last = ahead.lock(); last && last->kept)
            return;
        std::erase_if(kept, [](const auto& item) {
            const auto p = item.lock();
            return !p || !p->kept;
        });
        std::shared_ptr<GpuHomeBacking> next;
        for (const auto& weak : kept)
            if (const auto p = weak.lock();
                p && p->order < before && (!next || p->order > next->order))
                next = p;
        if (!next)
            return;
        next->ahead = true;
        ahead = next;
        workers.run([&](Gpu& gpu) {
            const auto l = std::size_t(gpu.local);
            auto& context = *local[l];
            if (context.prefetching.valid())
                context.telemetry.measure(StorageTelemetry::fetch_wait, context.prefetch_bytes,
                                          [&] { context.prefetching.get(); });
            const Word n = next->physical.elements[std::size_t(gpu.rank)];
            auto& ticket = next->tickets[l];
            if (ticket.owner != Word(gpu.rank))
                throw std::logic_error("prefetch home ticket changed devices");
            double* to = context.in.at_least(n, context.telemetry);
            context.prefetch_bytes = n * sizeof(double);
            context.prefetching =
                std::async(std::launch::async, [owned = std::move(ticket.values), to, n]() mutable {
                    owned.take_into(std::span<double>(to, n));
                });
        });
    }
};
GpuHomeStates::GpuHomeStates(Node& node, Workers& workers, std::size_t host_budget,
                             const std::filesystem::path& scratch_dir)
    : impl_(std::make_unique<Impl>(node, workers, host_budget, scratch_dir)) {}
GpuHomeStates::~GpuHomeStates() = default;
GpuHomeLayoutPlan GpuHomeStates::layout(const BatchedLayout& stored, const BatchedLayout& logical,
                                        bool right, std::size_t orbitals,
                                        std::span<const Word> prepared) {
    return impl_->layout(stored, logical, right, Word(orbitals), prepared);
}
PlannedHandle GpuHomeStates::allocate(BatchedLayout canonical, const GpuHomeLayoutPlan& layout,
                                      std::size_t orbitals, std::size_t cut, bool right) {
    auto result = impl_->make(std::move(canonical), orbitals, cut, right, layout);
    impl_->allocate(*result->backing);
    return result;
}
PlannedHandle GpuHomeStates::load(BatchedState state, std::size_t orbitals) {
    if (state.values.size() != state.layout.elements())
        throw std::invalid_argument("home load values differ from canonical geometry");
    auto layout = impl_->layout(state.layout, state.layout, state.right, orbitals, {});
    auto result =
        impl_->make(std::move(state.layout), orbitals, state.cut, state.right, std::move(layout));
    impl_->allocate(*result->backing);
    impl_->workers.run([&](Gpu& gpu) {
        gpu.enter(PhaseClock::place);
        double* output = result->backing->allocations[std::size_t(gpu.local)].data;
        for (const auto& copy : result->layout.copies)
            if (copy.owner == Word(gpu.rank))
                cuda_detail::check(
                    cudaMemcpy2DAsync(
                        output + copy.destination, copy.destination_ld * sizeof(double),
                        state.values.data() + copy.source, copy.source_ld * sizeof(double),
                        copy.rows * sizeof(double), copy.cols, cudaMemcpyHostToDevice, gpu.stream),
                    "load canonical home array");
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home load complete");
        gpu.enter(PhaseClock::wait);
    });
    return result;
}
PlannedHandle GpuHomeStates::keep(const PlannedValues& source, const BatchedLayout& canonical) {
    const auto& from = state_of(source);
    impl_->fetch(*from.backing);
    auto result = impl_->make(canonical, from.orbitals, from.cut, from.right,
                              impl_->layout(canonical, canonical, from.right, from.orbitals, {}));
    auto backing = result->backing;
    backing->kept = true;
    backing->order = ++impl_->order;
    impl_->kept.push_back(backing);
    impl_->workers.run([&](Gpu& gpu) {
        const auto l = std::size_t(gpu.local);
        auto& context = *impl_->local[l];
        const Word n = result->layout.elements[std::size_t(gpu.rank)];
        gpu.enter(PhaseClock::store);
        if (context.storing.valid())
            context.telemetry.measure(StorageTelemetry::store_wait, context.storing_bytes,
                                      [&] { context.storing.get(); });
        double* output = context.out.at_least(n, context.telemetry);
        for (std::size_t c = 0; c < canonical.classes().size(); ++c) {
            const auto& cls = canonical.classes()[c];
            for (std::size_t b = 0; b < cls.blocks.size(); ++b) {
                const auto& slab = canonical.slab(c, b);
                for (std::size_t m = 0; m < cls.members.size(); ++m) {
                    const auto& to =
                        result->layout.member(cls.blocks[b].slab, cls.blocks[b].run + m);
                    if (to.owner != Word(gpu.rank))
                        continue;
                    const auto at = from.logical.find(cls.members[m]);
                    if (!at)
                        throw std::invalid_argument(
                            "kept canonical operator is absent from source");
                    const auto block = from.logical.find_block(at->first, slab.source, slab.target);
                    const plan::MemberView* read =
                        block == BatchedLayout::npos
                            ? nullptr
                            : &from.layout.member(
                                  from.logical.classes()[at->first].blocks[block].slab,
                                  from.logical.classes()[at->first].blocks[block].run + at->second);
                    if (!read || !read->present) {
                        for (Word j = 0; j < to.cols; ++j)
                            std::fill_n(output + to.offset + j * to.leading_dimension, to.rows,
                                        0.0);
                        continue;
                    }
                    if (read->owner != to.owner || read->transposed || read->scale != 1 ||
                        read->rows != to.rows || read->cols != to.cols)
                        throw std::invalid_argument(
                            "keep requires the source canonical operator at its fixed home");
                    cuda_detail::check(
                        cudaMemcpy2DAsync(output + to.offset, to.leading_dimension * sizeof(double),
                                          from.backing->allocations[l].data + read->offset,
                                          read->leading_dimension * sizeof(double),
                                          to.rows * sizeof(double), to.cols, cudaMemcpyDeviceToHost,
                                          gpu.stream),
                        "keep canonical home array");
                }
            }
        }
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home store download complete");
        context.storing_bytes = n * sizeof(double);
        context.storing = std::async(std::launch::async, [&context, backing, l, n] {
            backing->tickets[l].values = context.tier->keep(
                std::span<const double>(static_cast<const double*>(context.out.p), n));
        });
        gpu.enter(PhaseClock::wait);
    });
    impl_->stored_bytes += canonical.elements() * sizeof(double);
    result->tables.reset();
    return result;
}
PlannedHandle GpuHomeStates::expand(const PlannedValues& source, const BatchedLayout& logical) {
    const auto& from = state_of(source);
    impl_->fetch(*from.backing);
    auto result = std::make_shared<GpuHomeValues>();
    result->orbitals = from.orbitals;
    result->cut = from.cut;
    result->right = from.right;
    result->logical = logical;
    auto planned = impl_->layout(from.backing->canonical, logical, from.right, from.orbitals, {});
    result->layout = std::move(planned.host);
    result->tables = std::move(planned.tables);
    result->backing = from.backing;
    return result;
}
std::vector<double*> GpuHomeStates::values(const PlannedValues& state) {
    const auto& from = state_of(state);
    impl_->fetch(*from.backing);
    std::vector<double*> result(std::size_t(impl_->node.R));
    for (int l = 0; l < impl_->node.G; ++l)
        result[std::size_t(impl_->node.first + l)] = from.backing->allocations[std::size_t(l)].data;
    return result;
}
std::vector<plan::GpuHomeLayoutView> GpuHomeStates::views(const PlannedValues& state) {
    const auto& from = state_of(state);
    if (!from.tables)
        from.tables =
            impl_->layout(from.backing->canonical, from.logical, from.right, from.orbitals, {})
                .tables;
    return impl_->views(from.tables);
}
std::vector<plan::GpuHomeLayoutView> GpuHomeStates::views(const GpuHomeLayoutPlan& layout) const {
    return impl_->views(layout.tables);
}
std::vector<plan::GpuHomeLayoutView> GpuHomeStates::canonical_views(const PlannedValues& state) {
    const auto& from = state_of(state);
    (void)views(state);
    std::vector<plan::GpuHomeLayoutView> result;
    for (const auto& item : from.tables->local)
        result.push_back(item.canonical);
    return result;
}
const plan::GpuHomeLayout& GpuHomeStates::physical_layout(const PlannedValues& state) const {
    return state_of(state).backing->physical;
}
const BatchedLayout& GpuHomeStates::canonical(const PlannedValues& state) const {
    return state_of(state).backing->canonical;
}
void GpuHomeStates::release(const PlannedValues& state) {
    auto& backing = *state_of(state).backing;
    impl_->workers.run([&](Gpu& gpu) { Impl::release_mine(backing, gpu); });
    backing.resident = false;
}
std::pair<std::size_t, std::size_t> GpuHomeStates::disk_totals(std::size_t local) const {
    return impl_->local.at(local)->tier->disk_totals();
}
StorageTelemetry GpuHomeStates::take_telemetry(std::size_t local) {
    auto& context = *impl_->local.at(local);
    auto result = std::exchange(context.telemetry, {});
    const auto tier = context.tier->take_telemetry();
    for (std::size_t i = StorageTelemetry::file_write; i < StorageTelemetry::count; ++i)
        result.samples[i] = tier.samples[i];
    return result;
}
std::size_t GpuHomeStates::kept_bytes() const {
    return impl_->stored_bytes;
}
} // namespace vibemaquis::gpu_run

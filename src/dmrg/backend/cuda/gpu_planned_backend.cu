#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#include "dmrg/contraction/batched_cut_plan.hpp"
#include "dmrg/plan/gpu_home_action_program.hpp"

#include "base/cuda_check.hpp"
#include "dmrg/backend/action_counts.hpp"
#include "dmrg/backend/cuda/device_davidson.hpp"
#include "dmrg/backend/cuda/gpu_bonds.hpp"
#include "dmrg/backend/cuda/gpu_factorization.hpp"
#include "dmrg/backend/cuda/gpu_home_states.hpp"
#include "dmrg/backend/cuda/gpu_home_step_bond.hpp"
#include "dmrg/backend/cuda/gpu_node.hpp"
#include "dmrg/backend/cuda/gpu_tier.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"
#include <cub/block/block_reduce.cuh>

#include <source_location>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis {
namespace {

using namespace gpu_run;

using Values = GpuHomeValues;
const Values& values_of(const PlannedValues& value) {
    return static_cast<const Values&>(value);
}

// The planned work on the GPUs of every process: one thread per local GPU, NCCL between all ranks'
// GPUs; canonical states at fixed homes, distributed mixes, bounded staging, stored states in
// host memory and files; the local solve in device Davidson over the ranks' row segments.
class Engine {
public:
    Engine(const std::vector<std::size_t>& devices, vm::execution::Communicator* ranks,
           std::size_t host_budget, std::size_t chunk_elements,
           const std::filesystem::path& scratch_dir)
        : node_(devices, ranks), workers_(node_),
          states_(node_, workers_, host_budget, scratch_dir), local_(std::size_t(node_.G)) {
        std::optional<dmrg_detail::Timeline::Scope> timing(std::in_place,
                                                           dmrg_detail::Segment::device_handles);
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
            const Word local_chunk = chunk_;
            workers_.run([&](Gpu& gpu) {
                Word chunk = local_chunk;
                for (const auto& value : node_.gather(gpu.local, {chunk}))
                    chunk = std::min(chunk, value[0]);
                gpu.chunk = chunk;
                if (gpu.local == 0)
                    chunk_ = chunk;
            });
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
                local_[std::size_t(gpu.local)].after_open = device_memory(gpu.pool);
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
        end_action();
        workers_.run([&](Gpu& gpu) {
            auto& g = local_[std::size_t(gpu.local)];
            g.scratch.reset();
            g.segments.reset();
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

    PlannedHandle load(BatchedState state, std::size_t orbitals) {
        return states_.load(std::move(state), orbitals);
    }
    PlannedStepResult step(std::span<const std::uint64_t> words, std::span<const double> site,
                           PlannedHandle source, std::span<const double> bra);
    PlannedHandle keep(const PlannedValues& source, const BatchedLayout& canonical) {
        return states_.keep(source, canonical);
    }
    PlannedHandle expand(const PlannedValues& stored, const BatchedAdjointExpansion& expansion,
                         const BatchedLayout& logical) {
        if (logical.elements() != expansion.full_elements)
            throw std::invalid_argument("home expansion has inconsistent logical geometry");
        return states_.expand(stored, logical);
    }
    std::vector<double> inner_products(const PlannedValues& left, const BatchedLayout& left_layout,
                                       const PlannedValues& right,
                                       const BatchedLayout& right_layout,
                                       std::span<const MemberPair> pairs);
    void prepare(std::span<const std::uint64_t> words, PlannedHandle left, PlannedHandle right,
                 const Su2PairCoupledBasis& basis);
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
        for (std::size_t l = 0; l < local_.size(); ++l) {
            const auto [written, read] = states_.disk_totals(l);
            out.disk_spilled_bytes += written;
            out.disk_read_bytes += read;
        }
        out.host_spilled_bytes = states_.kept_bytes();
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
        std::unique_ptr<ActionBond> action;
        std::unique_ptr<Arena> segments; // the prepared action's diagonal segment
        std::unique_ptr<Arena> scratch;  // one solve's or apply's vectors, replaced by the next
        double* diagonal = nullptr;
        cublasHandle_t vectors = nullptr;
        // The largest action, step and solve allocations since the last report (bytes).
        std::size_t action_bytes = 0, step_bytes = 0, solve_bytes = 0;
        DeviceMemory after_open, after_prepare, after_step;
        std::array<Word, 6> capture_memory{};
        std::array<Word, 5> graph_counts{};
    };
    void end_action() {
        const bool active = !local_.empty() && bool(local_.front().action);
        if (active)
            workers_.run([](Gpu& gpu) { gpu.enter(PhaseClock::step_action_cleanup); });
        workers_.run([&](Gpu& gpu) {
            // Public numerical calls have already joined the action's output stream.
            local_[std::size_t(gpu.local)].action.reset();
        });
        held_[0] = held_[1] = nullptr;
        vector_.reset();
        counts_ = {};
        apply_flops_ = 0;
        workers_.run([&](Gpu& gpu) {
            auto& local = local_[std::size_t(gpu.local)];
            local.scratch.reset();
            local.segments.reset();
            local.diagonal = nullptr;
            if (active)
                gpu.enter(PhaseClock::wait);
        });
    }
    // The prepared action's row segment of this rank: [lo, hi) of the pair vector.
    [[nodiscard]] std::pair<Word, Word> segment(int rank) const {
        return {std::min<Word>(size_, Word(rank) * segment_),
                std::min<Word>(size_, Word(rank + 1) * segment_)};
    }
    // A pair vector in batched order from every rank's segment (`parts[l]`, this process's).
    std::vector<double> whole(const std::vector<const double*>& parts);
    void apply_segments(std::span<const double* const>, std::span<double* const>);

    Node node_;
    Workers workers_;
    GpuHomeStates states_;
    std::vector<Local> local_;
    std::mutex lock_;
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
};

PlannedStepResult Engine::step(std::span<const std::uint64_t> words, std::span<const double> site,
                               PlannedHandle source, std::span<const double> bra) {
    end_action();
    const auto& state = values_of(*source);
    const bool handed_over = source.use_count() == 1;
    auto input = states_.values(*source);
    const auto input_views = states_.canonical_views(*source);
    GpuHomeLayoutPlan layout;
    GpuHomeStepFinal final;
    PlannedHandle output;
    const auto work = gpu_home_step(
        node_, workers_, words, site, bra, states_.canonical(*source),
        states_.physical_layout(*source), input_views, input, state.orbitals,
        [&] {
            if (handed_over)
                states_.release(*source);
        },
        [&](const GpuHomeStepFinal& requested) {
            final = requested;
            layout = states_.layout(final.canonical, final.canonical, final.right, state.orbitals,
                                    plan::gpu_home_member_section(words));
            return GpuHomeStepLayout{layout.host, states_.views(layout)};
        },
        [&] {
            output =
                states_.allocate(final.canonical, layout, state.orbitals, final.cut, final.right);
            return states_.values(*output);
        });
    if (!output)
        throw std::logic_error("home step returned without a destination");
    workers_.run([&](Gpu& gpu) {
        const auto& local = work.at(std::size_t(gpu.local));
        local_[std::size_t(gpu.local)].step_bytes =
            std::max(local_[std::size_t(gpu.local)].step_bytes, local.transient_bytes);
        const auto live = local.program_memory_bytes;
        local_[std::size_t(gpu.local)].after_step = {Word(live[0]), Word(live[1]), Word(live[2])};
        constexpr std::array phases{PhaseClock::step_phase_a, PhaseClock::step_rounds,
                                    PhaseClock::step_drain};
        for (std::size_t stage = 0; stage < phases.size(); ++stage)
            gpu.flops[phases[stage]] += local.gemm_flops[stage];
    });
    double step_flops = 0;
    for (const auto& local : work)
        for (double flops : local.gemm_flops)
            step_flops += flops;
    if (node_.ranks && node_.nodes > 1)
        node_.ranks->sum({&step_flops, 1});
    statistics_.step_flops += step_flops;
    ++statistics_.steps;
    PlannedStepResult result{output, std::move(final.classes), std::move(final.blocks),
                             std::move(final.slabs)};
    leave();
    return result;
}

// Columns reduce independently; one launch consumes a member block in either orientation.
__global__ void member_block_dot(Word rows, Word cols, const double* left, Word ld_left,
                                 bool transpose_left, const double* right, Word ld_right,
                                 bool transpose_right, double scale, double* result,
                                 double* nonfinite) {
    using Reduce = cub::BlockReduce<double, 128>;
    __shared__ typename Reduce::TempStorage scratch;
    for (Word col = blockIdx.x; col < cols; col += gridDim.x) {
        double partial = 0;
        for (Word row = threadIdx.x; row < rows; row += blockDim.x) {
            const auto l = transpose_left ? col + row * ld_left : row + col * ld_left;
            const auto r = transpose_right ? col + row * ld_right : row + col * ld_right;
            partial += left[l] * right[r];
        }
        const double value = Reduce(scratch).Sum(partial);
        if (threadIdx.x == 0) {
            // Check before scaling so a zero coefficient cannot hide a nonfinite column.
            if (!isfinite(value))
                atomicAdd(nonfinite, 1.0);
            else
                atomicAdd(result, scale * value);
        }
        __syncthreads();
    }
}

// RDM strings stream only when their homes differ; co-owned operators are read as views.
std::vector<double> Engine::inner_products(const PlannedValues& left,
                                           const BatchedLayout& left_layout,
                                           const PlannedValues& right,
                                           const BatchedLayout& right_layout,
                                           std::span<const MemberPair> pairs) {
    const auto received_before = statistics_.pair_received_bytes;
    const auto pieces_before = statistics_.pair_pieces;
    std::vector<double> result(pairs.size());
    if (pairs.empty())
        return result;
    const auto& left_state = values_of(left);
    const auto& right_state = values_of(right);
    const auto ap = states_.layout(states_.canonical(left), left_layout, left_state.right,
                                   left_state.orbitals, {});
    const auto bp = states_.layout(states_.canonical(right), right_layout, right_state.right,
                                   right_state.orbitals, {});
    const auto& a = ap.host;
    const auto& b = bp.host;
    auto av = states_.values(left), bv = states_.values(right);
    std::vector<std::vector<double>> partial(std::size_t(node_.G),
                                             std::vector<double>(pairs.size()));
    const auto each_block = [&](auto&& consume) {
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto& pair = pairs[i];
            if (pair.a_class >= left_layout.classes().size() ||
                pair.b_class >= right_layout.classes().size())
                throw std::out_of_range("home member product class is absent");
            const auto& cls = left_layout.classes()[pair.a_class];
            static_cast<void>(cls.members.at(pair.a_member));
            static_cast<void>(right_layout.classes()[pair.b_class].members.at(pair.b_member));
            for (std::size_t q = 0; q < cls.blocks.size(); ++q) {
                const auto& slab = left_layout.slab(pair.a_class, q);
                const auto block = right_layout.find_block(pair.b_class, slab.source, slab.target);
                if (block == BatchedLayout::npos)
                    continue;
                const auto& other = right_layout.slab(pair.b_class, block);
                if (slab.rows != other.rows || slab.cols != other.cols)
                    throw std::invalid_argument("home inner product block extents differ");
                const auto& l = a.member(cls.blocks[q].slab, cls.blocks[q].run + pair.a_member);
                const auto& r = b.member(right_layout.classes()[pair.b_class].blocks[block].slab,
                                         right_layout.classes()[pair.b_class].blocks[block].run +
                                             pair.b_member);
                if (l.present && r.present)
                    consume(i, slab.rows, slab.cols, l, r);
            }
        }
    };
    struct Dots {
        int device = 0;
        std::unique_ptr<Arena> arena;
        Pinned host;
        double *results = nullptr, *pinned = nullptr;
        ~Dots() {
            const cuda_detail::CurrentDevice restore;
            (void)cudaSetDevice(device);
            arena.reset();
        }
    };
    std::vector<Dots> dots(std::size_t(node_.G));
    workers_.run([&](Gpu& gpu) {
        auto& d = dots[std::size_t(gpu.local)];
        d.device = int(node_.devices[std::size_t(gpu.local)]);
        d.arena = std::make_unique<Arena>(gpu.stream);
        d.results = d.arena->get<double>(Index(pairs.size() + 1));
        StorageTelemetry telemetry;
        d.pinned = d.host.at_least(pairs.size() + 1, telemetry);
        plan::DeviceExecution{gpu.stream}.zero(d.results,
                                               Index((pairs.size() + 1) * sizeof(double)));
    });
    const auto dot = [&](Gpu& gpu, std::size_t pair, Word rows, Word cols, const double* l,
                         Word ld_l, bool transpose_l, const double* r, Word ld_r, bool transpose_r,
                         double scale) {
        if (!rows || !cols)
            return;
        auto* results = dots[std::size_t(gpu.local)].results;
        member_block_dot<<<unsigned(std::min<Word>(65535, cols)), 128, 0, gpu.stream>>>(
            rows, cols, l, ld_l, transpose_l, r, ld_r, transpose_r, scale, results + pair,
            results + pairs.size());
        cuda_detail::check(cudaGetLastError(), "home member block product");
        gpu.flops[PhaseClock::pair_products] += 2.0 * double(rows) * double(cols);
    };
    workers_.run([&](Gpu& gpu) {
        gpu.enter(PhaseClock::pair_products);
        each_block([&](std::size_t i, Word rows, Word cols, const auto& l, const auto& r) {
            if (l.owner == r.owner && l.owner == Word(gpu.rank))
                dot(gpu, i, rows, cols, av[l.owner] + l.offset, l.leading_dimension, l.transposed,
                    bv[r.owner] + r.offset, r.leading_dimension, r.transposed, l.scale * r.scale);
        });
    });
    const Word capacity = plan::single_batch_bytes / sizeof(double);
    std::vector<std::unique_ptr<Arena>> memory(std::size_t(node_.G));
    std::vector<double*> receive(std::size_t(node_.G));
    const auto& stored = states_.canonical(left);
    using Read = std::pair<Word, OperatorIdentity>; // reader, canonical member
    std::map<Read, std::vector<std::size_t>> readers;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        const auto& identity = left_layout.classes()[pair.a_class].members[pair.a_member];
        const auto canonical = stored.find(identity) ? identity : adjoint_key(identity).stored;
        const auto reader =
            plan::operator_home(right_layout.classes()[pair.b_class].members[pair.b_member],
                                right_state.orbitals, Word(node_.R));
        if (reader != plan::operator_home(canonical, left_state.orbitals, Word(node_.R)))
            readers[{reader, canonical}].push_back(i);
    }
    struct Product {
        std::size_t pair;
        plan::MemberView left, right;
    };
    for (const auto& [key, indices] : readers) {
        const auto [reader, identity] = key;
        if (plan::pair_operator(identity.family))
            throw std::logic_error("member product would communicate a raw pair");
        const auto at = stored.find(identity);
        if (!at)
            throw std::logic_error("RDM canonical source is absent");
        const Word owner = plan::operator_home(identity, left_state.orbitals, Word(node_.R));
        const auto& cls = stored.classes()[at->first];
        for (std::size_t sector = 0; sector < cls.blocks.size(); ++sector) {
            const auto& slab = stored.slab(at->first, sector);
            const auto block =
                std::find_if(a.blocks.begin(), a.blocks.end(), [&](const auto& item) {
                    return item.owner == owner && item.cls == at->first && item.block == sector &&
                           !plan::pair_operator(cls.members[item.members.front()].family);
                });
            if (block == a.blocks.end())
                throw std::logic_error("RDM canonical physical block is absent");
            const auto member =
                std::lower_bound(block->members.begin(), block->members.end(), at->second);
            if (member == block->members.end() || *member != at->second)
                throw std::logic_error("RDM canonical local ordinal is absent");
            const Word offset =
                block->offset + Word(member - block->members.begin()) * block->member_stride;
            std::vector<Product> products;
            for (const auto i : indices) {
                const auto& pair = pairs[i];
                const auto& left_class = left_layout.classes()[pair.a_class];
                const bool transpose = !stored.find(left_class.members[pair.a_member]);
                const auto source = transpose ? slab.target : slab.source;
                const auto target = transpose ? slab.source : slab.target;
                const auto lb = left_layout.find_block(pair.a_class, source, target),
                           rb = right_layout.find_block(pair.b_class, source, target);
                if (lb == BatchedLayout::npos || rb == BatchedLayout::npos)
                    continue;
                const auto& l =
                    a.member(left_class.blocks[lb].slab, left_class.blocks[lb].run + pair.a_member);
                const auto& r =
                    b.member(right_layout.classes()[pair.b_class].blocks[rb].slab,
                             right_layout.classes()[pair.b_class].blocks[rb].run + pair.b_member);
                if (l.present && r.present)
                    products.push_back({i, l, r});
            }
            if (products.empty())
                continue;
            if (block->column_stride != block->rows || block->rows > capacity)
                throw std::logic_error("streamed nonpair is not a bounded canonical matrix");
            const Word columns = capacity / block->rows;
            for (Word first = 0; first < block->cols; first += columns) {
                const Word count = std::min(columns, block->cols - first),
                           elements = block->rows * count;
                workers_.run([&](Gpu& gpu) {
                    const auto local = std::size_t(gpu.local);
                    gpu.enter(PhaseClock::pair_exchange);
                    if (Word(gpu.rank) == reader && !memory[local]) {
                        memory[local] = std::make_unique<Arena>(gpu.stream);
                        receive[local] = memory[local]->get<double>(Index(capacity));
                    }
                    nc(ncclGroupStart(), "RDM member stream");
                    if (Word(gpu.rank) == owner) {
                        gpu.transfer(TransferClass::member_stream)
                            .peer(owner, reader, gpu.physical_nodes, elements * sizeof(double), 0);
                        nc(ncclSend(av[owner] + offset + first * block->column_stride, elements,
                                    ncclDouble, int(reader), gpu.comm, gpu.stream),
                           "send RDM member");
                    }
                    if (Word(gpu.rank) == reader) {
                        gpu.transfer(TransferClass::member_stream)
                            .peer(reader, owner, gpu.physical_nodes, 0, elements * sizeof(double));
                        nc(ncclRecv(receive[local], elements, ncclDouble, int(owner), gpu.comm,
                                    gpu.stream),
                           "receive RDM member");
                    }
                    nc(ncclGroupEnd(), "RDM member stream end");
                    if (Word(gpu.rank) == reader) {
                        gpu.enter(PhaseClock::pair_products);
                        for (const auto& product : products) {
                            const auto& l = product.left;
                            const auto& r = product.right;
                            const double* right_values = bv[r.owner] + r.offset;
                            if (l.transposed) {
                                right_values += r.transposed ? first * r.leading_dimension : first;
                                dot(gpu, product.pair, count, l.rows, receive[local], l.rows, true,
                                    right_values, r.leading_dimension, r.transposed,
                                    l.scale * r.scale);
                            } else {
                                right_values += r.transposed ? first : first * r.leading_dimension;
                                dot(gpu, product.pair, l.rows, count, receive[local], l.rows, false,
                                    right_values, r.leading_dimension, r.transposed,
                                    l.scale * r.scale);
                            }
                        }
                    }
                });
                if (reader >= Word(node_.first) && reader < Word(node_.first + node_.G)) {
                    statistics_.pair_received_bytes += elements * sizeof(double);
                    ++statistics_.pair_pieces;
                }
            }
        }
    }
    workers_.run([&](Gpu& gpu) {
        auto& d = dots[std::size_t(gpu.local)];
        cuda_detail::check(cudaMemcpyAsync(d.pinned, d.results, (pairs.size() + 1) * sizeof(double),
                                           cudaMemcpyDeviceToHost, gpu.stream),
                           "download home pair products and finite flag");
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home products complete");
        d.arena.reset();
        memory[std::size_t(gpu.local)].reset();
        const auto* values = d.pinned;
        if (values[pairs.size()] != 0)
            throw std::runtime_error("nonfinite home operator product");
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            if (!std::isfinite(values[i]))
                throw std::runtime_error("nonfinite home operator product");
            partial[std::size_t(gpu.local)][i] = values[i];
        }

        gpu.enter(PhaseClock::pair_sum);
    });
    for (const auto& values : partial)
        for (std::size_t i = 0; i < pairs.size(); ++i)
            result[i] += values[i];
    if (node_.ranks && node_.nodes > 1)
        node_.ranks->sum(result);
    if (node_.ranks && node_.nodes > 1) {
        std::array<double, 2> traffic{double(statistics_.pair_received_bytes - received_before),
                                      double(statistics_.pair_pieces - pieces_before)};
        node_.ranks->sum(traffic);
        statistics_.pair_received_bytes = received_before + std::size_t(traffic[0]);
        statistics_.pair_pieces = pieces_before + std::size_t(traffic[1]);
    }
    ++statistics_.inner_products;
    leave();
    return result;
}

void Engine::prepare(std::span<const std::uint64_t> words, PlannedHandle left, PlannedHandle right,
                     const Su2PairCoupledBasis& basis) {
    end_action();
    vector_ = std::make_unique<BatchedPairVector>(basis);
    size_ = vector_->size();
    segment_ = (size_ + Word(node_.R) - 1) / Word(node_.R);
    auto left_values = states_.values(*left), right_values = states_.values(*right);
    const auto left_layout = states_.canonical_views(*left);
    const auto right_layout = states_.canonical_views(*right);
    auto actions = prepare_actions(node_, workers_, words, left_layout, right_layout, left_values,
                                   right_values, size_, chunk_);
    for (std::size_t l = 0; l < local_.size(); ++l)
        local_[l].action = std::move(actions[std::size_t(node_.first) + l]);
    held_[0] = std::move(left);
    held_[1] = std::move(right);
    PlannedActionCounts counts;
    workers_.run([&](Gpu& gpu) {
        const auto l = std::size_t(gpu.local);
        auto& local = local_[l];
        local.capture_memory = local.action->capture_resources;
        const auto graphs = local.action->graphs.counts();
        const std::array<Word, 5> graph_counts{graphs.captured, graphs.updated, graphs.instantiated,
                                               graphs.retired, graphs.nodes};
        for (std::size_t i = 0; i < graph_counts.size(); ++i)
            local.graph_counts[i] += graph_counts[i];
        gpu.enter(PhaseClock::diagonal);
        local.action_bytes = std::max(local.action_bytes, local.action->arena.bytes);
        local.segments = std::make_unique<Arena>(gpu.stream);
        local.diagonal = local.segments->get<double>(Index(segment_));
        gpu.transfer(TransferClass::diagonal_reduce_scatter)
            .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_,
                        gpu.physical_nodes.size());
        nc(ncclReduceScatter(local.action->output, local.diagonal, segment_, ncclDouble, ncclSum,
                             gpu.comm, gpu.stream),
           "home diagonal reduce scatter");
        // The diagonal and its consumers use this stream; let CPU setup overlap its tail.
        local.after_prepare = device_memory(gpu.pool);
        gpu.enter(PhaseClock::wait);
        const std::lock_guard<std::mutex> hold(lock_);
        merge_counts(counts, local.action->counts());
    });
    if (node_.ranks && node_.nodes > 1) {
        std::array<double, 4> totals{counts.stage1, counts.stage2, counts.finals,
                                     double(counts.outputs)};
        node_.ranks->sum(totals);
        counts.stage1 = totals[0];
        counts.stage2 = totals[1];
        counts.finals = totals[2];
        counts.outputs = std::size_t(totals[3]);
        // Nonnegative finite doubles sort in the same order as their unsigned bits.
        std::array<std::uint64_t, 2> largest{std::bit_cast<std::uint64_t>(counts.largest_chunk),
                                             std::bit_cast<std::uint64_t>(counts.largest_device)};
        node_.ranks->max(largest);
        counts.largest_chunk = std::bit_cast<double>(largest[0]);
        counts.largest_device = std::bit_cast<double>(largest[1]);
    }
    counts_ = counts;
    apply_flops_ = counts.stage1 + counts.stage2 + counts.finals;
    leave();
}

void Engine::apply_segments(std::span<const double* const> input, std::span<double* const> output) {
    workers_.run([&](Gpu& gpu) {
        const auto local = std::size_t(gpu.local);
        auto& action = *local_[local].action;
        gpu.enter(PhaseClock::gather);
        gpu.transfer(TransferClass::apply_allgather)
            .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_, std::size_t(node_.R));
        nc(ncclAllGather(input[local], action.input, segment_, ncclDouble, gpu.comm, gpu.stream),
           "all-gather");
        action.apply();
        gpu.enter(PhaseClock::reduce);
        gpu.transfer(TransferClass::apply_reduce_scatter)
            .collective(std::size_t(gpu.rank), gpu.physical_nodes, segment_, std::size_t(node_.R));
        nc(ncclReduceScatter(action.output, output[local], segment_, ncclDouble, ncclSum, gpu.comm,
                             gpu.stream),
           "reduce-scatter");
        gpu.enter(PhaseClock::davidson);
    });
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
             const std::vector<const double*> inputs(in.parts.begin(), in.parts.end());
             apply_segments(inputs, out.parts);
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
        throw std::logic_error("planned GPU backend has no prepared action");
    const cuda_detail::CurrentDevice restore;
    std::vector<double> batched(size_);
    vector_->gather(input, batched);
    std::vector<const double*> inputs(std::size_t(node_.G));
    std::vector<double*> outputs(std::size_t(node_.G));
    workers_.run([&](Gpu& gpu) {
        const auto l = std::size_t(gpu.local);
        auto& local = local_[l];
        const auto [first, last] = segment(gpu.rank);
        gpu.enter(PhaseClock::gather);
        local.scratch = std::make_unique<Arena>(gpu.stream);
        auto* from = local.scratch->get<double>(Index(segment_));
        inputs[l] = from;
        outputs[l] = local.scratch->get<double>(Index(segment_));
        cuda_detail::check(cudaMemsetAsync(from, 0, segment_ * sizeof(double), gpu.stream),
                           "clear input segment");
        if (last > first)
            cuda_detail::check(cudaMemcpyAsync(from, batched.data() + first,
                                               (last - first) * sizeof(double),
                                               cudaMemcpyHostToDevice, gpu.stream),
                               "load input segment");
    });
    apply_segments(inputs, outputs);
    workers_.run([&](Gpu& gpu) {
        cuda_detail::check(cudaStreamSynchronize(gpu.stream), "home apply complete");
        gpu.enter(PhaseClock::wait);
    });
    const std::vector<const double*> parts(outputs.begin(), outputs.end());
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
    constexpr std::array memory{"peak",
                                "pool_reserved",
                                "action",
                                "step",
                                "solve",
                                "device_total",
                                "action_chunk_bytes",
                                "baseline_device_used",
                                "baseline_pool_used",
                                "baseline_pool_reserved",
                                "nccl_device_used",
                                "nccl_pool_used",
                                "nccl_pool_reserved",
                                "handles_device_used",
                                "handles_pool_used",
                                "handles_pool_reserved",
                                "connections_device_used",
                                "connections_pool_used",
                                "connections_pool_reserved",
                                "open_device_used",
                                "open_pool_used",
                                "open_pool_reserved",
                                "prepare_device_used",
                                "prepare_pool_used",
                                "prepare_pool_reserved",
                                "report_device_used",
                                "report_pool_used",
                                "report_pool_reserved",
                                "step_live_device_used",
                                "step_live_pool_used",
                                "step_live_pool_reserved",
                                "capture_before_device_used",
                                "capture_live_device_used",
                                "capture_before_pool_reserved",
                                "capture_live_pool_reserved",
                                "capture_released_device_used",
                                "capture_released_pool_reserved"};
    std::vector<std::vector<Word>> all;
    workers_.run([&](Gpu& gpu) {
        auto& g = local_[std::size_t(gpu.local)];
        const auto [host, stream] = gpu.clock.take();
        const auto flops = std::exchange(gpu.flops, {});
        std::vector<Word> mine;
        for (const auto* phases : {&host, &stream, &flops})
            for (const double x : *phases)
                mine.push_back(plan::as_word(x));
        for (const auto bytes :
             {std::size_t(gpu.high()), std::size_t(gpu.reserved_high()), g.action_bytes,
              g.step_bytes, g.solve_bytes, std::size_t(gpu.device_total_bytes),
              std::size_t(gpu.chunk * sizeof(double))})
            mine.push_back(plan::as_word(double(bytes)));
        const auto report_memory = device_memory(gpu.pool);
        for (const auto& sample :
             {node_.before_nccl[std::size_t(gpu.local)], node_.after_nccl[std::size_t(gpu.local)],
              gpu.after_handles, gpu.after_connections, g.after_open, g.after_prepare,
              report_memory, g.after_step})
            for (const Word value : {sample.device_used, sample.pool_used, sample.pool_reserved})
                mine.push_back(plan::as_word(double(value)));
        for (const Word value : g.capture_memory)
            mine.push_back(plan::as_word(double(value)));
        const auto [written, read] = states_.disk_totals(std::size_t(gpu.local));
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
        const auto storage = states_.take_telemetry(std::size_t(gpu.local));
        for (std::size_t i = 0; i < StorageTelemetry::count; ++i) {
            const auto& sample = storage.samples[i];
            for (const double value :
                 {sample.sum, sample.maximum, double(sample.bytes), double(sample.operations)})
                mine.push_back(plan::as_word(value));
        }
        for (const Word value : g.graph_counts)
            mine.push_back(plan::as_word(double(value)));
        for (const Word value : gpu.matrix_counts)
            mine.push_back(plan::as_word(double(value)));
        gpu.matrix_counts = {};
        gpu.reset_high();
        g.action_bytes = g.step_bytes = g.solve_bytes = 0;
        g.after_prepare = g.after_step = {};
        g.capture_memory = {};
        g.graph_counts = {};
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
    for (const auto* name : {"captured", "updated", "instantiated", "retired", "nodes"})
        row(out.graph_counts, name, at++, true);
    for (const auto* name : {"mix.cublas_calls", "mix.pack_kernels", "mix.pack_bytes",
                             "mix.classes", "boundary.cublas_calls", "boundary.classes"})
        row(out.matrix_work, name, at++, true);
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
         std::size_t host_budget, std::size_t chunk_elements,
         const std::filesystem::path& scratch_dir)
        : engine(devices, ranks, host_budget, chunk_elements, scratch_dir) {}
    Engine engine;
};

GpuPlannedBackend::GpuPlannedBackend(const std::vector<std::size_t>& devices,
                                     vm::execution::Communicator* ranks, std::size_t host_budget,
                                     std::size_t chunk_elements,
                                     std::filesystem::path scratch_dir) {
    if (devices.empty())
        throw std::invalid_argument("the planned GPU backend needs a device");
    const cuda_detail::CurrentDevice restore;
    impl_ = std::make_unique<Impl>(devices, ranks, host_budget, chunk_elements, scratch_dir);
}
GpuPlannedBackend::~GpuPlannedBackend() = default;

PlannedHandle GpuPlannedBackend::load(BatchedState state, std::size_t orbitals) {
    return impl_->engine.load(std::move(state), orbitals);
}
PlannedStepResult GpuPlannedBackend::step(std::span<const std::uint64_t> words,
                                          std::span<const double> site, PlannedHandle source,
                                          std::span<const double> bra) {
    const cuda_detail::CurrentDevice restore;
    return impl_->engine.step(words, site, std::move(source), bra);
}
PlannedHandle GpuPlannedBackend::keep(const PlannedValues& values, const BatchedLayout& from,
                                      const BatchedLayout& to) {
    const cuda_detail::CurrentDevice restore;
    static_cast<void>(from);
    return impl_->engine.keep(values, to);
}
PlannedHandle GpuPlannedBackend::expand(const PlannedValues& stored,
                                        const BatchedAdjointExpansion& expansion,
                                        const BatchedLayout& logical) {
    const cuda_detail::CurrentDevice restore;
    return impl_->engine.expand(stored, expansion, logical);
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
                                int /*moving_side*/) {
    const cuda_detail::CurrentDevice restore;
    impl_->engine.prepare(words, std::move(left), std::move(right), basis);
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

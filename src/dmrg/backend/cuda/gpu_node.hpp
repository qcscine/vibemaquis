// The GPUs of one process as ranks of a run over every process: one thread per GPU (its stream,
// cuBLAS handle and lanes, pool and NCCL communicator), NCCL between all ranks' GPUs, host tables
// gathered through the run's communicator. Ranks are global GPU indices (process * GPUs per process
// + local GPU); every process drives as many GPUs.
#pragma once

#include "base/nccl_check.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/copy_plan.hpp"
#include "dmrg/backend/cuda/gpu_pinned.hpp"
#include "dmrg/backend/cuda/planned_run.cuh"
#include "dmrg/backend/transfer_telemetry.hpp"
#include "dmrg/plan/exchange_plan.hpp"
#include "dmrg/plan/execution.hpp"
#include "dmrg/plan/memory.hpp"
#include "dmrg/runtime/timeline.hpp"
#include "dmrg/support/errors.hpp"
#include "execution/communicator.hpp"

#include <cub/device/device_memcpy.cuh>
#include <nccl.h>
#include <sched.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace vibemaquis::gpu_run {

using plan::Index;
using plan::Word;

// Stream-ordered device memory from the current device's pool, returned together.
struct Arena {
    explicit Arena(cudaStream_t s) : stream(s) {}
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    ~Arena() {
        for (void* p : blocks)
            (void)cudaFreeAsync(p, stream);
    }
    // A failure names the caller, the request and what this arena already holds.
    template <class T>
    T* get(Index count, const std::source_location& where = std::source_location::current()) {
        void* p = nullptr;
        const auto b = std::size_t(std::max<Index>(count, 1)) * sizeof(T);
        const auto holds = "allocate (arena holds " + vm::base::gb(bytes) + " in " +
                           vm::base::text(blocks.size()) + " blocks)";
        cuda_detail::check_allocation(cuda_detail::pool_allocate(&p, b, stream), holds.c_str(), b,
                                      where);
        blocks.push_back(p);
        bytes += b;
        return static_cast<T*>(p);
    }
    cudaStream_t stream;
    std::vector<void*> blocks;
    std::size_t bytes = 0;
};

// `n` (at least one) device doubles from the current device's pool on `stream`; a failure names
// the caller and the request.
inline double* allocate(Word n, cudaStream_t stream,
                        const std::source_location& where = std::source_location::current()) {
    void* p = nullptr;
    const auto bytes = std::size_t(std::max<Word>(n, 1)) * sizeof(double);
    cuda_detail::check_allocation(cuda_detail::pool_allocate(&p, bytes, stream), "allocate", bytes,
                                  where);
    return static_cast<double*>(p);
}

// Lists as one word list (count, then per list its length and words) and back.
inline std::vector<Word> flatten(const std::vector<std::vector<Word>>& lists) {
    std::vector<Word> out{Word(lists.size())};
    for (const auto& l : lists) {
        out.push_back(Word(l.size()));
        out.insert(out.end(), l.begin(), l.end());
    }
    return out;
}
inline std::vector<std::vector<Word>> unflatten(const std::vector<Word>& flat) {
    std::vector<std::vector<Word>> out(flat.at(0));
    for (std::size_t q = 1, i = 0; i < out.size(); ++i) {
        out[i].assign(flat.begin() + std::ptrdiff_t(q + 1),
                      flat.begin() + std::ptrdiff_t(q + 1 + flat[q]));
        q += 1 + flat[q];
    }
    return out;
}

// Piece i's source, target and size in bytes (a pieces table: three words per piece).
struct PieceSource {
    const Word* table;
    const double* base;
    __host__ __device__ const double* operator()(Index i) const { return base + table[3 * i]; }
};
struct PieceTarget {
    const Word* table;
    double* base;
    __host__ __device__ double* operator()(Index i) const { return base + table[3 * i + 2]; }
};
struct PieceBytes {
    const Word* table;
    __host__ __device__ std::size_t operator()(Index i) const {
        return std::size_t(table[3 * i + 1]) * sizeof(double);
    }
};
// A list of pieces (from offset, elements, to offset; three words each) as one batched copy
// (cub::DeviceMemcpy::Batched): its table on the device and the copy's scratch.
class Pieces {
public:
    Pieces() = default;
    Pieces(Index count, const Word* table, void* scratch, std::size_t scratch_bytes)
        : count_(count), table_(table), scratch_(scratch), scratch_bytes_(scratch_bytes) {}
    static std::size_t scratch_bytes(Index count) {
        if (count == 0)
            return 0;
        Pieces p;
        p.count_ = count;
        cuda_detail::check(p.batched(nullptr, nullptr, nullptr, nullptr, nullptr), "copy scratch");
        return p.scratch_bytes_;
    }
    // `list`'s pieces, the table and scratch from `values` (copies once x has synchronized).
    Pieces(const std::vector<Word>& list, Arena& values, const plan::DeviceExecution& x)
        : count_(Index(list.size() / 3)) {
        if (count_ == 0)
            return;
        auto* table = values.get<Word>(Index(list.size()));
        x.copy(table, list.data(), Index(list.size() * sizeof(Word)));
        table_ = table;
        scratch_bytes_ = scratch_bytes(count_);
        scratch_ = values.get<unsigned char>(Index(scratch_bytes_));
    }
    void copy(const double* from, double* to, cudaStream_t stream) const {
        if (count_ != 0)
            cuda_detail::check(batched(scratch_, table_, from, to, stream), "batched copy");
    }

private:
    // Sizes the scratch when `scratch` is null, else copies.
    cudaError_t batched(void* scratch, const Word* table, const double* from, double* to,
                        cudaStream_t stream) const {
        const thrust::counting_iterator<Index> at(0);
        return cub::DeviceMemcpy::Batched(
            scratch, scratch_bytes_, thrust::make_transform_iterator(at, PieceSource{table, from}),
            thrust::make_transform_iterator(at, PieceTarget{table, to}),
            thrust::make_transform_iterator(at, PieceBytes{table}), count_, stream);
    }
    Index count_ = 0;
    const Word* table_ = nullptr;
    void* scratch_ = nullptr;
    mutable std::size_t scratch_bytes_ = 0;
};

// One process's GPUs (CUDA ordinals `devices`) as ranks over the run's processes (`ranks`; none:
// this process alone): their NCCL communicators, a barrier, and gathers of host tables.
struct Node {
    int G = 0, nodes = 1, node = 0, R = 0,
        first = 0; // GPUs here, processes, this one, ranks, first rank here
    std::vector<int> devices;
    vm::execution::Communicator* ranks = nullptr;
    std::vector<ncclComm_t> comms;
    std::unique_ptr<std::barrier<>> sync;
    std::vector<std::vector<Word>> slots, gathered;
    std::vector<std::uint64_t> gpu_nodes;

    Node(const std::vector<std::size_t>& ordinals, vm::execution::Communicator* run)
        : G(int(ordinals.size())), ranks(run) {
        const dmrg_detail::Timeline::Scope timing(dmrg_detail::Segment::device_communicators);
        for (const auto o : ordinals)
            devices.push_back(int(o));
        if (ranks != nullptr) {
            nodes = int(ranks->size());
            node = int(ranks->rank());
            if (!ranks->agree(std::uint64_t(G)))
                throw std::invalid_argument("every process of a run drives as many GPUs: rank " +
                                            vm::base::text(ranks->rank()) + " of " +
                                            vm::base::text(ranks->size()) + " drives " +
                                            vm::base::text(G) + ", another rank differs");
        }
        reject_shared_gpus();
        require_nccl_version();
        comms.resize(static_cast<std::size_t>(G));
        sync = std::make_unique<std::barrier<>>(G);
        slots.resize(static_cast<std::size_t>(G));
        R = nodes * G;
        first = node * G;
        std::vector<std::uint64_t> roots(static_cast<std::size_t>(nodes), 0U);
        if (ranks != nullptr) {
            const std::uint64_t root = ranks->node_root();
            ranks->gather(std::as_bytes(std::span(&root, 1)),
                          std::as_writable_bytes(std::span(roots)));
        }
        for (const auto root : roots)
            gpu_nodes.insert(gpu_nodes.end(), std::size_t(G), root);
        ncclUniqueId id;
        if (node == 0)
            nc(ncclGetUniqueId(&id), "unique id");
        if (ranks != nullptr)
            ranks->broadcast(std::as_writable_bytes(std::span(&id, 1)), 0U);
        nc(ncclGroupStart(), "group");
        for (int l = 0; l < G; ++l) {
            cuda_detail::check(cudaSetDevice(devices[std::size_t(l)]), "select device");
            nc(ncclCommInitRank(&comms[std::size_t(l)], R, id, first + l), "init");
        }
        nc(ncclGroupEnd(), "group end");
    }
    // The loaded library, not the build's header: before 2.23, NCCL read another GPU's async-pool
    // buffers in the same process over PCIe direct P2P without access to them.
    void require_nccl_version() const {
        if (G < 2)
            return;
        int version = 0;
        nc(ncclGetVersion(&version), "version");
        if (version < NCCL_VERSION(2, 23, 0))
            throw std::runtime_error("one process driving several GPUs needs NCCL 2.23 or newer; "
                                     "loaded NCCL " +
                                     std::to_string(version / 10000) + "." +
                                     std::to_string(version / 100 % 100) + "." +
                                     std::to_string(version % 100));
    }
    // Every rank of the run on its own physical GPU: NCCL takes no GPU twice in a communicator,
    // and two processes on one would deadlock there. Every process sees the same table, so all
    // reject together, before any NCCL call.
    void reject_shared_gpus() const {
        constexpr std::size_t uuid_bytes = sizeof(cudaUUID_t);
        std::vector<std::byte> mine(std::size_t(G) * uuid_bytes);
        for (int l = 0; l < G; ++l) {
            cudaDeviceProp properties{};
            cuda_detail::check(cudaGetDeviceProperties(&properties, devices[std::size_t(l)]),
                               "device properties");
            std::memcpy(mine.data() + std::size_t(l) * uuid_bytes, &properties.uuid, uuid_bytes);
        }
        std::vector<std::byte> all = mine;
        if (ranks != nullptr) {
            all.resize(mine.size() * std::size_t(nodes));
            ranks->gather(mine, all);
        }
        const std::size_t count = all.size() / uuid_bytes;
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t j = i + 1U; j < count; ++j)
                if (std::memcmp(all.data() + i * uuid_bytes, all.data() + j * uuid_bytes,
                                uuid_bytes) == 0)
                    throw std::invalid_argument(
                        "every rank of a distributed run needs its own GPU; two share one: GPUs " +
                        vm::base::text(i) + " and " + vm::base::text(j) + " of the gathered " +
                        vm::base::text(count) + " have the same UUID");
    }
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    ~Node() {
        dmrg_detail::OperationRegion timing(OperationDetail::cleanup_communicators);
        for (auto c : comms)
            (void)ncclCommDestroy(c);
    }
    // Every rank's `mine`, indexed by rank (call from every GPU thread of every process).
    std::vector<std::vector<Word>> gather(int local, std::vector<Word> mine) {
        slots[std::size_t(local)] = std::move(mine);
        sync->arrive_and_wait();
        if (local == 0) {
            if (nodes == 1)
                gathered = slots;
            else {
                // Every process's flattened lists, padded to the longest.
                const auto flat = flatten(slots);
                std::vector<Word> lengths(static_cast<std::size_t>(nodes));
                const Word n = flat.size();
                ranks->gather(std::as_bytes(std::span(&n, 1)),
                              std::as_writable_bytes(std::span(lengths)));
                const Word longest = *std::max_element(lengths.begin(), lengths.end());
                std::vector<Word> padded(flat), all(longest * Word(nodes));
                padded.resize(longest);
                ranks->gather(std::as_bytes(std::span(padded)),
                              std::as_writable_bytes(std::span(all)));
                gathered.clear();
                for (int i = 0; i < nodes; ++i) {
                    const auto at = all.begin() + std::ptrdiff_t(longest * Word(i));
                    for (auto& p : unflatten(
                             std::vector<Word>(at, at + std::ptrdiff_t(lengths[std::size_t(i)]))))
                        gathered.push_back(std::move(p));
                }
            }
        }
        sync->arrive_and_wait();
        auto out = gathered;
        sync->arrive_and_wait();
        return out;
    }
    // The largest of every rank's `n`.
    std::size_t agree(int local, std::size_t n) {
        std::size_t m = 0;
        for (const auto& v : gather(local, {Word(n)}))
            m = std::max<std::size_t>(m, v[0]);
        return m;
    }
};

// Where one GPU's time goes. Its thread marks each phase as it enters it: a host timestamp and a
// timing event on the GPU's stream. A phase's host seconds are its thread's time from its mark to
// the next (idle, wait and davidson are not the thread's); its stream seconds run from its event to
// the next one, so the phases partition the stream's time, idle and waits included. Events are read
// once the stream has passed them (no synchronization); a later take reports the rest.
class PhaseClock {
public:
    enum Phase : std::size_t {
        idle,           // outside the engine's calls: the driver's own work (split, SVD, ...)
        wait,           // inside a call, this GPU's part done: the other GPUs, ranks or the host
        plan,           // the action planned on the GPU and its tables read
        home_plan,      // home placement on the planning device
        home_move_plan, // host routing of unread operands into the existing exchange
        plan_exchange,  // the ranks' mix regions and pack needs gathered, the mix groups planned
        place,          // the states moved to the action's cuts
        tables,         // the action's calls, exchanges and buffers
        packs,          // the packed operands from every rank
        mix_groups,     // the distributed mixes computed and delivered
        mixes,          // this rank's mixes and the diagonal's terms
        capture,        // the apply graphs captured and instantiated
        diagonal,       // the diagonal reduced to its segments
        solve_setup,    // the solve's vectors
        gather,         // an apply's input vector gathered from every rank
        stage1,         // an apply's stage-1 graphs
        stage2,         // an apply's stage-2 graphs
        finals,         // an apply's final graphs
        reduce,         // an apply's output rows summed to their ranks
        davidson,       // between applies: the eigensolver's vector work
        step_plan,      // the step planned on the GPU and its tables read
        step_exchange,  // the ranks' source needs gathered, the gather's exchange built
        step_place,     // the step's source moved to its cuts, the destination's cuts
        step_gather,    // the source sub-slabs gathered from the ranks
        step_prepare,   // the step's site, buffers and calls
        step_phase_a,   // phase A: the source's combinations into the temporaries
        step_rounds,    // the destination rounds, their reductions overlapped
        step_drain,     // the last rounds' reductions
        fetch,          // a stored state back from the tiers
        store,          // a state down to the host tier
        trim,           // a state's kept members copied out
        pair_plan,      // inner products: the copies and products planned on the host
        pair_place,     // inner products: a loaded or expanded state moved to its cuts
        pair_copy_plan, // inner products: the copies' exchange planned on the host
        pair_pack,      // inner products: the needed columns copied side by side on the GPU
        pair_exchange,  // inner products: other ranks' columns received
        pair_products,  // inner products: the GEMMs
        pair_read,      // inner products: the sums read back
        pair_sum,       // inner products: the GPUs' and processes' sums added on the host
        white,          // complete grown operators and their density Grams
        count
    };
    static constexpr std::array<const char*, count> names{
        "idle",          "wait",          "plan",       "home_plan",      "home_move_plan",
        "plan_exchange", "place",         "tables",     "packs",          "mix_groups",
        "mixes",         "capture",       "diagonal",   "solve_setup",    "gather",
        "stage1",        "stage2",        "finals",     "reduce",         "davidson",
        "step_plan",     "step_exchange", "step_place", "step_gather",    "step_prepare",
        "step_phase_a",  "step_rounds",   "step_drain", "fetch",          "store",
        "trim",          "pair_plan",     "pair_place", "pair_copy_plan", "pair_pack",
        "pair_exchange", "pair_products", "pair_read",  "pair_sum",       "white"};
    using ByPhase = std::array<double, count>;

    PhaseClock() = default;
    PhaseClock(const PhaseClock&) = delete;
    PhaseClock& operator=(const PhaseClock&) = delete;
    ~PhaseClock() {
        for (const auto& m : marks_)
            (void)cudaEventDestroy(m.event);
        for (auto e : spare_)
            (void)cudaEventDestroy(e);
    }
    // Allocate timing events before enqueuing a copy's chunks.
    void reserve(std::size_t n) {
        marks_.reserve(marks_.size() + n);
        spare_.reserve(n);
        while (spare_.size() < n) {
            cudaEvent_t event = nullptr;
            cuda_detail::check(cudaEventCreate(&event), "phase event");
            spare_.push_back(event);
        }
    }
    // Enters `phase` on `stream` (from the GPU's thread, its device current, outside a capture).
    void mark(cudaStream_t stream, Phase phase) {
        const auto now = std::chrono::steady_clock::now();
        if (current_ != idle && current_ != wait && current_ != davidson)
            host_[current_] += std::chrono::duration<double>(now - since_).count();
        cudaEvent_t e = nullptr;
        if (spare_.empty())
            cuda_detail::check(cudaEventCreate(&e), "phase event");
        else {
            e = spare_.back();
            spare_.pop_back();
        }
        cuda_detail::check(cudaEventRecord(e, stream), "phase event");
        marks_.push_back({e, phase});
        current_ = phase;
        since_ = now;
    }
    // The seconds by phase since the last take (host; stream as far as it has run).
    std::pair<ByPhase, ByPhase> take() {
        std::size_t done = 0;
        for (; done + 1 < marks_.size(); ++done) {
            const auto ready = cudaEventQuery(marks_[done + 1].event);
            if (ready == cudaErrorNotReady) {
                (void)cudaGetLastError(); // not an error: the stream has not got there yet
                break;
            }
            cuda_detail::check(ready, "phase event");
            float ms = 0.0F;
            cuda_detail::check(
                cudaEventElapsedTime(&ms, marks_[done].event, marks_[done + 1].event), "elapsed");
            stream_[marks_[done].phase] +=
                std::chrono::duration<double>(std::chrono::duration<float, std::milli>(ms)).count();
            spare_.push_back(marks_[done].event);
        }
        marks_.erase(marks_.begin(), marks_.begin() + std::ptrdiff_t(done));
        return {std::exchange(host_, ByPhase{}), std::exchange(stream_, ByPhase{})};
    }

private:
    struct Mark {
        cudaEvent_t event;
        Phase phase;
    };
    std::vector<Mark> marks_;
    std::vector<cudaEvent_t> spare_;
    Phase current_ = idle;
    std::chrono::steady_clock::time_point since_ = std::chrono::steady_clock::now();
    ByPhase host_{}, stream_{};
};

struct Gpu {
    int local = 0, rank = 0;
    cudaStream_t stream = nullptr, comm_stream = nullptr;
    cublasHandle_t blas = nullptr;
    plan_gpu::Lanes lanes;
    cudaMemPool_t pool = nullptr;
    Word chunk = 0;
    ncclComm_t comm;
    PhaseClock clock, exchange_clock, reduction_clock;
    Pinned copy_descriptors;
    TransferTelemetry traffic{};
    std::span<const std::uint64_t> physical_nodes;
    TransferCounters& transfer(TransferClass kind) { return traffic[std::size_t(kind)]; }
    PhaseClock::ByPhase flops{}; // the applies' FLOPs since the last report, by phase
    void enter(PhaseClock::Phase phase) { clock.mark(stream, phase); }
    Gpu(const Node& node, int l)
        : local(l), rank(node.first + l), comm(node.comms[l]), physical_nodes(node.gpu_nodes) {
        // shortcut: the process's cores split evenly in order, assumes core numbering follows the
        // GPUs' memory nodes
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
            std::vector<int> cores;
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &allowed))
                    cores.push_back(c);
            const std::size_t per = cores.size() / std::size_t(node.G);
            if (per > 0) {
                cpu_set_t set;
                CPU_ZERO(&set);
                for (std::size_t c = per * std::size_t(l); c < per * std::size_t(l + 1); ++c)
                    CPU_SET(cores[c], &set);
                (void)sched_setaffinity(0, sizeof(set), &set);
            }
        }
        try {
            open(node, l);
        } catch (...) {
            close();
            throw;
        }
    }
    // The device's pool, streams, handle, lanes and connections (on failure, `close` releases
    // what was made).
    void open(const Node& node, int l) {
        const int device = node.devices[std::size_t(l)];
        cuda_detail::check(cudaSetDevice(device), "select device");
        // The pool keeps freed blocks: returning them to the device re-maps a bond's memory on
        // its next allocations (a zero threshold slowed a CAS(113,76) D3072 sweep by 28%). Set,
        // not assumed: another library in the process may have changed the default pool's.
        cuda_detail::check(cudaDeviceGetDefaultMemPool(&pool, device), "pool");
        std::uint64_t release_threshold = std::numeric_limits<std::uint64_t>::max();
        cuda_detail::check(
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &release_threshold),
            "pool release threshold");
        std::size_t free = 0, total = 0;
        cuda_detail::check(cudaMemGetInfo(&free, &total), "memory");
        cuda_detail::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        cuda_detail::check(cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking),
                           "stream");
        cuda_detail::check(cublasCreate(&blas), "handle");
        cuda_detail::check(cublasSetStream(blas, stream), "stream");
        lanes = plan_gpu::make_lanes(stream, blas);
        chunk = total / sizeof(double) / 16U;
        connect(node.R);
    }
    // Every connection this rank uses, made now: NCCL connects a peer at its first use, and a
    // thread blocked there while its peers wait on earlier work deadlocks across nodes.
    void connect(int R) const {
        const auto n = std::size_t(4 * R);
        double* const raw = allocate(Word(n), stream);
        const auto free_buffer = [s = stream](double* p) { (void)cudaFreeAsync(p, s); };
        const std::unique_ptr<double, decltype(free_buffer)> owned(raw, free_buffer);
        double* const buffer = owned.get();
        cuda_detail::check(cudaMemsetAsync(buffer, 0, n * sizeof(double), stream), "clear");
        nc(ncclGroupStart(), "group");
        for (int e = 0; e < R; ++e)
            if (e != rank) {
                nc(ncclSend(buffer + e, 1, ncclDouble, e, comm, stream), "send");
                nc(ncclRecv(buffer + R + e, 1, ncclDouble, e, comm, stream), "recv");
            }
        nc(ncclGroupEnd(), "group end");
        nc(ncclAllGather(buffer, buffer + 2 * R, 1, ncclDouble, comm, stream), "all-gather");
        nc(ncclReduceScatter(buffer, buffer + 3 * R, 1, ncclDouble, ncclSum, comm, stream),
           "reduce-scatter");
        { // the step's reductions run on the comm stream
            cudaEvent_t raw_event = nullptr;
            cuda_detail::check(cudaEventCreateWithFlags(&raw_event, cudaEventDisableTiming),
                               "event");
            const auto destroy = [](cudaEvent_t e) { (void)cudaEventDestroy(e); };
            const std::unique_ptr<CUevent_st, decltype(destroy)> before(raw_event, destroy);
            cuda_detail::check(cudaEventRecord(before.get(), stream), "record");
            cuda_detail::check(cudaStreamWaitEvent(comm_stream, before.get(), 0), "wait");
        }
        nc(ncclGroupStart(), "group");
        for (int e = 0; e < R; ++e)
            nc(ncclReduce(buffer + e, buffer + 2 * R + e, 1, ncclDouble, ncclSum, e, comm,
                          comm_stream),
               "reduce");
        nc(ncclGroupEnd(), "group end");
        cuda_detail::check(cudaStreamSynchronize(comm_stream), "sync");
        cuda_detail::check(cudaStreamSynchronize(stream), "sync");
    }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    ~Gpu() { close(); }
    void close() noexcept {
        if (stream != nullptr)
            (void)cudaStreamSynchronize(stream);
        if (comm_stream != nullptr)
            (void)cudaStreamSynchronize(comm_stream);
        plan_gpu::destroy_lanes(lanes);
        // The default pool outlives the engine; return its freed blocks to the next engine.
        {
            dmrg_detail::OperationRegion timing(OperationDetail::cleanup_gpu_pool);
            if (pool != nullptr)
                (void)cudaMemPoolTrimTo(pool, 0);
        }
        if (blas != nullptr)
            (void)cublasDestroy(blas);
        if (comm_stream != nullptr)
            (void)cudaStreamDestroy(comm_stream);
        if (stream != nullptr)
            (void)cudaStreamDestroy(stream);
        blas = nullptr;
        stream = comm_stream = nullptr;
    }
    void reset_high() const {
        std::uint64_t zero = 0;
        cuda_detail::check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero),
                           "reset high");
        cuda_detail::check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero),
                           "reset high");
    }
    [[nodiscard]] std::uint64_t reserved_high() const {
        std::uint64_t v = 0;
        cuda_detail::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &v),
                           "pool reserved attribute");
        return v;
    }
    // The pool's high-water mark of memory in use (bytes) since the last reset.
    [[nodiscard]] std::uint64_t high() const {
        std::uint64_t v = 0;
        cuda_detail::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &v),
                           "pool attribute");
        return v;
    }
};

// One worker thread per local GPU, each owning its Gpu; run(f) runs f on all and waits.
class Workers {
public:
    explicit Workers(Node& node) : node_(node), gpus_(node.G) {
        const dmrg_detail::Timeline::Scope timing(dmrg_detail::Segment::device_workers);
        for (int l = 0; l < node.G; ++l)
            threads_.emplace_back([this, l] { loop(l); });
        try {
            run([](Gpu&) {}); // every Gpu made (and connected)
        } catch (...) {
            stop(); // a failed GPU's error leaves no thread joinable behind it
            throw;
        }
    }
    ~Workers() {
        {
            dmrg_detail::OperationRegion timing(OperationDetail::cleanup_threads);
            stop();
        }
        dmrg_detail::OperationRegion timing(OperationDetail::cleanup_gpu_workers);
        gpus_.clear();
    }
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;
    template <class F>
    void run(F&& f) {
        std::unique_lock<std::mutex> hold(lock_);
        task_ = std::forward<F>(f);
        done_ = 0;
        ++generation_;
        wake_.notify_all();
        finished_.wait(hold, [&] { return done_ == node_.G; });
        if (failure_)
            std::rethrow_exception(std::exchange(failure_, nullptr));
    }
    Gpu& gpu(int l) { return *gpus_[l]; }

private:
    void stop() {
        {
            const std::lock_guard<std::mutex> hold(lock_);
            stop_ = true;
            ++generation_;
        }
        wake_.notify_all();
        for (auto& t : threads_)
            if (t.joinable())
                t.join();
    }
    void loop(int l) {
        std::uint64_t seen = 0;
        for (;;) {
            std::function<void(Gpu&)> task;
            {
                std::unique_lock<std::mutex> hold(lock_);
                wake_.wait(hold, [&] { return generation_ != seen; });
                seen = generation_;
                if (stop_)
                    return;
                task = task_;
            }
            try {
                if (!gpus_[l])
                    gpus_[l] = std::make_unique<Gpu>(node_, l);
                task(*gpus_[l]);
            } catch (const std::exception& e) {
                if (node_.R > 1) { // other ranks would wait forever in a collective: the run stops
                    std::fprintf(stderr, "rank %d: %s%s\n", node_.first + l, e.what(),
                                 dmrg_detail::CurrentUpdate::suffix().c_str());
                    std::fflush(stderr);
                    vm::execution::abort_world(1);
                    std::abort();
                }
                const std::lock_guard<std::mutex> hold(lock_);
                failure_ = std::current_exception(); // one rank: the caller sees it
            }
            {
                const std::lock_guard<std::mutex> hold(lock_);
                ++done_;
            }
            finished_.notify_all();
        }
    }
    Node& node_;
    std::vector<std::unique_ptr<Gpu>> gpus_;
    std::vector<std::thread> threads_;
    std::mutex lock_;
    std::condition_variable wake_, finished_;
    std::function<void(Gpu&)> task_;
    std::uint64_t generation_ = 0;
    int done_ = 0;
    bool stop_ = false;
    std::exception_ptr failure_;
};

// Pieces (from offset in the sender's buffer, elements, to offset in the receiver's buffer) moved
// between this rank and every other with NCCL, through staging bounded by `cap` elements per rank
// pair and direction: each pair's list is cut into batches of at most `cap` elements (pieces split
// at the cuts; both ends cut the same list the same way), cycling through fixed peer slots.
// Pieces this rank sends itself are plain copies.
struct Exchange : copy_plan::ExchangePlan {
    TransferClass kind = TransferClass::boundary_expand;
    struct DeviceBatch {
        Pieces packing, unpacking;
    };
    std::vector<DeviceBatch> device_batches;
    Pieces copying;
    Word peer_received_pieces = 0;
    double *sendbuf = nullptr, *recvbuf = nullptr;
    void build(int rank, int R, const std::vector<std::vector<Word>>& send,
               const std::vector<std::vector<Word>>& receive, Word cap_elements, double* send_stage,
               double* receive_stage, Arena& values, const plan::DeviceExecution& x,
               TransferClass transfer = TransferClass::boundary_expand) {
        plan(rank, R, send, receive, cap_elements);
        bind(
            send_stage, receive_stage,
            [&](const std::vector<Word>& list) { return Pieces(list, values, x); }, transfer);
    }
    template <class MakePieces>
    void bind(double* send_stage, double* receive_stage, MakePieces&& make,
              TransferClass transfer) {
        kind = transfer;
        sendbuf = send_stage;
        recvbuf = receive_stage;
        device_batches.resize(batches.size());
        for (std::size_t i = 0; i < batches.size(); ++i) {
            device_batches[i].packing = make(batches[i].pack);
            device_batches[i].unpacking = make(batches[i].unpack);
        }
        copying = make(self);
    }
    template <class Routes>
    void build_routes(int rank, int R, Routes routes, Word cap_elements, Word max_peer_elements,
                      double* send_stage, double* receive_stage, Arena& values,
                      const plan::DeviceExecution& x,
                      TransferClass transfer = TransferClass::boundary_expand) {
        kind = transfer;
        cap = cap_elements;
        sendbuf = send_stage;
        recvbuf = receive_stage;
        Arena scratch(x.stream);
        auto planned = plan::count_route_exchange(x, routes, Word(R), Word(rank), cap,
                                                  max_peer_elements, scratch);
        plan::read_exchange(x, planned); // replaces the exchange's existing planner synchronization
        const auto n = std::size_t(planned.host[1]);
        batches.resize(n);
        device_batches.resize(n);
        std::vector<Word*> packing(n), unpacking(n);
        const auto own_count = Index(planned.host[2 + planned.limit * 4 * Word(R)]);
        Index max_count = own_count;
        for (std::size_t b = 0; b < n; ++b)
            max_count = std::max(
                {max_count, Index(planned.pieces(Word(b), 0)), Index(planned.pieces(Word(b), 1))});
        const auto scratch_bytes = Pieces::scratch_bytes(max_count);
        auto* copy_scratch =
            max_count != 0 ? values.get<unsigned char>(Index(scratch_bytes)) : nullptr;
        for (std::size_t b = 0; b < n; ++b) {
            auto& batch = batches[b];
            batch.send_count.resize(std::size_t(R));
            batch.recv_count.resize(std::size_t(R));
            for (int e = 0; e < R; ++e) {
                batch.send_count[std::size_t(e)] = planned.at(Word(b), 0, Word(e), 1);
                batch.recv_count[std::size_t(e)] = planned.at(Word(b), 1, Word(e), 1);
                moved += batch.recv_count[std::size_t(e)];
            }
            const auto np = Index(planned.pieces(Word(b), 0));
            const auto nu = Index(planned.pieces(Word(b), 1));
            packing[b] = np != 0 ? values.get<Word>(np * 3) : nullptr;
            unpacking[b] = nu != 0 ? values.get<Word>(nu * 3) : nullptr;
            device_batches[b].packing = Pieces(np, packing[b], copy_scratch, scratch_bytes);
            device_batches[b].unpacking = Pieces(nu, unpacking[b], copy_scratch, scratch_bytes);
        }
        for (int e = 0; e < R; ++e)
            if (e != rank)
                peer_received_pieces += planned.host[3 + planned.limit * 4 * Word(R) + Word(R + e)];
        Word* own = own_count != 0 ? values.get<Word>(own_count * 3) : nullptr;
        plan::emit_route_exchange(x, planned, packing, unpacking, own, scratch);
        copying = Pieces(own_count, own, copy_scratch, scratch_bytes);
    }
    void build_device(int rank, int R, const std::vector<std::vector<Word>>& send,
                      const std::vector<std::vector<Word>>& receive, Word cap_elements,
                      Word max_peer_elements, double* send_stage, double* receive_stage,
                      Arena& values, const plan::DeviceExecution& x,
                      TransferClass transfer = TransferClass::boundary_expand) {
        Arena scratch(x.stream);
        const auto lists = plan::exchange_lists(x, send, receive, scratch);
        build_routes(rank, R, plan::ExchangeListRoutes{lists}, cap_elements, max_peer_elements,
                     send_stage, receive_stage, values, x, transfer);
    }
    void copy_self(const double* source, double* target, cudaStream_t stream) const {
        copying.copy(source, target, stream);
    }
    // Batch k: pack before the NCCL group, transfers inside it, unpack after.
    void pack_from(std::size_t k, const double* source, cudaStream_t stream) const {
        if (k < batches.size())
            device_batches[k].packing.copy(source, sendbuf, stream);
    }
    void transfers(std::size_t k, int rank, int R, ncclComm_t comm, cudaStream_t stream) const {
        if (k >= batches.size())
            return;
        for (int e = 0; e < R; ++e) {
            if (e == rank)
                continue;
            if (batches[k].send_count[e] != 0)
                nc(ncclSend(sendbuf + slot(rank, e, R) * cap, batches[k].send_count[e], ncclDouble,
                            e, comm, stream),
                   "send");
            if (batches[k].recv_count[e] != 0)
                nc(ncclRecv(recvbuf + slot(rank, e, R) * cap, batches[k].recv_count[e], ncclDouble,
                            e, comm, stream),
                   "recv");
        }
    }
    void unpack_into(std::size_t k, double* target, cudaStream_t stream) const {
        if (k < batches.size())
            device_batches[k].unpacking.copy(recvbuf, target, stream);
    }
};

// `n` batch rounds of several exchanges in lockstep: per batch, pack, one NCCL group, unpack.
template <class Source, class Target>
void run_batches(std::size_t n, std::initializer_list<const Exchange*> list, Source&& source_of,
                 Target&& target_of, Gpu& gpu, int R) {
    const std::span<const Exchange* const> exchanges(list.begin(), list.size());
    for (const auto* e : exchanges)
        gpu.transfer(e->kind).exchange(*e, std::size_t(gpu.rank), gpu.physical_nodes, n);
    const auto phase = [&] {
        switch (exchanges.front()->kind) {
        case TransferClass::action_pack_left:
        case TransferClass::action_pack_right:
            return PhaseClock::packs;
        case TransferClass::action_mix:
            return PhaseClock::mix_groups;
        case TransferClass::placement:
            return PhaseClock::place;
        case TransferClass::step_source:
            return PhaseClock::step_gather;
        case TransferClass::storage_trim:
            return PhaseClock::trim;
        case TransferClass::pair_pack_left:
        case TransferClass::pair_pack_right:
            return PhaseClock::pair_exchange;
        default:
            return PhaseClock::fetch;
        }
    }();
    if (n != 0U)
        gpu.exchange_clock.mark(gpu.stream, phase);
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t i = 0; i < exchanges.size(); ++i)
            exchanges[i]->pack_from(k, source_of(i), gpu.stream);
        nc(ncclGroupStart(), "group");
        for (const auto* e : exchanges)
            e->transfers(k, gpu.rank, R, gpu.comm, gpu.stream);
        nc(ncclGroupEnd(), "group end");
        for (std::size_t i = 0; i < exchanges.size(); ++i)
            exchanges[i]->unpack_into(k, target_of(i), gpu.stream);
    }
    if (n != 0U)
        gpu.exchange_clock.mark(gpu.stream, PhaseClock::idle);
}

using copy_plan::split_by_owner;

} // namespace vibemaquis::gpu_run

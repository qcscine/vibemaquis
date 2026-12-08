#include "execution/communicator.hpp"
#include "base/text.hpp"

#include "base/call_site.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>

#ifdef VM_ENABLE_MPI
#include <mpi.h>
#endif

namespace vm::execution {
namespace {

#ifdef VM_ENABLE_MPI
void check(int status, const char* what,
           const std::source_location& where = std::source_location::current()) {
    if (status == MPI_SUCCESS)
        return;
    char text[MPI_MAX_ERROR_STRING];
    int length = 0;
    if (MPI_Error_string(status, text, &length) != MPI_SUCCESS)
        length = 0;
    throw std::runtime_error(std::string("MPI ") + what + " failed: " + std::string(text, length) +
                             vm::base::call_site(where));
}

class MpiCommunicator final : public Communicator {
public:
    // A duplicate of `ranks`: the run's messages never match the caller's.
    explicit MpiCommunicator(MPI_Comm ranks) {
        check(MPI_Comm_dup(ranks, &comm_), "duplicate");
        int rank = 0, size = 1;
        check(MPI_Comm_rank(comm_, &rank), "rank");
        check(MPI_Comm_size(comm_, &size), "size");
        rank_ = static_cast<std::size_t>(rank);
        size_ = static_cast<std::size_t>(size);
        check(MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_),
              "node split");
        check(MPI_Comm_rank(node_, &rank), "node rank");
        check(MPI_Comm_size(node_, &size), "node size");
        node_rank_ = static_cast<std::size_t>(rank);
        node_size_ = static_cast<std::size_t>(size);
        int root = static_cast<int>(rank_);
        check(MPI_Bcast(&root, 1, MPI_INT, 0, node_), "node root");
        node_root_ = static_cast<std::size_t>(root);
    }
    ~MpiCommunicator() override {
        int finalized = 0; // a caller's MPI (mpi4py's) may end before this process does
        (void)MPI_Finalized(&finalized);
        if (finalized == 0) {
            (void)MPI_Comm_free(&node_);
            (void)MPI_Comm_free(&comm_);
        }
    }
    MpiCommunicator(const MpiCommunicator&) = delete;
    MpiCommunicator& operator=(const MpiCommunicator&) = delete;

    std::size_t rank() const noexcept override { return rank_; }
    std::size_t size() const noexcept override { return size_; }
    std::size_t node_size() const noexcept override { return node_size_; }
    std::size_t node_rank() const noexcept override { return node_rank_; }
    std::size_t node_root() const noexcept override { return node_root_; }
    void sum(std::span<double> values) override {
        const auto timing = time(sum_call, values.size_bytes());
        check(MPI_Allreduce(MPI_IN_PLACE, values.data(), count(values.size()), MPI_DOUBLE, MPI_SUM,
                            comm_),
              "sum");
    }
    void max(std::span<std::uint64_t> values) override {
        const auto timing = time(max_call, values.size_bytes());
        check(MPI_Allreduce(MPI_IN_PLACE, values.data(), count(values.size()), MPI_UINT64_T,
                            MPI_MAX, comm_),
              "max");
    }
    void gather(std::span<const std::byte> mine, std::span<std::byte> all) override {
        const auto timing = time(gather_call, mine.size());
        if (all.size() != mine.size() * size_)
            throw std::invalid_argument(
                "communicator gather sizes differ: " + vm::base::text(all.size()) +
                " bytes gathered, expected " + vm::base::text(mine.size()) + " x " +
                vm::base::text(size_) + " ranks");
        check(MPI_Allgather(mine.data(), count(mine.size()), MPI_BYTE, all.data(),
                            count(mine.size()), MPI_BYTE, comm_),
              "gather");
    }
    void broadcast(std::span<std::byte> bytes, std::size_t root) override {
        const auto timing = time(broadcast_call, bytes.size());
        check(MPI_Bcast(bytes.data(), count(bytes.size()), MPI_BYTE, static_cast<int>(root), comm_),
              "broadcast");
    }
    void barrier() override {
        const auto timing = time(barrier_call, 0U);
        check(MPI_Barrier(comm_), "barrier");
    }
    [[nodiscard]] MPI_Comm comm() const noexcept { return comm_; }

private:
    static int count(std::size_t n) {
        if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument(
                "communicator message exceeds an MPI count: " + vm::base::text(n) +
                " elements, limit " + vm::base::text(std::numeric_limits<int>::max()));
        return static_cast<int>(n);
    }
    std::size_t rank_ = 0U, size_ = 1U, node_rank_ = 0U, node_size_ = 1U, node_root_ = 0U;
    MPI_Comm comm_ = MPI_COMM_NULL, node_ = MPI_COMM_NULL;
};
#endif

std::unique_ptr<Communicator>& instance() {
    static std::unique_ptr<Communicator> world;
    return world;
}

} // namespace

Communicator* world() noexcept {
    return instance().get();
}

Communicator* attach_world(std::optional<int> fortran_handle) {
    instance().reset();
    if (!fortran_handle)
        return nullptr;
#ifdef VM_ENABLE_MPI
    int initialized = 0, provided = 0, size = 1;
    check(MPI_Initialized(&initialized), "initialized");
    if (initialized == 0)
        throw std::runtime_error("a communicator needs MPI initialized by the caller");
    // The GPU backend's worker threads call MPI, one at a time.
    check(MPI_Query_thread(&provided), "thread level");
    if (provided < MPI_THREAD_SERIALIZED)
        throw std::runtime_error("MPI without MPI_THREAD_SERIALIZED: provided thread level " +
                                 vm::base::text(provided) + ", required " +
                                 vm::base::text(static_cast<int>(MPI_THREAD_SERIALIZED)));
    const MPI_Comm ranks = MPI_Comm_f2c(static_cast<MPI_Fint>(*fortran_handle));
    check(MPI_Comm_size(ranks, &size), "size");
    if (size > 1)
        instance() = std::make_unique<MpiCommunicator>(ranks);
    return world();
#else
    throw std::runtime_error("this build has no MPI support; a communicator is not accepted");
#endif
}

Communicator* initialize_world([[maybe_unused]] int& argc, [[maybe_unused]] char**& argv) {
#ifdef VM_ENABLE_MPI
    int provided = 0;
    check(MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided), "init");
    return attach_world(MPI_Comm_c2f(MPI_COMM_WORLD));
#else
    return world();
#endif
}

void finalize_world() noexcept {
    instance().reset();
#ifdef VM_ENABLE_MPI
    int finalized = 0;
    (void)MPI_Finalized(&finalized);
    if (finalized == 0)
        (void)MPI_Finalize();
#endif
}

void abort_world([[maybe_unused]] int status) noexcept {
#ifdef VM_ENABLE_MPI
    if (const auto* ranks = dynamic_cast<const MpiCommunicator*>(world()); ranks != nullptr)
        (void)MPI_Abort(ranks->comm(), status);
#endif
}

} // namespace vm::execution

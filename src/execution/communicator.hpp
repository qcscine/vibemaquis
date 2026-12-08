#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>

namespace vm::execution {

// The processes of one distributed run. Every rank calls each collective in the
// same order; results are identical on every rank.
class Communicator {
public:
    enum Collective : std::size_t {
        sum_call,
        max_call,
        gather_call,
        broadcast_call,
        barrier_call,
        count
    };
    struct CollectiveTiming {
        std::array<double, count> seconds{};
        std::array<std::uint64_t, count> calls{}, bytes{};
    };
    CollectiveTiming take_timing() { return std::exchange(timing_, {}); }
    virtual ~Communicator() = default;
    [[nodiscard]] virtual std::size_t rank() const noexcept = 0;
    [[nodiscard]] virtual std::size_t size() const noexcept = 0;
    // Ranks sharing this rank's node, and this rank's place among them.
    [[nodiscard]] virtual std::size_t node_size() const noexcept = 0;
    [[nodiscard]] virtual std::size_t node_rank() const noexcept = 0;

    // Run rank of the first process on this physical node, including interleaved rank layouts.
    [[nodiscard]] virtual std::size_t node_root() const noexcept = 0;

    // In place over every rank.
    virtual void sum(std::span<double> values) = 0;
    virtual void max(std::span<std::uint64_t> values) = 0;
    // Every rank's equally long `mine`, concatenated in rank order.
    virtual void gather(std::span<const std::byte> mine, std::span<std::byte> all) = 0;
    virtual void broadcast(std::span<std::byte> bytes, std::size_t root) = 0;
    virtual void barrier() = 0;

    [[nodiscard]] bool all(bool value) {
        std::uint64_t failed = value ? 0U : 1U;
        max({&failed, 1U});
        return failed == 0U;
    }
    // Whether every rank passed the same value.
    [[nodiscard]] bool agree(std::uint64_t value) {
        std::uint64_t extremes[2]{value, ~value};
        max(extremes);
        return extremes[0] == ~extremes[1];
    }

protected:
    struct CallTiming {
        CollectiveTiming& timing;
        Collective kind;
        std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        ~CallTiming() {
            timing.seconds[kind] +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
    };
    CallTiming time(Collective kind, std::size_t bytes) {
        ++timing_.calls[kind];
        timing_.bytes[kind] += bytes;
        return {timing_, kind};
    }

private:
    CollectiveTiming timing_;
};

// The run's communicator: null in a single-process run (a build without MPI, or one rank).
[[nodiscard]] Communicator* world() noexcept;
// Runs from now on over the ranks of the caller's MPI communicator (its Fortran handle; MPI
// initialized by the caller); none, or one rank: single-process. Needs an MPI build.
Communicator* attach_world(std::optional<int> fortran_handle);
// Starts MPI in an MPI build and attaches MPI_COMM_WORLD; call once, first thing in main.
Communicator* initialize_world(int& argc, char**& argv);
void finalize_world() noexcept;
// Stop every rank after a local failure; a single-process run returns normally.
void abort_world(int status) noexcept;

} // namespace vm::execution

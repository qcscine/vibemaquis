#pragma once

#include "dmrg/backend/storage_telemetry.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis {

class SpillFile;

// One backend's stored states: the boundaries a sweep keeps and reads back once, later. A keep
// decides where a state lives for good: in host memory while the budget allows, else, only when a
// scratch directory is set, in an anonymous file there, unlinked as it is created (direct I/O
// where the buffer and the file system allow it). Without a scratch directory a state beyond the
// budget, or one that does not fit the directory's free space, ends the run with a message naming
// both remedies (dmrg.execution.max_memory and dmrg.execution.scratch_dir). The ticket a keep
// returns is the only way back to the state: reading it empties it; destroying a ticket that still
// holds its state frees the memory or closes the file. Everything is synchronous; a failed write
// or read throws (the run ends).
class StoredStates {
    struct Shared;

public:
    class Ticket {
    public:
        Ticket() = default; // holds nothing
        Ticket(Ticket&&) noexcept = default;
        Ticket& operator=(Ticket&& other) noexcept;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        ~Ticket();

        [[nodiscard]] explicit operator bool() const noexcept { return shared_ != nullptr; }
        [[nodiscard]] std::size_t size() const noexcept { return count_; }
        // The values; the ticket holds nothing afterwards.
        [[nodiscard]] std::vector<double> take();
        // The values into `destination` (exactly size() of them); the ticket holds nothing
        // afterwards.
        void take_into(std::span<double> destination);

    private:
        friend class StoredStates;
        void release() noexcept;
        std::shared_ptr<Shared> shared_;        // set while it holds a state
        std::vector<double> memory_;            // the state, when in memory
        std::shared_ptr<const SpillFile> file_; // the state, when in a file
        std::size_t count_ = 0U;
    };

    // `budget`: bytes of states held in host memory at once. `scratch_dir`: where states beyond it
    // go (empty: nowhere, the run ends instead).
    explicit StoredStates(std::size_t budget, std::filesystem::path scratch_dir = {});
    StoredStates(const StoredStates&) = delete;
    StoredStates& operator=(const StoredStates&) = delete;
    ~StoredStates();

    // Keeps `values`: moved in when it stays in memory, else written to a file.
    [[nodiscard]] Ticket keep(std::vector<double>&& values);
    // Keeps a copy of `values`: in memory, or written to a file straight from `values`.
    [[nodiscard]] Ticket keep(std::span<const double> values);

    // Bytes written to and read from files so far.
    [[nodiscard]] std::pair<std::size_t, std::size_t> disk_totals() const;
    // Completed file service and placement decisions since the previous snapshot; never waits
    // for I/O. Concurrent completions appear wholly in this snapshot or the next.
    [[nodiscard]] StorageTelemetry take_telemetry();

private:
    // Whether `bytes` more fit in memory (counted if so).
    [[nodiscard]] bool fits(std::size_t bytes);

    std::shared_ptr<Shared> shared_; // with every ticket, which may outlive the store
};

} // namespace vibemaquis

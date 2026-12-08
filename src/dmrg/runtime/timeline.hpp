#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <string_view>
#include <utility>

namespace vibemaquis::dmrg_detail {

// What a thread is doing. A segment's time excludes the segments entered inside it, so a
// thread's segments are exclusive and add up to its wall time.
enum class Segment : std::size_t {
    between,      // between updates: the driver's records and progress
    merge,        // the two-site tensor
    descriptor,   // preparing the action, outside the named part below
    action_words, // the action's templates and planner words
    solve,        // the local solve
    solve_sum,    // the eigensolver's inner products and eigenvector summed over the ranks
    split,        // the split, outside its named parts below
    svd,          // the split's factorizations
    truncate,     // the split's choice of kept singular vectors
    assemble,     // the split's site tensors
    gauge,        // the gauge
    gauge_wait,   // waiting for the overlapped gauge
    boundary,     // the boundary step, outside the named parts below
    expand,       // a state in its full layout: a stored one read back, a step's adjoints
    admit,        // device memory made room for a step or an action
    store,        // the state a step leaves trimmed and kept
    step,         // a step planned and launched
    symbolic,     // a step's symbolic plan and planner words
    tables,       // the coefficient plan's lazy tables filled
    device,       // the GPU backend constructed (NCCL, streams, connections)
    integral_records,
    source_rows,
    lower_rows,
    aggregate_terms,
    coefficient_index,
    coefficient_compile,
    coefficient_finalize,
    device_communicators,
    device_workers,
    device_handles,
    device_factorizations,
    device_capacity,
    untimed, // inside an update, in no segment
    count
};

inline constexpr std::array<std::string_view, static_cast<std::size_t>(Segment::count)>
    segment_names{"between",
                  "merge",
                  "descriptor",
                  "action_words",
                  "solve",
                  "solve_sum",
                  "split",
                  "svd",
                  "truncate",
                  "assemble",
                  "gauge",
                  "gauge_wait",
                  "boundary",
                  "expand",
                  "admit",
                  "store",
                  "step",
                  "symbolic",
                  "tables",
                  "device",
                  "integral_records",
                  "source_rows",
                  "lower_rows",
                  "aggregate_terms",
                  "coefficient_index",
                  "coefficient_compile",
                  "coefficient_finalize",
                  "device_communicators",
                  "device_workers",
                  "device_handles",
                  "device_factorizations",
                  "device_capacity",
                  "untimed"};

static_assert(segment_names.back() == "untimed", "every segment has a name");

using SegmentSeconds = std::array<double, static_cast<std::size_t>(Segment::count)>;

// This thread's time by segment since the last take.
class Timeline {
public:
    using Clock = std::chrono::steady_clock;

    // Enters `segment` until destruction, then returns to the segment around it.
    class Scope {
    public:
        explicit Scope(Segment segment) : previous_(current().enter(segment)) {}
        ~Scope() { current().enter(previous_); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&&) = delete;
        Scope& operator=(Scope&&) = delete;

    private:
        Segment previous_;
    };

    [[nodiscard]] static Timeline& current() {
        thread_local Timeline timeline;
        return timeline;
    }
    // Starts an update; the time since the last take was spent between updates.
    void begin() { (void)enter(Segment::untimed); }
    // The time by segment since the last take; what follows is between updates.
    [[nodiscard]] SegmentSeconds take() {
        (void)enter(Segment::between);
        return std::exchange(seconds_, SegmentSeconds{});
    }

private:
    Segment enter(Segment segment) {
        const auto now = Clock::now();
        seconds_[static_cast<std::size_t>(segment_)] +=
            std::chrono::duration<double>(now - since_).count();
        since_ = now;
        return std::exchange(segment_, segment);
    }

    Segment segment_ = Segment::between;
    Clock::time_point since_ = Clock::now();
    SegmentSeconds seconds_{};
};

} // namespace vibemaquis::dmrg_detail

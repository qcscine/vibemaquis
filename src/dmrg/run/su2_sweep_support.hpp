#pragma once

#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_factorization.hpp"
#include "vibemaquis/progress.hpp"

#include <cstdint>
#include <future>
#include <random>
#include <span>
#include <vector>

// Local split and stability support for the SU(2) sweep driver.
namespace vibemaquis::dmrg_detail {

// Seeds the random engine by seed, sweep and bond.
[[nodiscard]] inline std::mt19937_64 bond_engine(std::uint64_t seed, std::size_t sweep,
                                                 std::size_t bond) {
    return std::mt19937_64(seed + 0x9e3779b97f4a7c15ULL * (bond + 1U) +
                           0xbf58476d1ce4e5b9ULL * sweep);
}

// A stability sweep's tally over its updates (those with a probe): bonds probed, the
// instabilities (a probe below the root by more than `tolerance`) and the largest drop.
template <class Updates>
[[nodiscard]] StabilityCheckProgress tally_stability(Updates&& updates, double tolerance) {
    StabilityCheckProgress tally;
    for (const auto& update : updates) {
        if (!update.stability_gap)
            continue;
        ++tally.bonds;
        if (*update.stability_gap >= -tolerance)
            continue;
        if (tally.instabilities++ == 0U || *update.stability_gap < tally.largest_drop) {
            tally.largest_drop = *update.stability_gap;
            tally.largest_drop_bond = update.bond_index;
        }
    }
    return tally;
}

// Commits a two-site split to `sites`: the site the sweep advances past keeps the
// isometry; the other is normalized outward and its gauge absorbed by the next neighbour.
// With `overlap`, the gauge runs on another host thread, completing at wait() or finish().
class SplitCommit {
public:
    struct Factorization {
        vm::execution::TaskExecutor* executor = nullptr;
        // An overlapped gauge can outlive the caller's selected list on an exception.
        std::vector<const DenseFactorizationProvider*> providers;
    };
    SplitCommit(std::span<MpsTensor> sites, std::size_t first, bool rightward,
                TwoSiteSplitResult&& split, Factorization factorization, bool overlap);
    SplitCommit(const SplitCommit&) = delete;
    SplitCommit& operator=(const SplitCommit&) = delete;
    ~SplitCommit();

    // The truncation record and stage times (the tensors are in `sites`).
    [[nodiscard]] const TwoSiteSplitResult& split() const noexcept { return split_; }
    // Completes an overlapped gauge; returns the seconds spent waiting.
    double finish();
    // Lets lookahead read the outward sites after gauge completion, on its own thread.
    [[nodiscard]] std::shared_future<double> gauge_completion() const { return overlapped_; }

private:
    void place_isometry();
    void gauge_outward();

    std::span<MpsTensor> sites_;
    std::size_t first_;
    bool rightward_;
    TwoSiteSplitResult split_;
    Factorization factorization_;

    std::shared_future<double> overlapped_;
};

} // namespace vibemaquis::dmrg_detail

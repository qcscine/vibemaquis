#include "dmrg/run/su2_sweep_support.hpp"

#include "linalg/blas_threads.hpp"

#include <algorithm>
#include <chrono>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis::dmrg_detail {

SplitCommit::SplitCommit(std::span<MpsTensor> sites, std::size_t first, bool rightward,
                         TwoSiteSplitResult&& split, Factorization factorization, bool overlap)
    : sites_(sites), first_(first), rightward_(rightward), split_(std::move(split)),
      factorization_(std::move(factorization)) {
    using Clock = std::chrono::steady_clock;
    if (overlap) {
        place_isometry();
        overlapped_ = std::async(std::launch::async, [this] {
                          const vm::linalg::SingleThreadedBlas single_threaded_blas;
                          const auto started = Clock::now();
                          gauge_outward();
                          return std::chrono::duration<double>(Clock::now() - started).count();
                      }).share();
        return;
    }
    gauge_outward();
    place_isometry();
}

SplitCommit::~SplitCommit() {
    if (overlapped_.valid())
        overlapped_.wait();
}

double SplitCommit::finish() {
    if (!overlapped_.valid())
        return 0.0;
    const auto started = std::chrono::steady_clock::now();
    (void)std::exchange(overlapped_, {}).get();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

void SplitCommit::place_isometry() {
    if (rightward_)
        sites_[first_] = std::move(split_.left);
    else
        sites_[first_ + 1U] = std::move(split_.right);
}

void SplitCommit::gauge_outward() {
    const auto& executor = factorization_.executor;
    const auto& providers = factorization_.providers;
    if (rightward_) {
        if (first_ + 2U < sites_.size())
            propagate_outward_l2r(split_, sites_[first_ + 2U], executor, providers);
        else
            (void)normalize_outward_l2r(split_, executor, providers);
        sites_[first_ + 1U] = std::move(split_.right);
    } else {
        if (first_ > 0U)
            propagate_outward_r2l(split_, sites_[first_ - 1U], executor, providers);
        else
            (void)normalize_outward_r2l(split_, executor, providers);
        sites_[first_] = std::move(split_.left);
    }
}

} // namespace vibemaquis::dmrg_detail

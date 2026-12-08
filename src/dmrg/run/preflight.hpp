#pragma once

#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "execution/task_executor.hpp"

#include <chrono>
#include <cstddef>
#include <future>
#include <memory>
#include <span>
#include <vector>

namespace vibemaquis::dmrg_detail {

// The boundary-operator bond dimensions reported before the first sweep, computed beside the setup
// on lanes of their own: they read only the coefficient plan's tables, which start() fills first on
// the plan's owner thread.
class Preflight {
public:
    void start(const std::shared_ptr<const BoundaryCoefficientPlan>& plan,
               std::span<const PG> irreps, std::span<const TaggedTerm> terms, std::size_t lanes) {
        const auto started = std::chrono::steady_clock::now();
        plan->fill_tables();
        lanes_ = std::make_shared<vm::execution::TaskExecutor>(lanes);
        dimensions_ = std::async(std::launch::async, [this, plan, irreps, terms] {
            const auto started = std::chrono::steady_clock::now();
            auto out = boundary_bond_dimensions(
                *plan, irreps, boundary_detail::centre_residuals(terms, irreps.size()),
                lanes_.get());
            seconds_ = seconds_since(started);
            return out;
        });
        prepare_ = seconds_since(started);
    }
    [[nodiscard]] bool started() const { return dimensions_.valid(); }
    // The dimensions, once computed (the wait is the setup's).
    [[nodiscard]] std::vector<std::size_t> dimensions() {
        const auto started = std::chrono::steady_clock::now();
        auto out = dimensions_.get();
        wait_ = seconds_since(started);
        return out;
    }
    [[nodiscard]] double prepare_seconds() const { return prepare_; }
    [[nodiscard]] double seconds() const { return seconds_; }
    [[nodiscard]] double wait_seconds() const { return wait_; }

private:
    static double seconds_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }
    std::shared_ptr<vm::execution::TaskExecutor> lanes_;
    std::future<std::vector<std::size_t>> dimensions_;
    double prepare_ = 0.0, seconds_ = 0.0, wait_ = 0.0;
};

} // namespace vibemaquis::dmrg_detail

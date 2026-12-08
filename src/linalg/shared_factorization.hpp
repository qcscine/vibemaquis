#pragma once

#include "execution/joining_thread.hpp"
#include "execution/lane_schedule.hpp"
#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"
#include "linalg/dense_factorization.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis {

// Host wall time of factorize_shared: until the last device finished, and of the host lanes.
struct SharedFactorizationTiming {
    double device_seconds = 0.0;
    double host_seconds = 0.0;
};

struct SharedFactorizationSchedule {
    std::vector<std::vector<std::size_t>> device;
    std::vector<std::size_t> host;
};

// Planning and execution use the same provider assignment in the same job order.
template <class Shape>
SharedFactorizationSchedule
schedule_factorizations(std::span<const std::size_t> items,
                        std::span<const DenseFactorizationProvider* const> providers,
                        Shape&& shape) {
    SharedFactorizationSchedule result;
    result.device.resize(providers.size());
    std::vector<std::size_t> device, costs;
    for (const auto item : items) {
        const auto [rows, cols] = shape(item);
        if (!providers.empty() && providers.front()->accepts(rows, cols)) {
            device.push_back(item);
            costs.push_back(rows * cols * std::min(rows, cols));
        } else {
            result.host.push_back(item);
        }
    }
    if (!device.empty()) {
        auto shares = vm::execution::lane_schedule(costs, providers.size());
        for (std::size_t p = 0U; p < providers.size(); ++p)
            for (const auto position : shares[p])
                result.device[p].push_back(device[position]);
    }
    return result;
}

// Runs task(i, provider) for every listed item the device providers accept (all accept the
// same shapes), shared among them by
// cost with one host thread per provider, while task(i, nullptr) runs the others across the
// executor's lanes on this thread. `shape(i)` is item i's (rows, cols); it costs
// rows * cols * min(rows, cols). Failures are rethrown once every thread has finished.
template <class Shape, class Task>
SharedFactorizationTiming
factorize_shared(const SharedFactorizationSchedule& schedule,
                 std::span<const DenseFactorizationProvider* const> providers,
                 vm::execution::TaskExecutor* executor, Shape&& shape, Task&& task) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const auto cost = [&](std::size_t item) {
        const auto [rows, cols] = shape(item);
        return rows * cols * std::min(rows, cols);
    };
    const auto& host = schedule.host;
    SharedFactorizationTiming timing;
    std::vector<std::exception_ptr> failures(providers.size() + 1U);
    std::vector<double> finished(providers.size(), 0.0);
    // Joined on every exit: a failed start of a later worker unwinds the earlier ones, which
    // outlive nothing they reference (declared after `failures` and `finished`).
    std::vector<vm::execution::JoiningThread> threads;
    for (std::size_t p = 0U; p < providers.size(); ++p) {
        if (!schedule.device[p].empty()) {
            threads.emplace_back([&, p] {
                const vm::linalg::SingleThreadedBlas single_threaded_blas;
                try {
                    for (const auto item : schedule.device[p])
                        task(item, providers[p]);
                } catch (...) {
                    failures[p] = std::current_exception();
                }
                finished[p] = std::chrono::duration<double>(Clock::now() - started).count();
            });
        }
    }
    const auto host_started = Clock::now();
    try {
        if (executor == nullptr || executor->nlanes() <= 1U || host.size() <= 1U) {
            for (const auto item : host)
                task(item, nullptr);
        } else {
            std::vector<std::size_t> costs;
            costs.reserve(host.size());
            for (const auto item : host)
                costs.push_back(cost(item));
            const auto lanes = vm::execution::lane_schedule(costs, executor->nlanes());
            executor->execute([&](std::size_t lane) {
                for (const auto position : lanes[lane])
                    task(host[position], nullptr);
            });
        }
    } catch (...) {
        failures.back() = std::current_exception();
    }
    timing.host_seconds = std::chrono::duration<double>(Clock::now() - host_started).count();
    for (auto& thread : threads)
        thread.join();
    for (const auto seconds : finished)
        timing.device_seconds = std::max(timing.device_seconds, seconds);
    for (const auto& failure : failures)
        if (failure)
            std::rethrow_exception(failure);
    return timing;
}

// Schedule once; distributed splits can pass their rank's part of the global schedule above.
template <class Shape, class Task>
SharedFactorizationTiming
factorize_shared(std::span<const std::size_t> items,
                 std::span<const DenseFactorizationProvider* const> providers,
                 vm::execution::TaskExecutor* executor, Shape&& shape, Task&& task) {
    return factorize_shared(schedule_factorizations(items, providers, shape), providers, executor,
                            shape, task);
}

} // namespace vibemaquis

#include "task_executor.hpp"
#include "base/text.hpp"

#include "linalg/blas_threads.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <cerrno>
#include <fstream>
#include <memory>
#include <sched.h>
#include <set>
#include <string>
#include <unistd.h>
#elif defined(__APPLE__)
#include <cstdint>
#include <sys/sysctl.h>
#endif

namespace vm::execution {
namespace {

#if !defined(__linux__)
[[nodiscard]] std::size_t hardware_threads() noexcept {
    return std::max<std::size_t>(1U, std::thread::hardware_concurrency());
}
#endif

#if defined(__linux__)
[[nodiscard]] bool topology_value(std::size_t cpu, const char* name, long& value) {
    std::ifstream input("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + name);
    return static_cast<bool>(input >> value);
}

struct CpuSetDeleter {
    void operator()(cpu_set_t* value) const noexcept { CPU_FREE(value); }
};

[[nodiscard]] std::size_t linux_physical_cores() {
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    std::size_t capacity = configured > 0 ? static_cast<std::size_t>(configured)
                                          : static_cast<std::size_t>(CPU_SETSIZE);
    std::unique_ptr<cpu_set_t, CpuSetDeleter> allowed;
    std::size_t bytes = 0U;
    bool affinity_loaded = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        bytes = CPU_ALLOC_SIZE(capacity);
        allowed.reset(CPU_ALLOC(capacity));
        if (!allowed)
            return 1U;
        CPU_ZERO_S(bytes, allowed.get());
        if (sched_getaffinity(0, bytes, allowed.get()) == 0) {
            affinity_loaded = true;
            break;
        }
        if (errno != EINVAL)
            return 1U;
        capacity *= 2U;
        allowed.reset();
    }
    if (!affinity_loaded)
        return 1U;
    const auto logical = static_cast<std::size_t>(CPU_COUNT_S(bytes, allowed.get()));
    if (logical == 0U)
        return 1U;
    std::set<std::pair<long, long>> cores;
    for (std::size_t cpu = 0U; cpu < capacity; ++cpu) {
        if (!CPU_ISSET_S(cpu, bytes, allowed.get()))
            continue;
        long package = 0;
        long core = 0;
        if (!topology_value(cpu, "physical_package_id", package) ||
            !topology_value(cpu, "core_id", core))
            return logical;
        cores.emplace(package, core);
    }
    return std::max<std::size_t>(1U, cores.empty() ? logical : cores.size());
}

// The node's physical cores, whatever this process's affinity: distinct (package, core) pairs
// of the CPUs whose topology is readable, else the online CPU count.
[[nodiscard]] std::size_t linux_node_cores() {
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    std::set<std::pair<long, long>> cores;
    for (long cpu = 0; cpu < configured; ++cpu) {
        long package = 0;
        long core = 0;
        if (topology_value(static_cast<std::size_t>(cpu), "physical_package_id", package) &&
            topology_value(static_cast<std::size_t>(cpu), "core_id", core))
            cores.emplace(package, core);
    }
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    return std::max<std::size_t>(1U, !cores.empty() ? cores.size()
                                     : online > 0   ? static_cast<std::size_t>(online)
                                                    : 1U);
}
#elif defined(__APPLE__)
[[nodiscard]] std::size_t macos_physical_cores() noexcept {
    std::uint32_t count = 0U;
    std::size_t size = sizeof(count);
    if (sysctlbyname("hw.physicalcpu", &count, &size, nullptr, 0) == 0 && count != 0U)
        return count;
    return hardware_threads();
}
#endif

[[nodiscard]] std::size_t physical_cores() {
#if defined(__linux__)
    return linux_physical_cores();
#elif defined(__APPLE__)
    return macos_physical_cores();
#else
    return hardware_threads();
#endif
}

[[nodiscard]] std::size_t node_cores() {
#if defined(__linux__)
    return linux_node_cores();
#else
    return physical_cores();
#endif
}

} // namespace

std::size_t resolve_cpu_threads(std::size_t requested) {
    if (requested != 0U)
        return requested;
    // A process bound to its own cores keeps them.
    return std::max<std::size_t>(1U, std::min(physical_cores(), node_cores()));
}

TaskExecutor::TaskExecutor(std::size_t lanes) : nlanes_(lanes) {
    if (lanes == 0U)
        throw std::invalid_argument("task executor lane count must be positive: got " +
                                    vm::base::text(lanes));
    workers_.reserve(lanes - 1U);
    try {
        for (std::size_t lane = 1U; lane < lanes; ++lane)
            workers_.emplace_back([this, lane] { worker_loop(lane); });
    } catch (...) {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        work_available_.notify_all();
        for (auto& worker : workers_)
            if (worker.joinable())
                worker.join();
        workers_.clear();
        throw;
    }
}

TaskExecutor::~TaskExecutor() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    work_available_.notify_all();
    // Join while the mutex, condition variables, and state observed by workers
    // are still alive; workers_ is declared before those members.
    for (auto& worker : workers_)
        if (worker.joinable())
            worker.join();
    workers_.clear();
}

void TaskExecutor::record_exception(std::exception_ptr error) noexcept {
    const std::lock_guard lock(mutex_);
    if (!first_exception_)
        first_exception_ = std::move(error);
}

void TaskExecutor::execute_job(Job& job) {
    {
        const std::lock_guard lock(mutex_);
        if (executing_)
            throw std::logic_error("task executor rejects nested or concurrent execution: " +
                                   vm::base::text(nlanes_) + " lanes");
        if (stopping_)
            throw std::logic_error("task executor is stopping: " + vm::base::text(nlanes_) +
                                   " lanes");
        executing_ = true;
        active_job_ = &job;
        first_exception_ = nullptr;
        completed_lanes_ = 0U;
        ++generation_;
    }
    work_available_.notify_all();

    try {
        job.invoke(job.object, 0U);
    } catch (...) {
        record_exception(std::current_exception());
    }

    std::exception_ptr error;
    {
        std::unique_lock lock(mutex_);
        ++completed_lanes_;
        work_complete_.wait(lock, [this] { return completed_lanes_ == nlanes_; });
        error = first_exception_;
        active_job_ = nullptr;
        executing_ = false;
    }
    if (error)
        std::rethrow_exception(error);
}

void TaskExecutor::worker_loop(std::size_t lane) {
    const vm::linalg::SingleThreadedBlas single_threaded_blas;
    std::size_t observed_generation = 0U;
    while (true) {
        Job* job = nullptr;
        {
            std::unique_lock lock(mutex_);
            work_available_.wait(lock, [this, observed_generation] {
                return stopping_ || generation_ != observed_generation;
            });
            if (stopping_)
                return;
            observed_generation = generation_;
            job = active_job_;
        }

        try {
            job->invoke(job->object, lane);
        } catch (...) {
            record_exception(std::current_exception());
        }

        {
            const std::lock_guard lock(mutex_);
            ++completed_lanes_;
            if (completed_lanes_ == nlanes_)
                work_complete_.notify_one();
        }
    }
}

} // namespace vm::execution

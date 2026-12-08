#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace vm::execution {

// Resolve zero from platform topology and the process affinity when available: the physical
// cores this process may use, at most an even share of the node's among `sharers` processes
// (at least one thread each).
[[nodiscard]] std::size_t resolve_cpu_threads(std::size_t requested);

// Fixed-size synchronous host executor. The submitting thread is lane zero;
// the remaining lanes are persistent workers. Jobs must not outlive execute(),
// and nested or concurrent submissions are rejected.
class TaskExecutor {
public:
    explicit TaskExecutor(std::size_t lanes);
    ~TaskExecutor();

    TaskExecutor(const TaskExecutor&) = delete;
    TaskExecutor& operator=(const TaskExecutor&) = delete;
    TaskExecutor(TaskExecutor&&) = delete;
    TaskExecutor& operator=(TaskExecutor&&) = delete;

    [[nodiscard]] std::size_t nlanes() const noexcept { return nlanes_; }

    template <class Function>
    void execute(Function&& function) {
        using Callable = std::remove_reference_t<Function>;
        Callable& callable = function;
        Job job{const_cast<void*>(static_cast<const void*>(&callable)),
                [](void* object, std::size_t lane) { (*static_cast<Callable*>(object))(lane); }};
        execute_job(job);
    }

private:
    struct Job {
        void* object = nullptr;
        void (*invoke)(void*, std::size_t) = nullptr;
    };

    void execute_job(Job& job);
    void worker_loop(std::size_t lane);
    void record_exception(std::exception_ptr error) noexcept;

    const std::size_t nlanes_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable work_available_;
    std::condition_variable work_complete_;
    Job* active_job_ = nullptr;
    std::exception_ptr first_exception_;
    std::size_t generation_ = 0U;
    std::size_t completed_lanes_ = 0U;
    bool executing_ = false;
    bool stopping_ = false;
};

} // namespace vm::execution

#pragma once

#include <thread>
#include <utility>

namespace vm::execution {

// std::jthread without stop tokens: joins when destroyed, also during unwinding. libc++ before 20
// (Xcode 16) has no std::jthread.
class JoiningThread {
public:
    template <class Function>
    explicit JoiningThread(Function&& function) : thread_(std::forward<Function>(function)) {}
    JoiningThread(JoiningThread&&) noexcept = default;
    JoiningThread& operator=(JoiningThread&&) = delete;
    ~JoiningThread() {
        if (thread_.joinable())
            thread_.join();
    }

    void join() { thread_.join(); }

private:
    std::thread thread_;
};

} // namespace vm::execution

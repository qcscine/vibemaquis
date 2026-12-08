#include "execution/task_executor.hpp"

#include <atomic>
#include <cstddef>
#include <memory>

int main() {
    // Register the owner's destruction before workers first pin the BLAS. This
    // also occurs with a static host engine whose workers start after its ctor.
    static std::unique_ptr<vm::execution::TaskExecutor> executor;
    executor = std::make_unique<vm::execution::TaskExecutor>(4U);
    std::atomic<std::size_t> visits = 0U;
    executor->execute([&](std::size_t) { ++visits; });
    return visits.load() == 4U ? 0 : 1;
}

#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

TEST_CASE("executor lanes and the guarded caller run the host BLAS on one thread",
          "[execution][threads][blas]") {
    // Zero: the provider's thread count is unknown, so there is nothing to pin.
    const int before = vm::linalg::blas_threads();
    {
        const vm::linalg::SingleThreadedBlas single_threaded_blas;
        vm::execution::TaskExecutor executor(4U);
        std::array<std::atomic<int>, 4> lanes{};
        executor.execute([&](std::size_t lane) { lanes[lane] = vm::linalg::blas_threads(); });
        for (const auto& threads : lanes)
            REQUIRE(threads == (before == 0 ? 0 : 1));
    }
    REQUIRE(vm::linalg::blas_threads() == before);
}

TEST_CASE("automatic CPU threads resolve positively and exact overrides win",
          "[execution][threads]") {
    REQUIRE(vm::execution::resolve_cpu_threads(3U) == 3U);
    REQUIRE(vm::execution::resolve_cpu_threads(0U) > 0U);
}

#if defined(__linux__)
TEST_CASE("automatic CPU threads stay inside a restricted Linux affinity mask",
          "[execution][threads]") {
    struct CpuSetDeleter {
        void operator()(cpu_set_t* value) const noexcept { CPU_FREE(value); }
    };
    const long configured = sysconf(_SC_NPROCESSORS_CONF);
    REQUIRE(configured > 0);
    const auto capacity = static_cast<std::size_t>(configured);
    const auto bytes = CPU_ALLOC_SIZE(capacity);
    std::unique_ptr<cpu_set_t, CpuSetDeleter> original(CPU_ALLOC(capacity));
    std::unique_ptr<cpu_set_t, CpuSetDeleter> single(CPU_ALLOC(capacity));
    REQUIRE(original != nullptr);
    REQUIRE(single != nullptr);
    CPU_ZERO_S(bytes, original.get());
    REQUIRE(sched_getaffinity(0, bytes, original.get()) == 0);
    std::size_t first = capacity;
    for (std::size_t cpu = 0U; cpu < capacity; ++cpu)
        if (CPU_ISSET_S(cpu, bytes, original.get())) {
            first = cpu;
            break;
        }
    REQUIRE(first < capacity);
    CPU_ZERO_S(bytes, single.get());
    CPU_SET_S(first, bytes, single.get());
    struct RestoreAffinity {
        std::size_t bytes;
        cpu_set_t* original;
        ~RestoreAffinity() { (void)sched_setaffinity(0, bytes, original); }
    } restore{bytes, original.get()};
    REQUIRE(sched_setaffinity(0, bytes, single.get()) == 0);
    REQUIRE(vm::execution::resolve_cpu_threads(0U) == 1U);
}
#endif

TEST_CASE("fixed task executor uses exact persistent lanes", "[execution][threads]") {
    vm::execution::TaskExecutor executor(4U);
    REQUIRE(executor.nlanes() == 4U);

    std::array<std::thread::id, 4U> first{};
    std::array<std::thread::id, 4U> second{};
    executor.execute([&](std::size_t lane) { first[lane] = std::this_thread::get_id(); });
    executor.execute([&](std::size_t lane) { second[lane] = std::this_thread::get_id(); });

    REQUIRE(first == second);
    REQUIRE(first[0] == std::this_thread::get_id());
    for (std::size_t left = 0U; left < first.size(); ++left)
        for (std::size_t right = left + 1U; right < first.size(); ++right)
            REQUIRE(first[left] != first[right]);
}

TEST_CASE("single-lane task executor is inline", "[execution][threads]") {
    vm::execution::TaskExecutor executor(1U);
    bool called = false;
    const auto coordinator = std::this_thread::get_id();
    executor.execute([&](std::size_t lane) {
        REQUIRE(lane == 0U);
        REQUIRE(std::this_thread::get_id() == coordinator);
        called = true;
    });
    REQUIRE(called);
}

TEST_CASE("task executor is reusable after every lane fails", "[execution][threads]") {
    vm::execution::TaskExecutor executor(3U);
    std::atomic<std::size_t> visits = 0U;
    REQUIRE_THROWS_AS(executor.execute([&](std::size_t) {
        ++visits;
        throw std::runtime_error("lane failure");
    }),
                      std::runtime_error);
    REQUIRE(visits.load() == executor.nlanes());

    visits = 0U;
    executor.execute([&](std::size_t) { ++visits; });
    REQUIRE(visits.load() == executor.nlanes());
}

TEST_CASE("task executor rejects nested submission", "[execution][threads]") {
    vm::execution::TaskExecutor executor(2U);
    REQUIRE_THROWS_AS(executor.execute([&](std::size_t lane) {
        if (lane == 0U)
            executor.execute([](std::size_t) {});
    }),
                      std::logic_error);
}

TEST_CASE("task executor rejects zero lanes and repeatedly tears down workers",
          "[execution][threads]") {
    REQUIRE_THROWS_AS(vm::execution::TaskExecutor(0U), std::invalid_argument);
    for (std::size_t repetition = 0U; repetition < 64U; ++repetition) {
        std::atomic<std::size_t> visits = 0U;
        {
            vm::execution::TaskExecutor executor(4U);
            executor.execute([&](std::size_t) { ++visits; });
            executor.execute([&](std::size_t) { ++visits; });
        }
        REQUIRE(visits.load() == 8U);
    }
}

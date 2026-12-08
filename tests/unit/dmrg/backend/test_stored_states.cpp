#include "dmrg/backend/stored_states.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using vibemaquis::StoredStates;

constexpr std::size_t n = 1000; // values per state

std::vector<double> state(std::uint64_t key) {
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i)
        v[i] = double(key) + 1e-3 * double(i);
    return v;
}

bool holds(const std::vector<double>& values, std::uint64_t key) {
    return values == state(key);
}

// The files in a directory tree.
std::size_t files_under(const std::filesystem::path& root) {
    std::size_t count = 0U;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
        count += entry.is_regular_file() ? 1U : 0U;
    return count;
}

} // namespace

TEST_CASE("stored states stay in memory within the budget and go to files beyond it",
          "[plan][tiers]") {
    const auto root =
        std::filesystem::temp_directory_path() / ("vm-stored-states-" + std::to_string(::getpid()));
    std::filesystem::create_directories(root);
    {
        SECTION("placed once, at keep; read back exactly, once") {
            StoredStates store(2U * n * sizeof(double), root);
            std::vector<StoredStates::Ticket> tickets;
            for (std::uint64_t key = 1; key <= 4; ++key)
                tickets.push_back(store.keep(state(key))); // 1, 2 in memory; 3, 4 in files
            CHECK(store.disk_totals().first == 2U * n * sizeof(double));
            const auto written = store.take_telemetry();
            using T = vibemaquis::StorageTelemetry;
            for (const auto op : {T::host_store, T::file_store, T::file_write}) {
                CHECK(written.samples[op].operations == 2U);
                CHECK(written.samples[op].bytes == 2U * n * sizeof(double));
                CHECK(written.samples[op].sum >= written.samples[op].maximum);
                CHECK(written.samples[op].maximum >= 0.0);
            }
            CHECK(written.samples[T::file_read].operations == 0U);
            CHECK(files_under(root) == 0U); // unlinked as made: nothing left if the run is killed
            for (std::uint64_t key = 4; key >= 1; --key)
                CHECK(holds(tickets[key - 1U].take(), key));
            CHECK(store.disk_totals().second == 2U * n * sizeof(double));
            const auto read = store.take_telemetry();
            CHECK(read.samples[T::file_read].operations == 2U);
            CHECK(read.samples[T::file_read].bytes == 2U * n * sizeof(double));
            CHECK(read.samples[T::file_read].sum >= read.samples[T::file_read].maximum);
            CHECK(read.samples[T::file_read].maximum >= 0.0);
            CHECK(read.samples[T::file_write].operations == 0U); // snapshots reset, not totals
            for (const auto& sample : store.take_telemetry().samples) {
                CHECK(sample.operations == 0U);
                CHECK(sample.bytes == 0U);
                CHECK(sample.sum == 0.0);
                CHECK(sample.maximum == 0.0);
            }
            CHECK(files_under(root) == 0U);
            CHECK_THROWS_AS(tickets.front().take(), std::logic_error); // read once
            CHECK_FALSE(tickets.front());
        }
        SECTION("a ticket dropped unread frees its memory and closes its file") {
            StoredStates store(n * sizeof(double), root);
            {
                const auto in_memory = store.keep(state(1));
                const auto in_file = store.keep(state(2));
            }
            const auto again = store.keep(state(3)); // its memory is free again
            CHECK(store.disk_totals().first == n * sizeof(double));
        }
        SECTION("a copy kept from a buffer reads back into a buffer, by direct I/O or not") {
            StoredStates store(0U, root); // every state in a file
            // A page-aligned buffer with a partial last page, and an unaligned one.
            constexpr std::size_t count = 1000U; // 8000 bytes: one page and a part
            auto* aligned = static_cast<double*>(std::aligned_alloc(4096U, 8192U));
            REQUIRE(aligned != nullptr);
            const auto values = state(7);
            std::copy(values.begin(), values.end(), aligned);
            std::vector<double> unaligned(count + 1U);
            std::copy(values.begin(), values.end(), unaligned.begin() + 1);
            auto from_aligned = store.keep(std::span<const double>(aligned, count));
            auto from_unaligned = store.keep(std::span<const double>(unaligned).subspan(1));
            std::fill(aligned, aligned + count, 0.0);
            from_aligned.take_into(std::span<double>(aligned, count));
            CHECK(std::equal(values.begin(), values.end(), aligned));
            std::vector<double> back(count + 1U);
            CHECK_THROWS_AS(from_unaligned.take_into(std::span<double>(back)), std::logic_error);
            from_unaligned.take_into(std::span<double>(back).subspan(1));
            CHECK(std::equal(values.begin(), values.end(), back.begin() + 1));
            // Written unaligned, read aligned (and the reverse): every file is whole pages.
            auto unaligned_in = store.keep(std::span<const double>(unaligned).subspan(1));
            std::fill(aligned, aligned + count, 0.0);
            unaligned_in.take_into(std::span<double>(aligned, count));
            CHECK(std::equal(values.begin(), values.end(), aligned));
            auto aligned_in = store.keep(std::span<const double>(aligned, count));
            std::vector<double> out(count + 1U);
            aligned_in.take_into(std::span<double>(out).subspan(1));
            CHECK(std::equal(values.begin(), values.end(), out.begin() + 1));
            std::free(aligned);
        }
        SECTION("an empty state is kept and read back") {
            StoredStates store(0U, root);
            auto empty = store.keep(std::vector<double>{});
            CHECK(empty.size() == 0U);
            CHECK(empty.take().empty());
        }
        SECTION("a ticket outlives its store") {
            StoredStates::Ticket kept;
            {
                StoredStates store(0U, root);
                kept = store.keep(state(5));
            }
            CHECK(holds(kept.take(), 5));
        }
    }
    std::filesystem::remove_all(root);
}

TEST_CASE("a state that cannot be written fails its keep", "[plan][tiers]") {
    StoredStates store(0U, "/nonexistent-vibemaquis-tmp");
    CHECK_THROWS_WITH(store.keep(state(1)),
                      Catch::Matchers::ContainsSubstring("create /nonexistent-vibemaquis-tmp/") &&
                          Catch::Matchers::ContainsSubstring("No such file or directory"));
}

TEST_CASE("without a scratch directory a state beyond the budget names both remedies",
          "[plan][tiers]") {
    StoredStates store(n * sizeof(double)); // one state fits, nothing goes to disk
    auto first = store.keep(state(1));
    CHECK_THROWS_WITH(store.keep(state(2)),
                      Catch::Matchers::ContainsSubstring("dmrg.execution.max_memory") &&
                          Catch::Matchers::ContainsSubstring("dmrg.execution.scratch_dir"));
    CHECK(holds(first.take(), 1));
}

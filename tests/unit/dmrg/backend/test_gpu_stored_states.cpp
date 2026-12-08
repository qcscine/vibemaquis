#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#include "dmrg/contraction/batched_boundary.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace vibemaquis;

// One class of `members` members over one rows x cols block.
BatchedLayout layout(std::size_t members, std::size_t rows, std::size_t cols) {
    BatchedLayout::ClassShape shape;
    for (std::size_t m = 0U; m < members; ++m)
        shape.members.push_back(OperatorIdentity{.first = m});
    shape.blocks.push_back({.rows = rows, .cols = cols});
    return BatchedLayout({shape});
}

// The expansion that reads a layout back as it was kept.
BatchedAdjointExpansion unchanged(const BatchedLayout& l) {
    BatchedAdjointExpansion e;
    e.stored = l;
    e.full_elements = l.elements();
    for (const auto& s : l.slabs())
        e.blocks.push_back({.source = s.offset,
                            .destination = s.offset,
                            .source_ld = s.leading_dimension(),
                            .destination_ld = s.leading_dimension(),
                            .rows = s.rows,
                            .cols = s.cols,
                            .batch = s.members});
    return e;
}

std::vector<double> values(std::size_t n, double seed) {
    std::vector<double> v(n);
    for (std::size_t i = 0U; i < n; ++i)
        v[i] = std::sin(0.37 * double(i) + seed);
    return v;
}

// |read - expected|^2 over every member, from inner products on the GPU.
double distance(PlannedBackend& backend, const PlannedValues& read, const BatchedLayout& l,
                const std::vector<double>& expected) {
    const auto reference = backend.load(expected);
    std::vector<MemberPair> pairs;
    for (std::uint32_t m = 0U; m < l.member_count(); ++m)
        pairs.push_back({0U, m, 0U, m});
    const auto rr = backend.inner_products(read, l, read, l, pairs);
    const auto re = backend.inner_products(read, l, *reference, l, pairs);
    const auto ee = backend.inner_products(*reference, l, *reference, l, pairs);
    double d = 0.0;
    for (std::size_t m = 0U; m < pairs.size(); ++m)
        d += rr[m] - 2.0 * re[m] + ee[m];
    return std::abs(d);
}

} // namespace

TEST_CASE("kept GPU states read back exactly, in any order, read ahead or not",
          "[cuda][storage][gpu-store]") {
    const auto device = resolve_cuda_devices({}).front();
    const auto l = layout(3U, 40U, 30U);
    // In memory, and every state in a file.
    const auto budget = GENERATE(std::size_t{1U} << 30U, std::size_t{1U});
    CAPTURE(budget);
    const auto scratch = std::filesystem::temp_directory_path();
    SECTION("kept A, B, C; read C (B read ahead), A, then B") {
        GpuPlannedBackend backend({device}, nullptr, budget, 0U, false, scratch);
        std::vector<std::vector<double>> originals;
        std::vector<PlannedHandle> kept;
        for (int k = 0; k < 3; ++k) {
            originals.push_back(values(l.elements(), double(k)));
            kept.push_back(backend.keep(*backend.load(originals.back()), l, l));
        }
        // Report while the last write may still be running, then join it and every read.
        const auto before = backend.take_report();
        for (const int k : {2, 0, 1}) {
            const auto read = backend.expand(*kept[std::size_t(k)], unchanged(l));
            CHECK(distance(backend, *read, l, originals[std::size_t(k)]) < 1e-20);
        }
        const auto after = backend.take_report();
        const auto field = [](const DeviceTable& table, const std::string& name) {
            const auto found = std::find_if(table.begin(), table.end(),
                                            [&](const auto& row) { return row.first == name; });
            REQUIRE(found != table.end());
            REQUIRE(found->second.size() == 1U);
            return found->second.front();
        };
        for (const auto* report : {&before, &after})
            for (const auto* op :
                 {"store_wait", "fetch_wait", "pinned_growth", "file_write", "file_read"}) {
                const auto sum = field(report->spill_seconds, std::string(op) + ".sum");
                const auto maximum = field(report->spill_seconds, std::string(op) + ".max");
                CHECK(sum >= maximum);
                CHECK(maximum >= 0.0);
            }
        const auto total = [&](const std::string& op) {
            return field(before.spill_bytes, op) + field(after.spill_bytes, op);
        };
        const bool spilled = budget == 1U;
        const auto payload = double(3U * l.elements() * sizeof(double));
        CHECK(total("file_write") == (spilled ? payload : 0.0));
        CHECK(total("file_read") == (spilled ? payload : 0.0));
        CHECK(total("file_store") == (spilled ? payload : 0.0));
        CHECK(total("host_store") == (spilled ? 0.0 : payload));
        CHECK(field(after.spill_counts, "fetch_wait") > 0.0);
        const auto empty = backend.take_report();
        for (const auto* table : {&empty.spill_counts, &empty.spill_bytes, &empty.spill_seconds})
            for (const auto& [name, row] : *table) {
                CAPTURE(name);
                CHECK(row == std::vector{0.0});
            }
    }
    SECTION("a state dropped while it is read ahead") {
        GpuPlannedBackend backend({device}, nullptr, budget, 0U, false, scratch);
        std::vector<std::vector<double>> originals;
        std::vector<PlannedHandle> kept;
        for (int k = 0; k < 3; ++k) {
            originals.push_back(values(l.elements(), double(k)));
            kept.push_back(backend.keep(*backend.load(originals.back()), l, l));
        }
        const auto c = backend.expand(*kept[2], unchanged(l)); // reads B ahead
        kept[1].reset();                                       // B dropped unread
        const auto a = backend.expand(*kept[0], unchanged(l));
        CHECK(distance(backend, *c, l, originals[2]) < 1e-20);
        CHECK(distance(backend, *a, l, originals[0]) < 1e-20);
    }
    SECTION("the backend ends while a state is read ahead") {
        auto backend = std::make_unique<GpuPlannedBackend>(std::vector<std::size_t>{device},
                                                           nullptr, budget, 0U, false, scratch);
        std::vector<PlannedHandle> kept;
        for (int k = 0; k < 2; ++k)
            kept.push_back(backend->keep(*backend->load(values(l.elements(), double(k))), l, l));
        auto b = backend->expand(*kept[1], unchanged(l)); // reads A ahead
        kept.clear();
        b.reset();
        backend.reset(); // waits for the read ahead
    }
}

TEST_CASE("a GPU engine gives its pool's kept blocks back when it is destroyed",
          "[cuda][storage][gpu-store]") {
    const auto device = resolve_cuda_devices({}).front();
    cudaMemPool_t pool = nullptr;
    REQUIRE(cudaDeviceGetDefaultMemPool(&pool, int(device)) == cudaSuccess);
    const auto reserved = [&] {
        std::uint64_t bytes = 0U;
        REQUIRE(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &bytes) ==
                cudaSuccess);
        return bytes;
    };
    {
        GpuPlannedBackend backend({device}, nullptr);
        const auto l = layout(4U, 512U, 512U); // 8 MiB of values
        auto state = backend.load(values(l.elements(), 1.0));
        CHECK(backend.capacities().size() == 1U);
        CHECK(backend.capacities()[0] > 0U);
        CHECK(distance(backend, *state, l, values(l.elements(), 1.0)) < 1e-20);
        REQUIRE(reserved() > 0U); // the engine's freed blocks stay in the pool while it lives
        state.reset();
        backend.release_free_memory();
        CHECK(reserved() == 0U);
        // Refill the pool so destruction is checked independently of the explicit trim.
        auto again = backend.load(values(l.elements(), 1.0));
        CHECK(distance(backend, *again, l, values(l.elements(), 1.0)) < 1e-20);
        REQUIRE(reserved() > 0U);
    }
    CHECK(reserved() == 0U);
}

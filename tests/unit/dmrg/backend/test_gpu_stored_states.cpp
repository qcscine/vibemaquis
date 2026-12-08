#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/operator_boundary.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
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

// Relative squared distance from separately reduced products has a rounding floor.
double distance(PlannedBackend& backend, const PlannedValues& read, const BatchedLayout& l,
                const std::vector<double>& expected) {
    const auto reference = backend.load({0, false, l, expected}, 54);
    std::vector<MemberPair> pairs;
    for (std::uint32_t m = 0U; m < l.member_count(); ++m)
        pairs.push_back({0U, m, 0U, m});
    const auto rr = backend.inner_products(read, l, read, l, pairs);
    const auto re = backend.inner_products(read, l, *reference, l, pairs);
    const auto ee = backend.inner_products(*reference, l, *reference, l, pairs);
    double d = 0.0;
    for (std::size_t m = 0U; m < pairs.size(); ++m) {
        const auto scale = std::max(std::numeric_limits<double>::min(),
                                    std::abs(rr[m]) + 2.0 * std::abs(re[m]) + std::abs(ee[m]));
        d = std::max(d, std::abs(rr[m] - 2.0 * re[m] + ee[m]) / scale);
    }
    return d;
}

} // namespace

TEST_CASE("kept GPU states retain values in any order, read ahead or not",
          "[cuda][storage][gpu-store]") {
    const auto device = resolve_cuda_devices({}).front();
    const auto l = layout(3U, 40U, 30U);
    // In memory, and every state in a file.
    const auto budget = GENERATE(std::size_t{1U} << 30U, std::size_t{1U});
    CAPTURE(budget);
    const auto scratch = std::filesystem::temp_directory_path();
    SECTION("kept A, B, C; read C (B read ahead), A, then B") {
        GpuPlannedBackend backend({device}, nullptr, budget, 0U, scratch);
        std::vector<std::vector<double>> originals;
        std::vector<PlannedHandle> kept;
        for (int k = 0; k < 3; ++k) {
            originals.push_back(values(l.elements(), double(k)));
            kept.push_back(backend.keep(*backend.load({0, false, l, originals.back()}, 54), l, l));
        }
        // Report while the last write may still be running, then join it and every read.
        const auto before = backend.take_report();
        for (const int k : {2, 0, 1}) {
            const auto read = backend.expand(*kept[std::size_t(k)], unchanged(l), l);
            CHECK(distance(backend, *read, l, originals[std::size_t(k)]) < 1e-14);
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
        GpuPlannedBackend backend({device}, nullptr, budget, 0U, scratch);
        std::vector<std::vector<double>> originals;
        std::vector<PlannedHandle> kept;
        for (int k = 0; k < 3; ++k) {
            originals.push_back(values(l.elements(), double(k)));
            kept.push_back(backend.keep(*backend.load({0, false, l, originals.back()}, 54), l, l));
        }
        const auto c = backend.expand(*kept[2], unchanged(l), l); // reads B ahead
        kept[1].reset();                                          // B dropped unread
        const auto a = backend.expand(*kept[0], unchanged(l), l);
        CHECK(distance(backend, *c, l, originals[2]) < 1e-14);
        CHECK(distance(backend, *a, l, originals[0]) < 1e-14);
    }
    SECTION("the backend ends while a state is read ahead") {
        auto backend = std::make_unique<GpuPlannedBackend>(std::vector<std::size_t>{device},
                                                           nullptr, budget, 0U, scratch);
        std::vector<PlannedHandle> kept;
        for (int k = 0; k < 2; ++k)
            kept.push_back(backend->keep(
                *backend->load({0, false, l, values(l.elements(), double(k))}, 54), l, l));
        auto b = backend->expand(*kept[1], unchanged(l), l); // reads A ahead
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
        auto state = backend.load({0, false, l, values(l.elements(), 1.0)}, 54);
        CHECK(backend.capacities().size() == 1U);
        CHECK(backend.capacities()[0] > 0U);
        CHECK(distance(backend, *state, l, values(l.elements(), 1.0)) < 1e-14);
        REQUIRE(reserved() > 0U); // the engine's freed blocks stay in the pool while it lives
        state.reset();
        backend.release_free_memory();
        CHECK(reserved() == 0U);
        // Refill the pool so destruction is checked independently of the explicit trim.
        auto again = backend.load({0, false, l, values(l.elements(), 1.0)}, 54);
        CHECK(distance(backend, *again, l, values(l.elements(), 1.0)) < 1e-14);
        REQUIRE(reserved() > 0U);
    }
    CHECK(reserved() == 0U);
}

TEST_CASE("kept GPU staging grows geometrically and reuses its warm capacity",
          "[cuda][storage][gpu-store]") {
    const auto device = resolve_cuda_devices({}).front();
    GpuPlannedBackend backend({device}, nullptr, 1U << 26U, 0U);
    std::vector<PlannedHandle> kept;
    std::vector<BatchedLayout> layouts;
    std::vector<std::vector<double>> originals;
    const auto field = [](const DeviceTable& table, const std::string& name) {
        const auto it = std::find_if(table.begin(), table.end(),
                                     [&](const auto& row) { return row.first == name; });
        REQUIRE(it != table.end());
        return it->second.front();
    };
    double stored = 0, expected = 0;
    for (const std::size_t rows : {32U, 36U, 40U, 44U, 48U, 52U}) {
        layouts.push_back(layout(3U, rows, 30U));
        originals.push_back(values(layouts.back().elements(), double(rows)));
        kept.push_back(backend.keep(*backend.load({0, false, layouts.back(), originals.back()}, 54),
                                    layouts.back(), layouts.back()));
        // Storage completion is asynchronous; sum its bytes across all reports.
        const auto report = backend.take_report();
        CHECK(field(report.spill_counts, "pinned_growth") == (rows <= 36U ? 1.0 : 0.0));
        stored += field(report.spill_bytes, "host_store");
        expected += double(layouts.back().elements() * sizeof(double));
    }
    for (std::size_t i = 0; i < kept.size(); ++i) {
        const auto read = backend.expand(*kept[i], unchanged(layouts[i]), layouts[i]);
        CHECK(distance(backend, *read, layouts[i], originals[i]) < 1e-14);
    }
    stored += field(backend.take_report().spill_bytes, "host_store");
    CHECK(stored == expected);
}

TEST_CASE("GPU home member products defer scalars without losing adjoints or nonfinite rejection",
          "[cuda][rdm][gpu-home-products]") {
    const auto device = resolve_cuda_devices({}).front();
    GpuPlannedBackend backend({device}, nullptr);
    const ReducedCharge source{0, 0, {}}, target{0, 2, {}};
    const OperatorIdentity forward{OperatorFamily::neutral_pair, 0, 1, 2};
    const OperatorIdentity reverse{OperatorFamily::neutral_pair, 1, 0, 2};
    const BatchedLayout logical(
        {{{2, 0, {}}, {forward, reverse}, {{source, target, 2, 3}, {target, source, 3, 2}}}});
    const std::vector<PG> irreps(54);
    const BoundaryCoefficientPlan coefficients(irreps, {});
    const std::array<MemberPair, 4> pairs{{{0, 0, 0, 0}, {0, 1, 0, 1}, {0, 0, 0, 1}, {0, 1, 0, 0}}};
    for (const bool right : {false, true})
        for (const bool transpose_left : {false, true})
            for (const bool transpose_right : {false, true}) {
                const auto stored = [&](bool transpose) {
                    return transpose
                               ? BatchedLayout({{{2, 0, {}}, {forward}, {{source, target, 2, 3}}}})
                               : logical;
                };
                const auto a = stored(transpose_left), b = stored(transpose_right);
                const auto av = values(a.elements(), 0.3), bv = values(b.elements(), -0.7);
                const auto ax = expand_batched_adjoint(
                    compile_batched_adjoint_expansion(a, logical, coefficients, right, true), av);
                const auto bx = expand_batched_adjoint(
                    compile_batched_adjoint_expansion(b, logical, coefficients, right, true), bv);
                const auto left = backend.load({0, right, a, av}, 54),
                           other = backend.load({0, right, b, bv}, 54);
                const auto actual = backend.inner_products(*left, logical, *other, logical, pairs);
                for (std::size_t p = 0; p < pairs.size(); ++p) {
                    double expected = 0;
                    for (std::size_t block = 0; block < 2; ++block) {
                        const auto& slab = logical.slab(0, block);
                        for (std::size_t col = 0; col < slab.cols; ++col)
                            for (std::size_t row = 0; row < slab.rows; ++row)
                                expected += ax[logical.offset(0, block, pairs[p].a_member) + row +
                                               col * slab.leading_dimension()] *
                                            bx[logical.offset(0, block, pairs[p].b_member) + row +
                                               col * slab.leading_dimension()];
                    }
                    CHECK(std::abs(actual[p] - expected) <=
                          1e-12 * std::max(1.0, std::abs(expected)));
                }
            }
    const auto plain = layout(1, 3, 5);
    const std::array<MemberPair, 1> one{{{0, 0, 0, 0}}};
    for (const double bad :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        auto v = values(plain.elements(), 0.1);
        v.back() = bad;
        const auto state = backend.load({0, false, plain, v}, 54);
        CHECK_THROWS_AS(backend.inner_products(*state, plain, *state, plain, one),
                        std::runtime_error);
    }
    const auto finite = backend.load({0, false, plain, values(plain.elements(), 0.1)}, 54);
    CHECK(std::isfinite(backend.inner_products(*finite, plain, *finite, plain, one).front()));
    CHECK(backend.inner_products(*finite, plain, *finite, plain, {}).empty());
    auto changed = values(plain.elements(), 0.1);
    CHECK(distance(backend, *finite, plain, changed) < 1e-14);
    changed[0] += 1.0;
    CHECK(distance(backend, *finite, plain, changed) > 1e-5);
}

TEST_CASE("GPU stored states require explicit scratch beyond the process budget",
          "[cuda][storage][gpu-store]") {
    const auto device = resolve_cuda_devices({}).front();
    const auto l = layout(3U, 40U, 30U);
    GpuPlannedBackend backend({device}, nullptr, 0U);
    const auto state = backend.load({0, false, l, values(l.elements(), 1.0)}, 54);
    const auto kept = backend.keep(*state, l, l);
    CHECK_THROWS_WITH(backend.expand(*kept, unchanged(l), l),
                      Catch::Matchers::ContainsSubstring("scratch_dir"));
}

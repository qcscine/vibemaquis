#include "dmrg/backend/planning_backend.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/run/su2_sweep_support.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/tensor/wf_state.hpp"
#ifdef VM_DRYRUN_CUSOLVER
#include "dmrg/backend/cuda/gpu_factorization.hpp"

#include <cuda_runtime_api.h>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <filesystem>
#include <future>
#include <unistd.h>
#include <utility>

using namespace vibemaquis;
using namespace vibemaquis::planning;
namespace plan = vibemaquis::plan;

namespace {
struct Capture {
    std::ostringstream output;
    std::streambuf* previous = std::cout.rdbuf(output.rdbuf());
    ~Capture() { std::cout.rdbuf(previous); }
};
} // namespace

TEST_CASE("dry step matches GPU allocation sum and consumes the owned source", "[dryrun]") {
    const LocalAlgebra algebra(PG{});
    const std::vector<ReducedIndex> physical(2U, algebra.physical_index());
    const auto bonds = make_charge_legal_bonds(physical, ReducedCharge{0, 2, {}}, 16U);
    const auto site = MpsTensor::from_exact_bonds(physical[0], bonds[0], bonds[1]);
    auto vacuum = dmrg_detail::string_vacuum(bonds[0], 0U, false);
    const auto step = dmrg_detail::carry_root(vacuum.layout);
    const auto skeleton = compile_batched_step_skeleton(step, vacuum.layout, false);
    const auto words = batched_step_planner_words(
        step, skeleton, batched_step_symbolic_words(step, skeleton, vacuum.layout, algebra),
        vacuum.layout, site, algebra, false, 0U, default_step_scratch_cap);
    const Capture capture;
    for (const bool borrowed : {false, true}) {
        PlanningBackend backend(1U, 1024U, 0U);
        backend.replay = true;
        backend.capacity = std::size_t{1U} << 40U;
        auto source = backend.load(vacuum, physical.size());
        const auto retained = borrowed ? source : PlannedHandle{};
        const auto result = backend.step(words, batched_site_values(site), std::move(source), {});
        REQUIRE(bool(result.values));
        CHECK(bool(retained) == borrowed);
        const auto gpu_home_layout =
            plan::gpu_home_layout(vacuum.layout, vacuum.layout, false, physical.size(), 1);
        const auto counted = plan::gpu_home_step_census(words, vacuum.layout, gpu_home_layout,
                                                        physical.size(), false);
        REQUIRE(counted.phases.size() == 1);
        const auto expected = counted.phases[0].devices[0].payload_bytes;
        CHECK(backend.step_need[0] == expected);
        PlanningBackend quiet(1U, 1024U, 0U);
        auto quiet_source = quiet.load(vacuum, physical.size());
        const auto quiet_retained = borrowed ? quiet_source : PlannedHandle{};
        (void)quiet.step(words, batched_site_values(site), std::move(quiet_source), {});
        CHECK(bool(quiet_retained) == borrowed);
        CHECK(quiet.step_peak == backend.step_peak);
        CHECK(quiet.trace.empty());
        REQUIRE(backend.peak_snapshots.size() == 1);
        const auto& snapshot = backend.peak_snapshots[0];
        std::size_t component_sum = 0;
        for (const auto& [name, values] : snapshot.components) {
            (void)name;
            REQUIRE(values.size() == 1);
            component_sum += values[0];
        }
        CHECK(component_sum == backend.peak[0]);
        CHECK(snapshot.components.at("boundary_payload")[0] > 0);
        CHECK(snapshot.phase == backend.peak_at[0]);
        const auto compute = std::ranges::find_if(
            backend.trace, [](const auto& line) { return line.first.ends_with("phase compute"); });
        REQUIRE(compute != backend.trace.end());
        CHECK(compute->second[0] >= expected + dry_memory::doubles(vacuum.values.size()));
        // GpuHomes retain metadata views; no source packing, column copies or adjoints appear.
        CHECK(std::ranges::none_of(backend.trace, [](const auto& line) {
            return line.first.ends_with("phase gather") ||
                   line.first.ends_with("phase materialize");
        }));
    }
}

TEST_CASE("dry measurement replays a solved checkpoint with its orbital order", "[dryrun]") {
    const auto checkpoint =
        std::filesystem::temp_directory_path() / ("rdm-replay-" + std::to_string(getpid()) + ".h5");
    struct Remove {
        std::filesystem::path path;
        ~Remove() { std::filesystem::remove(path); }
    } remove{checkpoint};
    DMRGOpts opts{
        FcidumpPath{std::string(VM_TEST_SOURCE_DIR) + "/tests/data/c2-ccpvdz-cas44.fcidump"},
        Su2Sector{0}};
    opts.max_bond_dims = {16U};
    opts.max_sweeps = 2U;
    opts.execution.cpu_threads = 1U;
    opts.orbital_order = {2U, 0U, 3U, 1U};
    opts.chkp.output = checkpoint;
    const auto solved = run(opts);
    REQUIRE((solved.status == Status::converged || solved.status == Status::max_sweeps));
    const auto wf = load_wf(checkpoint.string(), 0U);
    CHECK(detail::WFAccess::snapshot(wf).metadata().internal_to_original == opts.orbital_order);
    const Capture capture;
    const std::array<measurement_detail::SweepPair, 1> pairs{{{&wf, &wf}}};
    for (const Word devices : {1U, 2U})
        for (const unsigned kind : {0U, 1U, 2U}) {
            PlanningBackend backend(devices, 1024U, 0U);
            backend.replay = true;
            backend.capacity = std::size_t{1U} << 40U;
            const std::vector<double> energies =
                kind == 2U ? std::vector<double>{-0.7, -0.3, 0.2, 0.9} : std::vector<double>{};
            const auto measured =
                measurement_detail::rdm_densities(pairs, kind == 0U ? 3U : 0U, kind != 0U, energies,
                                                  {.cpu_threads = 1U}, false, nullptr, &backend);
            REQUIRE(measured.size() == 1U);
            REQUIRE(backend.peak.size() == devices);
            for (Word d = 0; d < devices; ++d) {
                CHECK(backend.peak[d] > 0U);
                CHECK_FALSE(backend.peak_at[d].empty());
            }
            CHECK(backend.report());
            if (devices == 2U) {
                const auto samples = backend.trace.size();
                const std::array<std::size_t, 2> capacities{std::numeric_limits<std::size_t>::max(),
                                                            0U};
                const measurement_detail::SweepElement element{1U, {0U, 0U}, 0U};
                REQUIRE_THROWS_WITH(
                    measurement_detail::measure_rdm_sweeps(pairs,
                                                           {.elements = std::span(&element, 1U),
                                                            .nslots = 1U,
                                                            .engine = {.cpu_threads = 1U}},
                                                           backend, capacities),
                    Catch::Matchers::ContainsSubstring("device 1 requires") &&
                        Catch::Matchers::ContainsSubstring("capacity 0 bytes"));
                CHECK(backend.trace.size() == samples);
            }
            backend.capacity = 0U;
            CHECK_FALSE(backend.report());
        }
    CHECK(capture.output.str().find("PEAK device 0 bytes ") != std::string::npos);
}

TEST_CASE("dry factorization providers spread the largest blocks across local devices",
          "[dryrun][factorization]") {
    for (const Word devices : {1U, 4U}) {
        CAPTURE(devices);
        PlanningBackend backend(devices, 1024U, 0U);
        backend.replay = true;
        const auto providers = backend.factorization_providers();
        REQUIRE(providers.size() == devices * device_factorizations_per_gpu);
        const std::array<std::size_t, 6U> items{0U, 1U, 2U, 3U, 4U, 5U};
        std::array<const DenseFactorizationProvider*, 6U> assigned{};
        (void)factorize_shared(
            items, providers, nullptr,
            [](std::size_t item) {
                return std::pair<std::size_t, std::size_t>{100U * (item + 1U), 300U};
            },
            [&](std::size_t item, const DenseFactorizationProvider* provider) {
                assigned[item] = provider;
            });
        CHECK(assigned[0] == nullptr);
        CHECK(assigned[1] == nullptr);
        for (std::size_t largest = 0U; largest < 4U; ++largest) {
            const auto* provider = assigned[5U - largest];
            REQUIRE(provider != nullptr);
            CHECK(static_cast<const PlanningFactorization*>(provider)->device == largest % devices);
            if (devices == 1U)
                CHECK(provider == providers[largest]);
        }
    }
}

TEST_CASE("an overlapped gauge owns its selected provider list", "[dryrun][factorization]") {
    struct Provider final : DenseFactorizationProvider {
        mutable std::promise<void> started;
        std::shared_future<void> release;
        mutable std::size_t calls = 0U;
        bool forbidden = false;
        bool accepts(std::size_t, std::size_t) const override { return true; }
        DenseSvd svd(const DenseMatrix<double>&) const override { return {}; }
        DenseQr qr(DenseMatrix<double> input) const override {
            if (forbidden)
                throw std::logic_error("gauge borrowed the caller's provider list");
            if (calls++ == 0U)
                started.set_value();
            release.wait();
            return dense_qr(std::move(input));
        }
    } provider, other;
    other.forbidden = true;
    std::promise<void> release;
    provider.release = release.get_future().share();
    auto started = provider.started.get_future();
    const LocalAlgebra algebra(PG{});
    const std::vector<ReducedIndex> physical(4U, algebra.physical_index());
    auto sites = initialize_canonical_mps(physical, ReducedCharge{0, 4, {}}, 8U, 1U);
    const TwoSiteTensor pair(sites[0], sites[1]);
    auto split = pair.split_l2r({.maximum = 8U});
    std::vector<const DenseFactorizationProvider*> selected{&provider};
    dmrg_detail::SplitCommit commit(sites, 0U, true, std::move(split), {nullptr, selected}, true);
    const auto status = started.wait_for(std::chrono::seconds(5));
    selected[0] = &other;
    release.set_value();
    CHECK(status == std::future_status::ready);
    CHECK_NOTHROW(commit.finish());
    CHECK(provider.calls > 1U);
}

TEST_CASE("dry QR providers take the GPU's blocks and record their device footprint", "[dryrun]") {
    const PlanningFactorization provider(0U);
    CHECK(provider.accepts(256U, 300U));
    CHECK_FALSE(provider.accepts(255U, 300U));
    DenseMatrix<double> block(300U, 256U);
    for (std::size_t c = 0U; c < 256U; ++c)
        for (std::size_t r = 0U; r < 300U; ++r)
            block(r, c) = std::sin(double(r * 7U + c * 3U + 1U));
#ifdef VM_DRYRUN_CUSOLVER
    const auto qr = provider.qr(std::move(block));
    CHECK(qr.q.rows() == 300U);
    CHECK(qr.q.cols() == 256U);
    CHECK(qr.r.rows() == 256U);
    CHECK(qr.r.cols() == 256U);
    // Matrix, tau, status and at least one workspace double.
    CHECK(provider.largest >= dry_memory::doubles(300U * 256U) + dry_memory::doubles(256U) + (8U) +
                                  dry_memory::doubles(1U));
#else
    CHECK_THROWS_WITH(provider.qr(std::move(block)),
                      Catch::Matchers::ContainsSubstring("cuSOLVER"));
#endif
}

#ifdef VM_DRYRUN_CUSOLVER
TEST_CASE("a dry QR's footprint equals the GPU QR's pool high-water mark", "[dryrun][cuda]") {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
    const GpuFactorization gpu(0);
    const PlanningFactorization dry(0U);
    cudaMemPool_t pool = nullptr;
    REQUIRE(cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess);
    for (const auto& [rows, cols] : {std::pair{300U, 256U}, std::pair{1000U, 700U}}) {
        CAPTURE(rows, cols);
        const auto block = [&] {
            DenseMatrix<double> m(rows, cols);
            for (std::size_t c = 0U; c < cols; ++c)
                for (std::size_t r = 0U; r < rows; ++r)
                    m(r, c) = std::sin(double(r * 7U + c * 3U + 1U));
            return m;
        };
        std::uint64_t zero = 0U, high = 0U, used = 0U;
        REQUIRE(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess);
        REQUIRE(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero) == cudaSuccess);
        (void)gpu.qr(block());
        REQUIRE(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &high) == cudaSuccess);
        dry.largest = 0U;
        (void)dry.qr(block());
        CHECK(dry.largest == high - used);
    }
}
#endif

TEST_CASE("action storage excludes completed assembly exchanges and packed operands", "[dryrun]") {
    plan::ActionShare share;
    share.packed_elements[0] = 123;
    share.packed_elements[1] = 456;
    share.mix_elements = 33;
    share.partial_elements = 17;
    share.stage_elements = 25;
    share.diagonal_scratch[0] = 9;
    share.diagonal_scratch[1] = 13;
    const auto apply = plan::action_buffers(share, 64);
    CHECK(apply.values == 128);
    CHECK(apply.transient == 170);
    share.diagonal_scratch[0] = 200;
    share.diagonal_scratch[1] = 100;
    CHECK(plan::action_buffers(share, 64).transient == 300);
}

TEST_CASE("four-lane lookahead and boundary keeping do not overlap executor submissions",
          "[dryrun][threading]") {
    DMRGOpts opts{
        FcidumpPath{std::string(VM_TEST_SOURCE_DIR) + "/tests/data/c2-ccpvdz-cas44.fcidump"},
        Su2Sector{0}};
    opts.max_bond_dims = {64U};
    opts.min_bond_dims = {64U};
    opts.max_sweeps = 4U;
    opts.energy_tol = 1e-12;
    opts.discarded_weight_cutoff = 0.0;
    opts.execution.cpu_threads = 4U;
    for (int repeat = 0; repeat < 20; ++repeat) {
        CAPTURE(repeat);
        const auto result = run(opts);
        INFO(result.message);
        REQUIRE(result.status == Status::converged);
        REQUIRE(result.roots.size() == 1);
        REQUIRE(result.roots.front().energy.has_value());
        CHECK(std::abs(*result.roots.front().energy - (-75.43610188472164)) < 1e-10);
    }
}

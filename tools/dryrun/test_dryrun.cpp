#include "dmrg/backend/planning_backend.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/plan/exchange_plan.hpp"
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
struct RecordedArena : plan::HostArena {
    std::vector<std::size_t> allocations;
    template <class T>
    T* get(Index count) {
        allocations.push_back((std::size_t(std::max<Index>(count, 1)) * sizeof(T)));
        return HostArena::get<T>(count);
    }
    std::size_t sum() const {
        return std::accumulate(allocations.begin(), allocations.end(), std::size_t{0});
    }
};

struct Capture {
    std::ostringstream output;
    std::streambuf* previous = std::cout.rdbuf(output.rdbuf());
    ~Capture() { std::cout.rdbuf(previous); }
};
} // namespace

TEST_CASE("dry GEMM census records batch chunks and bounded dense calls", "[dryrun][gemm]") {
    const auto directory =
        std::filesystem::temp_directory_path() / ("gemm-census-" + std::to_string(getpid()));
    struct Remove {
        std::filesystem::path path;
        ~Remove() { std::filesystem::remove_all(path); }
    } remove{directory};
    std::filesystem::create_directory(directory);
    PlanningBackend backend(1U, 1024U, 0U);
    backend.dump = directory.string();
    plan::Calls calls;
    calls.keys = {{{0U, 0U, 2U, 0U, 2U, 3U, 4U, 2U, 4U, 2U}}};
    calls.count = {65536};
    backend.dump_calls("step", 0U, calls);
    const Word m = plan::max_gemm_extent + 1U;
    const Word dense[]{0U, 0U, m, 2U, m * 3U, 2U, 3U, 0U, m * 2U, 0U, m, m};
    backend.dump_dense("step-dense-a", 0U, dense, 1);
    std::ifstream in(directory / "calls0-0.jsonl");
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);)
        lines.push_back(std::move(line));
    REQUIRE(lines.size() == 4U);
    CHECK_THAT(lines[0], Catch::Matchers::ContainsSubstring("\"batch\":65535"));
    CHECK_THAT(lines[1], Catch::Matchers::ContainsSubstring("\"batch\":1"));
    CHECK_THAT(lines[2], Catch::Matchers::ContainsSubstring("\"key\":[0,0,0,0,524280,3,2"));
    CHECK_THAT(lines[3], Catch::Matchers::ContainsSubstring("\"key\":[0,0,0,0,1,3,2"));
    CHECK_THAT(lines[3], Catch::Matchers::ContainsSubstring("\"strides\":[1048562,0,1572843]"));
}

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
        auto source = backend.load(vacuum.values);
        const auto retained = borrowed ? source : PlannedHandle{};
        const auto result = backend.step(words, batched_site_values(site), std::move(source), {});
        REQUIRE(bool(result.values));
        CHECK(bool(retained) == borrowed);
        RecordedArena tables;
        const auto p = plan::plan_step(plan::HostExecution{}, words.data(), Index(words.size()), 1U,
                                       plan::step_round_cap, tables);
        const auto share = plan::step_share(plan::HostExecution{}, p, 0U, tables);
        const auto sizes = plan::step_buffers(p, share, 1U, false);
        // GPU StepBond::prepare lists both rounds with scratch, in the same tables arena.
        (void)plan::step_calls(plan::HostExecution{}, share, fake, fake, fake, fake, fake,
                               plan::step_batch_cap, tables);
        (void)plan::step_calls(plan::HostExecution{}, share, fake, fake, fake, fake, fake,
                               plan::step_batch_cap, tables);
        // This one-rank scalar source needs exactly one self-copy piece.
        const auto exchange = (3U * sizeof(Word)) + (dry_memory::pieces_scratch(1U));
        const auto expected = tables.sum() + dry_memory::doubles(sizes.gathered) +
                              dry_memory::doubles(sizes.prepared) +
                              dry_memory::doubles(p.destination.elements) + exchange;
        CHECK(backend.step_need[0] == expected);
        const auto compute = std::ranges::find_if(
            backend.trace, [](const auto& line) { return line.first.ends_with("phase compute"); });
        REQUIRE(compute != backend.trace.end());
        CHECK(compute->second[0] ==
              expected + (borrowed ? dry_memory::doubles(vacuum.values.size()) : 0U));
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
        const auto density = factorizations_on_device(providers, 0U);
        REQUIRE(density.size() == device_factorizations_per_gpu);
        for (std::size_t lane = 0U; lane < density.size(); ++lane) {
            CHECK(static_cast<const PlanningFactorization*>(density[lane])->device == 0U);
            CHECK(density[lane] == providers[lane * devices]);
        }
        if (devices == 1U)
            CHECK(std::ranges::equal(density, providers));
        CHECK_THROWS_AS(factorizations_on_device(providers, devices), std::invalid_argument);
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
TEST_CASE("dry symmetric eigen footprint equals its GPU pool high-water mark", "[dryrun][cuda]") {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        SKIP("no CUDA device");
    const GpuFactorization gpu(0);
    const PlanningFactorization dry(0U);
    constexpr std::size_t n = 256U;
    const auto block = [] {
        DenseMatrix<double> m(n, n);
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i)
                m(i, j) = (i == j ? 2.0 + double(i) / n : 0.0) + 0.001 * std::cos(double(i + j));
        return m;
    };
    cudaMemPool_t pool = nullptr;
    REQUIRE(cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess);
    std::uint64_t zero = 0U, high = 0U, used = 0U;
    REQUIRE(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess);
    REQUIRE(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero) == cudaSuccess);
    (void)gpu.eigen(block());
    REQUIRE(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &high) == cudaSuccess);
    (void)dry.eigen(block());
    REQUIRE(dry.largest == high - used);
}
#endif

TEST_CASE("operand homes preserve work stacks and route unread and shared blocks",
          "[dryrun][homes]") {
    std::vector<Word> words{0};
    const auto section = [&](Word tag, Word width, std::initializer_list<Word> data) {
        words.insert(words.end(), {tag, Word(data.size()) / width, width});
        words.insert(words.end(), data);
    };
    section(8, 4, {0, 0, 1, 3});
    section(9, 2, {0, 0});
    section(10, 6, {0, 0, 2, 3, 3, 0});
    section(11, 4, {0, 0, 1, 2});
    section(12, 2, {0, 0});
    section(13, 6, {0, 0, 2, 2, 2, 0});
    const std::vector<std::vector<Word>> packs{{0, 0, 0, 2, 0}, {0, 0, 1, 1, 0, 1, 0, 0, 2, 0}};
    const auto build = [&](const std::vector<std::vector<Word>>& readers) {
        plan::ActionPlan p;
        p.template_words = words.data();
        p.members = 5;
        p.slab_members = 5;
        for (std::size_t i = 1; i < words.size();) {
            if (words[i] == 10 || words[i] == 13)
                p.slabs[(words[i] - 10) / 3] = {words.data() + i + 3, 1, 6};
            i += 3 + words[i + 1] * words[i + 2];
        }
        std::vector<Word> records, info, parts;
        const Word super[7] = {};
        p.supers = {super, 1, 7};
        for (Word d = 0; d < readers.size(); ++d)
            for (std::size_t q = 0; q < readers[d].size(); q += 5) {
                const Word* r = readers[d].data() + q;
                const Word index = Word(records.size() / 6);
                records.insert(records.end(), {0, 0, 0, 0, 0, 0});
                info.insert(info.end(), {r[0], 0, 0, 0});
                parts.insert(parts.end(), {index, r[0] == 0 ? r[2] : 0, r[3], r[0] == 1 ? r[2] : 0,
                                           r[0] == 0 ? 1U : 2U, 0, 0, 0, d});
            }
        p.records = records.data();
        p.run_info = info.data();
        Word positions[] = {0, 3, 5};
        plan::ActionParts all;
        all.parts = parts.data();
        all.count = plan::Index(parts.size() / 9);
        all.slab_position = positions;
        plan::HostArena scratch;
        std::array<plan::HomeDeviceView, 2> placed;
        plan::HomeDownloads downloads;
        auto homes = plan::work_homes(plan::HostExecution{}, words, p, all, Word(readers.size()), 0,
                                      scratch, &placed, &downloads);
        std::vector<unsigned char> staging(std::size_t(downloads.bytes));
        downloads.queue(plan::HostExecution{}, staging.data());
        downloads.finish();
        return homes;
    };
    const auto homes = build(packs);
    const auto contiguous = build({{0, 0, 0, 3, 0}, {1, 0, 0, 2, 0}});
    CHECK(contiguous[0].locate(0).available == 6);
    CHECK(contiguous[0].locate(3).available == 3);
    CHECK(contiguous[0].locate(6).available == 6);
    const auto& h = homes[0];
    REQUIRE(h.elements == std::vector<Word>{18, 6});
    REQUIRE(h.blocks[0].rank == 0);
    REQUIRE(h.blocks[1].rank == 1);
    REQUIRE(h.blocks[2].unread);
    std::vector<std::vector<double>> resident{{}, {}};
    for (Word d = 0; d < 2; ++d)
        resident[d].resize(h.elements[d], -1);
    for (Word at = 0; at < 18; ++at) {
        const auto p = h.locate(at);
        resident[p.rank][p.offset] = double(at + 1);
    }
    // The extra reader's physical copy keeps its original stack/leading dimension.
    for (Word c = 0; c < 3; ++c)
        for (Word row = 0; row < 2; ++row)
            resident[0][2 + row + 4 * c] = double(3 + row + 6 * c);
    std::fill(resident[0].begin() + 12, resident[0].end(), -2.0);
    std::vector<std::vector<Word>> unread(2);
    copy_plan::unread_needs(h, {0, 9, 18}, 0, unread);
    for (Word s = 0; s < 2; ++s)
        for (std::size_t q = 0; q < unread[s].size(); q += 3)
            for (Word i = 0; i < unread[s][q + 1]; ++i)
                resident[0][unread[s][q + 2] + i] = double(9 * s + unread[s][q] + i + 1);
    for (Word at = 0; at < 18; ++at) {
        const auto p = h.locate(at);
        REQUIRE(resident[p.rank][p.offset] == double(at + 1));
    }
    REQUIRE_THROWS_AS(h.locate(18), std::logic_error);
    const std::vector<Word> destination{0, 5, 12};
    const std::vector<Word> subset{2, 0, 6, 4, 4, 3, 0, plan::as_word(1.0), 1};
    std::vector<double> output(12, -1);
    for (int d = 0; d < 2; ++d) {
        const auto p = copy_plan::plan_copy(subset, {0, 9, 18}, destination, d, &h);
        REQUIRE(p.direct);
        REQUIRE(p.staging == 0);
        for (Word s = 0; s < 2; ++s)
            for (std::size_t q = 0; q < p.receive[s].size(); q += 3)
                for (Word i = 0; i < p.receive[s][q + 1]; ++i)
                    output[destination[d] + p.receive[s][q + 2] + i] =
                        resident[s][p.receive[s][q] + i];
    }
    for (Word c = 0; c < 3; ++c)
        for (Word row = 0; row < 4; ++row)
            REQUIRE(output[row + 4 * c] == double(3 + row + 6 * c));
    const std::vector<Word> transpose{2, 0, 6, 3, 3, 2, 1, plan::as_word(1.0), 1};
    const std::vector<Word> dcuts{0, 3, 6};
    REQUIRE_THROWS_AS(copy_plan::plan_copy(transpose, {0, 9, 18}, dcuts, 0, &h), std::logic_error);
    auto scaled = subset;
    scaled[7] = plan::as_word(-2.0);
    REQUIRE_THROWS_AS(copy_plan::plan_copy(scaled, {0, 9, 18}, destination, 0, &h),
                      std::logic_error);
}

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

TEST_CASE("home scratch stays live through premix and placement", "[dryrun][homes]") {
    constexpr Word members = 256, devices = 4;
    std::vector<Word> words{0};
    const auto section = [&](Word tag, Word width, std::initializer_list<Word> data) {
        words.insert(words.end(), {tag, Word(data.size()) / width, width});
        words.insert(words.end(), data);
    };
    section(1, 6, {0, 0, 0, devices, 1024, 1});
    for (Word side = 0; side < 2; ++side) {
        section(8 + 3 * side, 4, {0, 0, 1, members});
        section(9 + 3 * side, 2, {0, 0});
        section(10 + 3 * side, 6, {0, 0, 1, 1, members, 0});
    }
    section(20, 1, {0});
    const LocalAlgebra algebra(PG{});
    const std::vector<ReducedIndex> physical(2U, algebra.physical_index());
    const auto bonds = make_charge_legal_bonds(physical, ReducedCharge{0, 2, {}}, 1U);
    const auto a = MpsTensor::from_exact_bonds(physical[0], bonds[0], bonds[1]);
    const auto b = MpsTensor::from_exact_bonds(physical[1], bonds[1], bonds[2]);
    const Su2PairCoupledBasis basis(TwoSiteTensor(a, b));
    const Word vector = BatchedPairVector(basis).size();
    const Word extent = (vector + devices - 1) / devices * devices;
    plan::HostArena tables, home_scratch;
    const plan::HostExecution x;
    const auto planned = plan::plan_action(x, words.data(), Index(words.size()), tables);
    const auto parts = plan::action_parts(x, planned, devices, tables);
    (void)plan::work_homes(x, words, planned, parts, devices, 0, home_scratch);
    REQUIRE(home_scratch.bytes > 2 * members * sizeof(double));
    const Capture capture;
    PlanningBackend backend(devices, 1024U, 0U);
    backend.replay = true;
    const std::vector<double> input(members);
    backend.prepare(words, backend.load(input), backend.load(input), basis);
    const auto premix = std::ranges::find_if(
        backend.trace, [](const auto& line) { return line.first.ends_with("phase premix"); });
    REQUIRE(premix != backend.trace.end());
    for (Word d = 0; d < devices; ++d) {
        plan::HostArena share_tables;
        const auto share =
            plan::action_share(x, planned, parts, d, 1024U, true, share_tables, true);
        const auto expected = tables.bytes + share_tables.bytes + home_scratch.bytes +
                              dry_memory::doubles(plan::action_buffers(share, extent).values) +
                              dry_memory::doubles(plan::exchange_staging(devices, 2U)) +
                              (d == 0 ? 2 * members * sizeof(double) : 2 * sizeof(double));
        CAPTURE(d);
        CHECK(premix->second[d] == expected);
        CHECK(backend.peak[d] == expected);
        CHECK(backend.peak_at[d].ends_with("phase premix"));
    }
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

TEST_CASE("device exchange descriptors equal bounded host exchange batches", "[dryrun][exchange]") {
    const std::vector<std::vector<Word>> send{{3, 11, 1, 20, 7, 31}, {}, {9, 13, 41}};
    const std::vector<std::vector<Word>> receive{{2, 17, 7}, {4, 5, 2}, {1, 2, 9, 8, 15, 20}};
    for (const Word cap : {1U, 4U, 16U, 64U}) {
        plan::HostArena scratch;
        const plan::HostExecution x;
        const auto lists = plan::exchange_lists(x, send, receive, scratch);
        auto actual = plan::count_route_exchange(x, plan::ExchangeListRoutes{lists}, lists.ranks, 1,
                                                 cap, 64, scratch);
        plan::read_exchange(x, actual);
        copy_plan::ExchangePlan expected;
        expected.plan(1, 3, send, receive, cap);
        REQUIRE(actual.host[1] == expected.batches.size());
        std::vector<std::vector<Word>> pack(expected.batches.size()), unpack(pack.size());
        std::vector<Word*> packing(pack.size()), unpacking(pack.size());
        for (std::size_t b = 0; b < pack.size(); ++b) {
            pack[b].resize(std::size_t(actual.pieces(Word(b), 0) * 3));
            unpack[b].resize(std::size_t(actual.pieces(Word(b), 1) * 3));
            packing[b] = pack[b].data();
            unpacking[b] = unpack[b].data();
            for (Word e = 0; e < 3; ++e) {
                CHECK(actual.at(Word(b), 0, e, 1) == expected.batches[b].send_count[e]);
                CHECK(actual.at(Word(b), 1, e, 1) == expected.batches[b].recv_count[e]);
            }
        }
        plan::emit_route_exchange(x, actual, packing, unpacking, nullptr, scratch);
        for (std::size_t b = 0; b < pack.size(); ++b) {
            CHECK(pack[b] == expected.batches[b].pack);
            CHECK(unpack[b] == expected.batches[b].unpack);
        }
    }
}

TEST_CASE("fixed exchange slots cycle peers without changing exchanged data", "[dryrun][buffers]") {
    using copy_plan::ExchangePlan;
    CHECK(plan::exchange_staging(1U, 2U) == 0U);
    CHECK(plan::exchange_staging(4U, 2U) == 8U * plan::exchange_stage_cap);
    CHECK(plan::exchange_staging(16U, 6U) == 24U * plan::exchange_stage_cap);
    constexpr Word cap = 4U, stage_size = plan::exchange_peer_slots * cap;
    for (int R : {2, 3, 4, 5, 6, 9, 16}) {
        std::vector<ExchangePlan> plans(R);
        std::vector<std::vector<double>> source(R, std::vector<double>(Word(R) * 40U)),
            expected = source, actual = source, packed(R, std::vector<double>(stage_size)),
            received = packed;
        const auto copy = [](const std::vector<Word>& pieces, const std::vector<double>& from,
                             std::vector<double>& to) {
            for (std::size_t q = 0; q < pieces.size(); q += 3)
                for (Word i = 0; i < pieces[q + 1]; ++i)
                    to.at(pieces[q + 2] + i) = from.at(pieces[q] + i);
        };
        for (int r = 0; r < R; ++r)
            for (Word i = 0; i < source[r].size(); ++i)
                source[r][i] = double(10000 * r + i + 1U);
        std::size_t rounds = 0;
        for (int r = 0; r < R; ++r) {
            std::vector<std::vector<Word>> send(R), receive(R);
            const auto pieces = [](int from, int to) -> std::vector<Word> {
                if ((from + 2 * to) % 5 == 0)
                    return {};
                return {Word(to * 40),
                        Word(1 + (from * 3 + to) % 19),
                        Word(from * 40),
                        Word(to * 40 + 24),
                        7U,
                        Word(from * 40 + 24)};
            };
            for (int e = 0; e < R; ++e) {
                send[e] = pieces(r, e);
                receive[e] = pieces(e, r);
                copy(receive[e], source[e], expected[r]);
            }
            plans[r].plan(r, R, send, receive, cap);
            copy(plans[r].self, source[r], actual[r]);
            rounds = std::max(rounds, plans[r].batches.size());
        }
        for (std::size_t k = 0; k < rounds; ++k) {
            for (int r = 0; r < R; ++r)
                if (k < plans[r].batches.size())
                    copy(plans[r].batches[k].pack, source[r], packed[r]);
            for (int r = 0; r < R; ++r) {
                if (k >= plans[r].batches.size())
                    continue;
                const auto& b = plans[r].batches[k];
                Word peers = 0U;
                for (int e = 0; e < R; ++e)
                    if (b.send_count[e] || b.recv_count[e]) {
                        ++peers;
                        REQUIRE(k < plans[e].batches.size());
                        REQUIRE(b.send_count[e] == plans[e].batches[k].recv_count[r]);
                        REQUIRE(b.recv_count[e] == plans[e].batches[k].send_count[r]);
                        const Word at = ExchangePlan::slot(r, e, R) * cap;
                        for (Word i = 0; i < b.recv_count[e]; ++i)
                            received[r].at(at + i) = packed[e].at(at + i);
                    }
                CHECK(peers <= plan::exchange_peer_slots);
                copy(b.unpack, received[r], actual[r]);
            }
        }
        CHECK(actual == expected);
    }
}

TEST_CASE("streamed block copies preserve scaled transposes and batches", "[dryrun][buffers]") {
    const std::vector<Word> S{0, 37, 89, 160}, D{0, 31, 80, 160};
    for (Word transpose : {0U, 1U}) {
        const Word rows = 5U, cols = 7U, members = 3U;
        const Word source_ld = (transpose ? cols : rows) * members;
        const Word destination_ld = rows * members;
        const std::vector<Word> blocks{3U,   4U,        source_ld,           destination_ld, rows,
                                       cols, transpose, plan::as_word(-2.0), members};
        for (Word cap : {8U, 32U, 256U}) {
            std::vector<double> target(160, 0.0);
            for (int r = 0; r < 3; ++r) {
                const auto cp = copy_plan::plan_copy(blocks, S, D, r, nullptr, cap);
                CHECK(cp.staging <= cap);
                const auto copy = [&](const std::vector<Word>& table,
                                      const std::vector<double>& src) {
                    for (std::size_t q = 0; q < table.size(); q += copy_plan::block_words) {
                        const auto* b = table.data() + q;
                        for (Word m = 0; m < b[8]; ++m)
                            for (Word j = 0; j < b[5]; ++j)
                                for (Word i = 0; i < b[4]; ++i) {
                                    const Word to = b[1] + m * b[4] + i + j * b[3];
                                    const Word from = b[0] + (b[6] ? m * b[5] + j + i * b[2]
                                                                   : m * b[4] + i + j * b[2]);
                                    if (to >= D[r] && to < D[r + 1])
                                        target.at(to) = plan::as_double(b[7]) * src.at(from);
                                }
                    }
                };
                std::vector<double> local(S[r + 1] - S[r]);
                for (Word i = 0; i < local.size(); ++i)
                    local[i] = double(S[r] + i + 1U);
                copy(cp.local, local);
                for (const auto& round : cp.rounds) {
                    CHECK(round.staging <= cap);
                    std::vector<double> stage(round.staging);
                    for (int e = 0; e < 3; ++e) {
                        const auto& list = round.receive[e];
                        for (std::size_t q = 0; q < list.size(); q += 3)
                            for (Word i = 0; i < list[q + 1]; ++i)
                                stage.at(list[q + 2] + i) = double(S[e] + list[q] + i + 1U);
                    }
                    copy(round.remote, stage);
                }
            }
            for (Word m = 0; m < members; ++m)
                for (Word j = 0; j < cols; ++j)
                    for (Word i = 0; i < rows; ++i) {
                        const Word from = 3U + (transpose ? m * cols + j + i * source_ld
                                                          : m * rows + i + j * source_ld);
                        CHECK(target.at(4U + m * rows + i + j * destination_ld) ==
                              -2.0 * double(from + 1U));
                    }
        }
    }
}

TEST_CASE("local block copies need no streaming rounds", "[dryrun][buffers]") {
    const std::vector<Word> cuts{0, 16, 32};
    const std::vector<Word> blocks{0, 4, 2, 2, 2, 3, 0, plan::as_word(1.0), 1};
    const auto cp = copy_plan::plan_copy(blocks, cuts, cuts, 0, nullptr, 4);
    CHECK(cp.rounds.empty());
    CHECK(cp.staging == 0);
    CHECK(cp.local.size() == copy_plan::block_words);
    const auto other = copy_plan::plan_copy(blocks, cuts, cuts, 1, nullptr, 4);
    CHECK(other.local.empty());
    CHECK(other.rounds.empty());
}

TEST_CASE("copy descriptors share a bounded arena and retain every chunk", "[dryrun][buffers]") {
    constexpr Word cap = 8U;
    for (int ranks : {2, 4, 5, 9, 16}) {
        std::vector<Word> cuts;
        for (int r = 0; r <= ranks; ++r)
            cuts.push_back(Word(r) * 128U);
        std::vector<Word> blocks;
        for (int r = 0; r < ranks; ++r)
            for (int e = 0; e < ranks; ++e)
                if (r != e)
                    blocks.insert(blocks.end(),
                                  {Word(r) * 128U + 3U, Word(e) * 128U + 8U + 6U * Word(r), 3U, 3U,
                                   3U, 2U, 0U, plan::as_word(-2.0), 1U});
        for (int r = 0; r < ranks; ++r) {
            const auto cp = copy_plan::plan_copy(blocks, cuts, cuts, r, nullptr, cap);
            const copy_plan::CopyTables tables(cp, r, ranks, cap);
            REQUIRE(tables.chunks.size() == cp.rounds.size());
            REQUIRE(tables.chunks.size() > 1U);
            CHECK(tables.local_words <= tables.device_words);
            Word max_words = tables.local_words, received = 0;
            for (std::size_t i = 0; i < tables.chunks.size(); ++i) {
                const auto& chunk = tables.chunks[i];
                CHECK(chunk.words <= tables.device_words);
                max_words = std::max(max_words, chunk.words);
                const auto& e = chunk.exchange;
                Word at = chunk.begin;
                const auto check = [&](const std::vector<Word>& list) {
                    REQUIRE(at + list.size() <= tables.words.size());
                    CHECK(std::equal(list.begin(), list.end(), tables.words.begin() + at));
                    at += list.size();
                    CHECK(list.size() / 3U <= tables.max_pieces);
                };
                for (const auto& b : e.batches) {
                    check(b.pack);
                    check(b.unpack);
                }
                check(e.self);
                CHECK(at == chunk.begin + chunk.blocks.offset);
                const auto& remote = cp.rounds[i].remote;
                CHECK(chunk.blocks.rows == remote.size() / copy_plan::block_words);
                CHECK(std::equal(remote.begin(), remote.end(), tables.words.begin() + at));
                if (!remote.empty()) {
                    const Word prefix = at + remote.size();
                    CHECK(tables.words[prefix] == 0U);
                    CHECK(tables.words[prefix + chunk.blocks.rows] == chunk.blocks.tiles);
                    CHECK(chunk.blocks.tiles == chunk.blocks.rows);
                }
                received += e.moved;
            }
            CHECK(max_words == tables.device_words);
            CHECK(tables.received_elements == received);
            CHECK(tables.received_pieces * 6U == received);
        }
    }
    const copy_plan::CopyTables empty(copy_plan::CopyPlan{}, 0, 1);
    CHECK(empty.words.empty());
    CHECK(empty.device_words == 0U);
    const std::vector<Word> too_large{0, 0, 1, 1, Word{1} << 36U, 1, 0, plan::as_word(1.0), 1};
    copy_plan::CopyPlan invalid;
    invalid.local = too_large;
    CHECK_THROWS_AS(copy_plan::CopyTables(invalid, 0, 1), std::runtime_error);
}

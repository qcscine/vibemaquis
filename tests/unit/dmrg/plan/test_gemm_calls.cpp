#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/host_gemm.hpp"
#include "dmrg/plan/step_calls.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <limits>
#include <vector>

using namespace vibemaquis::plan;

TEST_CASE("planner prefix owners skip empty groups and exclude the sentinel", "[plan][search]") {
    const std::array<Index, 7> prefix{0, 0, 3, 3, 7, 7, 7};
    CHECK(action_detail::owner(prefix.data(), 0, Index{4}) == 0);
    CHECK(action_detail::owner(static_cast<const Index*>(nullptr), 0, Index{4}) == 0);
    CHECK(action_detail::owner(prefix.data(), 6, Index{-1}) == 0);
    CHECK(action_detail::owner(prefix.data(), 6, 0) == 1);
    CHECK(action_detail::owner(prefix.data(), 6, 2) == 1);
    CHECK(action_detail::owner(prefix.data(), 6, 3) == 3);
    CHECK(action_detail::owner(prefix.data(), 6, 6) == 3);
    // The terminal value is deliberately excluded even when it repeats.
    CHECK(action_detail::owner(prefix.data(), 4, 7) == 3);
    const std::array<Word, 10> strided{2U, 99U, 2U, 99U, 4U, 99U, 7U, 99U, 7U, 99U};
    for (Word value = 0U; value < 10U; ++value) {
        const std::array<Word, 5> contiguous{2U, 2U, 4U, 7U, 7U};
        Index expected = 0;
        for (Index i = 0; i < 4; ++i)
            if (contiguous[static_cast<std::size_t>(i)] <= value)
                expected = i;
        CHECK(action_detail::owner(contiguous.data(), 4, value) == expected);
        CHECK(action_detail::owner(strided.data(), 4, value, 2) == expected);
    }
    CHECK(action_detail::owner(strided.data(), 0, Word{4U}, 2) == 0);
    const std::array<Word, 5> keys{2U, 4U, 4U, 9U, 12U};
    for (const auto [key, expected] : std::array<std::array<Word, 2>, 6>{
             {{0U, 0U}, {2U, 0U}, {4U, 1U}, {5U, 3U}, {12U, 4U}, {13U, 5U}}})
        CHECK(thrust::lower_bound(thrust::seq, keys.data(), keys.data() + keys.size(), key) -
                  keys.data() ==
              static_cast<Index>(expected));
    CHECK(thrust::lower_bound(thrust::seq, keys.data(), keys.data(), Word{4U}) == keys.data());
    HostArena arena;
    CHECK(action_calls(HostExecution{}, ActionShare{}, ActionArenas{}, arena).keys.empty());
}

TEST_CASE("action calls assign rows after duplicate chunk prefixes to the last equal owner",
          "[plan][search]") {
    std::array<Word, 3U * action_detail::gemm_words> rows{};
    for (Index i = 0; i < 3; ++i) {
        Word* row = rows.data() + i * action_detail::gemm_words;
        row[1] = row[2] = row[3] = row[7] = row[11] = row[15] = row[17] = 1U;
    }
    ActionShare share;
    share.gemms[1] = rows.data();
    share.gemm_count[1] = 3;
    share.chunks = 4;
    share.chunk_first[0] = {0, 0, 2, 2, 3};
    share.chunk_first[1] = share.chunk_first[2] = {0, 0, 0, 0, 0};
    double storage = 0.0;
    ActionArenas buffers{};
    buffers.base[0] = &storage;
    HostArena arena;
    const auto calls = action_calls(HostExecution{}, share, buffers, arena);
    REQUIRE(calls.keys.size() == 2U);
    CHECK(calls.keys[0].w[0] == 1U);
    CHECK(calls.keys[1].w[0] == 3U);
    CHECK(calls.count == std::vector<Index>{2, 1});
}

TEST_CASE("GEMM rectangles cover both oversized extents without changing k or leading dimensions",
          "[plan][gemm]") {
    const GemmBlocks blocks{max_gemm_extent + 3U, max_gemm_extent + 7U};
    REQUIRE(blocks.count() == 4U);
    Word area = 0U;
    for (Word q = 0; q < blocks.count(); ++q) {
        const auto b = blocks[q];
        CHECK(b.m <= max_gemm_extent);
        CHECK(b.n <= max_gemm_extent);
        CHECK(b.row + b.m <= blocks.m);
        CHECK(b.column + b.n <= blocks.n);
        area += b.m * b.n;
    }
    CHECK(area == blocks.m * blocks.n);
    CHECK(GemmBlocks{0U, 2U}.count() == 0U);
    CHECK(GemmBlocks{2U, 0U}.count() == 0U);
}

TEST_CASE("GEMM host checks reject narrowing and invalid storage before a vendor launch",
          "[plan][gemm]") {
    const Word too_big = Word(std::numeric_limits<int>::max()) + 1U;
    REQUIRE_NOTHROW(check_gemm("test", false, max_gemm_extent, 2U, 3U, max_gemm_extent, 3U,
                               max_gemm_extent, 2U));
    REQUIRE_THROWS_WITH(
        check_gemm("test caller", false, max_gemm_extent + 1U, 2U, 3U, max_gemm_extent + 1U, 3U,
                   max_gemm_extent + 1U, 2U),
        Catch::Matchers::ContainsSubstring("test caller: invalid GEMM 524281 x 2 x 3"));
    for (int field = 0; field < 7; ++field) {
        std::array<Word, 7> shape{2U, 2U, 2U, 2U, 2U, 2U, 1U};
        shape[std::size_t(field)] = too_big;
        CHECK_THROWS_AS(check_gemm("test", false, shape[0], shape[1], shape[2], shape[3], shape[4],
                                   shape[5], shape[6]),
                        std::logic_error);
    }
    CHECK_THROWS_AS(check_gemm("test", false, 2U, 2U, 2U, 1U, 2U, 2U, 1U), std::logic_error);
    CHECK_THROWS_AS(check_gemm("test", true, 2U, 2U, 3U, 2U, 3U, 2U, 1U), std::logic_error);
    CHECK_THROWS_AS(check_gemm("test", false, 2U, 2U, 2U, 2U, 1U, 2U, 1U), std::logic_error);
    CHECK_THROWS_AS(check_gemm("test", false, 2U, 3U, 2U, 2U, 2U, 2U, 1U, 0U, 0U, 0U, true),
                    std::logic_error);
    CHECK_NOTHROW(check_gemm("test", false, 2U, 3U, 2U, 2U, 3U, 2U, 1U, 0U, 0U, 0U, true));
    CHECK_THROWS_AS(check_gemm("test", false, 2U, 2U, 2U, 2U, 2U, 1U, 1U), std::logic_error);
    for (int field = 0; field < 3; ++field) {
        std::array<Word, 3> strides{};
        strides[std::size_t(field)] = Word(std::numeric_limits<long long>::max()) + 1U;
        CHECK_THROWS_AS(check_gemm("test", false, 2U, 2U, 2U, 2U, 2U, 2U, 1U, strides[0],
                                   strides[1], strides[2]),
                        std::logic_error);
    }
}

TEST_CASE("listed GEMM blocks equal the unsplit host product with padded storage and beta",
          "[plan][gemm]") {
    for (const bool wide : {false, true})
        for (const bool transposed : {false, true})
            for (const bool accumulate : {false, true}) {
                const Word m = wide ? 2U : max_gemm_extent + 3U;
                const Word n = wide ? max_gemm_extent + 3U : 2U;
                const Word k = 3U, lda = (transposed ? k : m) + 2U, ldb = k + 1U, ldc = m + 3U;
                std::vector<double> a(lda * (transposed ? m : k), -99.0), b(ldb * n, -99.0);
                std::vector<double> actual(ldc * n, 7.0), expected = actual;
                for (Word p = 0; p < k; ++p)
                    for (Word i = 0; i < m; ++i)
                        a[transposed ? p + i * lda : i + p * lda] = double(i % 7U + p + 1U);
                for (Word j = 0; j < n; ++j)
                    for (Word p = 0; p < k; ++p)
                        b[p + j * ldb] = double(j % 5U + p + 1U);
                host_gemm(transposed, m, n, k, a.data(), lda, b.data(), ldb, accumulate,
                          expected.data(), ldc);
                Word row[]{Word(transposed),
                           m,
                           n,
                           k,
                           Word(accumulate),
                           0U,
                           0U,
                           lda,
                           0U,
                           1U,
                           0U,
                           ldb,
                           0U,
                           2U,
                           0U,
                           ldc,
                           0U,
                           1U,
                           0U,
                           0U};
                ActionShare share;
                share.gemms[0] = row;
                share.gemm_count[0] = 1;
                for (auto& first : share.chunk_first)
                    first = {0};
                ActionArenas buffers{};
                buffers.base[0] = a.data();
                buffers.base[1] = b.data();
                buffers.base[2] = actual.data();
                HostArena arena;
                const auto calls = action_calls(HostExecution{}, share, buffers, arena);
                REQUIRE(calls.keys.size() == 2U);
                for (std::size_t r = 0; r < calls.keys.size(); ++r) {
                    const auto* s = calls.keys[r].w;
                    CHECK(s[4] <= max_gemm_extent);
                    CHECK(s[5] <= max_gemm_extent);
                    CHECK(s[6] == k);
                    CHECK(s[7] == lda);
                    CHECK(s[8] == ldb);
                    CHECK(s[9] == ldc);
                    const auto at = calls.first[r];
                    host_gemm(transposed, s[4], s[5], s[6], calls.a[at], s[7], calls.b[at], s[8],
                              accumulate, calls.c[at], s[9]);
                }
                CHECK(actual == expected);
            }
}

TEST_CASE("step GEMM stages zero one and two all list bounded rectangles", "[plan][gemm]") {
    for (const bool wide : {false, true}) {
        const Word m = wide ? 2U : max_gemm_extent + 3U;
        const Word n = wide ? max_gemm_extent + 3U : 2U;
        std::array<Word, step_detail::product_words> product{};
        product[3] = m;
        product[4] = 2U;
        product[5] = 1U;
        product[8] = n;
        product[10] = 2U;
        product[12] = 3U;
        StepGemm gemm{0U, 0U, 0U, m, m, n, 1U};
        Word zero = 0U;
        std::vector<double> buffer(std::size_t(m * (n + 3U) + 3U * n + 16U));
        StepShare share;
        share.products = product.data();
        share.products_count = 1;
        share.gemms = &gemm;
        share.gemms_count = 1;
        share.gemm_product = share.gemm_round = &zero;
        share.weights = buffer.data();
        HostArena arena;
        const auto calls =
            step_calls(HostExecution{}, share, buffer.data(), buffer.data(), buffer.data(),
                       buffer.data(), buffer.data(), std::numeric_limits<Word>::max(), arena);
        std::array<bool, 3> seen{};
        for (const auto& key : calls.keys) {
            seen[key.w[2]] = true;
            CHECK(key.w[4] <= max_gemm_extent);
            CHECK(key.w[5] <= max_gemm_extent);
        }
        CHECK(seen == std::array{true, true, true});
    }
}

TEST_CASE("dense strided GEMM blocks retain strides and reproduce the unsplit products",
          "[plan][gemm]") {
    for (const bool wide : {false, true}) {
        const Word m = wide ? 2U : max_gemm_extent + 3U;
        const Word n = wide ? max_gemm_extent + 3U : 2U;
        const Word lda = m + 1U, ldc = m + 2U, stride_a = lda * 2U, stride_c = ldc * n;
        std::vector<double> a(stride_a * 2U, 2.0), b(2U * n, 3.0);
        std::vector<double> actual(stride_c * 2U, 7.0), expected = actual;
        const Word dense[]{0U, 0U, m, 2U, stride_c, 2U, n, 0U, stride_a, 1U, ldc, lda};
        for (Word col = 0; col < 2U; ++col)
            host_gemm(false, m, n, 2U, a.data() + col * stride_a, lda, b.data(), 2U, true,
                      expected.data() + col * stride_c, ldc);
        Word count = 0U;
        list_dense_gemms(dense, [&](const Word* d) {
            ++count;
            CHECK(d[2] <= max_gemm_extent);
            CHECK(d[6] <= max_gemm_extent);
            CHECK(d[4] == stride_c);
            CHECK(d[8] == stride_a);
            for (Word col = 0; col < d[3]; ++col)
                host_gemm(false, d[2], d[6], d[5], a.data() + d[1] + col * d[8], d[11],
                          b.data() + d[7], d[5], true, actual.data() + d[0] + col * d[4], d[10]);
        });
        CHECK(count == 2U);
        CHECK(actual == expected);
    }
}

#include "dmrg/backend/copy_plan.hpp"
#include "dmrg/plan/exchange_plan.hpp"
#include "dmrg/plan/home_routes.hpp"

namespace {
template <class Routes>
void check_route_batches(Routes routes, Word rank, Word ranks,
                         const std::vector<std::vector<Word>>& send,
                         const std::vector<std::vector<Word>>& receive) {
    HostExecution x;
    HostArena scratch;
    constexpr Word cap = 5;
    auto p = count_route_exchange(x, routes, ranks, rank, cap, 1000, scratch);
    read_exchange(x, p);
    vibemaquis::copy_plan::ExchangePlan oracle;
    oracle.plan(int(rank), int(ranks), send, receive, cap);
    REQUIRE(p.host[1] == oracle.batches.size());
    std::vector<std::vector<Word>> pack(oracle.batches.size()), unpack(pack.size());
    std::vector<Word*> ps(pack.size()), us(pack.size());
    for (std::size_t b = 0; b < pack.size(); ++b) {
        pack[b].resize(p.pieces(Word(b), 0) * 3);
        unpack[b].resize(p.pieces(Word(b), 1) * 3);
        ps[b] = pack[b].data();
        us[b] = unpack[b].data();
    }
    std::vector<Word> own(p.host[2 + p.limit * 4 * ranks] * 3);
    emit_route_exchange(x, p, ps, us, own.data(), scratch);
    CHECK(own == oracle.self);
    for (std::size_t b = 0; b < pack.size(); ++b) {
        CHECK(pack[b] == oracle.batches[b].pack);
        CHECK(unpack[b] == oracle.batches[b].unpack);
    }
}
} // namespace
TEST_CASE("route predecessors retain sentinels and repeated slab starts", "[plan][search]") {
    const Word prefix[]{0, 0, 2, 2, 5};
    CHECK(route_row(prefix, 4, 0) == 1);
    CHECK(route_row(prefix, 4, 2) == 3);
    CHECK(route_row(prefix, 4, 5) == 4);
    CHECK(route_row(prefix, 0, 0) == 0);
    std::vector<Word> slabs(18);
    slabs[17] = 4;
    const Word order[]{0, 1, 2};
    const HomeDeviceView homes{.slabs = slabs.data(), .slab_count = 3, .first = order};
    CHECK(homes.slab_at(0) == 1);
    CHECK(homes.slab_at(4) == 2);
}

TEST_CASE("parallel route scans preserve bounded exchange descriptors", "[plan][routes]") {
    HostExecution x;
    for (const Word R : {4U, 8U})
        for (Word d = 0; d < R; ++d) {
            std::vector<std::vector<Word>> send(R), recv(R);
            send[1] = {3, 13, 8, 20, 2, 31};
            recv[0] = {9, 17, 4};
            recv[d] = {2, 3, 50, 8, 0, 60};
            HostArena arena;
            auto l = exchange_lists(x, send, recv, arena);
            check_route_batches(ExchangeListRoutes{l}, d, R, send, recv);
        }
    const Word R = 4;
    OperandHomes homes;
    homes.slabs = {0, 0, 2, 3, 4, 0, 0, 0, 1, 5, 3, 24};
    homes.block_first = {0, 4, 7};
    homes.first = {0, 1};
    homes.run_end = {2, 2, 3, 4, 1, 2, 3};
    homes.blocks = {{0, 0, 4, true}, {0, 2, 4, true},  {2, 0, 2, false}, {3, 0, 2, true},
                    {1, 0, 1, true}, {2, 6, 1, false}, {3, 6, 1, true}};
    const std::vector<Word> cuts{0, 5, 19, 30, 39};
    const std::vector<Word> blocks{0,  0,  8, 8, 2, 3, 0, as_word(1.), 4,
                                   24, 24, 3, 3, 1, 5, 0, as_word(1.), 3};
    for (Word d = 0; d < R; ++d) {
        HostArena a;
        const auto h = place_homes(x, homes, a);
        auto oracle = vibemaquis::copy_plan::plan_copy(blocks, cuts, cuts, int(d), &homes);
        check_route_batches(
            TrimHomeRoutes{h, route_table(x, blocks, a), 2, route_table(x, cuts, a), d, R}, d, R,
            oracle.send, oracle.receive);
        std::vector<std::vector<std::vector<Word>>> needs(R, std::vector<std::vector<Word>>(R));
        for (Word e = 0; e < R; ++e)
            vibemaquis::copy_plan::unread_needs(homes, cuts, e, needs[e]);
        std::vector<std::vector<Word>> send(R);
        for (Word e = 0; e < R; ++e)
            send[e] = needs[e][d];
        check_route_batches(UnreadHomeRoutes{h, route_table(x, cuts, a), 7, d, R}, d, R, send,
                            needs[d]);
        const std::vector<Word> ranges_first{0, 0, 1, 0, 0, 1, 2, 0};
        const std::vector<Word> ranges_count{4, 3, 2, 0, 1, 2, 1, 3};
        std::vector<std::vector<std::vector<Word>>> source(R, std::vector<std::vector<Word>>(R));
        for (Word e = 0; e < R; ++e) {
            Word base = 0;
            for (Word q = 0; q < 2; ++q) {
                const auto* sl = homes.slabs.data() + q * 6;
                const Word n = ranges_count[e * 2 + q], f = ranges_first[e * 2 + q];
                for (Word c = 0; c < sl[3]; ++c)
                    vibemaquis::copy_plan::split_source(cuts, homes,
                                                        sl[5] + sl[2] * (f + sl[4] * c), sl[2] * n,
                                                        base + sl[2] * n * c, source[e]);
                base += sl[2] * n * sl[3];
            }
        }
        for (Word e = 0; e < R; ++e)
            send[e] = source[e][d];
        check_route_batches(SourceHomeRoutes{h, route_table(x, homes.slabs, a),
                                             route_table(x, ranges_first, a),
                                             route_table(x, ranges_count, a), 2, nullptr, d, R},
                            d, R, send, source[d]);
        const std::vector<Word> whole{0,  0,  8, 8, 8, 3, 0, as_word(1.), 1,
                                      24, 24, 3, 3, 3, 5, 0, as_word(1.), 1};
        auto canonical = vibemaquis::copy_plan::plan_copy(whole, cuts, cuts, int(d), &homes);
        check_route_batches(
            TrimHomeRoutes{h, route_table(x, whole, a), 2, route_table(x, cuts, a), d, R}, d, R,
            canonical.send, canonical.receive);
        auto bad = whole;
        bad[6] = 1;
        auto invalid = count_route_exchange(
            x, TrimHomeRoutes{h, route_table(x, bad, a), 2, route_table(x, cuts, a), d, R}, R, d, 5,
            1000, a);
        CHECK_THROWS_AS(read_exchange(x, invalid), std::logic_error);
    }
}

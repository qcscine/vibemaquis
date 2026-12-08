#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/gpu_home_mix_deep.hpp"
#include "dmrg/plan/gpu_home_mix_exchange.hpp"
#include "dmrg/plan/gpu_home_route_index.hpp"
#include "dmrg/plan/host_gemm.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_host.hpp"
#include "dmrg/plan/step_linear_geometry.hpp"
#include "dmrg/plan/step_reuse_calls.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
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

TEST_CASE("action calls assign rows after duplicate chunk prefixes to the last equal home",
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

TEST_CASE("generic calls preserve adjoint flags and scale through grouping and blocking",
          "[plan][gemm][gpu-homes]") {
    SECTION("transpose-B uses the stored row offset at a column block boundary") {
        const Word n = max_gemm_extent + 3;
        const double left = 2.0;
        std::vector<double> right(n), result(n, 7.0);
        for (Word j = 0; j < n; ++j)
            right[j] = double(j % 7);
        const CallKey key{{0, 1, 0, 1, 1, n, 1, 1, n, 1, 1, as_word(3.0)}};
        const double *a[]{&left}, *b[]{right.data()};
        double* c[]{result.data()};
        Calls calls;
        HostArena arena;
        list_calls(HostExecution{}, &key, a, b, c, 1, calls, arena, true);
        REQUIRE(calls.keys.size() == 2);
        CHECK(calls.b[calls.first[1]] == right.data() + max_gemm_extent);
        for (std::size_t r = 0; r < calls.keys.size(); ++r) {
            const auto* k = calls.keys[r].w;
            CHECK(k[10] == 1);
            CHECK(as_double(k[11]) == 3.0);
            const auto i = calls.first[r];
            host_gemm(k[2] != 0, k[4], k[5], k[6], calls.a[i], k[7], calls.b[i], k[8], k[3] != 0,
                      calls.c[i], k[9], as_double(k[11]), k[10] != 0);
        }
        double maximum_error = 0;
        for (Word j = 0; j < n; ++j)
            maximum_error = std::max(maximum_error, std::abs(result[j] - 7.0 - 6.0 * right[j]));
        CHECK(maximum_error == 0);
    }
    SECTION("transpose and scale remain distinct launch groups") {
        const std::array<CallKey, 3> keys{{{{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 0, as_word(1.0)}},
                                           {{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 1, as_word(1.0)}},
                                           {{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 1, as_word(2.0)}}}};
        std::array<double, 4> values{};
        std::array<double, 12> output{};
        const double* a[]{values.data(), values.data(), values.data()};
        const double* b[]{values.data(), values.data(), values.data()};
        double* c[]{output.data(), output.data() + 4, output.data() + 8};
        Calls calls;
        HostArena arena;
        list_calls(HostExecution{}, keys.data(), a, b, c, 3, calls, arena, true);
        REQUIRE(calls.keys.size() == 3);
        CHECK(calls.count == std::vector<Index>{1, 1, 1});
    }
}

TEST_CASE("switch phase binds the coefficient source class among equal spin ranks",
          "[plan][gpu-homes][step]") {
    using namespace vibemaquis;
    const ReducedCharge zero{0, 0, {}}, two{2, 0, {}};
    const OperatorIdentity identity{OperatorFamily::normal_scalar},
        pair{OperatorFamily::creation_pair, 18, 22},
        complement{OperatorFamily::pair_complement, 2, 3};
    const BatchedLayout source({{{0, 0, {}}, {identity}, {{zero, zero, 2, 2}}},
                                {{0, 2, {}}, {pair}, {{zero, two, 2, 2}}}});
    const BatchedLayout destination({{{0, 2, {}}, {complement}, {{zero, two, 2, 2}}}});
    for (const Word devices : {1U, 128U}) {
        HostArena arena;
        const auto input_shape = copy_gpu_home_shape(HostExecution{}, source, arena);
        const auto output_shape = copy_gpu_home_shape(HostExecution{}, destination, arena);
        const auto input_homeship = gpu_home_layout(source, source, false, 54, devices);
        const auto output_homeship = gpu_home_layout(destination, destination, false, 54, devices);
        const auto input = copy_gpu_home_layout(HostExecution{}, input_homeship, arena);
        const auto output = copy_gpu_home_layout(HostExecution{}, output_homeship, arena);
        const auto found = source.find(pair).value();
        const auto& block = source.classes()[found.first].blocks[0];
        const auto view = input_homeship.member(block.slab, block.run + found.second);
        std::vector<double> values(input_homeship.elements[view.owner]);
        const std::array<double, 4> data{2, 3, 5, 7};
        for (Word col = 0; col < 2; ++col)
            for (Word row = 0; row < 2; ++row)
                values[view.offset + row + col * view.leading_dimension] = data[row + 2 * col];
        const Word bare[]{Word(pair.family), pair.first, pair.second, 0, 0, 0};
        const Word finals[]{Word(complement.family), complement.first, complement.second, 0, 0};
        const Word coefficients[]{0, 0, as_word(2.)};
        StepPlan metadata;
        metadata.crossover_bare = {bare, 1, 6};
        metadata.final_identities = {finals, 1, 5};
        metadata.crossover_terms = {coefficients, 1, 3};
        std::array<double, 4> actual{};
        for (Word rank = 0; rank < devices; ++rank) {
            HostArena scratch, retained;
            StepCompleteOutputs outputs;
            const auto program =
                step_linear_geometry(HostExecution{}, metadata, input_shape, output_shape, input,
                                     output, true, 54, rank, 128, outputs, scratch);
            CHECK(program.column_count == Word(rank == view.owner));
            REQUIRE(outputs.count == 1);
            CHECK(outputs.rows[0].active.count(outputs.active) == 1);
            CHECK(outputs.rows[0].active.contains(outputs.active, view.owner));
            const auto members = step_linear_coefficients(HostExecution{}, program, rank, retained);
            CHECK(members.term_count == Word(rank == view.owner));
            const auto tiles = step_consumer_tiles(HostExecution{}, program, 128, outputs, scratch);
            const auto reductions =
                step_reuse_reductions(HostExecution{}, tiles, devices, scratch, retained);
            const auto reuse = step_reuse_tables(HostExecution{}, program, tiles, reductions, rank,
                                                 scratch, retained);
            CHECK((reuse.work_count != 0) == (rank == view.owner));
            if (!program.column_count)
                continue;
            CHECK(program.linear.source_class[0] == found.first);
            struct Sum {
                const std::vector<double>& values;
                std::array<double, 4>& out;
                void operator()(const MemberView& v, double coefficient, GpuHomeBlockLocation) {
                    for (Word c = 0; c < 2; ++c)
                        for (Word r = 0; r < 2; ++r)
                            out[r + 2 * c] += coefficient * v.scale *
                                              values[v.offset + r + c * v.leading_dimension];
                }
            } sum{values, actual};
            step_reuse_detail::visit_column(program, 0, sum);
        }
        CHECK(actual == std::array<double, 4>{4, 6, 10, 14});
    }
}

TEST_CASE("home matrix dimensions determine the minimum batch working set",
          "[plan][gpu-homes][step]") {
    StepGeometryGroup group;
    group.rows = group.input_rows = 2;
    group.cols = group.input_cols = 3;
    group.operation = 1;
    StepGeometryColumn column;
    column.target = {0, 0, 2, 3, 2, false, 1, true, {}};
    StepGeometry geometry;
    geometry.source.devices = 1;
    geometry.groups = &group;
    geometry.columns = &column;
    geometry.group_count = geometry.column_count = 1;
    HostArena arena;
    const auto output = step_complete_outputs(HostExecution{}, geometry, 4, arena);
    REQUIRE(output.count == 1);
    REQUIRE(output.round_count == 1);
    CHECK(output.rounds[0].elements == 6);
    CHECK(step_reuse_detail::target_capacity(group, 4) == 1);
    group.input_rows = group.input_cols = 1764;
    group.rows = group.cols = 911;
    CHECK(step_reuse_detail::target_capacity(group, 4) == 1);
    GpuHomeStepSingleRead a{0, 1, 0, 0, 0, 6}, b{0, 1, 0, 1, 6, 6};
    CHECK_FALSE(gpu_home_step_detail::same_batch(a, b, 4));
    group.rows = 1;
    CHECK_THROWS_WITH(step_complete_outputs(HostExecution{}, geometry, 4, arena),
                      Catch::Matchers::ContainsSubstring("rows=2 cols=3 cap_elements=4"));
}

TEST_CASE("direct canonical boundary transforms share one stack across different operands",
          "[plan][gpu-homes][step]") {
    const HostExecution x;
    GpuHomeBlockView block;
    block.rows = block.cols = block.members = 2;
    block.member_stride = 2;
    block.column_stride = 4;
    std::array<StepGeometryGroup, 2> groups;
    groups[0].count = 1;
    groups[0].input_rows = groups[0].input_cols = 2;
    groups[0].rows = groups[0].cols = groups[0].pack_ld = 2;
    groups[0].direct_block = 0;
    groups[1] = groups[0];
    groups[1].first = 1;
    groups[1].operand = 4;
    std::array<StepGeometryColumn, 2> columns;
    for (Word i = 0; i < 2; ++i) {
        columns[i].group = i;
        columns[i].source_ordinal = i;
        columns[i].target = {0, i * 2, 2, 2, 4, false, 1, true, {}};
        columns[i].target_index = i;
    }
    StepGeometry geometry;
    geometry.groups = groups.data();
    geometry.group_count = 2;
    geometry.columns = columns.data();
    geometry.column_count = 2;
    geometry.source.blocks = &block;
    geometry.source.devices = 1;
    std::array<StepConsumerTile, 2> tiles{
        {{0, 0, 1, StepConsumerTile::direct}, {1, 1, 1, StepConsumerTile::direct}}};
    const Word empty[]{0, 0, 0};
    StepConsumerTiles units{tiles.data(), empty, nullptr, 2, 0, {}};
    HostArena scratch, retained;
    const auto reuse = step_reuse_tables(x, geometry, units, {}, 0, scratch, retained);
    CHECK(reuse.leaders[0] == reuse.leaders[1]);
    std::vector<double> source{1, 2, 3, 4, 5, 6, 7, 8}, dest(8), stack(8);
    const double packs[]{1, 0, 0, 1}, operands[]{1, 0, 0, 1, 2, 0, 0, 2};
    StepEmitBindings binding;
    binding.base[StepOperandRef::source][0] = source.data();
    binding.base[StepOperandRef::destination][0] = dest.data();
    binding.base[StepOperandRef::packs][0] = const_cast<double*>(packs);
    binding.base[StepOperandRef::operands][0] = const_cast<double*>(operands);
    binding.base[StepOperandRef::t][0] = stack.data();
    const auto calls = step_direct_calls(
        x, units.count, StepReuseEmitter{geometry, units, reuse, binding}, scratch, retained);
    std::array<Word, 2> items{};
    for (std::size_t r = 0; r < calls.calls.keys.size(); ++r) {
        const auto* k = calls.calls.keys[r].w;
        const auto v = calls.variants[k[2]];
        items.at(v.stage) += Word(calls.calls.count[r]);
        for (Index i = calls.calls.first[r]; i < calls.calls.first[r] + calls.calls.count[r]; ++i)
            host_gemm(v.transpose_a, k[4], k[5], k[6], calls.calls.a[i], k[7], calls.calls.b[i],
                      k[8], as_double(v.beta) != 0, calls.calls.c[i], k[9], as_double(v.alpha),
                      v.transpose_b);
    }
    CHECK(items[0] == 1);
    CHECK(items[1] == 2);
    CHECK(dest == std::vector<double>{1, 2, 6, 8, 5, 6, 14, 16});
    groups[1].alpha = 2;
    HostArena other_scratch, other_retained;
    const auto distinct =
        step_reuse_tables(x, geometry, units, {}, 0, other_scratch, other_retained);
    CHECK(distinct.leaders[0] != distinct.leaders[1]);
}

TEST_CASE("deep canonical formation sums all physical sources once through release calls",
          "[plan][gpu-homes][mix]") {
    std::vector<double> left(160), right(32), weights;
    for (std::size_t i = 0; i < left.size(); ++i)
        left[i] = (double(i % 19) - 9) / 8;
    for (std::size_t i = 0; i < right.size(); ++i)
        right[i] = (double(i % 11) - 5) / 4;
    const std::array<GpuHomeMixShape, 4> shapes{{{0, 2, 3}, {6, 2, 3}, {12, 2, 3}, {18, 2, 2}}};
    std::array<GpuHomeMixColumnView, 4> columns{};
    for (Word i = 0; i < columns.size(); ++i) {
        columns[i].block = i == 3 ? 1 : 0;
        columns[i].rows = shapes[i].rows;
        columns[i].cols = shapes[i].cols;
    }
    std::vector<GpuHomeMixWork> work;
    const auto add = [&](Word col, Word side, Word from, Word rows, Word cols, Word members,
                         bool transposed, bool pairs) {
        GpuHomeMixWork w{side,
                         rows,
                         cols,
                         members,
                         from,
                         pairs ? rows * members : rows,
                         shapes[col].offset,
                         0,
                         transposed,
                         pairs,
                         Word(weights.size()),
                         col};
        for (Word m = 0; m < members; ++m)
            weights.push_back((m == 1 && col == 1) ? 0 : double(m + col + 1) / 8);
        work.push_back(w);
    };
    for (Word c = 0; c < 3; ++c)
        add(c, 0, 0, 2, 3, 3, false, true);
    add(0, 0, 64, 3, 2, 2, true, true);
    add(2, 0, 64, 3, 2, 2, true, true);
    add(1, 0, 96, 2, 3, 2, false, false);
    add(0, 0, 0, 2, 3, 1, false, true);
    add(3, 1, 0, 2, 2, 1, false, true);
    // A physical block's column stride does not shrink when one member is selected.
    work[6].column_stride = 6;
    double* storage[]{left.data(), right.data()};
    std::vector<double> expected(22);
    for (const auto& w : work)
        for (Word c = 0; c < w.cols; ++c)
            for (Word r = 0; r < w.rows; ++r) {
                const auto shape = shapes[w.column];
                const Word target = w.to + (w.transposed ? c + r * shape.rows : r + c * shape.rows);
                for (Word m = 0; m < w.members; ++m)
                    expected[target] += weights[w.weight + m] *
                                        storage[w.side][w.from + r + c * w.column_stride +
                                                        m * (w.pairs ? w.rows : w.rows * w.cols)];
            }
    for (Word ranks : {Word{1}, Word{2}, Word{4}, Word{5}}) {
        std::vector<Word> home_sizes(ranks);
        for (Word begin : {Word{0}, Word{3}}) {
            const Word end = begin ? 4 : 3;
            for (Word rank = 0; rank < ranks; ++rank) {
                Word count = 0, member = 0;
                for (Word j = begin; j < end; ++j)
                    count += j % ranks == rank;
                for (Word j = begin; j < end; ++j)
                    if (j % ranks == rank) {
                        auto& c = columns[j];
                        c.reader = rank;
                        c.offset = home_sizes[rank] + member++ * c.rows;
                        c.leading_dimension = c.rows * count;
                    }
                home_sizes[rank] += columns[begin].rows * columns[begin].cols * count;
            }
        }
        for (bool empty : {false, true})
            for (Word capacity : {Word{12}, Word{13}, Word{32}, Word{256}}) {
                INFO("ranks=" << ranks << " empty=" << empty << " capacity=" << capacity);
                const HostExecution x;
                HostArena geometry;
                const GpuHomeMixBatchView whole{4,
                                                22,
                                                4,
                                                Word(work.size()),
                                                Word(weights.size()),
                                                shapes.data(),
                                                work.data(),
                                                weights.data()};
                const auto frames = gpu_home_mix_frames(x, whole, capacity, geometry);
                GpuHomeMixPlanView mixes;
                mixes.columns = columns.data();
                mixes.column_count = 4;
                mixes.devices = ranks;
                std::vector<GpuHomeTransfer> transfers;
                for (auto& c : columns) {
                    c.transfer_begin = transfers.size();
                    c.transfer_count = ranks - 1;
                    for (Word from = 0; from < ranks; ++from)
                        if (from != c.reader)
                            transfers.push_back({from, c.reader, 0, c.rows * c.cols});
                }
                mixes.transfers = transfers.data();
                mixes.transfer_count = transfers.size();
                struct Local {
                    HostArena retained;
                    std::vector<GpuHomeMixWork> work;
                    std::vector<double> weights, packed, send, receive, home;
                    GpuHomeDeepMixCalls deep;
                };
                std::vector<std::unique_ptr<Local>> local(ranks);
                std::vector<Word> active(ranks * 4);
                for (Word rank = 0; rank < ranks; ++rank) {
                    local[rank] = std::make_unique<Local>();
                    auto& l = *local[rank];
                    l.packed.resize(capacity);
                    l.send.resize(capacity, std::numeric_limits<double>::quiet_NaN());
                    l.receive.resize(capacity);
                    l.home.resize(home_sizes[rank], std::numeric_limits<double>::quiet_NaN());
                    for (Word i = 0; i < work.size() && !empty; ++i)
                        if (i % ranks == rank) {
                            auto w = work[i];
                            const Word first = w.weight;
                            w.weight = l.weights.size();
                            for (Word j = 0; j < w.members; ++j)
                                l.weights.push_back(weights[first + j]);
                            l.work.push_back(w);
                            active[rank * 4 + w.column] = 1;
                        }
                }
                HostArena sparse_scratch;
                const auto sparse =
                    gpu_home_sparse_mix(x, mixes, frames, active.data(), sparse_scratch, geometry);
                for (Word i = 0; i < sparse.count; ++i) {
                    const auto run = sparse.runs[i];
                    const auto c = columns[run.column];
                    bool concurrent = false;
                    for (Word j = 0; j < 4; ++j)
                        if (columns[j].block == c.block && columns[j].reader == c.reader &&
                            columns[j].offset >= c.offset &&
                            columns[j].offset < c.offset + c.rows * run.columns) {
                            Word writers = 0;
                            for (Word rank = 0; rank < ranks; ++rank)
                                writers += rank != c.reader && active[rank * 4 + j] != 0;
                            concurrent = concurrent || writers > 1;
                        }
                    CHECK(bool(run.concurrent) == concurrent);
                }
                Word sent = 0;
                for (Word i = 0; i < sparse.packets.size(); ++i) {
                    if (i / ranks % ranks == i % ranks)
                        CHECK(sparse.packets[i] == 0);
                    sent += sparse.packets[i];
                }
                Word expected_sent = 0;
                for (Word rank = 0; rank < ranks; ++rank)
                    for (Word j = 0; j < 4; ++j)
                        if (rank != columns[j].reader && active[rank * 4 + j])
                            expected_sent += columns[j].rows * columns[j].cols;
                CHECK(sent == expected_sent);
                if (expected_sent) {
                    auto invalid_columns = columns;
                    for (auto& c : invalid_columns)
                        c.transfer_count = 0;
                    auto invalid = mixes;
                    invalid.columns = invalid_columns.data();
                    HostArena invalid_scratch, invalid_retained;
                    CHECK_THROWS_WITH(gpu_home_sparse_mix(x, invalid, frames, active.data(),
                                                          invalid_scratch, invalid_retained),
                                      "sparse pre-sum payload exceeds sparse reduction traffic");
                }
                for (Word rank = 0; rank < ranks; ++rank) {
                    auto& l = *local[rank];
                    const GpuHomeMixBatchView batch{4,
                                                    22,
                                                    4,
                                                    Word(l.work.size()),
                                                    Word(l.weights.size()),
                                                    shapes.data(),
                                                    l.work.data(),
                                                    l.weights.data()};
                    HostArena scratch;
                    l.deep = gpu_home_deep_mix_calls(x, batch, mixes, frames, sparse, rank,
                                                     l.packed.data(), l.send.data(), l.home.data(),
                                                     capacity, scratch, l.retained);
                }
                const auto apply = [&](Local& l, Word chunk, Word phase) {
                    const auto& calls = l.deep.calls;
                    for (std::size_t cl = 0; cl < calls.keys.size(); ++cl) {
                        const auto* k = calls.keys[cl].w;
                        if (k[0] != chunk || k[1] != phase)
                            continue;
                        for (Index at = calls.first[cl]; at < calls.first[cl] + calls.count[cl];
                             ++at) {
                            const auto target = reinterpret_cast<std::uintptr_t>(calls.c[at]);
                            const auto last = target + (k[4] + (k[5] - 1) * k[9]) * sizeof(double);
                            const auto home = reinterpret_cast<std::uintptr_t>(l.home.data());
                            const auto send = reinterpret_cast<std::uintptr_t>(l.send.data());
                            REQUIRE(((target >= home && last <= home + l.home.size() * 8) ||
                                     (target >= send && last <= send + l.send.size() * 8)));
                            host_gemm(false, k[4], k[5], k[6], calls.a[at], k[7], calls.b[at], k[8],
                                      k[3] != 0, calls.c[at], k[9]);
                        }
                    }
                };
                for (Word rank = 0; rank < ranks; ++rank) {
                    Word bytes = 0;
                    for (Word j = 0; j < 4; ++j)
                        if (columns[j].reader == rank && !active[rank * 4 + j]) {
                            const auto c = columns[j];
                            for (Word i = 0; i < c.rows * c.cols; ++i)
                                local[rank]->home[gpu_home_sparse_target(c, c.rows, i)] = 0;
                            bytes += c.rows * c.cols;
                        }
                    CHECK(bytes == sparse.zeros[rank]);
                    CHECK(bytes ==
                          sparse.zero_prefix[(rank + 1) * 4] - sparse.zero_prefix[rank * 4]);
                }
                for (Word f = 0; f < frames.count; ++f) {
                    for (auto& entry : local) {
                        auto& l = *entry;
                        for (Word pass = 0; pass < l.deep.host_passes.size(); ++pass) {
                            const auto batch = l.deep.host_passes[pass];
                            if (batch.frame != f)
                                continue;
                            REQUIRE(batch.elements <= capacity);
                            for (Word j = batch.first; j < batch.end; ++j) {
                                const auto p = l.deep.packs[j];
                                const auto g = l.deep.groups[p.group];
                                for (Word k = 0; k < g.depth; ++k)
                                    for (Word row = 0; row < p.rows; ++row)
                                        l.packed[p.offset + k * p.rows + row] =
                                            l.deep.sources[g.source + k].value(storage,
                                                                               p.first + row);
                            }
                            apply(l, pass, 2 * f);
                        }
                    }
                    for (Word step = 0; step < ranks; ++step) {
                        const Word from = f % 2 ? step : ranks - 1 - step;
                        Word offset = 0;
                        for (Word to = 0; to < ranks; ++to) {
                            const Word n = sparse.packets[(f * ranks + from) * ranks + to];
                            REQUIRE(offset + n <= capacity);
                            for (Word j = 0; j < n; ++j)
                                REQUIRE(std::isfinite(local[from]->send[offset + j]));
                            std::copy_n(local[from]->send.data() + offset, n,
                                        local[to]->receive.data());
                            const Word packet = (f * ranks + from) * ranks + to;
                            for (Word i = 0; i < n; ++i) {
                                const auto r = sparse.runs[gpu_home_sparse_run(
                                    sparse.runs, sparse.order, sparse.first[packet],
                                    sparse.first[packet + 1], i)];
                                REQUIRE(r.source == from);
                                const auto c = columns[r.column];
                                REQUIRE(c.reader == to);
                                const Word target =
                                    gpu_home_sparse_target(c, c.rows * r.columns, i - r.offset);
                                REQUIRE(std::isfinite(local[to]->home[target]));
                                local[to]->home[target] += local[to]->receive[i];
                            }
                            offset += n;
                        }
                    }
                }
                for (Word j = 0; j < 4; ++j) {
                    const auto c = columns[j];
                    for (Word col = 0; col < c.cols; ++col)
                        for (Word row = 0; row < c.rows; ++row)
                            REQUIRE(
                                std::abs(
                                    local[c.reader]
                                        ->home[c.offset + row + col * c.leading_dimension] -
                                    (empty ? 0 : expected[shapes[j].offset + row + col * c.rows])) <
                                1e-13);
                }
            }
    }
}

TEST_CASE("mixed exchanges batch sources within two slots and reduce nodes before forwarding",
          "[plan][gpu-homes][mixes]") {
    const std::array<Word, 4> nodes{0, 0, 1, 1};
    std::vector<GpuHomeMixColumnView> columns(4);
    std::vector<GpuHomeMixShape> shapes(4);
    std::vector<GpuHomeTransfer> transfers;
    for (Word c = 0; c < 4; ++c) {
        columns[c] = {0, c, 3, 2 * c, 2, 2, 8, 0, 0, Word(transfers.size()), 3};
        shapes[c] = {4 * c, 2, 2};
        const Word aggregate = c % 2;
        transfers.push_back({1 - aggregate, aggregate, 0, 4, 0, 1});
        transfers.push_back({2, 3, 0, 4, 0, 1});
        transfers.push_back({aggregate, 3, 0, 4, 1, 1});
    }
    const std::array<GpuHomeMixFrame, 2> frames{{{0, 2, 8, 0}, {2, 4, 8, 8}}};
    const auto exchange = gpu_home_mix_exchange(columns, shapes, frames, transfers, nodes,
                                                std::vector<Word>(16, 1), 8);
    std::vector<std::vector<double>> home(4, std::vector<double>(16, 0));
    for (Word f = 0; f < frames.size(); ++f) {
        std::vector<std::vector<double>> partial(4, std::vector<double>(8));
        for (Word rank = 0; rank < 4; ++rank)
            for (Word c = frames[f].begin; c < frames[f].end; ++c) {
                const auto dense = exchange.columns[c];
                for (Word col = 0; col < 2; ++col)
                    for (Word row = 0; row < 2; ++row)
                        partial[rank][dense.offset + row + col * dense.leading_dimension] =
                            double(100 * rank + 10 * c + row + 2 * col);
            }
        Word previous_level = 0;
        for (const auto batch : exchange.frames[f].batches) {
            std::vector<std::array<Word, 2>> used(4);
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = exchange.packets[p];
                CHECK(packet.level >= previous_level);
                previous_level = packet.level;
                CHECK(packet.receive + packet.elements <= 8);
                CHECK(packet.receive >= used[packet.target][packet.receive_slot]);
                used[packet.target][packet.receive_slot] = packet.receive + packet.elements;
                for (Word r = exchange.first[p]; r < exchange.first[p + 1]; ++r) {
                    const auto run = exchange.runs[r];
                    const auto column = exchange.columns[run.column];
                    for (Word col = 0; col < column.cols; ++col)
                        for (Word row = 0; row < column.rows * run.columns; ++row) {
                            const Word at = column.offset + row + col * column.leading_dimension;
                            partial[packet.target][at] += partial[packet.source][at];
                        }
                }
            }
        }
        for (const auto copy : exchange.frames[f].outputs[3])
            for (Word col = 0; col < copy.cols; ++col)
                for (Word row = 0; row < copy.rows; ++row)
                    home[3][copy.to + row + col * copy.to_stride] =
                        partial[3][copy.from + row + col * copy.from_stride];
    }
    for (Word c = 0; c < 4; ++c)
        for (Word col = 0; col < 2; ++col)
            for (Word row = 0; row < 2; ++row)
                CHECK(home[3][2 * c + row + col * 8] == double(600 + 4 * (10 * c + row + 2 * col)));
    const auto empty = gpu_home_mix_exchange(columns, shapes, frames, transfers, nodes,
                                             std::vector<Word>(16, 0), 8);
    CHECK(empty.packets.empty());
    auto narrow = columns;
    auto narrow_shapes = shapes;
    for (Word c = 0; c < narrow.size(); ++c) {
        narrow[c].block = c;
        narrow[c].offset = 2 * c;
        narrow[c].cols = 1;
        narrow[c].leading_dimension = 2;
        narrow[c].transfer_begin = narrow[c].transfer_count = 0;
        narrow_shapes[c] = {2 * c, 2, 1};
    }
    const std::array<GpuHomeMixFrame, 1> narrow_frame{{{0, 4, 8, 0}}};
    const auto narrow_plan = gpu_home_mix_exchange(narrow, narrow_shapes, narrow_frame, {}, nodes,
                                                   std::vector<Word>(16, 1), 8);
    CHECK(narrow_plan.frames[0].outputs[3].size() == 4);
    for (const auto copy : narrow_plan.frames[0].outputs[3])
        CHECK(copy.rows <= std::min(copy.from_stride, copy.to_stride));
    auto invalid = transfers;
    invalid[0].level = 1;
    CHECK_THROWS_AS(
        gpu_home_mix_exchange(columns, shapes, frames, invalid, nodes, std::vector<Word>(16, 1), 8),
        std::invalid_argument);
    // A reader gets four full-frame sources: two bounded groups, not one group per source.
    std::array<GpuHomeMixColumnView, 1> dense{{{0, 0, 4, 0, 2, 2, 2, 0, 0, 0, 4}}};
    const std::array<GpuHomeMixShape, 1> shape{{{0, 2, 2}}};
    const std::array<GpuHomeMixFrame, 1> frame{{{0, 1, 4, 0}}};
    const std::array<Word, 5> separate{0, 1, 2, 3, 4};
    std::vector<GpuHomeTransfer> traffic;
    for (Word rank = 0; rank < 4; ++rank)
        traffic.push_back({rank, 4, 0, 4, 1, 1});
    const auto bounded =
        gpu_home_mix_exchange(dense, shape, frame, traffic, separate, std::vector<Word>(5, 1), 4);
    REQUIRE(bounded.frames[0].batches.size() == 2);
    CHECK(bounded.frames[0].batches[0].end - bounded.frames[0].batches[0].first == 2);
}

TEST_CASE("home route packet bases are reusable row prefixes", "[plan][gpu-homes][routes]") {
    for (const Word ranks : {Word{1}, Word{3}, Word{128}}) {
        const Word kinds = 2, count = kinds * ranks * ranks;
        std::vector<Word> totals(count), send(count), receive(count);
        for (Word i = 0; i < count; ++i)
            totals[i] = i % 7;
        Word error = 0;
        gpu_home_route_offsets(HostExecution{}, totals.data(), kinds, ranks, send.data(),
                               receive.data(), &error);
        CHECK(error == 0);
        for (Word kind = 0; kind < kinds; ++kind)
            for (Word from = 0; from < ranks; ++from)
                for (Word to = 0; to < ranks; ++to) {
                    Word sent = 0, received = 0;
                    for (Word peer = 0; peer < to; ++peer)
                        sent += totals[(kind * ranks + from) * ranks + peer];
                    for (Word peer = 0; peer < from; ++peer)
                        received += totals[(kind * ranks + peer) * ranks + to];
                    CHECK(send[(kind * ranks + from) * ranks + to] == sent);
                    CHECK(receive[(kind * ranks + from) * ranks + to] == received);
                }
    }
    const std::array<Word, 4> overflow{~Word{0}, 1, 0, 0};
    std::array<Word, 4> send{}, receive{};
    Word error = 0;
    gpu_home_route_offsets(HostExecution{}, overflow.data(), 1, 2, send.data(), receive.data(),
                           &error);
    CHECK(error == 1);
}

TEST_CASE("home route indexes compact both packet directions without count readbacks",
          "[plan][gpu-homes][routes]") {
    const Word ranks = 3, kinds = 2, count = kinds * ranks * ranks;
    for (const std::vector<Word>& keys :
         {std::vector<Word>{}, std::vector<Word>{1, 1, 2, 3, 5, 7, 10, 15, 15, count, count}}) {
        HostArena scratch, retained;
        std::vector<Word> rows(count);
        const auto index = gpu_home_route_index(HostExecution{}, keys.data(), keys.size(), kinds,
                                                ranks, rows.data(), scratch, retained);
        Word valid = 0;
        for (Word k = 0; k < count; ++k) {
            Word sent = 0, received = 0;
            for (const auto key : keys) {
                if (key == k)
                    ++sent;
                if (key < count &&
                    (key / (ranks * ranks) * ranks + key % ranks) * ranks + key / ranks % ranks ==
                        k)
                    ++received;
            }
            CHECK(rows[k] == sent);
            CHECK(index.send_first[k + 1] - index.send_first[k] == sent);
            CHECK(index.receive_first[k + 1] - index.receive_first[k] == received);
            Word previous = 0;
            for (Word at = index.receive_first[k]; at < index.receive_first[k + 1]; ++at) {
                const Word i = index.receive_order[at], key = keys[i];
                CHECK(key < count);
                CHECK((key / (ranks * ranks) * ranks + key % ranks) * ranks + key / ranks % ranks ==
                      k);
                if (at > index.receive_first[k])
                    CHECK(i > previous);
                previous = i;
            }
            valid += sent;
        }
        CHECK(index.send_first[count] == valid);
        CHECK(index.receive_first[count] == valid);
    }
}

TEST_CASE("GPU home packet counts fit signed planner indexes", "[plan][gpu-homes][mix]") {
    HostArena scratch, retained;
    GpuHomeMixPlanView mixes;
    mixes.devices = 4;
    GpuHomeMixFrames frames;
    frames.count = Word(std::numeric_limits<Index>::max()) / 16 + 1;
    CHECK_THROWS_AS(gpu_home_sparse_mix(HostExecution{}, mixes, frames, nullptr, scratch, retained),
                    std::invalid_argument);
    frames.count = 1;
    mixes.column_count = Word(std::numeric_limits<Index>::max()) / 4 + 1;
    CHECK_THROWS_AS(gpu_home_sparse_mix(HostExecution{}, mixes, frames, nullptr, scratch, retained),
                    std::invalid_argument);
}

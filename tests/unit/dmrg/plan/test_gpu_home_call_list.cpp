#include "dmrg/plan/gpu_home_action_calls.hpp"
#include "dmrg/plan/gpu_home_action_layout.hpp"
#include "dmrg/plan/gpu_home_action_order.hpp"
#include <random>

#include <catch2/catch_test_macros.hpp>

#include <array>

using namespace vibemaquis::plan;

TEST_CASE("home calls keep transpose-B and coefficients in separate batches", "[plan][gpu-homes]") {
    HostArena arena;
    std::array<double, 12> values{};
    std::array<CallKey, 4> keys{};
    for (auto& key : keys)
        key = CallKey{{0, 1, 0, 0, 2, 2, 2, 2, 2, 2, 0, as_word(1.0)}};
    keys[0].w[10] = 1;
    keys[2].w[11] = as_word(-1.0);
    const std::array<const double*, 4> a{values.data(), values.data() + 1, values.data() + 2,
                                         values.data() + 3};
    const std::array<const double*, 4> b{values.data() + 4, values.data() + 5, values.data() + 6,
                                         values.data() + 7};
    const std::array<double*, 4> c{values.data() + 8, values.data() + 9, values.data() + 10,
                                   values.data() + 11};
    Calls calls;
    list_calls(HostExecution{}, keys.data(), a.data(), b.data(), c.data(), 4, calls, arena, true);
    REQUIRE(calls.keys.size() == 3);
    CHECK(calls.count == std::vector<Index>{2, 1, 1});
    Word seen = 0;
    for (std::size_t r = 0; r < calls.keys.size(); ++r)
        for (Index j = calls.first[r]; j < calls.first[r] + calls.count[r]; ++j) {
            const auto original = std::size_t(calls.a[j] - values.data());
            REQUIRE(original < keys.size());
            CHECK(calls.b[j] == b[original]);
            CHECK(calls.c[j] == c[original]);
            CHECK(calls.keys[r].w[10] == keys[original].w[10]);
            CHECK(calls.keys[r].w[11] == keys[original].w[11]);
            seen |= Word{1} << original;
        }
    CHECK(seen == 15);
}

TEST_CASE("shared call groups retain full coefficient bits and lexicographic order",
          "[plan][gpu-homes]") {
    std::mt19937_64 random(83);
    std::vector<CallKey> keys(400);
    for (auto& key : keys) {
        for (unsigned i = 0; i < 11; ++i)
            key.w[i] = random() % 3 + 1;
        key.w[11] = random();
    }
    for (unsigned i = 1; i < keys.size(); i += 3)
        keys[i] = keys[i - 1];
    std::vector<double> values(keys.size());
    std::vector<const double*> inputs;
    std::vector<double*> outputs;
    for (auto& value : values) {
        inputs.push_back(&value);
        outputs.push_back(&value);
    }
    HostArena arena;
    Calls grouped;
    list_calls(HostExecution{}, keys.data(), inputs.data(), inputs.data(), outputs.data(),
               Index(keys.size()), grouped, arena, true);
    auto expected = keys;
    const auto less = [](const CallKey& a, const CallKey& b) {
        return std::lexicographical_compare(std::begin(a.w), std::end(a.w), std::begin(b.w),
                                            std::end(b.w));
    };
    std::stable_sort(expected.begin(), expected.end(), less);
    std::size_t total = 0;
    for (std::size_t group = 0; group < grouped.keys.size(); ++group)
        for (Index j = grouped.first[group]; j < grouped.first[group] + grouped.count[group]; ++j) {
            const auto source = std::size_t(grouped.a[j] - values.data());
            REQUIRE(source < keys.size());
            for (unsigned word = 0; word < 12; ++word) {
                CHECK(grouped.keys[group].w[word] == keys[source].w[word]);
                CHECK(grouped.keys[group].w[word] == expected[total].w[word]);
            }
            ++total;
        }
    CHECK(total == keys.size());
}

TEST_CASE("home output blocking respects a transposed B's row offset", "[plan][gpu-homes]") {
    HostArena arena;
    const Word n = max_gemm_extent + 1;
    std::vector<double> b(n), c(n);
    double a = 1;
    const CallKey key{{0, 2, 0, 0, 1, n, 1, 1, n, 1, 1, as_word(1.0)}};
    const double* pa = &a;
    const double* pb = b.data();
    double* pc = c.data();
    Calls calls;
    list_calls(HostExecution{}, &key, &pa, &pb, &pc, 1, calls, arena, true);
    REQUIRE(calls.keys.size() == 2);
    CHECK(calls.keys[0].w[5] == max_gemm_extent);
    CHECK(calls.keys[1].w[5] == 1);
    CHECK(calls.a[1] == &a);
    CHECK(calls.b[1] == b.data() + max_gemm_extent);
    CHECK(calls.c[1] == c.data() + max_gemm_extent);
}

TEST_CASE("packed home native keys retain exact lexicographic ordering", "[plan][gpu-homes]") {
    using namespace vibemaquis::plan;
    using namespace gpu_home_native_detail;
    ActionPlan action;
    action.records_count = 10000;
    action.mix_blocks_count = 500;
    GpuHomeLayoutView left, right;
    left.block_count = 1000;
    right.block_count = 800;
    left.member_count = 100000;
    right.member_count = 200000;
    const KeyEncoding encode(action, left, right);
    std::mt19937_64 random(37);
    std::vector<Key> keys;
    for (Word i = 0; i < 2000; ++i) {
        Key key;
        key.w[0] = random() % 3;
        key.w[1] = random() % 10000;
        if (!key.w[0]) {
            key.w[2] = random() % 1000;
            key.w[3] = random() % 100000;
            key.w[4] = random() % 800;
            key.w[5] = random() % 200000;
            key.w[6] = random() % 2;
            if (i % 7 == 0)
                key.w[3] = gpu_home_none;
            if (i % 11 == 0)
                key.w[4] = gpu_home_none;
            if (i % 13 == 0)
                key.w[5] = gpu_home_none;
        } else if (key.w[0] == 1) {
            key.w[2] = random() % 2;
            key.w[3] = random() % 800;
            key.w[4] = random();
            key.w[5] = random() % 2;
        } else {
            key.w[2] = random() % 500;
            key.w[3] = random();
        }
        keys.push_back(key);
    }
    for (Word type : {Word{1}, Word{2}})
        for (Word coefficient : {Word{0}, Word{1}, Word{1} << 63, gpu_home_none}) {
            Key key;
            key.w[0] = type;
            key.w[1] = 37;
            key.w[type == 1 ? 4 : 3] = coefficient;
            keys.push_back(key);
        }
    auto packed = keys;
    std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
        return std::lexicographical_compare(std::begin(a.w), std::end(a.w), std::begin(b.w),
                                            std::end(b.w));
    });
    std::sort(packed.begin(), packed.end(), [&](const Key& a, const Key& b) {
        const auto x = encode(a), y = encode(b);
        return x.high < y.high || (x.high == y.high && x.low < y.low);
    });
    for (std::size_t i = 0; i < keys.size(); ++i)
        for (unsigned word = 0; word < 8; ++word)
            CHECK(keys[i].w[word] == packed[i].w[word]);
    PackedKey padding;
    padding.append(1, 1);
    padding.append(0, 65);
    CHECK(padding.high == 2);
    CHECK(padding.low == 0);
}

TEST_CASE("home native contractions split at absent projected members", "[plan][gpu-homes]") {
    using namespace vibemaquis;
    std::array<Word, 6> record{0, 0, 0, 0, 0, 1}, slab{0, 0, 1, 1, 5, 0};
    std::array<Word, 4> info{};
    std::array<Word, 7> super{0, 0, 1, 1, 0, 0, 1};
    double transition = 1;
    ActionPlan action;
    action.records = record.data();
    action.records_count = 1;
    action.run_info = info.data();
    action.supers = {super.data(), 1, 7};
    action.transitions = &transition;
    action.transition_stride = 1;
    action.slabs[0] = action.slabs[1] = {slab.data(), 1, 6};
    GpuHomeLayout layout[2];
    for (unsigned side = 0; side < 2; ++side) {
        auto& l = layout[side];
        l.elements = {5};
        l.slab_begin = {0, 5};
        l.blocks.push_back({0, 0, 0, 0, 1, 1, {0, 1, 2, 3, 4}, 1, 5});
        for (Word m = 0; m < 5; ++m) {
            MemberView v;
            v.offset = m;
            v.rows = v.cols = 1;
            v.leading_dimension = 5;
            v.present = true;
            v.identity.family =
                side ? OperatorFamily::creation_pair : OperatorFamily::pair_complement;
            l.members.push_back(v);
        }
    }
    std::array<Word, 27> rows{};
    for (unsigned i = 0; i < 3; ++i) {
        const Word m = i ? i + 1 : 0;
        auto* p = rows.data() + 9 * i;
        p[1] = p[3] = m;
        p[2] = 1;
        p[7] = as_word(1.0);
    }
    std::array<Word, 8> mix{};
    std::array<Word, 15> readers{};
    Table columns{nullptr, 0, 3};
    bool mixed = false, transposed = false;
    SECTION("pair partners") {}
    SECTION("canonical adjoint partners") {
        transposed = true;
        for (auto& l : layout)
            for (auto& view : l.members)
                view.transposed = true;
    }
    SECTION("one canonical adjoint partner") {
        for (auto& view : layout[1].members)
            view.transposed = true;
    }
    SECTION("mixed reader columns") {
        mixed = true;
        action.mix_blocks = mix.data();
        action.mix_blocks_count = 1;
        mix[3] = 5;
        for (Word m = 0; m < 5; ++m)
            readers[3 * m + 2] = m;
        columns = {readers.data(), 5, 3};
        for (unsigned i = 0; i < 3; ++i) {
            auto* p = rows.data() + 9 * i;
            p[3] = 0;
            p[4] = 1;
            p[6] = p[1];
        }
    }
    HostArena arena;
    const auto left = copy_gpu_home_layout(HostExecution{}, layout[0], arena),
               right = copy_gpu_home_layout(HostExecution{}, layout[1], arena);
    ActionParts parts;
    parts.parts = rows.data();
    parts.count = 3;
    const auto native =
        native_action(HostExecution{}, action, parts, left, right, 0, columns, arena);
    REQUIRE(native.parts.count == (transposed ? 3 : 2));
    Word present = 0;
    for (Index i = 0; i < native.parts.count; ++i) {
        const auto* p = native.parts.parts + 9 * i;
        const auto v = action_detail::record_view(native.action, p[0]);
        for (Word m = 0; m < p[2]; ++m) {
            CHECK(native.layout[v.right_first]
                      .member(v.stage_slab(), p[v.right_first ? 3 : 1] + m)
                      .present);
            ++present;
        }
        if (mixed)
            CHECK((p[6] == 0 || p[6] == 2));
    }
    CHECK(present == 3);
}

TEST_CASE("compact native alias interning resolves fingerprint collisions exactly",
          "[plan][gpu-homes]") {
    using namespace gpu_home_native_detail;
    std::array<MemberView, 2> values{};
    for (auto& v : values) {
        v.present = true;
        v.leading_dimension = 1;
    }
    values[1].offset = 1;
    values[1].scale = 0;
    GpuHomeLayoutView layout;
    layout.members = values.data();
    std::array<Word, 3> projection{0, 1, 0}, candidates{0, 1, 2};
    std::array<Alias, 3> aliases{};
    for (Word i = 0; i < aliases.size(); ++i) {
        aliases[i].mode = 3;
        aliases[i].count = 1;
        aliases[i].begin = i;
    }
    // The last fingerprint field is XORed, so select coefficient bits that force a collision.
    values[1].scale = as_double(alias_fingerprint(aliases[0], layout, projection.data()) ^
                                alias_fingerprint(aliases[1], layout, projection.data()));
    REQUIRE(alias_fingerprint(aliases[0], layout, projection.data()) ==
            alias_fingerprint(aliases[1], layout, projection.data()));
    HostArena arena;
    const auto* ids = alias_sequences(HostExecution{}, aliases.data(), candidates.data(), 3, 3,
                                      layout, projection.data(), arena);
    CHECK(ids[0] == ids[2]);
    CHECK(ids[0] != ids[1]);
    CHECK((ids[0] < ids[1]) ==
          alias_sequence_before(aliases[0], aliases[1], layout, projection.data()));
    aliases[1].mode = 0;
    const auto* sparse = alias_sequences(HostExecution{}, aliases.data(), candidates.data(), 3, 3,
                                         layout, projection.data(), arena);
    CHECK(sparse[0] == sparse[2]);
    CHECK(sparse[1] == 0);
    for (auto& alias : aliases)
        alias.mode = 0;
    const auto* empty = alias_sequences(HostExecution{}, aliases.data(), candidates.data(), 3, 3,
                                        layout, projection.data(), arena);
    CHECK(std::all_of(empty, empty + 3, [](Word id) { return id == 0; }));
}

TEST_CASE("remote replica stage stacks split at cache member boundaries", "[plan][gpu-homes]") {
    std::array<double, 180> input{}, output{};
    std::array<double, 100> values{};
    std::array<Word, 6> slab{0, 0, 20, 1, 5, 0};
    std::array<Word, 2> first{0, 5};
    std::array<Word, 9> part{};
    std::array<unsigned, 1> kind{4};
    std::array<MemberView, 5> members{};
    for (Word m = 0; m < members.size(); ++m) {
        members[m].owner = 1;
        members[m].offset = m * 20;
        members[m].rows = members[m].leading_dimension = 20;
        members[m].cols = 1;
        members[m].present = true;
    }
    NativeActionView native;
    native.action.slabs[1] = {slab.data(), 1, 6};
    native.parts.parts = part.data();
    native.parts.count = 1;
    native.layout[1].members = members.data();
    native.layout[1].slab_begin = first.data();
    native.kind[1] = kind.data();
    ActionArenas at;
    at[0] = input.data();
    at[3] = values.data();
    at[5] = output.data();
    std::array<Word, action_detail::gemm_words> row{};
    action_detail::put(row.data(), 1, 9, 5, 20, 0, 0, 0, 20, 0, 3, 0, 20, 0, 5, 0, 9, 0, 1, 0, 0);
    const auto remote = gpu_home_action_call_detail::block(native, at, row.data(), 0, 1, nullptr);
    CHECK(remote.count == 5);
    CHECK(remote.projection == 2);
    CHECK_FALSE(remote.call.flat_b);
    CHECK(remote.call.key.w[5] == 1);
    part[8] = 1;
    const auto local = gpu_home_action_call_detail::block(native, at, row.data(), 0, 1, nullptr);
    CHECK(local.count == 1);
    CHECK(local.call.flat_b);
    CHECK(local.call.key.w[5] == 5);
    CHECK(remote.count * remote.call.key.w[4] * remote.call.key.w[5] * remote.call.key.w[6] ==
          local.count * local.call.key.w[4] * local.call.key.w[5] * local.call.key.w[6]);
}

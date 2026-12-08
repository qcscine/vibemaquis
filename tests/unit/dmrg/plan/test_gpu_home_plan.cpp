#include "dmrg/plan/gpu_home_action_diagonal.hpp"
#include "dmrg/plan/gpu_home_action_schedule.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"
#include "dmrg/plan/gpu_home_aliases.hpp"
#include "dmrg/plan/gpu_home_geometry.hpp"
#include "dmrg/plan/gpu_home_mix_frames.hpp"
#include "dmrg/plan/gpu_home_mix_scratch.hpp"
#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/gpu_home_step.hpp"
#include "dmrg/plan/gpu_home_step_dispatch.hpp"
#include "dmrg/plan/gpu_home_step_layout.hpp"
#include "dmrg/plan/gpu_home_tables.hpp"
#include "dmrg/plan/step_primitives.hpp"
#include "dmrg/plan/step_reduce_exchange.hpp"
#include "dmrg/plan/step_schedule.hpp"
#include "gpu_home_checks.hpp"
#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "gpu_home_step_probe.hpp"
#endif

#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/contraction/adjoint.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <vector>

using namespace vibemaquis;
using namespace vibemaquis::plan;

namespace {
GpuHomeMixPlanView mix_plan(const ActionPlan& action, const ActionParts& parts,
                            const GpuHomeLayout& left, const GpuHomeLayout& right,
                            std::span<const Word> nodes, HostArena& arena) {
    auto l = copy_gpu_home_layout(HostExecution{}, left, arena),
         r = copy_gpu_home_layout(HostExecution{}, right, arena);
    l.devices = r.devices = Word(nodes.size());
    return gpu_home_mixes(HostExecution{}, action, parts, l, r, nodes.data(), Word(nodes.size()),
                          arena);
}
std::vector<GpuHomeMixBatchView> mix_batches(const ActionPlan& action, GpuHomeMixPlanView mixes,
                                             const GpuHomeLayout& left, const GpuHomeLayout& right,
                                             Word begin, Word bytes, HostArena& arena) {
    const auto l = copy_gpu_home_layout(HostExecution{}, left, arena),
               r = copy_gpu_home_layout(HostExecution{}, right, arena);
    std::vector<GpuHomeMixBatchView> result;
    for (Word rank = 0; rank < mixes.devices; ++rank)
        result.push_back(
            gpu_home_mix_batch(HostExecution{}, action, mixes, l, r, begin, rank, arena, bytes));
    return result;
}
GpuHomeActionScheduleView cache_schedule(NativeActionView native,
                                         std::span<const GpuHomeGemm> calls,
                                         const ActionArenas& arenas, Word rank, HostArena& arena) {
    auto* blocks = arena.get<GpuHomeCallBlock>(Index(calls.size()));
    auto* first = arena.get<Word>(Index(calls.size() + 1));
    auto* row_of = arena.get<Index>(Index(calls.size()));
    for (std::size_t i = 0; i < calls.size(); ++i) {
        blocks[i] = gpu_home_decode_block(GpuHomeCallBlock{calls[i], 1}, native, arenas);
        first[i] = i;
        row_of[i] = Index(i);
    }
    first[calls.size()] = calls.size();
    return gpu_home_action_schedule(
        HostExecution{}, native, {blocks, first, row_of, Index(calls.size()), Index(calls.size())},
        arenas, rank, arena);
}
} // namespace

TEST_CASE("step metadata and full planning share section validation", "[plan][gpu-homes]") {
    HostArena arena;
    const auto reject = [&](std::span<const Word> words) {
        CHECK_THROWS_AS(gpu_home_step_metadata(HostExecution{}, words, arena),
                        std::invalid_argument);
        CHECK_THROWS_AS(
            plan_step(HostExecution{}, words.data(), Index(words.size()), 1, 1024, arena),
            std::invalid_argument);
    };
    const std::vector<Word> header{0, 1, 1, 8, 0, 7, 1024, 0, 0, 0, 0, 0};
    reject({});
    reject(std::span(header).first(3));
    auto words = header;
    words.insert(words.end(), {18, 1, 0});
    reject(words);
    words.back() = 4;
    reject(words);
    words = {0, 1, 1, 1, 0};
    reject(words);
    words = header;
    words.insert(words.end(), {18, 1, 4, 0, 0, 2, 3});
    const auto ordinary = gpu_home_step_metadata(HostExecution{}, words, arena);
    CHECK(ordinary.in.site == 7);
    CHECK(ordinary.in.bra_blocks.rows == ordinary.in.site_blocks.rows);
    words.insert(words.end(), {25, 1, 4, 0, 0, 3, 2});
    const auto rectangular = gpu_home_step_metadata(HostExecution{}, words, arena);
    CHECK(rectangular.in.bra_blocks.count == 1);
    CHECK(rectangular.in.bra_blocks.rows != rectangular.in.site_blocks.rows);
}

TEST_CASE("boundary loads reject unlabeled or truncated operator values", "[plan][gpu-homes]") {
    HostPlannedBackend backend;
    BatchedState state{
        0,
        false,
        BatchedLayout({{{0, 0, {}}, {{OperatorFamily::normal_scalar}}, {{{}, {}, 2, 2}}}}),
        {1, 0, 0, 1}};
    CHECK(backend.load(state, 54));
    state.values.pop_back();
    CHECK_THROWS_AS(backend.load(state, 54), std::invalid_argument);
    state.values.push_back(1);
    CHECK_THROWS_AS(backend.load(state, 0), std::invalid_argument);
    state.cut = 55;
    CHECK_THROWS_AS(backend.load(state, 54), std::invalid_argument);
}

TEST_CASE("home step switch coefficients stay factored by pair owners", "[plan][gpu-homes][step]") {
    Word finals[]{Word(OperatorFamily::pair_complement), 2, 4, 0, 0,
                  Word(OperatorFamily::pair_complement), 3, 5, 2, 2};
    Word bare[]{Word(OperatorFamily::neutral_pair),  0, 2, 0, 0, 77,
                Word(OperatorFamily::creation_pair), 1, 3, 2, 2, 88};
    Word coefficients[]{1, 1, as_word(-2.), 0, 1, as_word(0.),
                        0, 0, as_word(3.),  1, 0, as_word(4.)};
    for (const Word owners : {1U, 2U, 4U}) {
        HostArena arena;
        const auto plan = gpu_home_step_conversion_members(
            HostExecution{}, {finals, 2, 5}, {bare, 2, 6}, {coefficients, 4, 3}, 54, owners, arena);
        REQUIRE(plan.term_count == 3);
        REQUIRE(plan.target_count == 2);
        Word count = 0;
        for (Word r = 0; r < plan.target_count; ++r) {
            CHECK(plan.first[r] == count);
            for (Word i = plan.first[r]; i < plan.first[r + 1]; ++i) {
                const auto& term = plan.terms[i];
                CHECK(term.coefficient != 0);
                CHECK(term.reader == gpu_home_index(finals[term.target * 5],
                                                    finals[term.target * 5 + 1],
                                                    finals[term.target * 5 + 2], 54, owners));
                CHECK(term.owner == gpu_home_index(bare[term.source * 6], bare[term.source * 6 + 1],
                                                   bare[term.source * 6 + 2], 54, owners));
                ++count;
            }
        }
        CHECK(count == 3);
    }
    HostArena arena;
    coefficients[0] = 2;
    CHECK_THROWS_AS(gpu_home_step_conversion_members(HostExecution{}, {finals, 2, 5}, {bare, 2, 6},
                                                     {coefficients, 4, 3}, 54, 4, arena),
                    std::invalid_argument);
}

TEST_CASE("home step cache offsets retain every bounded input range", "[plan][gpu-homes][step]") {
    const ReducedCharge q{0, 0, {}};
    std::vector<OperatorIdentity> singles, pairs;
    std::vector<Word> identities;
    for (Word p = 0; p < 16; ++p) {
        singles.push_back({OperatorFamily::creation, p});
        pairs.push_back({OperatorFamily::creation_pair, p, p});
        identities.insert(identities.end(), {Word(OperatorFamily::creation), p, 0, 0, 0});
    }
    const BatchedLayout source({{{0, 0, {}}, singles, {{q, q, 2, 2}}}});
    const BatchedLayout target({{{0, 0, {}}, pairs, {{q, q, 2, 2}}}});
    Word source_class[]{0, 16, 0, 1}, slab[]{0, 0, 2, 2, 16, 0};
    std::vector<Word> products(16 * 16), which(16), rounds(16);
    std::vector<StepGemm> gemms;
    for (Word p = 0; p < 16; ++p) {
        auto* row = products.data() + p * 16;
        row[3] = row[4] = row[5] = row[10] = 2;
        row[7] = p;
        which[p] = p;
        gemms.push_back({0, 0, p * 2, 32, 2, 2, 2});
    }
    StepPlan step;
    step.in.source_classes = {source_class, 1, 4};
    step.in.source_slabs = {slab, 1, 6};
    step.in.phase_a = {nullptr, 0, 7};
    step.source_identities = {identities.data(), 16, 5};
    step.destination.slabs = slab;
    step.destination.slab_count = 1;
    step.rounds = 1;
    step.round_begin = {0};
    step.products = products.data();
    step.gemm_rows = gemms.data();
    step.gemm_product = which.data();
    step.gemm_round = rounds.data();
    step.gemms = 16;
    for (const Word owners : {1U, 2U, 4U, 128U}) {
        HostArena arena;
        const auto input = gpu_home_layout(source, source, false, 54, owners);
        const auto output = gpu_home_layout(target, target, false, 54, owners);
        const auto a = copy_gpu_home_layout(HostExecution{}, input, arena);
        const auto b = copy_gpu_home_layout(HostExecution{}, output, arena);
        const auto members = gpu_home_step_members(HostExecution{}, step.in, step.source_identities,
                                                   54, owners, arena);
        for (Word budget : {4U, 3U}) {
            const auto dispatch =
                gpu_home_step_dispatch(HostExecution{}, step, members, a, b, budget, arena);
            CHECK(dispatch.row_count == 16);
            Word expected_reads = 0;
            for (Word member = 0; member < 16; ++member)
                expected_reads += input.member(0, member).owner != output.member(0, member).owner;
            CHECK(dispatch.read_count == expected_reads);
            CHECK(dispatch.batch_count == dispatch.read_count);
            std::vector<Word> ordinal(owners);
            for (Word i = 0; i < dispatch.batch_count; ++i) {
                const auto& batch = dispatch.batches[i];
                CHECK(batch.sender != batch.reader);
                CHECK(batch.elements == 4);
                CHECK(batch.count == 1);
                CHECK(batch.cache_offset == ordinal[batch.reader]);
                ordinal[batch.reader] += batch.elements;
            }
            Word columns = 0, tiles = 0;
            for (Word rank = 0; rank < owners; ++rank) {
                HostArena scratch, retained;
                const auto local = step_local_geometry(HostExecution{}, step, a, b, 54, rank,
                                                       budget, scratch, retained);
                const auto units = step_consumer_tiles(HostExecution{}, local.geometry, budget,
                                                       local.outputs, scratch);
                columns += local.geometry.column_count;
                tiles += units.count;
                for (Word c = 0; c < local.geometry.column_count; ++c)
                    CHECK(local.geometry.columns[c].target.owner == rank);
                for (Word i = 0; i < units.count; ++i) {
                    const auto tile = units.rows[i];
                    REQUIRE(tile.kind == StepConsumerTile::cached_single);
                    const auto owner = a.blocks[local.geometry.spans[tile.span].block].owner;
                    CHECK((tile.batch == gpu_home_none) == (owner == rank));
                    if (owner != rank) {
                        CHECK(local.geometry.dispatch.batches[tile.batch].reader == rank);
                        CHECK(local.geometry.dispatch.batches[tile.batch].sender == owner);
                    }
                }
            }
            CHECK(columns == 16);
            CHECK(tiles == 16);
            if (owners > 1 && owners < 128)
                for (Word count : ordinal)
                    CHECK(count >= 4);
        }
    }
}

TEST_CASE("home destination labels retain zero-sector transition quantum numbers",
          "[plan][gpu-homes]") {
    std::array<Word, 3> cls{1, 0, 0}, quantum{2, static_cast<Word>(-3), 7};
    std::array<Word, 2> dest{1, 0};
    std::array<Word, 4> final{0, 0, 0, 0};
    std::array<Word, 5> key{static_cast<Word>(OperatorFamily::rdm_string), 42, 1, 2, 0};
    StepPlan step;
    step.destination.classes = cls.data();
    step.destination.class_count = 1;
    step.in.finals = {final.data(), 1, 4};
    step.in.full_classes.count = 1;
    step.in.dest_classes = {dest.data(), 1, 2};
    step.full_quantum = {quantum.data(), 1, 3};
    step.final_identities = {key.data(), 1, 5};
    const auto layout = gpu_home_step_destination(step);
    REQUIRE(layout.classes().size() == 1);
    CHECK(layout.classes()[0].quantum == OperatorClass{2, -3, PG{7}});
    CHECK(layout.classes()[0].members[0].first == 42);
    CHECK(layout.slabs().empty());
    CHECK(layout.elements() == 0);
}

TEST_CASE("FeMoco CAS(54,54) fixed ownership co-owns every pair family", "[plan][gpu-homes]") {
    for (const Word devices : {1U, 4U, 8U, 16U}) {
        for (Word p = 0; p < 54; ++p) {
            CHECK(operator_home({OperatorFamily::creation, p}, 54, devices) ==
                  devices - 1 - p % devices);
            for (Word q = p; q < 54; ++q) {
                const Word m = std::max(std::min(p, 53 - p), std::min(q, 53 - q));
                const Word n = std::min(std::min(p, 53 - p), std::min(q, 53 - q));
                Word expected = (m == n ? m : m * (m - 1) / 2 + n) % devices;
                if (devices == 4) {
                    const Word a = gpu_home_physical54_at(unsigned(p)),
                               b = gpu_home_physical54_at(unsigned(q));
                    expected =
                        gpu_home_optimized54(unsigned(54 + std::min(a, b) * 54 + std::max(a, b)));
                }
                for (const auto family :
                     {OperatorFamily::creation_pair, OperatorFamily::annihilation_pair,
                      OperatorFamily::neutral_pair, OperatorFamily::pair_complement})
                    for (const int rank : {0, 2}) {
                        CHECK(operator_home({family, p, q, rank, -2}, 54, devices) == expected);
                        CHECK(operator_home({family, q, p, rank, 2}, 54, devices) == expected);
                    }
            }
        }
        CHECK(operator_home({OperatorFamily::normal_scalar}, 54, devices) == 0);
        CHECK(operator_home({OperatorFamily::scalar_complement}, 54, devices) == 0);
        CHECK(operator_home({OperatorFamily::rdm_string, 1234}, 54, devices) == 1234 % devices);
    }
    CHECK_THROWS_AS(operator_home({OperatorFamily::creation, 54}, 54, 4), std::invalid_argument);
    CHECK_THROWS_AS(operator_home({}, 54, 0), std::invalid_argument);
}

TEST_CASE("home member offsets retain canonical matrices and reduced adjoint views",
          "[plan][gpu-homes]") {
    const ReducedCharge source{0, 0, {}}, target{0, 2, {}};
    const OperatorIdentity forward{OperatorFamily::neutral_pair, 0, 1, 2};
    const OperatorIdentity reverse{OperatorFamily::neutral_pair, 1, 0, 2};
    const BatchedLayout stored({{{2, 0, {}}, {forward}, {{source, target, 2, 3}}}});
    const BatchedLayout logical(
        {{{2, 0, {}}, {forward, reverse}, {{source, target, 2, 3}, {target, source, 3, 2}}}});
    for (const bool right : {false, true}) {
        const auto layout = gpu_home_layout(stored, logical, right, 54, 4);
        HostArena retained;
        GpuHomeLayoutView physical, aliases;
        {
            HostArena scratch;
            const auto generated =
                gpu_home_layout(HostExecution{}, stored, logical, right, 54, 4, {}, scratch);
            physical = retain_gpu_home_layout(HostExecution{}, generated.canonical, retained);
            aliases = retain_gpu_home_aliases(HostExecution{}, generated.layout,
                                              generated.canonical, physical, retained);
        }
        REQUIRE(physical.member_count == 1);
        REQUIRE(aliases.member_count == layout.members.size());
        CHECK(physical.members != aliases.members);
        CHECK(physical.blocks == aliases.blocks);
        CHECK(physical.elements == aliases.elements);
        CHECK(physical.member(0, 0).identity == forward);
        CHECK_FALSE(physical.member(0, 0).transposed);
        CHECK(std::accumulate(layout.elements.begin(), layout.elements.end(), Word{0}) == 6);
        REQUIRE(layout.copies.size() == 1);
        const auto forward_class = *logical.find(forward);
        const auto reverse_class = *logical.find(reverse);
        const auto b = logical.find_block(forward_class.first, source, target);
        const auto rb = logical.find_block(reverse_class.first, target, source);
        const auto& direct =
            layout.member(logical.classes()[forward_class.first].blocks[b].slab, 0);
        const auto& adjoint =
            layout.member(logical.classes()[reverse_class.first].blocks[rb].slab, 1);
        CHECK(direct.present);
        CHECK_FALSE(direct.transposed);
        CHECK(adjoint.present);
        CHECK(adjoint.transposed);
        CHECK(adjoint.owner == direct.owner);
        CHECK(adjoint.offset == direct.offset);
        CHECK(adjoint.leading_dimension == 2);
        CHECK(adjoint.scale ==
              Catch::Approx(adjoint_key(reverse).scale * adjoint_factor(2, source, target, right)));
        CHECK_FALSE(
            layout.member(logical.classes()[forward_class.first].blocks[b].slab, 1).present);
        const auto& zero = layout.member(logical.classes()[forward_class.first].blocks[b].slab, 1);
        CHECK(zero.rows == 2);
        CHECK(zero.cols == 3);
        CHECK(zero.leading_dimension == 2);
        CHECK_FALSE(zero.transposed);
        CHECK_THROWS_AS(layout.member(99, 0), std::out_of_range);
#ifndef VM_TEST_CUDA_UNAVAILABLE
        const auto device =
            vibemaquis_test::gpu_home_layout_probe(stored, logical, right, 54, 4, {});
        REQUIRE(device.elements == layout.elements);
        REQUIRE(device.slab_begin == layout.slab_begin);
        REQUIRE(device.members.size() == layout.members.size());
        for (std::size_t i = 0; i < layout.members.size(); ++i) {
            const auto& a = device.members[i];
            const auto& b = layout.members[i];
            CHECK(a.identity == b.identity);
            CHECK(a.owner == b.owner);
            CHECK(a.offset == b.offset);
            CHECK(a.rows == b.rows);
            CHECK(a.cols == b.cols);
            CHECK(a.leading_dimension == b.leading_dimension);
            CHECK(a.transposed == b.transposed);
            CHECK(a.present == b.present);
            CHECK(a.scale == Catch::Approx(b.scale));
        }
        // Explicitly stored reverse amplitudes take precedence over adjoint aliases.
        const auto complete =
            vibemaquis_test::gpu_home_layout_probe(logical, logical, right, 54, 4, {});
        for (const auto& view : complete.members) {
            CHECK(view.present);
            CHECK_FALSE(view.transposed);
            CHECK(view.scale == 1);
        }
#endif
    }
}

TEST_CASE("compact output bindings accept only explicitly absent operator aliases",
          "[plan][gpu-homes]") {
    const OperatorIdentity a{OperatorFamily::neutral_pair, 0, 1},
        q{OperatorFamily::pair_complement, 2, 3};
    const BatchedLayout stored({{{0, 0, {}}, {a}, {{{}, {}, 2, 3}}}}),
        logical({{{0, 0, {}}, {a, q}, {{{}, {}, 2, 3}}}});
    HostArena arena;
    const auto source = copy_gpu_home_shape(HostExecution{}, stored, arena),
               target = copy_gpu_home_shape(HostExecution{}, logical, arena);
    const auto members =
        gpu_home_member_plan(HostExecution{}, source.identities, source.class_begin,
                             Word(source.classes.count), 54, 4, arena);
    const auto physical = gpu_home_storage_plan(HostExecution{}, source, members, 4, arena);
    std::array<GpuHomeAliasMember, 2> aliases{
        {{0, 0, false, 1}, {gpu_home_none, gpu_home_none, false, 1}}};
    const auto sparse = gpu_home_logical_layout(HostExecution{}, source, target, physical.layout,
                                                aliases.data(), false, 54, arena);
    CHECK(sparse.member(0, 0).present);
    const auto absent = sparse.member(0, 1);
    CHECK_FALSE(absent.present);
    CHECK(absent.rows == 2);
    CHECK(absent.cols == 3);
    CHECK(absent.leading_dimension == 2);
    CHECK(absent.owner == operator_home(q, 54, 4));
#ifndef VM_TEST_CUDA_UNAVAILABLE
    const auto device = vibemaquis_test::gpu_home_sparse_alias_probe(stored, logical, aliases);
    REQUIRE(device.size() == sparse.member_count);
    CHECK(device[0].present);
    CHECK_FALSE(device[1].present);
    CHECK(device[1].rows == absent.rows);
    CHECK(device[1].cols == absent.cols);
    CHECK(device[1].leading_dimension == absent.leading_dimension);
    CHECK(device[1].owner == absent.owner);
#endif
    const auto keys = copy_gpu_home_alias_keys(HostExecution{}, logical, arena);
    CHECK_THROWS_AS(gpu_home_alias_members(HostExecution{}, source, target, keys, arena),
                    std::invalid_argument);
    aliases[1] = {0, 1, false, 1};
#ifndef VM_TEST_CUDA_UNAVAILABLE
    CHECK_THROWS_AS(vibemaquis_test::gpu_home_sparse_alias_probe(stored, logical, aliases),
                    std::invalid_argument);
#endif
    CHECK_THROWS_AS(gpu_home_logical_layout(HostExecution{}, source, target, physical.layout,
                                            aliases.data(), false, 54, arena),
                    std::invalid_argument);
}

TEST_CASE("home pair slabs interleave common pair order without copies", "[plan][gpu-homes]") {
    std::vector<OperatorIdentity> ab, pq;
    for (const auto& [p, q] : std::array<std::pair<Word, Word>, 8>{
             {{8, 11}, {0, 7}, {3, 9}, {1, 4}, {2, 6}, {5, 10}, {4, 4}, {0, 0}}}) {
        ab.push_back({OperatorFamily::neutral_pair, p, q});
        pq.push_back({OperatorFamily::pair_complement, p, q});
    }
    std::reverse(pq.begin(), pq.end());
    ab.insert(ab.begin() + 2, {OperatorFamily::normal_scalar});
    const ReducedCharge charge{};
    const BatchedLayout stored(
        {{{0, 0, {}}, ab, {{charge, charge, 2, 3}}}, {{0, 0, {}}, pq, {{charge, charge, 2, 3}}}});
    std::vector<double> original(stored.elements());
    std::iota(original.begin(), original.end(), 1.0);
    for (const Word devices : {1U, 4U, 16U}) {
        const auto layout = gpu_home_layout(stored, stored, false, 54, devices);
        CHECK(std::accumulate(layout.elements.begin(), layout.elements.end(), Word{0}) ==
              stored.elements());
        std::vector<std::vector<double>> owners(devices);
        for (Word owner = 0; owner < devices; ++owner)
            owners[owner].resize(layout.elements[owner], -1);
        for (const auto& copy : layout.copies)
            for (Word c = 0; c < copy.cols; ++c)
                for (Word r = 0; r < copy.rows; ++r)
                    owners[copy.owner][copy.destination + r + c * copy.destination_ld] =
                        original[copy.source + r + c * copy.source_ld];
        for (std::size_t cls = 0; cls < stored.classes().size(); ++cls) {
            const auto& c = stored.classes()[cls];
            const auto& block = c.blocks[0];
            for (Word member = 0; member < c.members.size(); ++member) {
                const auto& view = layout.member(block.slab, block.run + member);
                for (Word col = 0; col < view.cols; ++col)
                    for (Word row = 0; row < view.rows; ++row)
                        CHECK(
                            owners[view.owner][view.offset + row + col * view.leading_dimension] ==
                            original[stored.offset(cls, 0, member) + row +
                                     col * stored.leading_dimension(cls, 0)]);
            }
        }
        std::map<std::pair<Word, bool>, std::vector<std::pair<Word, Word>>> first_pairs;
        for (const auto& block : layout.blocks) {
            const auto& keys = stored.classes()[block.cls].members;
            const bool pairs = pair_operator(keys[block.members[0]].family);
            CHECK(block.member_stride == (pairs ? block.rows : block.rows * block.cols));
            CHECK(block.column_stride == (pairs ? block.rows * block.members.size() : block.rows));
            if (!pairs)
                continue;
            const bool self_adjoint = keys[block.members[0]].first == keys[block.members[0]].second;
            CHECK(std::all_of(block.members.begin(), block.members.end(), [&](Word m) {
                return (keys[m].first == keys[m].second) == self_adjoint;
            }));
            std::vector<std::pair<Word, Word>> ordered;
            for (Word m : block.members)
                ordered.emplace_back(keys[m].first, keys[m].second);
            if (block.cls == 0)
                first_pairs[{block.owner, self_adjoint}] = ordered;
            else
                CHECK(ordered == first_pairs.at({block.owner, self_adjoint}));
        }
    }
    const BatchedLayout creation(
        {{{0, 2, {}},
          {{OperatorFamily::creation_pair, 0, 0}, {OperatorFamily::creation_pair, 0, 1}},
          {{charge, charge, 2, 3}}}});
    // A_pp still has a distinct annihilation partner; it is not self-adjoint.
    CHECK(gpu_home_layout(creation, creation, false, 54, 1).blocks.size() == 1);
}

TEST_CASE("home member-only grouping and physical lookup share host and device passes",
          "[plan][gpu-homes]") {
    const BatchedLayout stored({
        {{0, 0, {}},
         {{OperatorFamily::normal_scalar},
          {OperatorFamily::neutral_pair, 0, 3},
          {OperatorFamily::neutral_pair, 0, 2},
          {OperatorFamily::neutral_pair, 0, 1},
          {OperatorFamily::neutral_pair, 0, 0},
          {OperatorFamily::pair_complement, 0, 0},
          {OperatorFamily::pair_complement, 0, 2},
          {OperatorFamily::neutral_pair, 50, 53}},
         {{{}, {}, 2, 2}, {{0, 2, {}}, {0, 2, {}}, 3, 3}}},
        {{0, 2, {}},
         {{OperatorFamily::creation_pair, 2, 5},
          {OperatorFamily::creation_pair, 0, 0},
          {OperatorFamily::creation_pair, 51, 53}},
         {{{}, {0, 2, {}}, 2, 3}}},
        {{1, 1, {}},
         {{OperatorFamily::creation, 0},
          {OperatorFamily::creation, 53},
          {OperatorFamily::one_body_single, 52},
          {OperatorFamily::four_body_single, 1}},
         {{{}, {1, 1, {}}, 2, 3}}},
    });
    const auto words = batched_layout_words(stored);
    const auto& ids = words.identities;
    const auto& first = words.class_begin;
    for (const Word devices : {1U, 4U, 16U}) {
        HostArena arena;
        const auto members =
            gpu_home_member_plan(HostExecution{}, {ids.data(), Index(ids.size() / 5), 5},
                                 first.data(), first.size() - 1, 54, devices, arena);
        const auto layout = gpu_home_layout(stored, stored, false, 54, devices);
        const auto shape = copy_gpu_home_shape(HostExecution{}, stored, arena);
        const auto geometry =
            gpu_home_storage_plan(HostExecution{}, shape, members, devices, arena);
        const auto check_geometry =
            [&](std::span<const Word> elements, std::span<const Word> slab_begin,
                std::span<const GpuHomeBlockView> blocks, std::span<const Word> block_members,
                std::span<const GpuHomeCopy> copies, std::span<const MemberView> members) {
                CHECK(std::vector<Word>(elements.begin(), elements.end()) == layout.elements);
                CHECK(std::vector<Word>(slab_begin.begin(), slab_begin.end()) == layout.slab_begin);
                REQUIRE(blocks.size() == layout.blocks.size());
                REQUIRE(copies.size() == layout.copies.size());
                for (std::size_t i = 0; i < layout.blocks.size(); ++i) {
                    const auto& a = blocks[i];
                    const auto& b = layout.blocks[i];
                    CHECK(std::tie(a.owner, a.cls, a.block, a.offset, a.rows, a.cols,
                                   a.member_stride, a.column_stride) ==
                          std::tie(b.owner, b.cls, b.block, b.offset, b.rows, b.cols,
                                   b.member_stride, b.column_stride));
                    CHECK(std::vector<Word>(block_members.data() + a.member_begin,
                                            block_members.data() + a.member_begin + a.members) ==
                          b.members);
                }
                for (std::size_t i = 0; i < layout.copies.size(); ++i) {
                    const auto& a = copies[i];
                    const auto& b = layout.copies[i];
                    CHECK(std::tie(a.owner, a.source, a.destination, a.rows, a.cols, a.source_ld,
                                   a.destination_ld) == std::tie(b.owner, b.source, b.destination,
                                                                 b.rows, b.cols, b.source_ld,
                                                                 b.destination_ld));
                }
                REQUIRE(members.size() == layout.members.size());
                for (std::size_t i = 0; i < layout.members.size(); ++i) {
                    const auto& a = members[i];
                    const auto& b = layout.members[i];
                    CHECK(vibemaquis_test::member_words(a) == vibemaquis_test::member_words(b));
                }
            };
        check_geometry(
            {geometry.layout.elements, std::size_t(devices)},
            {geometry.layout.slab_begin, std::size_t(geometry.layout.slabs + 1)},
            {geometry.layout.blocks, std::size_t(geometry.layout.block_count)},
            {geometry.layout.block_members, std::size_t(geometry.layout.block_member_count)},
            {geometry.copies, std::size_t(geometry.copy_count)},
            {geometry.layout.members, std::size_t(geometry.layout.member_count)});
        Word group = 0;
        for (const auto& block : layout.blocks) {
            if (block.block)
                continue;
            REQUIRE(group < members.group_count);
            const auto& actual = members.groups[group++];
            CHECK(actual.cls == block.cls);
            CHECK(actual.owner == block.owner);
            REQUIRE(actual.count == block.members.size());
            for (Word m = 0; m < actual.count; ++m)
                CHECK(members.order[actual.first + m] - first[actual.cls] == block.members[m]);
        }
        CHECK(group == members.group_count);
        const auto views = copy_gpu_home_layout(HostExecution{}, layout, arena);
        for (const auto& view : layout.members) {
            const auto at = gpu_home_physical_block(views, view);
            REQUIRE(at.block != gpu_home_none);
            const auto& block = layout.blocks.at(at.block);
            CHECK(block.owner == view.owner);
            CHECK(block.offset + at.member * block.member_stride == view.offset);
        }
#ifndef VM_TEST_CUDA_UNAVAILABLE
        const auto gpu = vibemaquis_test::gpu_home_tables_probe(stored, layout, ids, first, 54);
        check_geometry(gpu.elements, gpu.slab_begin, gpu.blocks, gpu.block_members, gpu.copies,
                       gpu.members);
        CHECK(gpu.owners == std::vector<Word>(members.owners, members.owners + members.members));
        CHECK(gpu.order == std::vector<Word>(members.order, members.order + members.members));
        CHECK(gpu.block_order ==
              std::vector<Word>(views.block_order, views.block_order + views.block_count));
        CHECK(gpu.gpu_home_block_begin ==
              std::vector<Word>(views.gpu_home_block_begin,
                                views.gpu_home_block_begin + devices + 1));
        REQUIRE(gpu.groups.size() == members.group_count);
        for (Word i = 0; i < members.group_count; ++i) {
            const auto& a = gpu.groups[i];
            const auto& b = members.groups[i];
            CHECK(std::tie(a.cls, a.owner, a.pairs, a.self_adjoint, a.first, a.count) ==
                  std::tie(b.cls, b.owner, b.pairs, b.self_adjoint, b.first, b.count));
        }
        REQUIRE(gpu.locations.size() == layout.members.size());
        for (std::size_t i = 0; i < gpu.locations.size(); ++i) {
            const auto at = gpu_home_physical_block(views, layout.members[i]);
            CHECK(gpu.locations[i].block == at.block);
            CHECK(gpu.locations[i].member == at.member);
        }
#endif
        const std::array<Word, 3> invalid{0, Word(ids.size()), Word(ids.size() / 5)};
        CHECK_THROWS_AS(gpu_home_member_plan(HostExecution{},
                                             {ids.data(), Index(ids.size() / 5), 5}, invalid.data(),
                                             2, 54, devices, arena),
                        std::invalid_argument);
    }
}

TEST_CASE("ahead member groups reproduce cold geometry and reject mismatched metadata",
          "[plan][gpu-homes]") {
    const BatchedLayout stored({{{0, 0, {}},
                                 {{OperatorFamily::neutral_pair, 5, 7},
                                  {OperatorFamily::neutral_pair, 0, 3},
                                  {OperatorFamily::neutral_pair, 1, 1}},
                                 {{{}, {}, 2, 3}}}});
    for (const Word devices : {1U, 4U, 16U}) {
        const auto prepared = gpu_home_member_words(stored, 54, devices);
        HostArena arena;
        const auto shape = copy_gpu_home_shape(HostExecution{}, stored, arena);
        const auto members =
            gpu_home_prepared_members(HostExecution{}, shape, prepared, 54, devices, arena);
        auto malformed = shape;
        malformed.identities.width = 4;
        CHECK_THROWS_AS(
            gpu_home_prepared_members(HostExecution{}, malformed, prepared, 54, devices, arena),
            std::invalid_argument);
        const auto cached =
            read_gpu_home_layout(HostExecution{}, gpu_home_storage_plan(HostExecution{}, shape,
                                                                        members, devices, arena));
        const auto cold = gpu_home_layout(stored, stored, false, 54, devices);
        CHECK(cached.elements == cold.elements);
        REQUIRE(cached.members.size() == cold.members.size());
        for (std::size_t i = 0; i < cached.members.size(); ++i) {
            CHECK(cached.members[i].owner == cold.members[i].owner);
            CHECK(cached.members[i].offset == cold.members[i].offset);
            CHECK(cached.members[i].leading_dimension == cold.members[i].leading_dimension);
        }
#ifndef VM_TEST_CUDA_UNAVAILABLE
        const auto gpu =
            vibemaquis_test::gpu_home_layout_probe(stored, stored, false, 54, devices, prepared);
        CHECK(gpu.elements == cold.elements);
        REQUIRE(gpu.members.size() == cold.members.size());
        for (std::size_t i = 0; i < gpu.members.size(); ++i)
            CHECK(gpu.members[i].offset == cold.members[i].offset);
#endif
        auto bad = prepared;
        bad[6] ^= 1;
        CHECK_THROWS_AS(gpu_home_prepared_members(HostExecution{}, shape, bad, 54, devices, arena),
                        std::invalid_argument);
        bad = prepared;
        bad.pop_back();
        CHECK_THROWS_AS(gpu_home_prepared_members(HostExecution{}, shape, bad, 54, devices, arena),
                        std::invalid_argument);
        bad = prepared;
        const Word order = 6 + 6 * members.members + members.classes;
        bad[order] = bad[order + 1];
        CHECK_THROWS_AS(gpu_home_prepared_members(HostExecution{}, shape, bad, 54, devices, arena),
                        std::invalid_argument);
#ifndef VM_TEST_CUDA_UNAVAILABLE
        CHECK_THROWS_AS(
            vibemaquis_test::gpu_home_layout_probe(stored, stored, false, 54, devices, bad),
            std::invalid_argument);
#endif
        std::vector<Word> frame{0x564d535445503031ULL, gpu_home_members_section,
                                Word(prepared.size()), 1};
        frame.insert(frame.end(), prepared.begin(), prepared.end());
        CHECK(std::ranges::equal(gpu_home_member_section(frame), prepared));
        frame.pop_back();
        CHECK_THROWS_AS(gpu_home_member_section(frame), std::invalid_argument);
    }
}

TEST_CASE("home geometry rejects matrix and cumulative extent overflow", "[plan][gpu-homes]") {
    HostArena arena;
    std::array<Word, 4> classes{0, 0, 1, 1};
    std::array<Word, 4> blocks{0, 0, 1, 0};
    std::array<Word, 12> slabs{0, 0, gpu_home_none, 2, 1, 0, 0, 0, gpu_home_none / 2 + 1, 1, 1, 0};
    std::array<Word, 5> ids{Word(OperatorFamily::normal_scalar), 0, 0, 0, 0};
    std::array<Word, 2> first{0, 1};
    const auto members =
        gpu_home_member_plan(HostExecution{}, {ids.data(), 1, 5}, first.data(), 1, 54, 1, arena);
    GpuHomeShapeView shape{{classes.data(), 1, 4},
                           {blocks.data(), 1, 2},
                           {slabs.data(), 1, 6},
                           {ids.data(), 1, 5},
                           first.data()};
    CHECK_THROWS_AS(gpu_home_storage_plan(HostExecution{}, shape, members, 1, arena),
                    std::overflow_error);
    classes[2] = 2;
    shape.blocks.count = shape.slabs.count = 2;
    slabs[2] = gpu_home_none / 2 + 1;
    slabs[3] = 1;
    CHECK_THROWS_AS(gpu_home_storage_plan(HostExecution{}, shape, members, 1, arena),
                    std::overflow_error);
    shape.classes.width = 3;
    CHECK_THROWS_AS(gpu_home_storage_plan(HostExecution{}, shape, members, 1, arena),
                    std::invalid_argument);
}

TEST_CASE("home mixes form only read columns with nonzero present sources", "[plan][gpu-homes]") {
    HostArena arena;
    std::array<Word, 8> block{1, 0, 3, 1, 0, 0, 0, 0};
    std::array<Word, 3> columns{0, 0, 2};
    std::array<Word, 6> slab{0, 0, 2, 3, 3, 0};
    std::array<double, 3> weights{2, 0, 5};
    std::array<Word, 18> rows{0, 0, 1, 0, 3, 0, 0, 0, 1, 0, 0, 1, 0, 3, 0, 0, 0, 1};
    ActionPlan action;
    action.mix_blocks = block.data();
    action.mix_blocks_count = 1;
    action.columns = columns.data();
    action.slabs[0] = {slab.data(), 1, 6};
    action.weights = weights.data();
    action.weights_count = 3;
    ActionParts parts;
    parts.parts = rows.data();
    parts.count = 2;
    GpuHomeLayout left;
    left.slab_begin = {0, 3};
    left.members = {{0, 0, 2, 3, 2, false, 1, true, {OperatorFamily::neutral_pair, 0, 1}},
                    {3, 0, 2, 3, 2, false, 1, true, {OperatorFamily::neutral_pair, 0, 2}},
                    {2, 0, 3, 2, 3, true, -0.5, true, {OperatorFamily::neutral_pair, 0, 3}}};
    const std::array<Word, 4> nodes{31, 31, 7, 7};
    const auto mixes = mix_plan(action, parts, left, {}, nodes, arena);
    REQUIRE(mixes.column_count == 1);
    CHECK(HostExecution{}.read(mixes.elements, mixes.devices) == std::vector<Word>{0, 6, 0, 0});
    REQUIRE(mixes.term_count == 2);
    CHECK(left.member(0, mixes.terms[1].member).transposed);
    CHECK(mixes.terms[1].coefficient == -2.5);
    REQUIRE(mixes.transfer_count == 2);
    CHECK(mixes.transfers[0].source == 0);
    CHECK(mixes.transfers[1].source == 2);
#ifndef VM_TEST_CUDA_UNAVAILABLE
    const auto device =
        vibemaquis_test::gpu_home_mixes_probe(action, parts, left, {}, nodes, arena);
    REQUIRE(HostExecution{}.read(device.elements, device.devices) ==
            HostExecution{}.read(mixes.elements, mixes.devices));
    REQUIRE(device.column_count == mixes.column_count);
    REQUIRE(device.term_count == mixes.term_count);
    REQUIRE(device.transfer_count == mixes.transfer_count);
    for (std::size_t i = 0; i < device.term_count; ++i) {
        CHECK(device.terms[i].coefficient == mixes.terms[i].coefficient);
        CHECK(left.member(0, device.terms[i].member).owner ==
              left.member(0, mixes.terms[i].member).owner);
        CHECK(left.member(0, device.terms[i].member).transposed ==
              left.member(0, mixes.terms[i].member).transposed);
    }
    for (std::size_t i = 0; i < device.transfer_count; ++i) {
        const auto a = device.transfers[i], b = mixes.transfers[i];
        CHECK(a.source == b.source);
        CHECK(a.destination == b.destination);
        CHECK(a.elements == b.elements);
        CHECK(a.level == b.level);
        CHECK(a.accumulate == b.accumulate);
    }
#endif
    left.members[2].present = false;
    CHECK(mix_plan(action, parts, left, {}, nodes, arena).term_count == 1);
    weights[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS(mix_plan(action, parts, left, {}, nodes, arena), std::invalid_argument);
}

TEST_CASE("home mix strides reject overflow even for zero-width sectors", "[plan][gpu-homes]") {
    HostArena arena;
    std::array<Word, 8> block{1, 0, 0, 2, 0, 0, 0, 0};
    std::array<Word, 6> columns{0, 1, 0, 0, 1, 0}, slab{0, 0, gpu_home_none, 0, 0, 0};
    std::array<Word, 9> row{0, 0, 2, 0, 1, 0, 0, 0, 0};
    ActionPlan action;
    action.mix_blocks = block.data();
    action.mix_blocks_count = 1;
    action.columns = columns.data();
    action.slabs[0] = {slab.data(), 1, 6};
    ActionParts parts;
    parts.parts = row.data();
    parts.count = 1;
    GpuHomeLayout layout;
    layout.elements = {0};
    layout.slab_begin = {0, 0};
    const std::array<Word, 1> nodes{0};
    CHECK_THROWS_AS(mix_plan(action, parts, layout, layout, nodes, arena), std::overflow_error);
#ifndef VM_TEST_CUDA_UNAVAILABLE
    CHECK_THROWS_AS(
        vibemaquis_test::gpu_home_mixes_probe(action, parts, layout, layout, nodes, arena),
        std::overflow_error);
#endif
}

TEST_CASE("home mixed columns scatter into one reader-local interleaved allocation",
          "[plan][gpu-homes]") {
    HostArena arena;
    std::array<Word, 8> block{1, 0, 1, 3, 0, 0, 0, 0};
    std::array<Word, 9> columns{0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::array<Word, 6> slab{0, 0, 2, 3, 1, 0};
    std::array<double, 3> weights{1, 2, 3};
    std::array<Word, 36> rows{};
    for (Word i = 0; i < 4; ++i) {
        auto* p = rows.data() + 9 * i;
        p[2] = 1;
        p[4] = 2;
        p[6] = i == 0 ? 0 : i == 1 ? 2 : i == 2 ? 1 : 2;
        p[8] = i < 2 ? 1 : 0;
    }
    ActionPlan action;
    action.mix_blocks = block.data();
    action.mix_blocks_count = 1;
    action.columns = columns.data();
    action.slabs[0] = {slab.data(), 1, 6};
    action.weights = weights.data();
    action.weights_count = 3;
    ActionParts parts;
    parts.parts = rows.data();
    parts.count = 4;
    GpuHomeLayout left;
    left.slab_begin = {0, 1};
    left.members = {{0, 0, 2, 3, 2, false, 1, true, {}}};
    const std::array<Word, 2> nodes{0, 0};
    const auto mixes = mix_plan(action, parts, left, {}, nodes, arena);
    REQUIRE(mixes.column_count == 4);
    REQUIRE(HostExecution{}.read(mixes.elements, mixes.devices) == std::vector<Word>{12, 12});
#ifndef VM_TEST_CUDA_UNAVAILABLE
    const auto device =
        vibemaquis_test::gpu_home_mixes_probe(action, parts, left, {}, nodes, arena);
    REQUIRE(HostExecution{}.read(device.elements, device.devices) ==
            HostExecution{}.read(mixes.elements, mixes.devices));
    REQUIRE(device.column_count == mixes.column_count);
    for (std::size_t i = 0; i < device.column_count; ++i) {
        CHECK(device.columns[i].offset == mixes.columns[i].offset);
        CHECK(device.columns[i].leading_dimension == mixes.columns[i].leading_dimension);
        CHECK(device.columns[i].reader == mixes.columns[i].reader);
        CHECK(device.columns[i].column == mixes.columns[i].column);
    }
#endif
    std::vector<std::vector<double>> values(2, std::vector<double>(12, -1));
    for (const auto& c : std::span(mixes.columns, mixes.column_count)) {
        CHECK(c.leading_dimension == 4);
        for (Word col = 0; col < c.cols; ++col)
            for (Word row = 0; row < c.rows; ++row) {
                const Word at = c.offset + row + col * c.leading_dimension;
                REQUIRE(at < values[c.reader].size());
                CHECK(values[c.reader][at] == -1);
                values[c.reader][at] = double(100 * c.column + 10 * col + row);
            }
    }
    for (const auto& owner : values)
        CHECK(std::find(owner.begin(), owner.end(), -1) == owner.end());
    for (const auto& c : std::span(mixes.columns, mixes.column_count))
        for (Word col = 0; col < c.cols; ++col)
            for (Word row = 0; row < c.rows; ++row)
                CHECK(values[c.reader][c.offset + row + col * c.leading_dimension] ==
                      double(100 * c.column + 10 * col + row));
}

TEST_CASE("actual action operands cache singles and scalars once per bond", "[plan][gpu-homes]") {
    std::array<Word, 6> slab{0, 0, 2, 2, 4, 0};
    HostArena arena;
    NativeActionView native;
    std::array<Word, 2> first{0, 4};
    std::array<MemberView, 4> members;
    native.action.slabs[0] = {slab.data(), 1, 6};
    native.layout[0].devices = native.layout[1].devices = 2;
    native.layout[0].slab_begin = native.layout[1].slab_begin = first.data();
    native.layout[0].slabs = 1;
    native.layout[0].members = members.data();
    native.layout[0].member_count = members.size();
    for (Word i = 0; i < 4; ++i)
        members[i] = {0, 4 * i,  2,
                      2, 2,      false,
                      1, i != 3, {i ? OperatorFamily::normal_scalar : OperatorFamily::creation}};
    ActionArenas arenas;
    for (Word i = 0; i < 8; ++i)
        arenas[i] = reinterpret_cast<double*>((i + 1) << 43U);
    std::vector<GpuHomeGemm> calls(5);
    for (std::size_t i = 0; i < calls.size(); ++i) {
        calls[i].key.w[1] = i == 3 ? 2 : 1;
        calls[i].key.w[0] = gpu_home_none - 1;
        calls[i].b = arenas[0];
        calls[i].a = arenas[2] + 2 * std::array<Word, 5>{0, 1, 2, 1, 3}[i];
    }
    const auto schedule = cache_schedule(native, calls, arenas, 1, arena);
    REQUIRE(schedule.remote_count == 3);
    CHECK(schedule.cached_single_elements == 4);
    CHECK(schedule.placements_a[0].kind == 1);
    CHECK(schedule.placements_a[4].kind == 0);
    CHECK(schedule.cached_scalar_elements == 8);
    CHECK(schedule.remotes[1].cache == 0);
    CHECK(schedule.remotes[2].cache == 4);
    // Repeated phase/chunk reads of one scalar share its cache slot.
    CHECK(schedule.placements_a[1].kind == schedule.placements_a[3].kind);
    CHECK(schedule.placements_a[1].offset == schedule.placements_a[3].offset);
#ifndef VM_TEST_CUDA_UNAVAILABLE
    const auto device = vibemaquis_test::gpu_home_cache_probe(native, calls, arenas, 1, arena);
    REQUIRE(device.remote_count == schedule.remote_count);
    REQUIRE(device.calls == schedule.calls);
    CHECK(device.cached_single_elements == schedule.cached_single_elements);
    for (std::size_t i = 0; i < schedule.calls; ++i) {
        CHECK(device.placements_a[i].kind == schedule.placements_a[i].kind);
        CHECK(device.placements_a[i].offset == schedule.placements_a[i].offset);
        CHECK(device.placements_b[i].kind == schedule.placements_b[i].kind);
        CHECK(device.placements_b[i].offset == schedule.placements_b[i].offset);
    }
    for (std::size_t i = 0; i < schedule.remote_count; ++i) {
        CHECK(device.remotes[i].offset == schedule.remotes[i].offset);
        CHECK(device.remotes[i].cache == schedule.remotes[i].cache);
    }
    CHECK(device.cached_scalar_elements == schedule.cached_scalar_elements);
#endif
    CHECK(cache_schedule(native, calls, arenas, 1, arena).cached_scalar_elements == 8);
    std::vector<GpuHomeActionRemote> ordered(schedule.remotes,
                                             schedule.remotes + schedule.remote_count);
    std::sort(ordered.begin(), ordered.end(), gpu_home_cache_detail::before);
    Word error = 0;
    const auto single = gpu_home_diagonal_detail::placement(
        native, arenas, arenas[2], 1, ordered.data(), ordered.size(), gpu_home_none, &error);
    CHECK(error == 0);
    CHECK(single.kind == 1);
    CHECK(single.offset == schedule.placements_a[0].offset);
    (void)gpu_home_diagonal_detail::placement(native, arenas, arenas[2], 1, nullptr, 0,
                                              gpu_home_none, &error);
    CHECK(error == 2);
    members[1].identity = {OperatorFamily::annihilation, 0};
    members[1].offset = 0;
    members[1].transposed = true;
    const auto aliases = cache_schedule(native, calls, arenas, 1, arena);
    CHECK(aliases.remote_count == 2);
    CHECK(aliases.cached_single_elements == 4);
    CHECK(aliases.cached_scalar_elements == 4);
    CHECK(aliases.placements_a[0].kind == aliases.placements_a[1].kind);
    CHECK(aliases.placements_a[0].offset == aliases.placements_a[1].offset);
    members[0].identity.family = OperatorFamily::creation_pair;
    CHECK_THROWS_AS(cache_schedule(native, calls, arenas, 1, arena), std::invalid_argument);
}

TEST_CASE("home mix batches count full physical block coefficient holes", "[plan][gpu-homes]") {
    const BatchedLayout stored({{{0, 0, {}},
                                 {{OperatorFamily::neutral_pair, 0, 1},
                                  {OperatorFamily::neutral_pair, 0, 2},
                                  {OperatorFamily::neutral_pair, 0, 3}},
                                 {{{}, {}, 2, 2}}}});
    const auto left = gpu_home_layout(stored, stored, false, 54, 2);
    GpuHomeLayout right;
    right.elements = {0, 0};
    std::array<Word, 8> block{1, 0, 3, 1, 0, 0, 0, 0};
    ActionPlan action;
    action.mix_blocks = block.data();
    action.mix_blocks_count = 1;
    const std::array<GpuHomeMixTermView, 8> terms{
        {{0, 4}, {1, 2}, {1, -2}, {2, 3}, {0, 4}, {1, 2}, {1, -2}, {2, 3}}};
    std::array<GpuHomeMixColumnView, 2> columns{};
    for (Word i = 0; i < 2; ++i) {
        columns[i].rows = columns[i].cols = 2;
        columns[i].term_begin = 4 * i;
        columns[i].term_count = 4;
    }
    GpuHomeMixPlanView mixes;
    mixes.columns = columns.data();
    mixes.column_count = columns.size();
    mixes.terms = terms.data();
    mixes.term_count = terms.size();
    mixes.devices = 2;
    HostArena arena;
    const auto batch = mix_batches(action, mixes, left, right, 0, 32, arena);
    REQUIRE(batch.size() == 2);
    CHECK(batch[0].end == 1);
    CHECK(batch[0].elements == 4);
    REQUIRE(batch[1].work_count == 1);
    CHECK(HostExecution{}.read(batch[1].weights, batch[1].weight_count) ==
          std::vector<double>{0, 3});
    CHECK(batch[1].work[0].members == 2);
    CHECK(batch[1].work[0].pairs);
    CHECK(batch[1].work[0].column_stride == 4);
#ifndef VM_TEST_CUDA_UNAVAILABLE
    const auto device =
        vibemaquis_test::gpu_home_mix_batch_probe(action, mixes, left, right, 0, 32, arena);
    REQUIRE(device.size() == batch.size());
    for (std::size_t rank = 0; rank < batch.size(); ++rank) {
        const auto& a = device[rank];
        const auto& b = batch[rank];
        CHECK(a.end == b.end);
        CHECK(a.elements == b.elements);
        CHECK(HostExecution{}.read(a.weights, a.weight_count) ==
              HostExecution{}.read(b.weights, b.weight_count));
        REQUIRE(a.work_count == b.work_count);
        for (std::size_t i = 0; i < a.work_count; ++i) {
            CHECK(a.work[i].from == b.work[i].from);
            CHECK(a.work[i].members == b.work[i].members);
            CHECK(a.work[i].column_stride == b.work[i].column_stride);
            CHECK(a.work[i].to == b.work[i].to);
            CHECK(a.work[i].weight == b.work[i].weight);
            CHECK(a.work[i].wave == b.work[i].wave);
            CHECK(a.work[i].pairs == b.work[i].pairs);
            CHECK(a.work[i].transposed == b.work[i].transposed);
        }
    }
    CHECK_THROWS_AS(
        vibemaquis_test::gpu_home_mix_batch_probe(action, mixes, left, right, 0, 8, arena),
        std::invalid_argument);
#endif
    CHECK(mix_batches(action, mixes, left, right, batch[0].end, 32, arena)[0].end == 2);
    CHECK_THROWS_AS(mix_batches(action, mixes, left, right, 0, 8, arena), std::invalid_argument);
    CHECK_THROWS_AS(mix_batches(action, mixes, left, right, 2, 32, arena), std::invalid_argument);
}

TEST_CASE("mixed input groups count distinct blocks and remote canonical matrices",
          "[plan][gpu-homes]") {
    const BatchedLayout stored({{{1, 1, {}},
                                 {{OperatorFamily::creation, 0}, {OperatorFamily::creation, 2}},
                                 {{{0, 0, {}}, {1, 1, {}}, 1, 1}}}});
    const auto storage = gpu_home_layout(stored, stored, false, 54, 2);
    GpuHomeLayout empty;
    empty.elements = {0, 0};
    HostArena arena;
    const auto left = copy_gpu_home_layout(HostExecution{}, storage, arena),
               right = copy_gpu_home_layout(HostExecution{}, empty, arena);
    std::array<Word, 8> block{1, 0, 2, 1, 0, 0, 0, 0};
    ActionPlan action;
    action.mix_blocks = block.data();
    action.mix_blocks_count = 1;
    std::array<GpuHomeMixTermView, 3> terms{{{0, 1}, {1, 2}, {0, -1}}};
    GpuHomeMixColumnView column;
    column.rows = column.cols = 1;
    column.term_count = terms.size();
    GpuHomeMixPlanView mixes;
    mixes.devices = 2;
    mixes.column_count = 1;
    mixes.columns = &column;
    mixes.term_count = terms.size();
    mixes.terms = terms.data();
    std::vector<GpuHomeActionRemote> remotes;
    for (const auto& view : storage.members)
        if (view.owner != 0)
            remotes.push_back(
                {0, view.owner, view.offset, 1, Word(remotes.size()), view.identity.family});
    const auto local = gpu_home_mix_batch(HostExecution{}, action, mixes, left, right, 0, 0, arena,
                                          gpu_home_none, remotes.data(), Word(remotes.size()));
    CHECK(local.work_count == 1);
    column.reader = 1;
    const auto whole =
        gpu_home_mix_batch(HostExecution{}, action, mixes, left, right, 0, 1, arena, gpu_home_none);
    CHECK(whole.work_count == 1);
    HostArena retained;
    const auto compact = retain_gpu_home_mix_work(HostExecution{}, whole, retained);
    CHECK(compact.weight_count == whole.weight_count);
    CHECK(retained.bytes == whole.shape_count * sizeof(GpuHomeMixShape) +
                                whole.work_count * sizeof(GpuHomeMixWork) +
                                whole.weight_count * sizeof(double));
}

TEST_CASE("home step local planning preserves shared reductions through 128 ranks",
          "[plan][gpu-homes][step]") {
    const ReducedCharge charge{0, 0, {}};
    const OperatorIdentity scalar{OperatorFamily::normal_scalar};
    const OperatorIdentity pair{OperatorFamily::neutral_pair, 18, 22, 0};
    const OperatorIdentity extra{OperatorFamily::neutral_pair, 1, 3, 0};
    const OperatorIdentity hamiltonian{OperatorFamily::scalar_complement};
    const BatchedLayout source({{{0, 0, {}}, {scalar, pair, extra}, {{charge, charge, 2, 2}}}});
    const BatchedLayout destination({{{0, 0, {}}, {hamiltonian}, {{charge, charge, 2, 2}}}});
    const auto sources = gpu_home_layout(source, source, false, 54, 4);
    const auto targets = gpu_home_layout(destination, destination, false, 54, 4);
    Word source_class[]{0, 3, 0, 1}, block[]{0, 0}, temporary_class[]{1, 0, 1};
    Word phase[]{0, 1, 0, 2, 1, 0, 1}, weights[]{as_word(3.0), as_word(-2.0)};
    Word product[]{1, 0, 10, 2, 2, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
    Word slab[]{0, 0, 2, 2, 1, 0}, which[]{0};
    const StepGemm gemm{0, 20, 0, 2, 2, 2, 2};
    StepPlan step;
    step.in.source_classes = {source_class, 1, 4};
    step.in.source_blocks = {block, 1, 2};
    step.in.phase_a = {phase, 1, 7};
    step.in.weights = {weights, 2, 1};
    Word identities[]{Word(scalar.family), 0, 0, 0, 0, Word(pair.family), 18, 22, 0, 0,
                      Word(extra.family),  1, 3, 0, 0};
    step.source_identities = {identities, 3, 5};
    step.in.source_slabs = {slab, 1, 6};
    step.temporaries.classes = temporary_class;
    step.temporaries.blocks = block;
    step.destination.slabs = slab;
    step.destination.slab_count = 1;
    step.gemms = 1;
    step.products = product;
    step.gemm_rows = &gemm;
    step.gemm_product = which;
    step.gemm_round = which;
    step.rounds = 1;
    step.round_begin = {0};
    auto check = [&] {
        HostArena arena;
        const auto members =
            gpu_home_step_members(HostExecution{}, step.in, step.source_identities, 54, 4, arena);
        REQUIRE(members.row_count == 1);
        REQUIRE(members.term_count == 2);
        CHECK(members.terms[0].coefficient == 3);
        CHECK(members.terms[1].coefficient == -2);
        const auto a = copy_gpu_home_layout(HostExecution{}, sources, arena);
        const auto b = copy_gpu_home_layout(HostExecution{}, targets, arena);
        const auto dispatch =
            gpu_home_step_dispatch(HostExecution{}, step, members, a, b, 128, arena);
        REQUIRE(dispatch.row_count == 2);
        CHECK(dispatch.rows[0].pairs == 0);
        CHECK(dispatch.rows[1].pairs == 1);
        CHECK(dispatch.rows[0].mix_row == 0);
        CHECK(dispatch.rows[1].mix_row == 0);
        CHECK(dispatch.read_count == 0);
        for (const Word devices : {4U, 128U}) {
            const auto inputs = gpu_home_layout(source, source, false, 54, devices);
            const auto outputs = gpu_home_layout(destination, destination, false, 54, devices);
            HostArena common;
            const auto in = copy_gpu_home_layout(HostExecution{}, inputs, common);
            const auto out = copy_gpu_home_layout(HostExecution{}, outputs, common);
            const auto coefficients = gpu_home_step_members(
                HostExecution{}, step.in, step.source_identities, 54, devices, common);
            const auto raw =
                gpu_home_step_dispatch(HostExecution{}, step, coefficients, in, out, 128, common);
            const auto grouped =
                step_geometry_dispatch(HostExecution{}, step, raw, in, out, common);
            const std::vector<Word> needed(in.member_count, 1);
            const auto spans = step_source_spans(HostExecution{}, in, needed.data(), common);
            const auto full =
                step_geometry(HostExecution{}, step, coefficients, grouped, in, out, spans, common);
            const auto shared = step_complete_outputs(HostExecution{}, full, 128, common);
            REQUIRE(shared.count == 1);
            if (devices == 128) {
                CHECK(inputs.member(0, 1).owner >= 64);
                CHECK(shared.rows[0].active.contains(shared.active, inputs.member(0, 1).owner));
            }
            for (Word rank = 0; rank < devices; ++rank) {
                HostArena scratch, retained;
                const auto local = step_local_geometry(HostExecution{}, step, in, out, 54, rank,
                                                       128, scratch, retained);
                REQUIRE(local.outputs.count == shared.count);
                CHECK(local.outputs.round_count == shared.round_count);
                CHECK(local.outputs.rows[0].target.offset == shared.rows[0].target.offset);
                CHECK(local.outputs.rows[0].round == shared.rows[0].round);
                CHECK(local.outputs.rows[0].offset == shared.rows[0].offset);
                for (Word peer = 0; peer < devices; ++peer)
                    CHECK(local.outputs.rows[0].active.contains(local.outputs.active, peer) ==
                          shared.rows[0].active.contains(shared.active, peer));
                Word expected_rows = 0;
                for (Word c = 0; c < full.column_count; ++c) {
                    step_reuse_detail::RankColumn visitor{rank};
                    step_reuse_detail::visit_column(full, c, visitor);
                    expected_rows += visitor.found;
                }
                CHECK(local.geometry.dispatch.row_count == expected_rows);
                for (Word t = 0; t < local.geometry.members.term_count; ++t)
                    CHECK(local.geometry.members.terms[t].owner == rank);
                for (Word span = 0; span < local.geometry.span_count; ++span)
                    CHECK(in.blocks[local.geometry.spans[span].block].owner == rank);
                const auto tiles = step_consumer_tiles(HostExecution{}, local.geometry, 128,
                                                       local.outputs, scratch);
                CHECK((tiles.count != 0) == shared.rows[0].active.contains(shared.active, rank));
            }
        }
    };
    check();
    Word sparse_row[]{0, 2}, sparse_terms[]{0, as_word(3.0), 1, as_word(-2.0)};
    phase[1] = 0;
    step.in.a_rows = {sparse_row, 1, 2};
    step.in.a_terms = {sparse_terms, 2, 2};
    check();
    Word destination_class[]{2, 0, 1};
    Word output_weights[]{as_word(7.0)};
    Word output_phase[]{0, 1, 1, 0, 1, 1, 0, 0};
    step.destination.classes = destination_class;
    step.destination.blocks = block;
    step.in.phase_c = {output_phase, 1, 8};
    step.in.weights = {output_weights, 1, 1};
    auto check_output = [&] {
        const auto combinations = gpu_home_step_output_combinations(step);
        REQUIRE(combinations.size() == 1);
        CHECK(combinations[0].target == GpuHomeLocation{0, 1});
        REQUIRE(combinations[0].terms.size() == 1);
        CHECK(combinations[0].terms[0].first == GpuHomeLocation{0, 0});
        CHECK(combinations[0].terms[0].second == 7);
    };
    check_output();
    Word output_row[]{1, 0, 1}, output_terms[]{0, as_word(7.0)};
    output_phase[1] = 0;
    output_phase[2] = 0;
    output_phase[3] = 1;
    step.in.c_rows = {output_row, 1, 3};
    step.in.c_terms = {output_terms, 1, 2};
    check_output();
}

TEST_CASE("home mix frames retain coefficients and rebase only numerical outputs",
          "[plan][gpu-homes]") {
    HostArena retained;
    GpuHomeMixBatchView whole;
    {
        HostArena scratch;
        auto* shapes = scratch.get<GpuHomeMixShape>(3);
        auto* work = scratch.get<GpuHomeMixWork>(3);
        auto* weights = scratch.get<double>(3);
        for (Word i = 0; i < 3; ++i) {
            shapes[i] = {4 * i, 2, 2};
            work[i].to = 4 * i;
            work[i].weight = i;
            weights[i] = double(i + 1);
        }
        whole = retain_gpu_home_mix_work(HostExecution{}, {3, 12, 3, 3, 3, shapes, work, weights},
                                         retained);
    }
    const std::array<GpuHomeMixColumnView, 3> columns{
        {{.rows = 2, .cols = 2}, {.rows = 2, .cols = 2}, {.rows = 2, .cols = 2}}};
    GpuHomeMixPlanView mixes;
    mixes.column_count = 3;
    mixes.columns = columns.data();
    HostArena frame;
    const auto windows = gpu_home_mix_frames(HostExecution{}, whole, 4, frame);
    REQUIRE(windows.count == 3);
    CHECK(windows.rows[1].begin == 1);
    CHECK(windows.rows[1].end == 2);
    CHECK(windows.rows[1].base == 4);
    CHECK(windows.rows[1].elements == 4);
    CHECK(windows.columns[1] == 1);
    CHECK(whole.work[1].to - windows.rows[1].base == 0);
    CHECK(whole.weights[whole.work[1].weight] == 2);
    CHECK_THROWS_AS(gpu_home_mix_frames(HostExecution{}, whole, 3, frame), std::invalid_argument);
}

TEST_CASE("compact home aliases retain projected and strided member views", "[plan][gpu-homes]") {
    HostArena retained;
    GpuHomeLayoutView result;
    {
        const std::array<Word, 2> first{0, 2};
        const std::array<Word, 4> aliases_first{0, 2, 4, 6};
        std::array<MemberView, 2> members{};
        for (Word i = 0; i < 2; ++i) {
            members[i].present = true;
            members[i].offset = 10 + 4 * i;
        }
        GpuHomeLayoutView physical;
        physical.members = retained.get<MemberView>(2);
        HostExecution{}.copy(const_cast<MemberView*>(physical.members), members.data(),
                             Index(sizeof(members)));
        physical.slabs = 1;
        physical.member_count = 2;
        physical.slab_begin = first.data();
        auto logical = physical;
        const std::array<Word, 2> projection{1, 0};
        const std::array<GpuHomeMemberSpan, 2> spans{
            {{members[0], 10, 4, gpu_home_none, 0}, {members[0], 10, 0, 0, gpu_home_none}}};
        logical.slab_begin = aliases_first.data();
        logical.slabs = 3;
        logical.member_count = 6;
        logical.aliases = spans.data();
        logical.alias_members = projection.data();
        logical.alias_slabs = 1;
        logical.alias_count = 2;
        logical.alias_member_count = 2;
        result = retain_gpu_home_aliases(HostExecution{}, logical, physical, physical, retained);
    }
    CHECK(result.member(0, 1).offset == 14);
    CHECK(result.member(1, 1).offset == 14);
    CHECK(result.member(2, 0).offset == 14);
    CHECK(result.member(2, 1).offset == 10);
    CHECK(result.aliases[0].uniform_home == 0);
    CHECK(result.aliases[1].uniform_home == gpu_home_none);
}

TEST_CASE("mixed pipeline borrows idle action scratch before allocating buffers",
          "[plan][gpu-homes]") {
    const auto mixed = gpu_home_mix_scratch(20, 12, 8, 6);
    CHECK(mixed.allocated == 24);
    CHECK(mixed.buffers[0].region == 0);
    CHECK(mixed.buffers[1].offset == 8);
    CHECK(mixed.buffers[2].region == 1);
    CHECK(mixed.buffers[3].region == 2);
    CHECK(mixed.buffers[5].offset == 16);
    const auto borrowed = gpu_home_mix_scratch(48, 0, 8, 6);
    CHECK(borrowed.allocated == 0);
    for (Word i = 0; i < borrowed.buffers.size(); ++i) {
        CHECK(borrowed.buffers[i].region == 0);
        CHECK(borrowed.buffers[i].offset == 8 * i);
    }
    CHECK_THROWS_AS(gpu_home_mix_scratch(0, 0, 0, 4), std::invalid_argument);
}

TEST_CASE("home output batches skip local pairs and zero contributors", "[plan][gpu-homes][step]") {
    HostArena scratch, retained;
    const std::array<Word, 3> active{0, 1, 3};
    std::array<StepOutputRoute, 4> r{};
    for (auto& v : r) {
        v.target = {0, 0, 2, 3, 2, false, 1, true, {}};
        v.active = {2, 1};
    }
    r[0].direct = true;
    r[1].active = {0, 1};
    r[2].active = {1, 1};
    r[3].target.offset = 6;
    const std::array<StepCompleteRound, 2> base{{{0, 0, 6, {1, 1}, 2, 1}, {0, 1, 6, {2, 1}, 3, 1}}};
    const auto s =
        step_output_schedule(HostExecution{}, r.data(), 4, 2, active.data(), active.size(), 6, 12,
                             base.data(), base.size(), scratch, retained);
    CHECK(s.output_count == 1);
    CHECK(s.frame_count == 1);
    CHECK(s.order[0] == 3);
    const std::array<Word, 2> nodes{0, 1};
    const auto exchange = step_reduction_exchange(r, {s.order, s.output_count},
                                                  {s.frames, s.frame_count}, active, nodes);
    CHECK(exchange.peer_bytes == 48);
    CHECK(exchange.partial[0][0] == 6);
    CHECK(exchange.partial[1][0] == 6);
    auto invalid = base;
    invalid[0].first = 5;
    CHECK_THROWS_AS(step_output_schedule(HostExecution{}, r.data(), 4, 2, active.data(),
                                         active.size(), 6, 12, invalid.data(), invalid.size(),
                                         scratch, retained),
                    std::invalid_argument);
}

TEST_CASE("home output batches retain one matrix larger than either batching budget",
          "[plan][gpu-homes][step]") {
    HostArena scratch, retained;
    const std::array<Word, 1> active{3};
    std::array<StepOutputRoute, 2> routes{};
    routes[0].target = {0, 0, 2, 3, 2, false, 1, true, {}};
    routes[1].target = {0, 6, 1, 2, 1, false, 1, true, {}};
    routes[0].active = routes[1].active = {0, 1};
    std::array<StepCompleteRound, 2> base{{{0, 0, 6, {0, 1}, 0, 1}, {0, 1, 2, {0, 1}, 1, 1}}};
    const auto schedule =
        step_output_schedule(HostExecution{}, routes.data(), 2, 2, active.data(), active.size(), 2,
                             4, base.data(), base.size(), scratch, retained);
    REQUIRE(schedule.frame_count == 2);
    CHECK(schedule.frames[0].elements == 6);
    CHECK(schedule.frames[1].elements == 2);
    const std::array<Word, 2> nodes{0, 1};
    const auto exchange =
        step_reduction_exchange(routes, {schedule.order, schedule.output_count},
                                {schedule.frames, schedule.frame_count}, active, nodes);
    CHECK(exchange.partial[1][0] == 6);
    CHECK(exchange.partial[1][1] == 2);
    CHECK(exchange.receive[0][0] == 6);
    CHECK(exchange.peer_bytes == 8 * sizeof(double));
    base[0].count = 2;
    CHECK_THROWS_AS(step_output_schedule(HostExecution{}, routes.data(), 2, 2, active.data(),
                                         active.size(), 2, 4, base.data(), base.size(), scratch,
                                         retained),
                    std::invalid_argument);
}

TEST_CASE("home step contributor sets schedule 128 devices deterministically",
          "[plan][gpu-homes][step]") {
    constexpr Word devices = 128;
    const std::array<std::vector<Word>, 4> members{
        {{0, 63, 64, 95, 127}, {0, 63, 64, 95, 127}, {127}, {1, 64, 65, 127}}};
    std::array<Word, 8> active{};
    std::array<StepOutputRoute, 4> routes{};
    std::array<StepCompleteRound, 4> base{};
    for (Word i = 0; i < routes.size(); ++i) {
        for (const Word rank : members[i])
            active[2 * i + rank / 64] |= Word{1} << (rank % 64);
        routes[i].target = {i < 2 ? Word{64} : Word{127}, i * 6, 2, 3, 2, false, 1, true, {}};
        routes[i].active = {2 * i, 2};
        base[i] = {routes[i].target.owner, i % 2, 6, routes[i].active, i, 1};
        CHECK(routes[i].active.count(active.data()) == members[i].size());
        for (Word rank = 0; rank < devices; ++rank)
            CHECK(routes[i].active.contains(active.data(), rank) ==
                  (std::find(members[i].begin(), members[i].end(), rank) != members[i].end()));
    }
    HostArena scratch, retained;
    const auto schedule =
        step_output_schedule(HostExecution{}, routes.data(), routes.size(), devices, active.data(),
                             active.size(), 6, 12, base.data(), base.size(), scratch, retained);
    REQUIRE(schedule.frame_count == 2);
    CHECK(schedule.output_count == 3);
    CHECK(schedule.frames[0].elements == 12);
    CHECK(schedule.frames[0].count == 2);
    CHECK(routes[schedule.order[schedule.frames[1].first]].target.owner == 127);
    CHECK(schedule.order[2] == 3);
    std::vector<Word> nodes(devices);
    for (Word rank = 0; rank < devices; ++rank)
        nodes[rank] = 100 + rank / 4;
    const auto exchange =
        step_reduction_exchange(routes, {schedule.order, schedule.output_count},
                                {schedule.frames, schedule.frame_count}, active, nodes);
    Word direct_bytes = 0;
    for (Word i = 0; i < routes.size(); ++i)
        direct_bytes += (routes[i].active.count(active.data()) - 1) * 6 * sizeof(double);
    CHECK(exchange.peer_bytes == direct_bytes);
    CHECK(direct_bytes == 528);
    CHECK(exchange.inter_bytes < direct_bytes);
    routes[0].active.words = 3;
    CHECK_THROWS_AS(step_output_schedule(HostExecution{}, routes.data(), routes.size(), devices,
                                         active.data(), active.size(), 6, 12, base.data(),
                                         base.size(), scratch, retained),
                    std::invalid_argument);
}

TEST_CASE("step work follows compute dependencies rather than cache transfer batches", "[plan]") {
    using namespace vibemaquis::plan;
    const std::array<StepCompleteRound, 3> rounds{{{.first = 0}, {.first = 1}, {.first = 2}}};
    const std::array<Word, 3> frames{0, 1, gpu_home_none};
    StepConsumerTiles tiles;
    tiles.outputs.rounds = rounds.data();
    StepOutputSchedule outputs;
    outputs.round = frames.data();
    const auto frame = [&](Word kind, Word reference) {
        return step_reuse_detail::work_frame(tiles, outputs, {0, kind, reference, 0, 0});
    };
    CHECK(frame(StepWorkRange::single, 7) == gpu_home_none);
    CHECK(frame(StepWorkRange::single, 19) == gpu_home_none);
    CHECK(frame(StepWorkRange::local, 0) == gpu_home_none);
    CHECK(frame(StepWorkRange::reduction, 0) == 0);
    CHECK(frame(StepWorkRange::reduction, 1) == 1);
    CHECK(frame(StepWorkRange::reduction, 2) == gpu_home_none);
}

TEST_CASE("boundary reduction frames batch 128 ranks with rotating physical-node aggregates",
          "[plan][gpu-homes][step][reduction]") {
    constexpr Word devices = 128, count = 96, capacity = 128;
    std::vector<Word> nodes(devices), active(count * 2);
    std::vector<StepOutputRoute> routes(count);
    std::vector<StepCompleteRound> base(count);
    for (Word rank = 0; rank < devices; ++rank)
        nodes[rank] = 101 + 7 * ((rank / 4 + 9) % 32);
    for (Word c = 0; c < count; ++c) {
        for (Word rank = 0; rank < devices; ++rank)
            if ((rank + c) % 11)
                active[c * 2 + rank / 64] |= Word{1} << (rank % 64);
        routes[c].target = {0, 10 * c, 2, 2, 5, false, 1, true, {}};
        routes[c].active = {2 * c, 2};
        base[c] = {0, c % 2, 4, routes[c].active, c, 1};
    }
    HostArena scratch, retained;
    const auto schedule =
        step_output_schedule(HostExecution{}, routes.data(), count, devices, active.data(),
                             active.size(), 4, capacity, base.data(), count, scratch, retained);
    REQUIRE(schedule.frame_count == 3);
    const auto exchange =
        step_reduction_exchange(routes, {schedule.order, schedule.output_count},
                                {schedule.frames, schedule.frame_count}, active, nodes);
    Word groups = 0, local_groups = 0;
    for (const auto& frame : exchange.wire.frames)
        groups += frame.batches.size();
    CHECK(groups < count);
    for (Word rank = 0; rank < devices; ++rank) {
        const auto local = step_local_reduction(
            exchange, routes, {schedule.order, schedule.output_count}, {schedule.round, count},
            {schedule.offset, count}, {schedule.frames, schedule.frame_count}, rank);
        for (const auto& round : local.rounds)
            local_groups += round.batches.size();
        CHECK(local.partial[0] + local.partial[1] + local.receive[0] + local.receive[1] +
                  local.send <=
              5 * capacity);
        for (const auto& output : local.outputs)
            CHECK(output.target.owner == rank);
    }
    CAPTURE(groups, local_groups);
    std::set<std::tuple<Word, Word, Word>> inter;
    std::map<Word, std::set<Word>> leaders;
    const auto value = [](Word rank, Word column, Word element) {
        return double(1000 * rank + 10 * column + element);
    };
    for (Word f = 0; f < schedule.frame_count; ++f) {
        const auto frame = schedule.frames[f];
        std::vector<std::vector<double>> partial(devices, std::vector<double>(frame.elements));
        std::vector<std::vector<double>> send(devices, std::vector<double>(capacity));
        std::vector<std::array<std::vector<double>, 2>> receive(devices);
        for (auto& slots : receive)
            for (auto& slot : slots)
                slot.resize(capacity);
        for (Word c = frame.first; c < frame.first + frame.count; ++c)
            for (Word rank = 0; rank < devices; ++rank)
                if (routes[c].active.contains(active.data(), rank))
                    for (Word i = 0; i < 4; ++i)
                        partial[rank][exchange.wire.columns[c].offset + i] = value(rank, c, i);
        for (const auto batch : exchange.wire.frames[f].batches) {
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = exchange.wire.packets[p];
                for (Word r = exchange.wire.first[p]; r < exchange.wire.first[p + 1]; ++r) {
                    const auto run = exchange.wire.runs[r];
                    const auto column = exchange.wire.columns[run.column];
                    std::copy_n(partial[packet.source].data() + column.offset, 4,
                                send[packet.source].data() + packet.send + run.offset);
                    if (packet.level) {
                        CHECK(inter.emplace(f, run.column, nodes[packet.source]).second);
                        leaders[nodes[packet.source]].insert(packet.source);
                    }
                }
            }
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = exchange.wire.packets[p];
                std::copy_n(send[packet.source].data() + packet.send, packet.elements,
                            receive[packet.target][packet.receive_slot].data() + packet.receive);
            }
            for (Word p = batch.first; p < batch.end; ++p) {
                const auto packet = exchange.wire.packets[p];
                for (Word r = exchange.wire.first[p]; r < exchange.wire.first[p + 1]; ++r) {
                    const auto run = exchange.wire.runs[r];
                    const auto column = exchange.wire.columns[run.column];
                    for (Word i = 0; i < 4; ++i)
                        partial[packet.target][column.offset + i] +=
                            receive[packet.target][packet.receive_slot]
                                   [packet.receive + run.offset + i];
                }
            }
        }
        for (Word c = frame.first; c < frame.first + frame.count; ++c)
            for (Word i = 0; i < 4; ++i) {
                double expected = 0;
                for (Word rank = 0; rank < devices; ++rank)
                    if (routes[c].active.contains(active.data(), rank))
                        expected += value(rank, c, i);
                CHECK(partial[0][exchange.wire.columns[c].offset + i] == expected);
            }
    }
    for (const auto& [node, ranks] : leaders) {
        CAPTURE(node);
        CHECK(ranks.size() > 1);
    }
    CHECK(exchange.inter_bytes < exchange.peer_bytes);
    INFO("old rounds/groups=" << count << "; new rounds=" << schedule.frame_count
                              << "; groups=" << groups << "; local group calls=" << local_groups);
    CHECK(groups == 54);
    auto invalid = routes;
    invalid[0].target.owner = devices;
    CHECK_THROWS_AS(step_reduction_exchange(invalid, {schedule.order, schedule.output_count},
                                            {schedule.frames, schedule.frame_count}, active, nodes),
                    std::invalid_argument);
    invalid = routes;
    invalid[0].active.words = 3;
    CHECK_THROWS_AS(step_reduction_exchange(invalid, {schedule.order, schedule.output_count},
                                            {schedule.frames, schedule.frame_count}, active, nodes),
                    std::invalid_argument);
}

TEST_CASE("matrix gather routes tile many stretches in one immutable batch",
          "[plan][gpu-homes][routes]") {
    GpuHomeCopyRoutes routes;
    std::vector<GpuHomeMatrixRoute> copies;
    for (Word i = 0; i < 96; ++i)
        copies.push_back({i % 2, 22, {i * 10000, i * 10000, 5003, 1, 5003, 5003}});
    const auto batch = routes.append(copies);
    CHECK(batch.count == 96);
    CHECK(batch.tiles == 192);
    CHECK(routes.first.size() == 97);
    for (Word i = 0; i < routes.first.size(); ++i)
        CHECK(routes.first[i] == 2 * i);
    CHECK(routes.append({}).tiles == 0);
    copies[0].copy.to_stride = 1;
    CHECK_THROWS_AS(routes.append(copies), std::invalid_argument);
    copies[0].copy.to_stride = 5003;
    copies[0].copy.from = gpu_home_none;
    CHECK_THROWS_AS(routes.append(copies), std::invalid_argument);
}

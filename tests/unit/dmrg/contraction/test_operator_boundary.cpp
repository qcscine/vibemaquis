#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/plan/action_plan.hpp"
#include "dmrg/plan/step_host.hpp"
#include "dmrg/run/planned_sweep.hpp"
#include "dmrg/run/su2_sweep_driver.hpp"
#include "dmrg/run/transition.hpp"
#include "generic_contraction_oracle.hpp"
#include "generic_mpo_oracle.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"
#include "su2_coupling_reference.hpp"
#include "vibemaquis_dense_test_utils.hpp"
#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#endif
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/operator_boundary.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "execution/task_executor.hpp"

#include "canonical_projection.hpp"
#include "dmrg/tensor/ci_deas.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "io/fcidump.hpp"
#include "linalg/shared_factorization.hpp"
#include "mpo.hpp"
#include "solver/local_eigensolver.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using namespace vibemaquis;
using Catch::Matchers::WithinAbs;

std::vector<TaggedTerm> without_core(std::span<const TaggedTerm> terms) {
    std::vector<TaggedTerm> result;
    for (const auto& term : terms)
        if (term.topology != IntegralTopology::core)
            result.push_back(term);
    return result;
}

std::shared_ptr<const BoundaryCoefficientPlan>
make_plan(std::span<const PG> irreps, std::span<const TaggedTerm> terms,
          std::shared_ptr<vm::execution::TaskExecutor> executor = {}) {
    return std::make_shared<BoundaryCoefficientPlan>(irreps, terms, executor);
}

std::vector<ReducedIndex> physical_indices(std::span<const PG> irreps) {
    std::vector<ReducedIndex> result;
    result.reserve(irreps.size());
    for (const auto irrep : irreps)
        result.push_back(LocalAlgebra(irrep).physical_index());
    return result;
}

} // namespace

TEST_CASE("factorization execution consumes the planned provider assignment",
          "[su2-algebra][operator-boundary][memory]") {
    struct Provider final : DenseFactorizationProvider {
        bool accepts(std::size_t rows, std::size_t cols) const override {
            return std::min(rows, cols) >= 2U;
        }
        DenseSvd svd(const DenseMatrix<double>&) const override { return {}; }
        DenseQr qr(DenseMatrix<double>) const override { return {}; }
    };
    const std::array<Provider, 4U> lanes{};
    const std::array<const DenseFactorizationProvider*, 4U> providers{&lanes[0], &lanes[1],
                                                                      &lanes[2], &lanes[3]};
    const std::array<std::size_t, 6U> items{0U, 1U, 2U, 3U, 4U, 5U};
    const auto shape = [](std::size_t item) { return std::pair{item + 1U, item + 2U}; };
    const auto schedule = schedule_factorizations(items, providers, shape);
    REQUIRE(schedule.host == std::vector<std::size_t>{0U});
    std::array<const DenseFactorizationProvider*, 6U> actual{};
    (void)factorize_shared(items, providers, nullptr, shape,
                           [&](std::size_t item, const DenseFactorizationProvider* provider) {
                               actual[item] = provider;
                           });
    REQUIRE(actual[0] == nullptr);
    for (std::size_t lane = 0U; lane < lanes.size(); ++lane) {
        REQUIRE_FALSE(schedule.device[lane].empty());
        for (const auto item : schedule.device[lane])
            REQUIRE(actual[item] == providers[lane]);
    }
}

TEST_CASE("three-factor tree change is orthogonal", "[su2-algebra][operator-boundary]") {
    constexpr std::array ranks{0, 2};
    for (const int left : ranks)
        for (const int other : ranks) {
            double overlap = 0.0;
            for (const int right : ranks)
                overlap += canonical_three_factor_recoupling(1, 1, 1, left, right, 1) *
                           canonical_three_factor_recoupling(1, 1, 1, other, right, 1);
            REQUIRE_THAT(overlap, WithinAbs(left == other ? 1.0 : 0.0, 2.0e-14));
        }
}

TEST_CASE("frozen cut projection covers every K4 lowering shape",
          "[su2-algebra][operator-boundary]") {
    const std::vector<PG> irreps{PG{0}, PG{1}, PG{2}, PG{3}};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l)
                    for (const auto& term : lower_two_body(4U, irreps, i, j, k, l, 1.0))
                        for (std::size_t cut = 0U; cut <= irreps.size(); ++cut) {
                            const auto frozen = project_tagged_path(term, cut, irreps);
                            const auto compiler = project_canonical_tagged_path(term, cut, irreps);
                            CAPTURE(i, j, k, l, cut);
                            REQUIRE(frozen.size() == compiler.size());
                            for (std::size_t edge = 0U; edge < frozen.size(); ++edge) {
                                REQUIRE(frozen[edge].two_rank == compiler[edge].two_rank);
                                REQUIRE(frozen[edge].left_path == compiler[edge].left_path);
                                REQUIRE(frozen[edge].right_path == compiler[edge].right_path);
                                REQUIRE_THAT(frozen[edge].weight,
                                             WithinAbs(compiler[edge].weight, 1.0e-15));
                            }
                        }

    TaggedTerm uncovered;
    uncovered.coefficient = 1.0;
    uncovered.topology = IntegralTopology::two_body_four_distinct;
    uncovered.factor_count = 5U;
    const std::vector<PG> six_irreps(6U, PG{});
    REQUIRE_THROWS_AS(project_tagged_path(uncovered, 3U, six_irreps), std::out_of_range);
    REQUIRE_THROWS_AS(three_factor_recoupling(3, 1, 1, 2, 0, 1), std::out_of_range);
}

TEST_CASE("structural scales are correctly rounded frozen constants",
          "[su2-algebra][operator-boundary]") {
    // In the frozen projection every transition scale is exactly 1 and a closure differs
    // from 1 only by the onsite outside-pair normalization sqrt(2)^(+-1).
    const std::vector<PG> irreps{PG{0}, PG{1}, PG{2}, PG{3}};
    constexpr std::array families{ScaleFamily::left_single,   ScaleFamily::right_single,
                                  ScaleFamily::left_scalar,   ScaleFamily::left_closure,
                                  ScaleFamily::right_closure, ScaleFamily::right_scalar};
    constexpr std::array outsides{OutsidePair::distinct, OutsidePair::onsite_neutral,
                                  OutsidePair::onsite_charge};
    std::array<std::size_t, families.size()> found{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                for (int l = 0; l < 4; ++l)
                    for (const auto& term : lower_two_body(4U, irreps, i, j, k, l, 1.0))
                        for (std::size_t family = 0U; family < families.size(); ++family)
                            for (std::size_t outer = 0U; outer <= irreps.size(); ++outer)
                                for (std::size_t inner = 0U; inner <= irreps.size(); ++inner)
                                    for (const auto outside : outsides) {
                                        std::vector<StructuralScale> rows;
                                        try {
                                            rows = structural_scales(families[family], term, outer,
                                                                     inner, irreps, outside);
                                        } catch (const std::logic_error&) {
                                            continue;
                                        }
                                        ++found[family];
                                        for (const auto& row : rows) {
                                            CAPTURE(i, j, k, l, family, outer, inner, row.scale);
                                            REQUIRE((row.scale == 1.0 ||
                                                     ((family == 3U || family == 4U) &&
                                                      outside != OutsidePair::distinct &&
                                                      (row.scale == std::sqrt(2.0) ||
                                                       row.scale == std::sqrt(0.5)))));
                                        }
                                    }
    for (const auto count : found)
        REQUIRE(count > 0U);
}

namespace {

// Legal bonds of dimension up to `dimension`, with every `drop`-th sector of each
// interior bond removed, as truncation leaves them.
// Random sites on `bonds`. Tensor construction prunes unreachable sectors; consecutive
// tensors must agree on their shared bond, so the bonds prune to a fixed point.
std::vector<MpsTensor> mps_on_bonds(std::span<const ReducedIndex> physical,
                                    std::vector<ReducedIndex> bonds, std::uint64_t seed) {
    std::vector<MpsTensor> sites;
    for (bool changed = true; changed;) {
        sites.clear();
        for (std::size_t site = 0U; site < physical.size(); ++site)
            sites.emplace_back(physical[site], bonds[site], bonds[site + 1U]);
        changed = false;
        for (std::size_t cut = 0U; cut < bonds.size(); ++cut) {
            ReducedIndex shared;
            for (const auto& sector : bonds[cut].sectors()) {
                const bool left = cut == 0U || sites[cut - 1U].right_index().find(sector.charge);
                const bool right =
                    cut == sites.size() || sites[cut].left_index().find(sector.charge);
                if (left && right)
                    shared.insert(sector.charge, sector.reduced_dimension);
            }
            changed |= shared.size() != bonds[cut].size();
            bonds[cut] = shared;
        }
    }
    for (std::size_t site = 0U; site < sites.size(); ++site)
        sites[site].fill_random(seed + site);
    return sites;
}

std::vector<MpsTensor> truncated_mps(std::span<const ReducedIndex> physical, ReducedCharge target,
                                     std::size_t dimension, std::size_t drop, std::uint64_t seed) {
    auto bonds = make_charge_legal_bonds(physical, target, dimension);
    for (std::size_t cut = 1U; drop != 0U && cut + 1U < bonds.size(); ++cut) {
        ReducedIndex kept;
        std::size_t ordinal = 0U;
        for (const auto& sector : bonds[cut].sectors())
            if (bonds[cut].size() == 1U || ordinal++ % drop != drop - 1U)
                kept.insert(sector.charge, sector.reduced_dimension);
        bonds[cut] = kept;
    }
    return mps_on_bonds(physical, std::move(bonds), seed);
}

} // namespace

namespace {

class GenericPairAction {
public:
    GenericPairAction(std::span<const MpsTensor> mps, std::span<const PG> irreps, std::size_t first,
                      std::span<const TaggedTerm> terms)
        : shape_(mps[first], mps[first + 1U]), basis_(shape_),
          mpo_(build_mpo(mps.size(), without_core(terms))) {
        for (const auto irrep : irreps)
            algebra_.emplace_back(irrep);
        left_ = Boundary::identity(mps.front().left_index(), mpo_.tensors.front().left_dimension());
        right_ =
            Boundary::identity(mps.back().right_index(), mpo_.tensors.back().right_dimension());
        for (std::size_t site = 0U; site < first; ++site)
            left_ =
                left_boundary_step(mps[site], mps[site], left_, mpo_.tensors[site], algebra_[site]);
        for (std::size_t site = mps.size(); site-- > first + 2U;)
            right_ = right_boundary_step(mps[site], mps[site], right_, mpo_.tensors[site],
                                         algebra_[site]);
        action_.emplace(shape_, left_, right_, mpo_.tensors[first], mpo_.tensors[first + 1U],
                        algebra_[first], algebra_[first + 1U]);
        diagonal_.resize(basis_.scalar_size());
        std::vector<double> input(diagonal_.size()), output(diagonal_.size());
        for (std::size_t i = 0U; i < input.size(); ++i) {
            input[i] = 1.0;
            apply_pair(input, output);
            diagonal_[i] = output[i];
            input[i] = 0.0;
        }
    }
    void apply_pair(std::span<const double> input, std::span<double> output) const {
        auto sequential = shape_.clone();
        basis_.to_sequential(input, sequential);
        const auto applied = action_->apply(sequential);
        basis_.from_sequential(applied, output);
    }
    const std::vector<double>& pair_diagonal() const { return diagonal_; }

private:
    TwoSiteTensor shape_;
    Su2PairCoupledBasis basis_;
    TaggedMpo mpo_;
    std::vector<LocalAlgebra> algebra_;
    Boundary left_, right_;
    std::optional<Su2TwoSiteProblem> action_;
    std::vector<double> diagonal_;
};

std::vector<TaggedTerm> dense_test_terms(std::span<const PG> irreps, std::size_t n) {
    std::vector<TaggedTerm> terms = lower_core(irreps.size(), irreps, 0.013);
    const auto append = [&](std::vector<TaggedTerm> addition) {
        terms.insert(terms.end(), std::make_move_iterator(addition.begin()),
                     std::make_move_iterator(addition.end()));
    };
    const int size = static_cast<int>(n);
    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j) {
            const int one_ordinal = i * size + j;
            append(lower_one_body(irreps.size(), irreps, i, j,
                                  (one_ordinal & 1 ? -1.0 : 1.0) * (one_ordinal + 1) * 2.0e-4));
            for (int k = 0; k < size; ++k)
                for (int l = 0; l < size; ++l) {
                    const int ordinal = ((i * size + j) * size + k) * size + l;
                    append(lower_two_body(irreps.size(), irreps, i, j, k, l,
                                          (ordinal & 1 ? -1.0 : 1.0) * (ordinal + 1) * 1.0e-5));
                }
        }
    return terms;
}

} // namespace

TEST_CASE("pair coefficient rows preserve input summation order and sorted keys",
          "[operator-boundary]") {
    const std::vector<PG> irreps(6U);
    // Include a centre site: two-block pairs now use the resident complementary environment.
    auto terms = lower_two_body(irreps.size(), irreps, 0, 1, 3, 5, 1.0);
    const auto originals = terms;
    for (const double scale : {1.0e16, -1.0e16, -1.0})
        for (auto term : originals) {
            term.coefficient *= scale;
            terms.push_back(std::move(term));
        }
    using Key = std::pair<PairComplementKey, PairKey>;
    std::map<Key, double> expected;
    for (const auto& term : terms) {
        const BoundaryCoefficientPlan single(irreps, {&term, 1U});
        for (const auto& entry : single.normal_pair_expansions(false, 2U))
            expected[{entry.external, entry.internal}] += entry.coefficient;
    }
    std::erase_if(expected, [](const auto& entry) { return entry.second == 0.0; });
    REQUIRE_FALSE(expected.empty());
    const BoundaryCoefficientPlan plan(irreps, terms);
    const auto actual = plan.normal_pair_expansions(false, 2U);
    REQUIRE(actual.size() == expected.size());
    auto entry = expected.begin();
    for (const auto& row : actual) {
        REQUIRE(row.external == entry->first.first);
        REQUIRE(row.internal == entry->first.second);
        REQUIRE(std::bit_cast<std::uint64_t>(row.coefficient) ==
                std::bit_cast<std::uint64_t>(entry->second));
        ++entry;
    }
}

TEST_CASE("planned sweeps act as the generic MPO oracle on every bond",
          "[plan][planned-sweep][operator-boundary]") {
    const std::array irreps_by_case{std::vector<PG>(4U, PG{}),
                                    std::vector<PG>{PG{0}, PG{1}, PG{1}, PG{0}},
                                    std::vector<PG>(5U, PG{})};
    // One device; three with packed operands, small chunks and destination rounds; two; four; two
    // and three folding every dense phase-A item that fits (with small rounds).
    const std::array options{
        HostPlannedOptions{},
        HostPlannedOptions{.devices = 3U, .chunk_elements = 64U, .step_round_elements = 40U},
        HostPlannedOptions{.devices = 2U},
        HostPlannedOptions{.devices = 4U},
        HostPlannedOptions{.devices = 2U, .step_fold_every_fit = true},
        HostPlannedOptions{.devices = 3U, .step_round_elements = 40U, .step_fold_every_fit = true}};
    std::uint64_t seed = 20260928U;
    for (const auto& irreps : irreps_by_case) {
        const auto physical = physical_indices(irreps);
        const ReducedCharge target{0, 4, PG{}};
        const auto terms = dense_test_terms(irreps, irreps.size());
        const auto coefficients = make_plan(irreps, terms);
        for (const auto& [dimension, drop] :
             {std::pair<std::size_t, std::size_t>{8U, 0U}, {6U, 3U}, {5U, 2U}}) {
            CAPTURE(dimension, drop);
            const auto mps = truncated_mps(physical, target, dimension, drop, seed++);
            for (std::size_t o = 0U; o < options.size(); ++o)
                for (const bool rightward : {true, false}) {
                    CAPTURE(o, rightward);
                    HostPlannedBackend backend(options[o]);
                    PlannedSweep sweep(coefficients, irreps, terms, mps, backend, rightward,
                                       nullptr);
                    sweep.start_sweep(mps, rightward);
                    const std::size_t bonds = irreps.size() - 1U;
                    for (std::size_t b = 0U; b < bonds; ++b) {
                        const auto first = rightward ? b : bonds - 1U - b;
                        CAPTURE(first);
                        const GenericPairAction problem(mps, irreps, first, terms);
                        const Su2PairCoupledBasis basis(TwoSiteTensor(mps[first], mps[first + 1U]));
                        sweep.prepare(first, rightward, basis);
                        std::vector<double> input(basis.scalar_size()), expected(input.size()),
                            actual(input.size());
                        for (std::size_t i = 0U; i < input.size(); ++i)
                            input[i] = std::sin(0.37 * static_cast<double>(i) + 0.11);
                        problem.apply_pair(input, expected);
                        backend.apply(input, actual);
                        const auto diagonal = backend.diagonal();
                        for (std::size_t i = 0U; i < actual.size(); ++i) {
                            REQUIRE(std::abs(actual[i] - expected[i]) <=
                                    1e-12 * (1.0 + std::abs(expected[i])));
                            REQUIRE(std::abs(diagonal[i] - problem.pair_diagonal()[i]) <=
                                    1e-12 * (1.0 + std::abs(problem.pair_diagonal()[i])));
                        }
                        sweep.advance(mps, first, rightward);
                    }
                }
        }
    }
}

TEST_CASE("weighted groups with conflicting block costs use one mix and match the MPO oracle",
          "[plan][operator-boundary][mix]") {
    const std::vector<PG> irreps(6U);
    const auto physical = physical_indices(irreps);
    const auto mps = truncated_mps(physical, ReducedCharge{0, 6, PG{}}, 16U, 0U, 20261101U);
    const auto terms = dense_test_terms(irreps, irreps.size());
    const auto coefficients = make_plan(irreps, terms);
    const std::size_t first = 2U;
    const auto boundary = [&](bool right) {
        BatchedSweep sweep(coefficients, irreps, mps, right);
        auto state = batched_vacuum_state(*coefficients, mps, right);
        while (sweep.cut() != (right ? first + 2U : first)) {
            const auto& site = mps[right ? sweep.cut() - 1U : sweep.cut()];
            const auto step = sweep.planner_step(site, sweep.symbolic_step());
            const auto values = batched_site_values(site);
            auto result = plan::run_planned_step_host(step.words.data(), step.words.size(),
                                                      values.data(), nullptr, state.values.data(),
                                                      1U, 1U << 20U, 1U << 20U, false, nullptr);
            auto full = batched_step_destination(*step.step, step.skeleton, result.classes,
                                                 result.blocks, result.slabs);
            const auto kept = batched_step_kept(*step.step, step.skeleton);
            state.values = kept.empty()
                               ? std::move(result.destination)
                               : expand_batched_adjoint(compile_batched_adjoint_expansion(
                                                            trim_batched_layout(full, kept), full,
                                                            *coefficients, right, true),
                                                        result.destination);
            state.layout = std::move(full);
            sweep.advance(state.layout);
        }
        return state;
    };
    const auto left = boundary(false), right = boundary(true);
    const Su2PairCoupledBasis basis(TwoSiteTensor(mps[first], mps[first + 1U]));
    const auto residuals = boundary_detail::centre_residuals(terms, irreps.size());
    const auto templates = plan_batched_action_templates(left.layout, right.layout, irreps, first,
                                                         residuals[first], coefficients.get());
    const auto words = batched_action_planner_words(templates, left.layout, right.layout, basis,
                                                    irreps, first, 64U, 1U);
    std::map<plan::Word, plan::Table> sections;
    for (std::size_t i = 1U; i < words.size();) {
        sections[words[i]] = {words.data() + i + 3U, plan::Index(words[i + 1U]),
                              plan::Index(words[i + 2U])};
        i += 3U + words[i + 1U] * words[i + 2U];
    }
    plan::action_detail::Templates in;
    in.groups = sections[2];
    in.supers = sections[14];
    for (std::size_t side = 0U; side < 2U; ++side) {
        in.classes[side] = sections[8U + 3U * side];
        in.blocks[side] = sections[9U + 3U * side];
        in.slabs[side] = sections[10U + 3U * side];
    }
    std::vector<plan::Word> order(static_cast<std::size_t>(in.supers.count));
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), plan::action_detail::SuperBefore{in.supers.rows});
    in.super_order = order.data();
    plan::HostArena arena;
    const auto action =
        plan::plan_action(plan::HostExecution{}, words.data(), plan::Index(words.size()), arena);
    std::size_t conflicting = 0U;
    for (plan::Index g = 0; g < in.groups.count; ++g) {
        const auto* group = in.groups.rows + g * plan::action_detail::group_words;
        if (group[5] != 0U)
            continue;
        const auto lc = plan::action_detail::class_of(in, 0, group[0]);
        const auto rc = plan::action_detail::class_of(in, 1, group[1]);
        unsigned preferences = 0U;
        for (plan::Index r = 0; r < rc.blocks; ++r)
            for (plan::Index l = 0; l < lc.blocks; ++l) {
                const auto* ls = plan::action_detail::slab_of(
                    in, 0, plan::action_detail::block_of(in, 0, lc, l)[0]);
                const auto* rs = plan::action_detail::slab_of(
                    in, 1, plan::action_detail::block_of(in, 1, rc, r)[0]);
                if (plan::action_detail::shares(in, ls, rs)) {
                    const auto cost = plan::action_detail::mix_costs(in, group, ls, rs);
                    preferences |= cost.left < cost.right ? 2U : 1U;
                }
            }
        unsigned used = 0U;
        for (plan::Index b = 0; b < action.mix_blocks_count; ++b)
            for (unsigned side = 0U; side < 2U; ++side)
                if (action.mix_blocks[b * plan::action_detail::mix_block_words + 7] ==
                    sections[4].rows[(group[16] + side) * plan::action_detail::mix_words + 4])
                    used |= 1U << side;
        CHECK((preferences == 0U ? used == 0U : used == 1U || used == 2U));
        conflicting += preferences == 3U ? 1U : 0U;
    }
    REQUIRE(conflicting > 0U);
    const GenericPairAction reference(mps, irreps, first, terms);
    std::vector<double> input(basis.scalar_size()), expected(input.size()), actual(input.size());
    for (std::size_t i = 0U; i < input.size(); ++i)
        input[i] = std::sin(0.37 * static_cast<double>(i) + 0.11);
    reference.apply_pair(input, expected);
    HostPlannedBackend host;
    host.prepare(words, host.load(left.values), host.load(right.values), basis);
    host.apply(input, actual);
    const auto check = [&](const auto& output, const auto& diagonal) {
        for (std::size_t i = 0U; i < input.size(); ++i) {
            CHECK_THAT(output[i], WithinAbs(expected[i], 1e-11));
            CHECK_THAT(diagonal[i], WithinAbs(reference.pair_diagonal()[i], 1e-11));
        }
    };
    check(actual, host.diagonal());
#ifndef VM_TEST_CUDA_UNAVAILABLE
    GpuPlannedBackend gpu({resolve_cuda_devices({}).front()}, nullptr);
    gpu.prepare(words, gpu.load(left.values), gpu.load(right.values), basis);
    gpu.apply(input, actual);
    check(actual, gpu.diagonal());
#endif
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("planned sweeps on the host and on GPU devices give the same actions",
          "[plan][planned-sweep][cuda]") {
    // One GPU, and three when there are (a rank per GPU: NCCL takes no GPU twice).
    const auto visible = resolve_cuda_devices({});
    std::vector<std::vector<std::size_t>> device_lists{{visible.front()}};
    if (visible.size() >= 3U)
        device_lists.push_back({visible[0], visible[1], visible[2]});
    const std::array irreps_by_case{std::vector<PG>(5U, PG{}),
                                    std::vector<PG>{PG{0}, PG{1}, PG{1}, PG{0}, PG{0}}};
    std::uint64_t seed = 20261024U;
    for (const auto& irreps : irreps_by_case) {
        const auto physical = physical_indices(irreps);
        const auto terms = dense_test_terms(irreps, irreps.size());
        const auto coefficients = make_plan(irreps, terms);
        const auto mps = mps_on_bonds(
            physical, make_charge_legal_bonds(physical, ReducedCharge{0, 4, PG{}}, 8U), seed++);
        // Each device list: stored states in host memory (0), beyond eight bytes there in files
        // (2), small action chunks (3), and folding every dense phase-A item that fits (4).
        for (const auto& devices : device_lists)
            for (const int tiered : {0, 2, 3, 4}) {
                CAPTURE(devices.size(), tiered);
                const std::size_t budget = tiered == 2 ? 8U : 0U;
                const bool fold = tiered == 4;
                for (const bool rightward : {true, false}) {
                    CAPTURE(rightward);
                    auto host_owned = std::make_unique<HostPlannedBackend>(
                        HostPlannedOptions{.host_budget = budget,
                                           .scratch_dir = std::filesystem::temp_directory_path(),
                                           .step_fold_every_fit = fold});
                    auto* host_backend = host_owned.get();
                    PlannedSweep host(coefficients, irreps, terms, mps, *host_owned, rightward,
                                      nullptr);
                    // tiered 3: chunks of 64 elements (many per action).
                    auto backend = std::make_unique<GpuPlannedBackend>(
                        devices, nullptr, budget, tiered == 3 ? 64U : 0U, fold,
                        std::filesystem::temp_directory_path());
                    auto* gpu_backend = backend.get();
                    PlannedSweep gpu(coefficients, irreps, terms, mps, *backend, rightward,
                                     nullptr);
                    host.start_sweep(mps, rightward);
                    gpu.start_sweep(mps, rightward);
                    // Every bond's action (the steps before it feed its boundaries).
                    const std::size_t bonds = irreps.size() - 1U;
                    for (std::size_t b = 0U; b < bonds; ++b) {
                        const auto first = rightward ? b : bonds - 1U - b;
                        CAPTURE(first);
                        const Su2PairCoupledBasis basis(TwoSiteTensor(mps[first], mps[first + 1U]));
                        host.prepare(first, rightward, basis);
                        gpu.prepare(first, rightward, basis);
                        const auto expected =
                            host.pair_expectation(mps[first], mps[first + 1U], basis);
                        const auto actual =
                            gpu.pair_expectation(mps[first], mps[first + 1U], basis);
                        CHECK(std::abs(actual.expectation - expected.expectation) <=
                              1e-11 * std::max(1.0, std::abs(expected.expectation)));
                        std::vector<double> x(basis.scalar_size()), hx(x.size()), gx(x.size());
                        for (std::size_t i = 0U; i < x.size(); ++i)
                            x[i] = std::sin(0.31 * static_cast<double>(i) + 1.0);
                        host.engine().apply(x, hx);
                        gpu.engine().apply(x, gx);
                        double scale = 0.0, worst = 0.0;
                        for (std::size_t i = 0U; i < x.size(); ++i) {
                            scale = std::max(scale, std::abs(hx[i]));
                            worst = std::max(worst, std::abs(gx[i] - hx[i]));
                        }
                        CHECK(worst <= 1e-12 * std::max(1.0, scale));
                        if (b == bonds / 2U) { // repeated applies reuse one workspace
                            const auto peak = [&] {
                                const auto report = gpu_backend->take_report();
                                double most = 0.0;
                                for (const auto& [name, values] : report.bytes)
                                    if (name == "peak")
                                        for (const double v : values)
                                            most = std::max(most, v);
                                return most;
                            };
                            (void)peak(); // from here on, applies only
                            for (int r = 0; r < 2; ++r)
                                gpu.engine().apply(x, gx);
                            const double two = peak();
                            for (int r = 0; r < 8; ++r)
                                gpu.engine().apply(x, gx);
                            CHECK(peak() <= two);
                        }
                        // The diagonal (the GPU sums each tile's terms as one GEMM).
                        const auto hd = host_backend->diagonal(), gd = gpu_backend->diagonal();
                        REQUIRE(hd.size() == gd.size());
                        for (std::size_t i = 0U; i < hd.size(); ++i)
                            CHECK(std::abs(gd[i] - hd[i]) <=
                                  1e-12 * std::max(1.0, std::abs(hd[i])));
                        host.advance(mps, first, rightward);
                        gpu.advance(mps, first, rightward);
                    }
                    // The last step ended the prepared action: nothing is left to apply or count.
                    std::vector<double> any(1);
                    CHECK_THROWS_AS(gpu_backend->apply(any, any), std::logic_error);
                    CHECK(gpu_backend->counts().stage1 == 0.0);
                    CHECK(gpu_backend->counts().largest_device == 0.0);
                    CHECK(gpu_backend->statistics().host_spilled_bytes > 0U);
                    if (tiered == 2) {
                        CHECK(gpu_backend->statistics().disk_spilled_bytes > 0U);
                        CHECK(gpu_backend->statistics().disk_read_bytes > 0U);
                        CHECK(host.engine().statistics().disk_read_bytes > 0U);
                    }
                }
            }
    }
}
#endif

TEST_CASE("bond dimensions follow the normal/complementary side rule",
          "[su2-algebra][operator-boundary]") {
    // Dense four-orbital fixture: every cut equals the generic MPO bond dimension.
    {
        const std::vector<PG> irreps{PG{0}, PG{1}, PG{1}, PG{0}};
        const auto terms = dense_test_terms(irreps, irreps.size());
        const auto boundary =
            boundary_bond_dimensions(*make_plan(irreps, terms), irreps,
                                     boundary_detail::centre_residuals(terms, irreps.size()));
        REQUIRE(boundary == build_mpo(irreps.size(), terms).bond_dimensions());
    }
    // H16: never above the generic MPO, and below it where that MPO is not minimal.
    {
        const auto parsed = dmrg_detail::parse_fcidump_file(
            VM_TEST_SOURCE_DIR "/tests/data/h16-sto3g-lowdin-1.8bohr.fcidump");
        const std::vector<PG> irreps(parsed.integrals.norb, PG{});
        const auto terms = lower_integrals(parsed.integrals, irreps);
        const auto boundary =
            boundary_bond_dimensions(*make_plan(irreps, terms), irreps,
                                     boundary_detail::centre_residuals(terms, irreps.size()));
        const auto generic = build_mpo(irreps.size(), terms).bond_dimensions();
        REQUIRE(boundary.size() == generic.size());
        for (std::size_t cut = 0U; cut < boundary.size(); ++cut) {
            CAPTURE(cut);
            REQUIRE(boundary[cut] <= generic[cut]);
        }
        // The middle cut now carries resident complements instead of expanded normal pairs.
        REQUIRE(boundary == std::vector<std::size_t>{1U, 10U, 34U, 70U, 98U, 134U, 178U, 230U, 290U,
                                                     230U, 178U, 134U, 98U, 70U, 34U, 10U, 1U});
    }
}

TEST_CASE("CI-DEAS suffix replacement keeps planned actions across three directional sweeps",
          "[ci-deas][planned-sweep]") {
    const std::vector<PG> irreps{PG{}, PG{1}, PG{1}, PG{}, PG{}};
    const auto physical = physical_indices(irreps);
    const ReducedCharge target{0, 4, {}};
    const auto terms = dense_test_terms(irreps, irreps.size());
    const auto coefficients = make_plan(irreps, terms);
    auto mps = initialize_canonical_mps(physical, target, 8U, 0U);
    const std::array diagonal{-3.0, -2.0, -1.0, 0.0, 1.0};
    const auto reference = dmrg_detail::ci_deas_reference(physical, diagonal, {}, target);
    const std::array<std::size_t, 5> priority{4, 3, 2, 1, 0};
    std::vector<dmrg_detail::CiDeasPath> previous_ci_paths;
    HostPlannedBackend backend;
    PlannedSweep sweep(coefficients, irreps, terms, mps, backend, true, nullptr, {}, true);
    for (std::size_t pass = 0U; pass < 3U; ++pass) {
        const bool rightward = pass != 1U;
        sweep.start_sweep(mps, rightward);
        for_each_bond(rightward, mps.size(), [&](std::size_t first) {
            CAPTURE(pass, first);
            if (pass == 0U) {
                auto env = dmrg_detail::ci_deas_environment(
                    physical, target, mps[first].left_index(), first, reference, priority, 1, 8U);
                dmrg_detail::install_ci_deas(mps, first, env, 17U + first, previous_ci_paths);
                previous_ci_paths = std::move(env.paths);
                sweep.replace_suffix(mps, first + 2U);
            }
            const GenericPairAction oracle(mps, irreps, first, terms);
            const TwoSiteTensor pair(mps[first], mps[first + 1U]);
            const Su2PairCoupledBasis basis(pair);
            sweep.prepare(first, rightward, basis);
            std::vector<double> input(basis.scalar_size()), expected(input.size()),
                actual(input.size());
            for (std::size_t i = 0U; i < input.size(); ++i)
                input[i] = std::sin(0.37 * static_cast<double>(i) + 0.11);
            oracle.apply_pair(input, expected);
            backend.apply(input, actual);
            for (std::size_t i = 0U; i < input.size(); ++i)
                REQUIRE_THAT(actual[i], WithinAbs(expected[i], 1e-11));
            auto split = pair.split_pair(basis, input,
                                         rightward ? SplitDirection::left_to_right
                                                   : SplitDirection::right_to_left,
                                         {.minimum = 8U, .maximum = 8U});
            // The same outward normalization as the driver, including its adjacent gauge.
            if (rightward && first + 2U < mps.size())
                propagate_outward_l2r(split, mps[first + 2U]);
            else if (!rightward && first > 0U)
                propagate_outward_r2l(split, mps[first - 1U]);
            mps[first] = std::move(split.left);
            mps[first + 1U] = std::move(split.right);
            sweep.advance(mps, first, rightward);
        });
    }
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("CI-DEAS suffix replacement agrees between CPU and CUDA", "[ci-deas][cuda]") {
    const auto devices = resolve_cuda_devices({});
    const std::vector<PG> irreps(5U);
    const auto physical = physical_indices(irreps);
    const ReducedCharge target{0, 4, {}};
    const auto terms = dense_test_terms(irreps, irreps.size());
    const auto coefficients = make_plan(irreps, terms);
    auto mps = initialize_canonical_mps(physical, target, 8U, 0U);
    const std::array<int, 5> reference{2, 2, 0, 0, 0};
    const std::array<std::size_t, 5> priority{4, 3, 2, 1, 0};
    std::vector<dmrg_detail::CiDeasPath> previous_ci_paths;
    HostPlannedBackend cpu;
    GpuPlannedBackend cuda({devices.front()}, nullptr);
    PlannedSweep host(coefficients, irreps, terms, mps, cpu, true, nullptr, {}, true);
    PlannedSweep gpu(coefficients, irreps, terms, mps, cuda, true, nullptr, {}, true);
    host.start_sweep(mps, true);
    gpu.start_sweep(mps, true);
    for_each_bond(true, mps.size(), [&](std::size_t first) {
        auto env = dmrg_detail::ci_deas_environment(physical, target, mps[first].left_index(),
                                                    first, reference, priority, 1, 8U);
        dmrg_detail::install_ci_deas(mps, first, env, 23U + first, previous_ci_paths);
        previous_ci_paths = std::move(env.paths);
        host.replace_suffix(mps, first + 2U);
        gpu.replace_suffix(mps, first + 2U);
        const TwoSiteTensor pair(mps[first], mps[first + 1U]);
        const Su2PairCoupledBasis basis(pair);
        host.prepare(first, true, basis);
        gpu.prepare(first, true, basis);
        std::vector<double> input(basis.scalar_size()), expected(input.size()),
            actual(input.size());
        basis.join(mps[first], mps[first + 1U], input);
        cpu.apply(input, expected);
        cuda.apply(input, actual);
        for (std::size_t i = 0U; i < input.size(); ++i)
            REQUIRE_THAT(actual[i], WithinAbs(expected[i], 1e-11));
        auto split = pair.split_pair(basis, input, SplitDirection::left_to_right,
                                     {.minimum = 8U, .maximum = 8U});
        if (first + 2U < mps.size())
            propagate_outward_l2r(split, mps[first + 2U]);
        mps[first] = std::move(split.left);
        mps[first + 1U] = std::move(split.right);
        host.advance(mps, first, true);
        gpu.advance(mps, first, true);
    });
}
#endif

TEST_CASE("White single-root truncation reports the solved state's projection loss",
          "[white][truncation][dmrg]") {
    class LocalStrategy final : public dmrg_detail::Su2SingleRootStrategy {
    public:
        using Su2SingleRootStrategy::Su2SingleRootStrategy;
        const TwoSiteTensor& merge(std::size_t, std::size_t first, bool) override {
            first_ = first;
            pair_.emplace(sites_[first], sites_[first + 1U]);
            return *pair_;
        }
    };
    const std::vector<PG> irreps(4U);
    const auto physical = physical_indices(irreps);
    const auto terms = dense_test_terms(irreps, 4U);
    const auto coefficients = make_plan(irreps, terms);
    for (const bool rightward : {true, false}) {
        CAPTURE(rightward);
        auto sites = initialize_canonical_mps(physical, ReducedCharge{0, 4, PG{}}, 16U, 1U, 73U);
        HostPlannedBackend backend;
        PlannedSweep sweep(coefficients, irreps, terms, sites, backend, rightward, nullptr);
        sweep.start_sweep(sites, rightward);
        const auto outer_bond = rightward ? 0U : 2U;
        const Su2PairCoupledBasis outer_basis(
            TwoSiteTensor(sites[outer_bond], sites[outer_bond + 1U]));
        sweep.prepare(outer_bond, rightward, outer_basis);
        sweep.advance(sites, outer_bond, rightward);
        LocalStrategy local(sites, {}, true);
        const auto& psi = local.merge(0U, 1U, rightward);
        const Su2PairCoupledBasis basis(psi);
        sweep.prepare(1U, rightward, basis);
        BatchedSolve solved;
        solved.solved.eigenvectors = local.initial(basis);
        constexpr double noise = 0.1;
        const auto density = sweep.density(std::span(&psi, 1U), std::array{1.0}, noise, rightward);
        const auto direction =
            rightward ? SplitDirection::left_to_right : SplitDirection::right_to_left;
        const auto capacities =
            make_su2_legal_bond_capacities(physical, ReducedCharge{0, 4, PG{}}, 1U);
        const auto& directional = capacities.prefix;
        const TruncationLimits limits{.maximum = 4U, .sector_capacities = &directional[2]};
        const auto split = TwoSiteTensor::split_state_avg(std::span(&psi, 1U), std::array{1.0},
                                                          direction, limits, 1e-5, {}, &density);
        const TwoSiteTensor retained(split.left.front(), split.right.front());
        const double norm = frobenius_inner_product(psi.data(), psi.data());
        const double cross = frobenius_inner_product(psi.data(), retained.data());
        const double loss =
            norm - cross * cross / frobenius_inner_product(retained.data(), retained.data());
        REQUIRE(loss > 1e-9);
        REQUIRE(std::abs(split.shared_truncation.discarded_weight - loss) > 1e-9);
        local.solution(basis, solved);
        local.white(sweep, basis, solved, rightward, noise);
        local.split(basis, solved, rightward, limits, {}, 1e-5);
        local.gauge(1U, rightward, {}, false);
        REQUIRE_THAT(local.truncation(0U).discarded_weight, WithinAbs(loss, 1e-12));
        REQUIRE_THAT(local.truncation(0U).discarded_fraction, WithinAbs(loss / norm, 1e-12));
    }
}

TEST_CASE("White four-orbital coherent census matches a magnetic Fock density",
          "[white][operator-boundary][fock]") {
    const std::vector<PG> irreps(4U);
    const auto physical = physical_indices(irreps);
    const auto terms = dense_test_terms(irreps, 4U);
    const auto coefficients = make_plan(irreps, terms);
    const ReducedCharge vacuum{0, 0, PG{}}, target{0, 4, PG{}};
    auto sites = mps_on_bonds(physical, make_charge_legal_bonds(physical, target, 16U), 73U);
    // The outside sites are exact one-orbital bases, so the centre's grown spaces are Fock(2).
    sites[0].data().scale(0.0);
    sites[3].data().scale(0.0);
    for (const auto& p : physical[0].sectors()) {
        sites[0].element(p.charge, vacuum, p.charge, 0U, 0U, 0U) = 1.0;
        auto dual = p.charge;
        dual.particle_number = 4 - dual.particle_number;
        sites[3].element(p.charge, dual, target, 0U, 0U, 0U) = 1.0;
    }
    const TwoSiteTensor psi(sites[1], sites[2]);
    constexpr double noise = 0.003;
    for (const bool rightward : {true, false}) {
        CAPTURE(rightward);
        HostPlannedBackend backend({.devices = 3U, .step_round_elements = 20U});
        PlannedSweep sweep(coefficients, irreps, terms, sites, backend, rightward, nullptr);
        sweep.start_sweep(sites, rightward);
        const auto outer_bond = rightward ? 0U : 2U;
        const Su2PairCoupledBasis outer_basis(
            TwoSiteTensor(sites[outer_bond], sites[outer_bond + 1U]));
        sweep.prepare(outer_bond, rightward, outer_basis);
        sweep.advance(sites, outer_bond, rightward);
        const Su2PairCoupledBasis basis(psi);
        sweep.prepare(1U, rightward, basis);
        const auto actual = sweep.density(std::span(&psi, 1U), std::array{1.0}, noise, rightward);
        std::array ensemble{psi.clone(), psi.clone()};
        ensemble[1].data().scale(2.0);
        const auto averaged = sweep.density(ensemble, std::array{0.35, 0.65}, noise, rightward);
        for (const auto& b : actual.blocks())
            for (std::size_t i = 0; i < b.values.size(); ++i)
                REQUIRE_THAT(averaged.find_block(b.source, b.target)->data()[i],
                             WithinAbs(2.95 * b.values.data()[i], 1e-11));
#ifndef VM_TEST_CUDA_UNAVAILABLE
        GpuPlannedBackend device({resolve_cuda_devices({}).front()}, nullptr);
        PlannedSweep gpu_sweep(coefficients, irreps, terms, sites, device, rightward, nullptr);
        gpu_sweep.start_sweep(sites, rightward);
        gpu_sweep.prepare(outer_bond, rightward, outer_basis);
        gpu_sweep.advance(sites, outer_bond, rightward);
        gpu_sweep.prepare(1U, rightward, basis);
        const auto gpu_density =
            gpu_sweep.density(ensemble, std::array{0.35, 0.65}, noise, rightward);
        REQUIRE_THROWS_AS(device.apply({}, {}), std::logic_error);
        for (const auto& b : averaged.blocks())
            for (std::size_t i = 0; i < b.values.size(); ++i)
                REQUIRE_THAT(gpu_density.find_block(b.source, b.target)->data()[i],
                             WithinAbs(b.values.data()[i], 1e-11));
#endif
        const auto& grown = rightward ? psi.left_product_basis() : psi.right_product_basis();
        const auto& outside = rightward ? psi.left_index() : psi.right_index();
        auto identity = MpsTensor::from_exact_bonds(
            physical[1], rightward ? outside : grown.index(), rightward ? grown.index() : outside);
        for (const auto& path : grown.entries())
            for (std::size_t i = 0; i < outside.find(path.right)->reduced_dimension; ++i)
                (rightward
                     ? identity.element(path.left, path.right, path.result, 0U, i, path.offset + i)
                     : identity.element(path.left, path.result, path.right, 0U, path.offset + i,
                                        i)) = 1.0;
        // Ordinary boundary propagation, independently of the rectangular amplitude/Gram path.
        BatchedSweep boundary(coefficients, irreps, sites, !rightward);
        auto state = batched_vacuum_state(*coefficients, sites, !rightward);
        for (std::size_t pass = 0; pass < 2U; ++pass) {
            const auto& absorbed = pass == 1U ? identity : sites[rightward ? 0U : 3U];
            auto symbolic = boundary.symbolic_step();
            if (pass == 1U) {
                const auto words = batched_step_planner_words(
                    *symbolic.step, symbolic.skeleton, symbolic.words, boundary.layout(), psi,
                    LocalAlgebra(PG{}), !rightward, rightward ? 1U : 2U, 128U);
                plan::HostArena arena;
                const plan::HostExecution x;
                const auto p = plan::plan_step(
                    x, words.data(), static_cast<plan::Index>(words.size()), 1U, 20U, arena);
                REQUIRE(p.in.identity_bra);
                REQUIRE(p.bra_elements == 0U);
                REQUIRE(p.operand_elements == 0U);
                const auto share = plan::step_share(x, p, 0U, arena);
                std::vector<double> packs(p.pack_elements), source(p.source_elements),
                    temporary(share.temporary_elements), partial(p.round_extent);
                const auto calls = plan::step_calls(x, share, packs.data(), nullptr, source.data(),
                                                    temporary.data(), partial.data(), 16U, arena);
                REQUIRE(calls.scratch_elements == 0U);
                REQUIRE(calls.stage2_calls == 0);
                REQUIRE(calls.stage1_flops ==
                        std::accumulate(p.product_flops, p.product_flops + p.products_count, 0.0));
                for (const auto& key : calls.keys)
                    REQUIRE(key.w[2] == plan::step_open);
            }
            const auto step = boundary.planner_step(absorbed, std::move(symbolic));
            const auto values = batched_site_values(absorbed);
            auto result = plan::run_planned_step_host(step.words.data(), step.words.size(),
                                                      values.data(), nullptr, state.values.data(),
                                                      1U, 1U << 20U, 1U << 20U, false, nullptr);
            auto full = batched_step_destination(*step.step, step.skeleton, result.classes,
                                                 result.blocks, result.slabs);
            const auto kept = batched_step_kept(*step.step, step.skeleton);
            state.values = kept.empty()
                               ? std::move(result.destination)
                               : expand_batched_adjoint(compile_batched_adjoint_expansion(
                                                            trim_batched_layout(full, kept), full,
                                                            *coefficients, !rightward, true),
                                                        result.destination);
            state.layout = std::move(full);
            boundary.advance(state.layout);
        }
        const auto residuals = boundary_detail::centre_residuals(terms, 4U);
        const auto selected = crossing_boundary_members(*coefficients, irreps, 2U, !rightward,
                                                        residuals[rightward ? 2U : 0U]);
        // Coupled -> explicit sixteen-state Fock basis, with independent factorial CG values.
        std::map<std::pair<ReducedCharge, int>, DenseMatrix<double>> magnetic;
        for (const auto& sector : grown.index().sectors())
            for (int m = -sector.charge.spin_twice; m <= sector.charge.spin_twice; m += 2) {
                DenseMatrix<double> u(16U, sector.reduced_dimension);
                for (std::size_t fock = 0; fock < 16U; ++fock) {
                    const auto digits = vibemaquis_test::digits(fock, 2U);
                    const auto local = rightward ? digits[1] : digits[0];
                    const auto outer = rightward ? digits[0] : digits[1];
                    auto oq = vibemaquis_test::charge(outer, PG{});
                    if (!rightward)
                        oq.particle_number = 4 - oq.particle_number;
                    for (const auto& path : grown.entries())
                        if (path.result == sector.charge &&
                            path.left == vibemaquis_test::charge(local, PG{}) && path.right == oq)
                            u(fock, path.offset) = vibemaquis_test::clebsch_gordan(
                                path.left.spin_twice, vibemaquis_test::two_m(local), oq.spin_twice,
                                vibemaquis_test::two_m(outer), sector.charge.spin_twice, m);
                }
                magnetic.emplace(std::pair{sector.charge, m}, std::move(u));
            }
        DenseMatrix<double> rho(16U, 16U);
        for (const auto& b : psi.data().blocks()) {
            const auto n = rightward ? b.values.rows() : b.values.cols();
            const auto env = rightward ? b.values.cols() : b.values.rows();
            for (int m = -b.source.spin_twice; m <= b.source.spin_twice; m += 2) {
                const auto& u = magnetic.at({b.source, m});
                for (std::size_t i = 0; i < 16U; ++i)
                    for (std::size_t j = 0; j < 16U; ++j)
                        for (std::size_t x = 0; x < n; ++x)
                            for (std::size_t y = 0; y < n; ++y)
                                for (std::size_t e = 0; e < env; ++e)
                                    rho(i, j) += u(i, x) * u(j, y) *
                                                 (rightward ? b.values(x, e) * b.values(y, e)
                                                            : b.values(e, x) * b.values(e, y)) /
                                                 double(b.source.spin_twice + 1);
            }
        }
        DenseMatrix<double> corrected(16U, 16U);
        std::copy_n(rho.data(), rho.size(), corrected.data());
        bool charge_changing = false, spin_changing = false, complementary = false;
        for (const auto& id : selected) {
            const auto [c, member] = *state.layout.find(id);
            const auto& cls = state.layout.classes()[c];
            const int rank = cls.quantum.two_rank;
            complementary |= id.family == OperatorFamily::pair_complement ||
                             id.family == OperatorFamily::four_body_single;
            for (int q = -rank; q <= rank; q += 2) {
                DenseMatrix<double> op(16U, 16U);
                for (std::size_t b = 0; b < cls.blocks.size(); ++b) {
                    const auto& slab = state.layout.slab(c, b);
                    charge_changing |= slab.source.particle_number != slab.target.particle_number;
                    spin_changing |= slab.source.spin_twice != slab.target.spin_twice;
                    const double normalization =
                        rightward ? std::sqrt(double(slab.source.spin_twice + 1) /
                                              double(slab.target.spin_twice + 1))
                                  : std::sqrt(double(rank + 1));
                    for (int ms = -slab.source.spin_twice; ms <= slab.source.spin_twice; ms += 2)
                        for (int mt = -slab.target.spin_twice; mt <= slab.target.spin_twice;
                             mt += 2) {
                            const double cg = vibemaquis_test::clebsch_gordan(
                                slab.source.spin_twice, ms, rank, q, slab.target.spin_twice, mt);
                            const auto& us = magnetic.at({slab.source, ms});
                            const auto& ut = magnetic.at({slab.target, mt});
                            for (std::size_t i = 0; i < 16U; ++i)
                                for (std::size_t j = 0; j < 16U; ++j)
                                    for (std::size_t x = 0; x < slab.rows; ++x)
                                        for (std::size_t y = 0; y < slab.cols; ++y)
                                            op(i, j) +=
                                                ut(i, y) * us(j, x) * normalization * cg *
                                                state.values[state.layout.offset(c, b, member) + x +
                                                             y * slab.leading_dimension()];
                        }
                }
                DenseMatrix<double> work(16U, 16U);
                vm::linalg::gemm(1.0, vm::linalg::view(op), vm::linalg::view(rho), 0.0,
                                 vm::linalg::view(work));
                vm::linalg::gemm(noise, vm::linalg::view(work),
                                 vm::linalg::transpose(vm::linalg::view(op)), 1.0,
                                 vm::linalg::view(corrected));
            }
        }
        REQUIRE(charge_changing);
        REQUIRE(spin_changing);
        REQUIRE(complementary);
        for (const auto& b : actual.blocks())
            for (std::size_t x = 0; x < b.values.rows(); ++x)
                for (std::size_t y = 0; y < b.values.cols(); ++y) {
                    double expected = 0;
                    for (int m = -b.source.spin_twice; m <= b.source.spin_twice; m += 2) {
                        const auto& u = magnetic.at({b.source, m});
                        for (std::size_t i = 0; i < 16U; ++i)
                            for (std::size_t j = 0; j < 16U; ++j)
                                expected += u(i, x) * corrected(i, j) * u(j, y);
                    }
                    REQUIRE_THAT(b.values(x, y), WithinAbs(expected, 1e-11));
                }
    }
}

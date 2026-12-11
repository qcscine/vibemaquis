#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/backend/planning_backend.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/plan/action_host.hpp"
#include "dmrg/plan/action_plan.hpp"
#include "dmrg/plan/gpu_home_action_census.hpp"
#include "dmrg/plan/gpu_home_action_input.hpp"
#include "dmrg/plan/gpu_home_action_program.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"
#include "dmrg/plan/gpu_home_aliases.hpp"
#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/gpu_home_step.hpp"
#include "dmrg/plan/step_host.hpp"
#include "dmrg/run/planned_sweep.hpp"
#include "dmrg/run/su2_sweep_driver.hpp"
#include "dmrg/run/su2_sweep_support.hpp"
#include "dmrg/run/transition.hpp"
#include "generic_contraction_oracle.hpp"
#include "generic_mpo_oracle.hpp"
#include "gpu_home_checks.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"
#include "su2_coupling_reference.hpp"
#include "vibemaquis_dense_test_utils.hpp"
#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#include "gpu_home_step_probe.hpp"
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
#include <future>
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
    const std::vector<TaggedTerm> temporary(terms.begin(), terms.end());
    return std::make_shared<BoundaryCoefficientPlan>(irreps, temporary, executor);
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

TEST_CASE("overlapped gauge completion orders next-pair shape snapshots",
          "[planned-sweep][gauge-completion]") {
    struct DelayedQr final : DenseFactorizationProvider {
        mutable std::promise<void> entered;
        std::shared_future<void> release;
        mutable bool signaled = false;
        bool accepts(std::size_t, std::size_t) const override { return true; }
        DenseSvd svd(const DenseMatrix<double>& input) const override { return dense_svd(input); }
        DenseQr qr(DenseMatrix<double> input) const override {
            if (!signaled) {
                signaled = true;
                entered.set_value();
            }
            release.get();
            return dense_qr(std::move(input));
        }
    };
    for (const bool rightward : {true, false}) {
        auto sites = initialize_canonical_mps(physical_indices(std::vector<PG>(4U)),
                                              ReducedCharge{2, 4, {}}, 4U, 1U, 7721U);
        TwoSiteTensor pair(sites[1], sites[2]);
        const auto next = rightward ? 2U : 0U;
        auto split = rightward ? pair.split_l2r({.maximum = 2U}) : pair.split_r2l({.maximum = 2U});
        std::promise<void> release;
        DelayedQr provider;
        provider.release = release.get_future().share();
        auto entered = provider.entered.get_future();
        dmrg_detail::SplitCommit commit(sites, 1U, rightward, std::move(split),
                                        {nullptr, {&provider}}, true);
        auto completion = commit.gauge_completion();
        auto snapshot = std::async(std::launch::async, [&, completion] {
            (void)completion.get();
            return TwoSiteTensor::shape_for(sites[next], sites[next + 1U]);
        });
        const auto started = entered.wait_for(std::chrono::seconds(5));
        const auto blocked = snapshot.wait_for(std::chrono::seconds(0));
        release.set_value(); // release before assertions so failures cannot strand the gauge
        (void)commit.finish();
        REQUIRE(started == std::future_status::ready);
        REQUIRE(blocked == std::future_status::timeout);
        REQUIRE_FALSE(commit.gauge_completion().valid());
        REQUIRE(commit.finish() == 0.0);
        const auto shape = snapshot.get();
        const auto expected = TwoSiteTensor::shape_for(sites[next], sites[next + 1U]);
        const Su2PairCoupledBasis actual_basis(shape), expected_basis(expected);
        REQUIRE(actual_basis.scalar_size() == expected_basis.scalar_size());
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

TEST_CASE("coefficient plans retain ordered residual terms and the core after source destruction",
          "[operator-boundary][memory]") {
    const std::vector<PG> irreps(6U);
    auto source = lower_two_body(6U, irreps, 0, 1, 4, 5, 0.7);
    const auto core = lower_core(6U, irreps, 1.25);
    const auto residual = lower_two_body(6U, irreps, 0, 2, 3, 5, -0.4);
    source.insert(source.end(), core.begin(), core.end());
    source.insert(source.end(), residual.begin(), residual.end());
    const auto hopping = lower_one_body(6U, irreps, 0, 5, 0.2);
    source.insert(source.end(), hopping.begin(), hopping.end());
    const auto plan = make_plan(irreps, source);
    REQUIRE(plan->terms().size() == core.size() + residual.size());
    std::vector<TaggedTerm> expected(core);
    expected.insert(expected.end(), residual.begin(), residual.end());
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        const auto& actual = plan->terms()[i];
        CHECK(actual.source_indices == expected[i].source_indices);
        CHECK(actual.coefficient == expected[i].coefficient);
        CHECK(std::ranges::equal(actual.active_factors(), expected[i].active_factors()));
    }
    REQUIRE_NOTHROW(plan->fill_tables());
}

TEST_CASE("two-site boundaries have exactly one complement side", "[operator-boundary]") {
    for (std::size_t nsites = 2U; nsites <= 101U; ++nsites)
        for (std::size_t first = 0U; first + 1U < nsites; ++first) {
            CAPTURE(nsites, first);
            CHECK(stores_pair_complements(nsites, false, first) !=
                  stores_pair_complements(nsites, true, first + 2U));
        }
    for (const std::size_t nsites : {2U, 3U, 4U, 5U, 7U}) {
        const std::vector<PG> irreps(nsites);
        const auto terms = dense_test_terms(irreps, nsites);
        const BoundaryCoefficientPlan plan(irreps, terms);
        plan.fill_tables();
        for (const bool right : {false, true})
            for (std::size_t cut = 0U; cut <= nsites; ++cut) {
                CAPTURE(nsites, right, cut);
                const bool complementary = stores_pair_complements(nsites, right, cut);
                for (const auto& member : plan.global_members(right, cut)) {
                    const auto family = member.identity.family;
                    if (complementary)
                        CHECK_FALSE((family == OperatorFamily::creation_pair ||
                                     family == OperatorFamily::annihilation_pair ||
                                     family == OperatorFamily::neutral_pair));
                    else
                        CHECK(family != OperatorFamily::pair_complement);
                }
                if (right ? cut == 0U : cut == nsites)
                    continue;
                CHECK(plan.global_step(right, cut).ownership_crossover ==
                      (!complementary &&
                       stores_pair_complements(nsites, right, right ? cut - 1U : cut + 1U)));
            }
        for (std::size_t first = 0U; first + 1U < nsites; ++first)
            for (const bool right : {false, true}) {
                const bool complementary =
                    stores_pair_complements(nsites, right, right ? first + 2U : first);
                const auto expanded = plan.normal_pair_expansions(right, first);
                if (complementary)
                    CHECK(expanded.empty());
                for (const auto& row : expanded)
                    CHECK((row.external.first == first || row.external.first == first + 1U ||
                           row.external.second == first || row.external.second == first + 1U));
            }
    }
}

TEST_CASE("planned sweeps act as the generic MPO oracle on every bond",
          "[plan][planned-sweep][operator-boundary]") {
    const std::array irreps_by_case{std::vector<PG>(2U, PG{}),
                                    std::vector<PG>(3U, PG{}),
                                    std::vector<PG>(7U, PG{}),
                                    std::vector<PG>(4U, PG{}),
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

TEST_CASE("post-renormalisation bare pairs reconstruct the complementary switch",
          "[plan][operator-boundary][gpu-homes][crossover]") {
    std::size_t switches = 0;
    for (const std::size_t orbitals : {4U, 5U}) {
        const std::vector<PG> irreps(orbitals);
        const auto physical = physical_indices(irreps);
        const auto mps = truncated_mps(physical, ReducedCharge{0, 4, PG{}}, 8U, 0U, 731U);
        const auto terms = dense_test_terms(irreps, orbitals);
        const auto coefficients = make_plan(irreps, terms);
        for (const bool right : {false, true}) {
            BatchedSweep sweep(coefficients, irreps, mps, right);
            auto state = batched_vacuum_state(*coefficients, mps, right);
            while (right ? sweep.cut() != 0 : sweep.cut() != orbitals) {
                const auto site_index = right ? sweep.cut() - 1 : sweep.cut();
                const auto& site = mps[site_index];
                const auto step = sweep.planner_step(site, sweep.symbolic_step());
                const auto values = batched_site_values(site);
                auto result = plan::run_planned_step_host(
                    step.words.data(), step.words.size(), values.data(), nullptr,
                    state.values.data(), 1U, 1U << 20U, 1U << 20U, false, nullptr);
#ifndef VM_TEST_CUDA_UNAVAILABLE
                CAPTURE(orbitals, right, site_index, step.step->ownership_crossover);
                const auto gpu_home_values =
                    vibemaquis_test::gpu_home_step_probe(step.words, values, {}, state, orbitals);
                REQUIRE(gpu_home_values.size() == result.destination.size());
                for (std::size_t i = 0; i < gpu_home_values.size(); ++i) {
                    CAPTURE(i);
                    REQUIRE_THAT(gpu_home_values[i], WithinAbs(result.destination[i], 1e-12));
                }
#endif
                auto full = batched_step_destination(*step.step, step.skeleton, result.classes,
                                                     result.blocks, result.slabs);
                const auto kept = batched_step_kept(*step.step, step.skeleton);
                auto complete = kept.empty()
                                    ? std::move(result.destination)
                                    : expand_batched_adjoint(compile_batched_adjoint_expansion(
                                                                 trim_batched_layout(full, kept),
                                                                 full, *coefficients, right, true),
                                                             result.destination);
                if (step.step->ownership_crossover) {
                    ++switches;
                    CAPTURE(orbitals, right, site_index);
                    REQUIRE_FALSE(step.step->pair_conversion.rows.empty());
#ifndef VM_TEST_CUDA_UNAVAILABLE
                    auto nonpairs = *step.step;
                    std::erase_if(nonpairs.finals, [](const auto& final) {
                        return final.first.identity.family == OperatorFamily::pair_complement;
                    });
                    const auto selected_skeleton = compile_batched_step_skeleton(
                        nonpairs, state.layout, right, [&](const OperatorIdentity& id) {
                            return coefficients->stored_identity(id);
                        });
                    const auto selected_symbolic = batched_step_symbolic_words(
                        nonpairs, selected_skeleton, state.layout, LocalAlgebra(PG{}));
                    const auto selected_words = batched_step_planner_words(
                        nonpairs, selected_skeleton, selected_symbolic, state.layout, site,
                        LocalAlgebra(PG{}), right, site_index, 128);
                    const plan::GpuHomeStepProgram selected_plan(selected_words, state.layout);
                    CHECK(selected_plan.step.crossover_words.count == 0);
                    const auto selected_reference = plan::run_planned_step_host(
                        selected_words.data(), selected_words.size(), values.data(), nullptr,
                        state.values.data(), 1, 128, 128, false, nullptr);
                    const auto selected_values = vibemaquis_test::gpu_home_step_probe(
                        selected_words, values, {}, state, orbitals);
                    REQUIRE(selected_values.size() == selected_reference.destination.size());
                    for (std::size_t i = 0; i < selected_values.size(); ++i)
                        REQUIRE_THAT(selected_values[i],
                                     WithinAbs(selected_reference.destination[i], 1e-12));
#endif

                    const auto bare = crossover_bare_step(*step.step);
                    const auto skeleton = compile_batched_step_skeleton(
                        bare, state.layout, right, [&](const OperatorIdentity& id) {
                            return coefficients->stored_identity(id);
                        });
                    plan::HostArena tables;
                    const auto planned = plan::plan_step(plan::HostExecution{}, step.words.data(),
                                                         step.words.size(), 1U, 1U << 20U, tables);
                    REQUIRE(planned.crossover_words.count > 0);
                    REQUIRE(planned.crossover_words.width == 1);
                    const auto ab = plan::run_planned_step_host(
                        planned.crossover_words.rows, planned.crossover_words.count, values.data(),
                        nullptr, state.values.data(), 1U, 1U << 20U, 1U << 20U, false, nullptr);
                    const auto layout =
                        batched_step_destination(bare, skeleton, ab.classes, ab.blocks, ab.slabs);
                    const auto bare_kept = batched_step_kept(bare, skeleton);
                    const auto bare_values =
                        bare_kept.empty()
                            ? ab.destination
                            : expand_batched_adjoint(compile_batched_adjoint_expansion(
                                                         trim_batched_layout(layout, bare_kept),
                                                         layout, *coefficients, right, true),
                                                     ab.destination);
                    CHECK(planned.crossover_bare.count ==
                          static_cast<plan::Index>(bare.finals.size()));
                    std::size_t terms = 0;
                    for (const auto& row : step.step->pair_conversion.rows) {
                        const auto final = std::find_if(
                            step.step->finals.begin(), step.step->finals.end(),
                            [&](const auto& f) { return f.first.identity == row.target; });
                        REQUIRE(final != step.step->finals.end());
                        if (step.skeleton.keep[static_cast<std::size_t>(
                                final - step.step->finals.begin())] != 0)
                            terms += row.terms.size();
                        const auto destination = full.find(row.target);
                        REQUIRE(destination.has_value());
                        const auto [dc, dm] = *destination;
                        for (std::size_t b = 0; b < full.classes()[dc].blocks.size(); ++b) {
                            const auto& slab = full.slab(dc, b);
                            for (std::size_t col = 0; col < slab.cols; ++col)
                                for (std::size_t r = 0; r < slab.rows; ++r) {
                                    double reconstructed = 0;
                                    for (const auto& [ordinal, coefficient] : row.terms) {
                                        const auto source =
                                            layout.find(bare.finals[ordinal].first.identity);
                                        REQUIRE(source.has_value());
                                        const auto [sc, sm] = *source;
                                        const auto sb =
                                            layout.find_block(sc, slab.source, slab.target);
                                        if (sb != BatchedLayout::npos)
                                            reconstructed +=
                                                coefficient *
                                                bare_values[layout.offset(sc, sb, sm) + r +
                                                            col * layout.leading_dimension(sc, sb)];
                                    }
                                    const auto expected =
                                        complete[full.offset(dc, b, dm) + r +
                                                 col * full.leading_dimension(dc, b)];
                                    CHECK_THAT(reconstructed, WithinAbs(expected, 1e-11));
                                }
                        }
                    }
                    CHECK(planned.crossover_terms.count == static_cast<plan::Index>(terms));
                } else {
                    CHECK(step.step->pair_conversion.bare.empty());
                    CHECK_THROWS_AS(crossover_bare_step(*step.step), std::invalid_argument);
                }
                state.values = std::move(complete);
                state.layout = full;
                sweep.advance(std::move(full));
            }
        }
    }
    CHECK(switches == 4);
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
                                                    irreps, first, 64U, 1U, {});
    SECTION("current source aliases preserve exact stored operators and canonical adjoints") {
        const auto local =
            plan_batched_action_templates(left.layout, right.layout, irreps, first,
                                          residuals[first], coefficients.get(), nullptr, 4);
        const auto lc = plan::gpu_home_canonical_layout(left.layout),
                   rc = plan::gpu_home_canonical_layout(right.layout);
        const std::array<plan::Word, 4> nodes{};
        for (const bool canonical : {false, true}) {
            const auto& ls = canonical ? lc : left.layout;
            const auto& rs = canonical ? rc : right.layout;
            const auto words = batched_action_planner_words(local, left.layout, right.layout, basis,
                                                            irreps, first, 64, 4, {&ls, &rs});
            const auto lh = plan::gpu_home_layout(ls, ls, false, irreps.size(), 4),
                       rh = plan::gpu_home_layout(rs, rs, true, irreps.size(), 4);
            plan::HostArena arena;
            const plan::HostExecution x;
            const auto input =
                plan::gpu_home_action_input(x, words, plan::copy_gpu_home_layout(x, lh, arena),
                                            plan::copy_gpu_home_layout(x, rh, arena), nodes, arena);
            for (unsigned side = 0; side < 2; ++side) {
                const auto expected =
                    plan::gpu_home_layout(side ? rs : ls, side ? right.layout : left.layout,
                                          bool(side), irreps.size(), 4);
                REQUIRE(input.layouts[side].member_count == expected.members.size());
                for (std::size_t i = 0; i < expected.members.size(); ++i)
                    CHECK(vibemaquis_test::member_words(input.layouts[side].members[i]) ==
                          vibemaquis_test::member_words(expected.members[i]));
            }
#ifndef VM_TEST_CUDA_UNAVAILABLE
            CHECK(vibemaquis_test::gpu_home_action_input_probe(words, lh, rh, 0) ==
                  vibemaquis_test::action_input_snapshot(x, input, 0, arena));
#endif
            const plan::GpuHomeProgramView program(
                plan::gpu_home_word_section(words, plan::gpu_home_input_section));
            const auto key = std::size_t(program.table(3).data() - words.data());
            for (const bool nonfinite : {false, true}) {
                auto invalid = words;
                invalid[key + (nonfinite ? 6 : 5)] =
                    nonfinite ? plan::as_word(std::numeric_limits<double>::quiet_NaN()) : 2;
                CHECK_THROWS_AS(plan::gpu_home_action_input(
                                    x, invalid, plan::copy_gpu_home_layout(x, lh, arena),
                                    plan::copy_gpu_home_layout(x, rh, arena), nodes, arena),
                                std::invalid_argument);
            }
        }
    }
    SECTION("active action inputs serialize current geometry without expanded alternatives") {
        const auto local =
            plan_batched_action_templates(left.layout, right.layout, irreps, first,
                                          residuals[first], coefficients.get(), nullptr, 4);
        const auto lc = plan::gpu_home_canonical_layout(left.layout),
                   rc = plan::gpu_home_canonical_layout(right.layout);
        const auto prepared = batched_action_planner_words(local, left.layout, right.layout, basis,
                                                           irreps, first, 64, 4, {&lc, &rc});
        const plan::GpuHomeProgramView program(
            plan::gpu_home_word_section(prepared, plan::gpu_home_input_section));
        REQUIRE(program.words[0] == 4);
        CHECK(program.table(0)[0] == 4);
        CHECK(program.table(0)[1] == basis.scalar_size());
        const auto lh = plan::gpu_home_layout(lc, lc, false, irreps.size(), 4),
                   rh = plan::gpu_home_layout(rc, rc, true, irreps.size(), 4);
        const std::array<plan::Word, 4> nodes{};
        plan::HostArena arena;
        const plan::HostExecution x;
        const auto input =
            plan::gpu_home_action_input(x, prepared, plan::copy_gpu_home_layout(x, lh, arena),
                                        plan::copy_gpu_home_layout(x, rh, arena), nodes, arena);
        for (plan::Word rank = 0; rank < 4; ++rank) {
            const auto host = vibemaquis_test::action_input_snapshot(x, input, rank, arena);
            REQUIRE_FALSE(host.empty());
#ifndef VM_TEST_CUDA_UNAVAILABLE
            CHECK(vibemaquis_test::gpu_home_action_input_probe(prepared, lh, rh, rank) == host);
#endif
        }
        auto invalid = prepared;
        invalid.pop_back();
        CHECK_THROWS_AS(plan::gpu_home_word_section(invalid, plan::gpu_home_input_section),
                        std::invalid_argument);
    }
    std::vector<BatchedLayout::ClassShape> member_classes;
    for (const auto& c : left.layout.classes())
        member_classes.push_back({c.quantum, c.members, {}});
    const BatchedLayout members_only(std::move(member_classes));
    const auto next_geometry = batched_action_planner_words(templates, members_only, right.layout,
                                                            basis, irreps, first, 128U, 4U, {});
    const auto label_sections = [](const auto& program) {
        std::vector<std::uint64_t> labels;
        for (std::size_t i = 1; i < program.size();) {
            const auto end = i + 3 + program[i + 1] * program[i + 2];
            if (program[i] >= 2 && program[i] <= 7)
                labels.insert(labels.end(), program.begin() + std::ptrdiff_t(i),
                              program.begin() + std::ptrdiff_t(end));
            i = end;
        }
        return labels;
    };
    CHECK(label_sections(words) == label_sections(next_geometry));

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
#ifndef VM_TEST_CUDA_UNAVAILABLE
    for (const plan::Word devices : {1U, 4U}) {
        const auto ll =
            plan::gpu_home_layout(left.layout, left.layout, false, irreps.size(), devices);
        const auto rr =
            plan::gpu_home_layout(right.layout, right.layout, true, irreps.size(), devices);
        plan::HostArena dispatch_arena;
        const auto dispatched = plan::gpu_home_action_parts(action, ll, rr, dispatch_arena);
        CHECK(vibemaquis_test::gpu_home_dispatch_probe(words, ll, rr) ==
              std::vector<plan::Word>(dispatched.parts,
                                      dispatched.parts +
                                          dispatched.count * plan::action_detail::part_words));
    }
#endif
    for (const unsigned side : {0U, 1U}) {
        const auto& layout = side == 0 ? left.layout : right.layout;
        const auto table = action.identities[side];
        REQUIRE(table.width == 5);
        REQUIRE(table.count == static_cast<plan::Index>(layout.member_count()));
        std::size_t ordinal = 0;
        for (const auto& cls : layout.classes())
            for (const auto& identity : cls.members) {
                const plan::Word* key = table.rows + ordinal++ * 5;
                CHECK(key[0] == static_cast<plan::Word>(identity.family));
                CHECK(key[1] == identity.first);
                CHECK(key[2] == identity.second);
                CHECK(key[3] == static_cast<plan::Word>(identity.two_rank));
                CHECK(key[4] == static_cast<plan::Word>(identity.external_particle_delta));
            }
    }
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
    host.prepare(words, host.load(left, irreps.size()), host.load(right, irreps.size()), basis);
    host.apply(input, actual);
    const auto check = [&](const auto& output, const auto& diagonal) {
        for (std::size_t i = 0U; i < input.size(); ++i) {
            CHECK_THAT(output[i], WithinAbs(expected[i], 1e-11));
            CHECK_THAT(diagonal[i], WithinAbs(reference.pair_diagonal()[i], 1e-11));
        }
    };
    check(actual, host.diagonal());
    for (const plan::Word owners : {1U, 4U}) {
        const auto local =
            plan_batched_action_templates(left.layout, right.layout, irreps, first,
                                          residuals[first], coefficients.get(), nullptr, owners);
        const auto local_words =
            batched_action_planner_words(local, left.layout, right.layout, basis, irreps, first,
                                         64U, owners, {&left.layout, &right.layout});
        const auto raw_local = batched_action_input_words(local, left.layout, right.layout, basis,
                                                          irreps, first, 64U, owners);
        host.prepare(raw_local, host.load(left, irreps.size()), host.load(right, irreps.size()),
                     basis);
        host.apply(input, actual);
        check(actual, host.diagonal());
        const auto ll =
            plan::gpu_home_layout(left.layout, left.layout, false, irreps.size(), owners);
        const auto rr =
            plan::gpu_home_layout(right.layout, right.layout, true, irreps.size(), owners);
        const std::vector<plan::Word> nodes(owners, 0);
        plan::HostArena local_arena;
        const auto local_action = plan::plan_action(plan::HostExecution{}, raw_local.data(),
                                                    plan::Index(raw_local.size()), local_arena);
        [[maybe_unused]] const auto local_parts =
            plan::gpu_home_action_parts(local_action, ll, rr, local_arena);
#ifndef VM_TEST_CUDA_UNAVAILABLE
        CHECK(vibemaquis_test::gpu_home_dispatch_probe(raw_local, ll, rr) ==
              std::vector<plan::Word>(local_parts.parts,
                                      local_parts.parts +
                                          local_parts.count * plan::action_detail::part_words));
#endif
        const auto census = plan::gpu_home_action_census(local_words, ll, rr, nodes, 64);
        REQUIRE(census.devices.size() == owners);
    }
    // Both explicit orientations must implement the same operator, independently of costs.
    for (const unsigned orientation : {1U, 2U}) {
        std::vector<unsigned> choices(static_cast<std::size_t>(in.groups.count), orientation);
        for (plan::Index g = 0; g < in.groups.count; ++g)
            if (in.groups.rows[g * plan::action_detail::group_words + 5] != 0)
                choices[static_cast<std::size_t>(g)] = 0;
        plan::HostArena storage;
        const auto forced =
            plan::plan_action(plan::HostExecution{}, words.data(),
                              static_cast<plan::Index>(words.size()), storage, choices);
        const auto ll = plan::gpu_home_layout(left.layout, left.layout, false, irreps.size(), 1);
        const auto rr = plan::gpu_home_layout(right.layout, right.layout, true, irreps.size(), 1);
        auto parts = plan::gpu_home_action_parts(forced, ll, rr, storage);
        const auto matrices = plan::gpu_home_action_members(forced, parts, storage);
        const auto share = plan::action_share(plan::HostExecution{}, matrices, parts, 0, 1U << 20U,
                                              false, storage);
        std::vector<double> output(input.size()), diagonal(input.size()), mix(share.mix_elements),
            stage(share.stage_elements), partial(share.partial_elements),
            packed_input(input.size()), pair_output(input.size()), pair_diagonal(input.size());
        const BatchedPairVector vector(basis);
        vector.gather(input, packed_input);
        const plan::ActionArenas buffers{{packed_input.data(), output.data(),
                                          const_cast<double*>(left.values.data()),
                                          const_cast<double*>(right.values.data()), partial.data(),
                                          stage.data(), share.weights, mix.data()}};
        const auto calls = plan::action_calls(plan::HostExecution{}, share, buffers, storage);
        plan::prepare_action_host(share, calls, buffers, diagonal.data(), nullptr);
        plan::apply_action_host(share, calls, nullptr);
        vector.scatter(output, pair_output);
        vector.scatter(diagonal, pair_diagonal);
        check(pair_output, pair_diagonal);
        choices[0] = 3;
        CHECK_THROWS_AS(plan::plan_action(plan::HostExecution{}, words.data(),
                                          static_cast<plan::Index>(words.size()), storage, choices),
                        std::invalid_argument);
    }
#ifndef VM_TEST_CUDA_UNAVAILABLE
    GpuPlannedBackend gpu({resolve_cuda_devices({}).front()}, nullptr);
    const auto owned_templates = plan_batched_action_templates(
        left.layout, right.layout, irreps, first, residuals[first], coefficients.get(), nullptr, 1);
    const auto owned_words =
        batched_action_planner_words(owned_templates, left.layout, right.layout, basis, irreps,
                                     first, gpu.chunk_elements(), 1, {&left.layout, &right.layout});
    const auto counted = plan::gpu_home_action_census(
        owned_words, plan::gpu_home_layout(left.layout, left.layout, false, irreps.size(), 1),
        plan::gpu_home_layout(right.layout, right.layout, true, irreps.size(), 1),
        std::array<plan::Word, 1>{0}, gpu.chunk_elements());
    gpu.prepare(owned_words, gpu.load(left, irreps.size()), gpu.load(right, irreps.size()), basis);
    REQUIRE(counted.devices.size() == 1);
    CHECK(gpu.counts().stage1 == counted.devices[0].flops[1]);
    CHECK(gpu.counts().stage2 == counted.devices[0].flops[2]);
    CHECK(gpu.counts().finals == counted.devices[0].flops[3]);
    const auto report = gpu.take_report();
    const auto bytes = std::find_if(report.bytes.begin(), report.bytes.end(),
                                    [](const auto& row) { return row.first == "action"; });
    REQUIRE(bytes != report.bytes.end());
    CHECK(bytes->second == std::vector<double>{double(counted.devices[0].resident_bytes)});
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
                        devices, nullptr, budget, tiered == 3 ? 64U : 0U,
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
    // H16: dimensions of the implemented normal/complementary representation, not a
    // minimal operator Schmidt rank; the midpoint now uses resident complements.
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

TEST_CASE("home active geometry follows three directions after truncation",
          "[plan][gpu-homes][planned-sweep]") {
    const std::vector<PG> irreps{PG{}, PG{1}, PG{1}, PG{}, PG{}};
    const auto physical = physical_indices(irreps);
    auto sites = initialize_canonical_mps(physical, ReducedCharge{0, 4, {}}, 8, 0);
    const auto terms = dense_test_terms(irreps, irreps.size());
    const auto coefficients = make_plan(irreps, terms);
    planning::PlanningBackend backend(4, 64, 0, 0);
    backend.capacity = std::numeric_limits<std::size_t>::max();
    backend.replay = true;
    PlannedSweep sweep(coefficients, irreps, terms, sites, backend, true, nullptr);
    for (const bool rightward : {true, false, true}) {
        sweep.start_sweep(sites, rightward);
        for_each_bond(rightward, sites.size(), [&](std::size_t first) {
            CAPTURE(rightward, first);
            const TwoSiteTensor pair(sites[first], sites[first + 1]);
            const Su2PairCoupledBasis basis(pair);
            REQUIRE_NOTHROW(sweep.prepare(first, rightward, basis));
            std::vector<double> input(basis.scalar_size());
            for (std::size_t i = 0; i < input.size(); ++i)
                input[i] = std::sin(0.37 * double(i) + 0.11);
            auto split = pair.split_pair(basis, input,
                                         rightward ? SplitDirection::left_to_right
                                                   : SplitDirection::right_to_left,
                                         {.minimum = 2, .maximum = 4});
            if (rightward && first + 2 < sites.size())
                propagate_outward_l2r(split, sites[first + 2]);
            else if (!rightward && first)
                propagate_outward_r2l(split, sites[first - 1]);
            sites[first] = std::move(split.left);
            sites[first + 1] = std::move(split.right);
            REQUIRE_NOTHROW(sweep.advance(sites, first, rightward));
        });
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

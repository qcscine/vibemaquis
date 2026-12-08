#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/planned_sweep.hpp"
#include "dmrg/tensor/ci_deas.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "io/fcidump.hpp"
#include "vibemaquis_determinant_test_oracles.hpp"
#include "vibemaquis_su2_test_oracles.hpp"
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

using namespace vibemaquis;
using namespace vibemaquis::dmrg_detail;

namespace {
std::vector<ReducedIndex> physical(std::size_t n) {
    return std::vector<ReducedIndex>(n, LocalAlgebra(PG{}).physical_index());
}

// Independent brute-force spin/occupation paths; no production counting or fusion routine.
std::vector<CiDeasPath> enumerate(std::span<const ReducedIndex> p, ReducedCharge target,
                                  const ReducedIndex& starts) {
    std::vector<CiDeasPath> out;
    CiDeasPath path;
    std::function<void(std::size_t, ReducedCharge)> visit = [&](std::size_t i, ReducedCharge q) {
        path.push_back(q);
        if (i == p.size()) {
            if (q == target)
                out.push_back(path);
        } else {
            for (const auto& sector : p[i].sectors()) {
                const auto s = sector.charge;
                for (int spin = std::abs(q.spin_twice - s.spin_twice);
                     spin <= q.spin_twice + s.spin_twice; spin += 2)
                    visit(i + 1U,
                          {spin, q.particle_number + s.particle_number,
                           PG{static_cast<unsigned>(q.point_group.irrep ^ s.point_group.irrep)}});
            }
        }
        path.pop_back();
    };
    for (const auto& sector : starts.sectors())
        visit(0U, sector.charge);
    return out;
}
} // namespace

TEST_CASE("CI-DEAS reference minimizes the diagonal with legal spin and irrep", "[ci-deas]") {
    auto p = physical(4U);
    const std::array diagonal{-3.0, -2.0, -1.0, 0.0};
    REQUIRE(ci_deas_reference(p, diagonal, {}, {0, 4, {}}) == std::vector<int>{2, 2, 0, 0});
    const std::array zeros{0.0, 0.0, 0.0, 0.0};
    const std::array<std::size_t, 4> reverse{3, 2, 1, 0};
    REQUIRE(ci_deas_reference(p, zeros, reverse, {0, 2, {}}) == std::vector<int>{0, 0, 0, 2});
    p[1] = LocalAlgebra(PG{1}).physical_index();
    const auto open = ci_deas_reference(p, diagonal, {}, {0, 2, PG{1}});
    REQUIRE(open == std::vector<int>{1, 1, 0, 0});
    REQUIRE_THROWS(ci_deas_reference(physical(1U), std::array{0.0}, {}, {0, 1, {}}));
}

TEST_CASE("CI-DEAS routing suffix equals enumerated environment paths", "[ci-deas]") {
    const auto p = physical(5U);
    const ReducedCharge target{0, 4, {}};
    ReducedIndex left;
    left.insert({}, 1U);
    const std::array<int, 5> ref{2, 2, 0, 0, 0};
    const std::array<std::size_t, 5> priority{4, 3, 2, 1, 0};
    // D exceeds the complete suffix space: every compatible environment path must appear.
    auto env = ci_deas_environment(p, target, left, 0U, ref, priority, 0, 1000U);
    const ProductBasis rows(p[0], left), starts(p[1], rows.index());
    const auto expected = enumerate(std::span(p).subspan(2U), target, starts.index());
    REQUIRE(std::set<CiDeasPath>(env.paths.begin(), env.paths.end()) ==
            std::set<CiDeasPath>(expected.begin(), expected.end()));
    REQUIRE(env.paths.size() == expected.size());
    for (const auto& site : env.suffix) {
        REQUIRE(site.canonical_form() == CanonicalForm::right);
        REQUIRE(site.right_isometry_error() == 0.0);
    }
    REQUIRE(env.capacity == env.unrestricted_capacity);
    auto again = ci_deas_environment(p, target, left, 0U, ref, priority, 0, 1000U);
    REQUIRE(again.paths == env.paths);
    REQUIRE(again.activated == env.activated);
}

TEST_CASE("CI-DEAS restriction freezes occupations and counts holes and particles separately",
          "[ci-deas]") {
    const auto p = physical(6U);
    const ReducedCharge target{0, 6, {}};
    ReducedIndex left;
    left.insert({}, 1U);
    const std::array<int, 6> ref{2, 2, 2, 0, 0, 0};
    const std::array<std::size_t, 6> priority{5, 4, 3, 2, 1, 0};
    const auto env = ci_deas_environment(p, target, left, 0U, ref, priority, 2, 3U);
    REQUIRE(env.excitation_level == 2);
    REQUIRE(env.capacity >= 3U);
    for (const auto& path : env.paths) {
        int holes = 0, particles = 0;
        for (std::size_t j = 0U; j + 1U < path.size(); ++j) {
            const auto n = path[j + 1U].particle_number - path[j].particle_number;
            const auto delta = n - ref[j + 2U];
            holes += std::max(-delta, 0);
            particles += std::max(delta, 0);
            if (std::find(env.activated.begin(), env.activated.end(), j + 2U) ==
                env.activated.end())
                REQUIRE(n == ref[j + 2U]);
        }
        REQUIRE(holes <= env.excitation_level);
        REQUIRE(particles <= env.excitation_level);
    }
}

TEST_CASE("CI-DEAS grows sector-resolved rank and handles the empty suffix", "[ci-deas]") {
    const auto p = physical(6U);
    const ReducedCharge target{0, 6, {}};
    const auto bonds = make_charge_legal_bonds(p, target, 8U);
    const std::array<int, 6> ref{2, 2, 2, 0, 0, 0};
    const std::array<std::size_t, 6> priority{5, 4, 3, 2, 1, 0};
    for (std::size_t first = 0U; first + 1U < p.size(); ++first) {
        const auto env = ci_deas_environment(p, target, bonds[first], first, ref, priority, 0, 8U);
        REQUIRE(env.capacity >= std::min<std::size_t>(8U, env.unrestricted_capacity));
        const TwoSiteTensor pair(
            MpsTensor::from_exact_bonds(p[first], bonds[first], bonds[first + 1U]),
            MpsTensor::from_exact_bonds(p[first + 1U], bonds[first + 1U], env.index));
        std::size_t rank = 0U;
        for (const auto& block : pair.data().blocks())
            rank += std::min(block.values.rows(), block.values.cols());
        REQUIRE(rank == env.capacity);
        if (first + 2U == p.size()) {
            REQUIRE(env.suffix.empty());
            REQUIRE(env.paths.size() == 1U);
        }
    }
}

TEST_CASE("CI-DEAS projected Hamiltonian equals the explicit dense Fock projection", "[ci-deas]") {
    for (const std::size_t n : {4U, 5U}) {
        CAPTURE(n);
        const auto p = physical(n);
        const std::vector<PG> irreps(n);
        const ReducedCharge target{0, 4, {}};
        FcidumpData integrals;
        integrals.norb = n;
        integrals.nelec = 4;
        integrals.one_body = OneBody(n, n);
        integrals.two_body.norb = n;
        integrals.two_body.data.resize(n * n * n * n);
        for (std::size_t i = 0U; i < n; ++i) {
            integrals.one_body(i, i) = -1.0 + 0.1 * static_cast<double>(i);
            integrals.two_body(i, i, i, i) = 0.3;
            for (std::size_t j = 0U; j < i; ++j) {
                integrals.one_body(i, j) = integrals.one_body(j, i) = 0.02;
                assign_two_body_orbit(integrals.two_body, two_body_orbit(i, j, i, j), 0.01);
                assign_two_body_orbit(integrals.two_body, two_body_orbit(i, i, j, j), 0.04);
            }
        }
        const auto terms = lower_integrals(integrals, irreps);
        const auto plan = std::make_shared<BoundaryCoefficientPlan>(irreps, terms);
        auto sites = initialize_canonical_mps(p, target, 8U, 0U);
        std::vector<int> ref(n);
        ref[0] = ref[1] = 2;
        std::vector<std::size_t> priority(n);
        std::iota(priority.rbegin(), priority.rend(), 0U);
        auto env = ci_deas_environment(p, target, sites[0].left_index(), 0U, ref, priority, 1, 4U);
        install_ci_deas(sites, 0U, env, 13U);
        HostPlannedBackend engine;
        PlannedSweep sweep(plan, irreps, terms, sites, engine, true, nullptr, {}, true);
        sweep.start_sweep(sites, true);
        sweep.replace_suffix(sites, 2U);
        const TwoSiteTensor pair(sites[0], sites[1]);
        const Su2PairCoupledBasis basis(pair);
        sweep.prepare(0U, true, basis);
        const auto dimension = basis.scalar_size();
        std::vector<std::vector<double>> vectors;
        for (std::size_t column = 0U; column < dimension; ++column) {
            std::vector<double> unit(dimension);
            unit[column] = 1.0;
            auto split =
                pair.split_pair(basis, unit, SplitDirection::left_to_right, {.maximum = 1024U});
            std::vector<MpsTensor> state;
            state.push_back(std::move(split.left));
            state.push_back(std::move(split.right));
            for (std::size_t j = 2U; j < sites.size(); ++j)
                state.push_back(sites[j].clone());
            vectors.push_back(su2_test::expand_highest_weight(state, target));
        }
        for (std::size_t column = 0U; column < dimension; ++column) {
            std::vector<double> unit(dimension), actual(dimension);
            unit[column] = 1.0;
            engine.apply(unit, actual);
            const auto action =
                determinant_test::dense_hamiltonian_action(integrals, vectors[column]);
            for (std::size_t row = 0U; row < dimension; ++row) {
                const auto gram = std::inner_product(vectors[row].begin(), vectors[row].end(),
                                                     vectors[column].begin(), 0.0);
                REQUIRE_THAT(gram, Catch::Matchers::WithinAbs(row == column ? 1.0 : 0.0, 1e-12));
                const auto expected = std::inner_product(vectors[row].begin(), vectors[row].end(),
                                                         action.begin(), 0.0);
                REQUIRE_THAT(actual[row], Catch::Matchers::WithinAbs(expected, 1e-12));
            }
        }
    }
}

TEST_CASE("CI-DEAS frozen single occupations retain the complete spin-path environment",
          "[ci-deas]") {
    const auto p = physical(5U);
    const ReducedCharge target{0, 4, {}};
    ReducedIndex left;
    left.insert({}, 1U);
    const std::array<int, 5> reference{2, 0, 1, 1, 0};
    const std::array<std::size_t, 5> priority{4, 3, 2, 1, 0};
    const auto env = ci_deas_environment(p, target, left, 0U, reference, priority, 2, 2U);
    const std::set<CiDeasPath> expected{{{0, 2, {}}, {1, 3, {}}, {0, 4, {}}, {0, 4, {}}},
                                        {{2, 2, {}}, {1, 3, {}}, {0, 4, {}}, {0, 4, {}}}};
    REQUIRE(std::set<CiDeasPath>(env.paths.begin(), env.paths.end()) == expected);
    REQUIRE(env.activated.empty());
    for (const auto& site : env.suffix)
        REQUIRE(site.right_isometry_error() == 0.0);
}

TEST_CASE("CI-DEAS transferred guess equals the full Fock-space projection", "[ci-deas]") {
    bool lost_weight = false;
    for (const std::size_t n : {4U, 5U, 6U}) {
        auto p = physical(n);
        p[0] = p[1] = LocalAlgebra(PG{1}).physical_index();
        const ReducedCharge target{0, static_cast<int>(2U * (n / 2U)), {}};
        auto sites = initialize_canonical_mps(p, target, 6U, 0U);
        std::vector<int> reference(n);
        std::fill_n(reference.begin(), n / 2U, 2);
        std::vector<std::size_t> priority(n);
        std::iota(priority.rbegin(), priority.rend(), 0U);
        std::vector<CiDeasPath> previous;
        for (std::size_t first = 0U; first + 1U < n; ++first) {
            CAPTURE(n, first);
            auto incoming = su2_test::expand_highest_weight(sites, target);
            const double incoming_norm = std::sqrt(
                std::inner_product(incoming.begin(), incoming.end(), incoming.begin(), 0.0));
            for (auto& value : incoming)
                value /= incoming_norm;
            auto env = ci_deas_environment(p, target, sites[first].left_index(), first, reference,
                                           priority, 1, 6U);
            const double retained = install_ci_deas(sites, first, env, 13U + first, previous);
            const TwoSiteTensor pair(sites[first], sites[first + 1U]);
            const Su2PairCoupledBasis basis(pair);
            if (first == 0U) {
                REQUIRE(retained == 0.0);
            } else {
                REQUIRE(retained > 0.0);
                std::vector<double> actual(basis.scalar_size());
                basis.join(sites[first], sites[first + 1U], actual);
                REQUIRE_THAT(std::inner_product(actual.begin(), actual.end(), actual.begin(), 0.0),
                             Catch::Matchers::WithinAbs(1.0, 1e-12));
                double dense_norm_squared = 0.0;
                std::vector<double> dense_projected(incoming.size());
                // Enumerate every new local basis vector in the full 4^n determinant space.
                for (std::size_t column = 0U; column < actual.size(); ++column) {
                    std::vector<double> unit(actual.size());
                    unit[column] = 1.0;
                    auto split = pair.split_pair(basis, unit, SplitDirection::left_to_right,
                                                 {.maximum = 1024U});
                    std::vector<MpsTensor> state;
                    for (const auto& site : sites)
                        state.push_back(site.clone());
                    state[first] = std::move(split.left);
                    state[first + 1U] = std::move(split.right);
                    const auto vector = su2_test::expand_highest_weight(state, target);
                    const double coefficient =
                        std::inner_product(vector.begin(), vector.end(), incoming.begin(), 0.0);
                    REQUIRE_THAT(actual[column] * retained,
                                 Catch::Matchers::WithinAbs(coefficient, 1e-12));
                    dense_norm_squared += coefficient * coefficient;
                    for (std::size_t i = 0U; i < vector.size(); ++i)
                        dense_projected[i] += coefficient * vector[i];
                }
                REQUIRE_THAT(retained,
                             Catch::Matchers::WithinAbs(std::sqrt(dense_norm_squared), 1e-12));
                const auto transferred = su2_test::expand_highest_weight(sites, target);
                for (std::size_t i = 0U; i < transferred.size(); ++i)
                    REQUIRE_THAT(transferred[i] * retained,
                                 Catch::Matchers::WithinAbs(dense_projected[i], 1e-12));
                lost_weight |= retained < 0.99;
            }
            previous = std::move(env.paths);
            // Model a solved centre and the ordinary sweep's outward gauge transfer.
            std::vector<double> solved(basis.scalar_size());
            for (std::size_t i = 0U; i < solved.size(); ++i)
                solved[i] = std::sin(0.37 * static_cast<double>(i) + 0.11);
            auto split = pair.split_pair(basis, solved, SplitDirection::left_to_right,
                                         {.minimum = 6U, .maximum = 6U});
            if (first + 2U < n)
                propagate_outward_l2r(split, sites[first + 2U]);
            sites[first] = std::move(split.left);
            sites[first + 1U] = std::move(split.right);
        }
    }
    REQUIRE(lost_weight);
}

TEST_CASE("CI-DEAS disjoint suffix projection uses the deterministic random fallback",
          "[ci-deas]") {
    const auto p = physical(6U);
    const ReducedCharge target{0, 6, {}};
    const std::array<int, 6> old_reference{2, 2, 2, 0, 0, 0};
    const std::array<int, 6> new_reference{2, 2, 0, 2, 0, 0};
    const std::array<std::size_t, 6> priority{5, 4, 3, 2, 1, 0};
    auto sites = initialize_canonical_mps(p, target, 1U, 0U);
    auto old =
        ci_deas_environment(p, target, sites[0].left_index(), 0U, old_reference, priority, 0, 1U);
    REQUIRE(install_ci_deas(sites, 0U, old, 13U) == 0.0);
    auto split = TwoSiteTensor(sites[0], sites[1]).split_l2r({.maximum = 1U});
    propagate_outward_l2r(split, sites[2]);
    sites[0] = std::move(split.left);
    sites[1] = std::move(split.right);
    REQUIRE(frobenius_norm(TwoSiteTensor(sites[1], sites[2]).data()) > 0.0);
    auto next =
        ci_deas_environment(p, target, sites[1].left_index(), 1U, new_reference, priority, 0, 1U);
    auto repeat_env =
        ci_deas_environment(p, target, sites[1].left_index(), 1U, new_reference, priority, 0, 1U);
    std::vector<MpsTensor> repeat;
    for (const auto& site : sites)
        repeat.push_back(site.clone());
    REQUIRE(install_ci_deas(sites, 1U, next, 17U, old.paths) == 0.0);
    REQUIRE(install_ci_deas(repeat, 1U, repeat_env, 17U) == 0.0);
    REQUIRE(su2_test::expand_highest_weight(sites, target) ==
            su2_test::expand_highest_weight(repeat, target));
    REQUIRE(frobenius_norm(TwoSiteTensor(sites[1], sites[2]).data()) > 0.0);
}

TEST_CASE("CI-DEAS subnormal transferred guesses use the zero-projection fallback", "[ci-deas]") {
    const auto p = physical(6U);
    const ReducedCharge target{0, 6, {}};
    const std::array<int, 6> reference{2, 2, 2, 0, 0, 0};
    const std::array<std::size_t, 6> priority{5, 4, 3, 2, 1, 0};
    auto sites = initialize_canonical_mps(p, target, 1U, 0U);
    auto old =
        ci_deas_environment(p, target, sites[0].left_index(), 0U, reference, priority, 0, 1U);
    REQUIRE(install_ci_deas(sites, 0U, old, 13U) == 0.0);
    sites[1].scale(1e-320);
    const double norm = frobenius_norm(TwoSiteTensor(sites[1], sites[2]).data());
    REQUIRE(norm > 0.0);
    REQUIRE(norm < std::numeric_limits<double>::min());
    std::vector<MpsTensor> repeat;
    for (const auto& site : sites)
        repeat.push_back(site.clone());
    auto next =
        ci_deas_environment(p, target, sites[1].left_index(), 1U, reference, priority, 0, 1U);
    auto repeat_env =
        ci_deas_environment(p, target, repeat[1].left_index(), 1U, reference, priority, 0, 1U);
    REQUIRE(install_ci_deas(sites, 1U, next, 17U, old.paths) == 0.0);
    REQUIRE(install_ci_deas(repeat, 1U, repeat_env, 17U) == 0.0);
    REQUIRE(su2_test::expand_highest_weight(sites, target) ==
            su2_test::expand_highest_weight(repeat, target));
}

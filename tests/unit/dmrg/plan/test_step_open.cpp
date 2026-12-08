#include "dmrg/backend/host_planned_backend.hpp"
#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_factorization.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#endif
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/plan/step_host.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"
#include "vibemaquis_dense_test_utils.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>

using namespace vibemaquis;
using Catch::Matchers::WithinAbs;

TEST_CASE("rectangular shared step with identity bra matches magnetic density",
          "[white][step][operator-boundary]") {
    const ReducedCharge outside{1, 1, PG{}};
    ReducedIndex outer;
    outer.insert(outside, 2U);
    const LocalAlgebra algebra(PG{});
    const auto physical = algebra.physical_index();
    const OperatorIdentity id{OperatorFamily::neutral_pair, 0, 0, 2};
    const OperatorClass quantum{2, 0, PG{}};
    const BatchedLayout boundary({{quantum, {id}, {{outside, outside, 2U, 2U}}}});
    const std::array values{0.7, -0.2, 0.4, 0.3};
    RecordedStep step;
    SymbolicNode state;
    state.quantum = quantum;
    step.nodes.push_back(state);
    SymbolicNode apply;
    apply.kind = SymbolicNode::Kind::apply;
    apply.quantum = quantum;
    apply.source = 0U;
    apply.local_kind = LocalOperatorKind::identity;
    step.nodes.push_back(apply);
    apply.local_kind = LocalOperatorKind::count;
    step.nodes.push_back(apply);
    SymbolicNode combined;
    combined.kind = SymbolicNode::Kind::combination;
    combined.quantum = quantum;
    combined.terms = {{1U, 1.0}, {2U, 0.3}};
    step.nodes.push_back(combined);
    step.finals.push_back({{id, quantum}, 3U});
    for (const bool right : {false, true}) {
        const ProductBasis grown(physical, outer,
                                 right ? ProductFusion::adjoint_left : ProductFusion::forward);
        ReducedIndex retained;
        for (const auto& sector : grown.index().sectors())
            if (sector.charge.spin_twice != 0)
                retained.insert(sector.charge, 1U);
        auto ket = MpsTensor::from_exact_bonds(physical, right ? retained : outer,
                                               right ? outer : retained);
        ket.fill_random(71U);
        auto bra = MpsTensor::from_exact_bonds(physical, right ? grown.index() : outer,
                                               right ? outer : grown.index());
        for (const auto& path : grown.entries())
            for (std::size_t i = 0; i < 2U; ++i) {
                const auto j = path.offset + i;
                (right ? bra.element(path.left, path.result, path.right, 0U, j, i)
                       : bra.element(path.left, path.right, path.result, 0U, i, j)) = 1.0;
            }
        const auto skeleton = compile_batched_step_skeleton(step, boundary, right);
        const auto symbolic = batched_step_symbolic_words(step, skeleton, boundary, algebra);
        const auto words = batched_step_planner_words(step, skeleton, symbolic, boundary, ket,
                                                      algebra, right, 1U, 128U, &bra);
        const auto site = batched_site_values(ket), operand = batched_site_values(bra);
        REQUIRE_THROWS_AS(plan::run_planned_step_host(words.data(), words.size(), site.data(),
                                                      nullptr, values.data(), 1U, 32U, 32U, false,
                                                      nullptr),
                          std::invalid_argument);
        const auto result =
            plan::run_planned_step_host(words.data(), words.size(), site.data(), operand.data(),
                                        values.data(), 1U, 32U, 32U, false, nullptr);
        const auto layout =
            batched_step_destination(step, skeleton, result.classes, result.blocks, result.slabs);
        ReducedBlockMatrix zero;
        for (const auto& t : grown.index().sectors())
            zero.insert_block(t.charge, t.charge, t.reduced_dimension, t.reduced_dimension);
        std::array programs{words};
        std::array inputs{site, site};
        for (auto& value : inputs[1])
            value *= 2.0;
        const std::array root_weights{0.35, 0.65};
        HostPlannedBackend host({.step_round_elements = 16U});
        const auto host_density = host.step_density(
            programs, inputs, root_weights, operand,
            host.load(std::vector<double>(values.begin(), values.end())), zero.clone(), 1.0);
#ifndef VM_TEST_CUDA_UNAVAILABLE
        GpuPlannedBackend gpu({resolve_cuda_devices({}).front()}, nullptr);
        const auto gpu_density = gpu.step_density(
            programs, inputs, root_weights, operand,
            gpu.load(std::vector<double>(values.begin(), values.end())), zero.clone(), 1.0);
#endif
        bool changed_spin = false, missing_source = false;
        for (const auto& target : grown.index().sectors()) {
            const auto t = target.charge;
            DenseMatrix<double> actual(target.reduced_dimension, target.reduced_dimension);
            DenseMatrix<double> expected(target.reduced_dimension, target.reduced_dimension);
            for (const auto& source : retained.sectors()) {
                const auto s = source.charge;
                const auto block = layout.find_block(0U, s, t);
                if (block != BatchedLayout::npos) {
                    const auto& slab = layout.slab(0U, block);
                    const double weight =
                        right ? 3.0 * (t.spin_twice + 1) / (s.spin_twice + 1) : 1.0;
                    const vm::linalg::MatrixView<const double> matrix(
                        result.destination.data() + layout.offset(0U, block, 0U), slab.rows,
                        slab.cols, 1U, layout.leading_dimension(0U, block));
                    vm::linalg::gemm(weight, vm::linalg::transpose(matrix), matrix, 1.0,
                                     vm::linalg::view(actual));
                }
                for (int mt = -t.spin_twice; mt <= t.spin_twice; mt += 2)
                    for (int ms = -s.spin_twice; ms <= s.spin_twice; ms += 2)
                        for (int q = -2; q <= 2; q += 2) {
                            std::vector<double> transformed(target.reduced_dimension);
                            for (const auto& sp : grown.entries())
                                for (const auto& tp : grown.entries()) {
                                    if (sp.result != s || tp.result != t || sp.left != tp.left)
                                        continue;
                                    double factor = 0.0;
                                    for (int mp = -sp.left.spin_twice; mp <= sp.left.spin_twice;
                                         mp += 2)
                                        for (int mo = -1; mo <= 1; mo += 2)
                                            for (int no = -1; no <= 1; no += 2)
                                                factor += vibemaquis_test::clebsch_gordan(
                                                              sp.left.spin_twice, right ? -mp : mp,
                                                              1, mo, s.spin_twice, ms) *
                                                          vibemaquis_test::clebsch_gordan(
                                                              tp.left.spin_twice, right ? -mp : mp,
                                                              1, no, t.spin_twice, mt) *
                                                          vibemaquis_test::clebsch_gordan(1, mo, 2,
                                                                                          q, 1, no);
                                    for (std::size_t i = 0; i < 2U; ++i)
                                        for (std::size_t j = 0; j < 2U; ++j) {
                                            const double c =
                                                right ? ket.element(sp.left, s, outside, 0U, 0U, i)
                                                      : ket.element(sp.left, outside, s, 0U, i, 0U);
                                            transformed[tp.offset + j] +=
                                                factor * (1.0 + 0.3 * sp.left.particle_number) *
                                                values[i + 2U * j] *
                                                (right ? std::sqrt(3.0) : 1.0) * c;
                                        }
                                }
                            for (std::size_t j = 0; j < transformed.size(); ++j)
                                for (std::size_t i = 0; i < transformed.size(); ++i)
                                    expected(i, j) += transformed[i] * transformed[j] /
                                                      static_cast<double>(s.spin_twice + 1);
                        }
                if (s.spin_twice != t.spin_twice && block != BatchedLayout::npos)
                    changed_spin = true;
            }
            for (std::size_t i = 0; i < actual.size(); ++i) {
                REQUIRE_THAT(actual.data()[i], WithinAbs(expected.data()[i], 1e-12));
                REQUIRE_THAT(host_density.find_block(t, t)->data()[i],
                             WithinAbs(2.95 * expected.data()[i], 1e-12));
#ifndef VM_TEST_CUDA_UNAVAILABLE
                REQUIRE_THAT(gpu_density.find_block(t, t)->data()[i],
                             WithinAbs(2.95 * expected.data()[i], 1e-12));
#endif
            }
            if (retained.find(t) == nullptr)
                for (std::size_t i = 0; i < actual.size(); ++i)
                    missing_source = missing_source || std::abs(actual.data()[i]) > 1e-10;
        }
        REQUIRE(changed_spin);
        REQUIRE(missing_source);
    }
}

TEST_CASE("crossing member selection excludes a disconnected cut", "[white][operator-boundary]") {
    const std::array irreps{PG{}, PG{}, PG{}, PG{}};
    std::vector<TaggedTerm> terms;
    for (std::size_t site = 0; site < irreps.size(); ++site) {
        const auto local = lower_one_body(irreps.size(), irreps, site, site, 1.0);
        terms.insert(terms.end(), local.begin(), local.end());
    }
    for (const bool connected : {false, true}) {
        if (connected) {
            const auto hopping = lower_one_body(irreps.size(), irreps, 0U, 3U, 0.7);
            terms.insert(terms.end(), hopping.begin(), hopping.end());
        }
        const BoundaryCoefficientPlan plan(irreps, terms);
        const auto residuals = boundary_detail::centre_residuals(terms, irreps.size());
        for (const bool right : {false, true}) {
            const auto selected =
                crossing_boundary_members(plan, irreps, 2U, right, residuals[right ? 0U : 2U]);
            REQUIRE(selected.empty() == !connected);
            for (const auto& member : selected) {
                REQUIRE(member.family != OperatorFamily::normal_scalar);
                REQUIRE(member.family != OperatorFamily::scalar_complement);
            }
        }
    }
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("density symmetric eigen provider agrees with LAPACK", "[white][cuda][factorization]") {
    constexpr std::size_t n = 256U;
    DenseMatrix<double> a(n, n), copy(n, n);
    for (std::size_t j = 0; j < n; ++j)
        for (std::size_t i = 0; i < n; ++i)
            a(i, j) = copy(i, j) =
                (i == j ? 2.0 + double(i) / n : 0.0) + 0.001 * std::cos(double(i + j));
    const auto expected = dense_eigen(std::move(copy));
    GpuFactorization provider(int(resolve_cuda_devices({}).front()));
    const auto result = provider.eigen(std::move(a));
    for (std::size_t k = 0; k < n; ++k) {
        REQUIRE_THAT(result.values[k], WithinAbs(expected.values[k], 1e-11));
        for (std::size_t i = 0; i < n; ++i) {
            double residual = -result.values[k] * result.vectors(i, k);
            for (std::size_t j = 0; j < n; ++j)
                residual +=
                    ((i == j ? 2.0 + double(i) / n : 0.0) + 0.001 * std::cos(double(i + j))) *
                    result.vectors(j, k);
            REQUIRE_THAT(residual, WithinAbs(0.0, 1e-11));
        }
    }
}
#endif

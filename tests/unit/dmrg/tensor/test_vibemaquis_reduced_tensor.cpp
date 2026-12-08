#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/contraction/projection.hpp"
#include "dmrg/symmetry/wigner.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "qcmaquis_reference_fixture.hpp"
#include "su2_coupling_reference.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <sched.h>
#include <stdlib.h>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

using Catch::Matchers::WithinAbs;

namespace {

bool terminates_abnormally(const std::function<void()>& operation) {
    const pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDOUT_FILENO);
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        operation();
        _exit(0);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    return !WIFEXITED(status) || WEXITSTATUS(status) != 0;
}

} // namespace

TEST_CASE("vibemaquis reduced indices and blocks are deterministically charge sorted",
          "[vibemaquis][reduced-tensor]") {
    using namespace vibemaquis;
    const ReducedCharge vacuum{0, 0, vibemaquis::PG{0}};
    const ReducedCharge pair{0, 2, vibemaquis::PG{0}};
    const ReducedCharge single{1, 1, vibemaquis::PG{3}};

    ReducedIndex index;
    index.insert(single, 4U);
    index.insert(pair, 2U);
    index.insert(vacuum, 1U);
    REQUIRE(index.sectors().size() == 3U);
    REQUIRE(index.sectors()[0].charge == vacuum);
    REQUIRE(index.sectors()[1].charge == pair);
    REQUIRE(index.sectors()[2].charge == single);
    REQUIRE(index.find(single)->reduced_dimension == 4U);
    REQUIRE(index.find(ReducedCharge{2, 2, vibemaquis::PG{0}}) == nullptr);

    ReducedBlockMatrix blocks;
    blocks.insert_block(single, pair, 2U, 1U)(1U, 0U) = 3.0;
    blocks.insert_block(vacuum, vacuum, 1U, 1U)(0U, 0U) = 2.0;
    REQUIRE(blocks.blocks()[0].source == vacuum);
    REQUIRE(blocks.blocks()[1].source == single);
    REQUIRE(blocks.find_block(pair, pair) == nullptr);
}

TEST_CASE("vibemaquis uses the ordinary block Frobenius inner product",
          "[vibemaquis][reduced-tensor]") {
    using namespace vibemaquis;
    const ReducedCharge q0{0, 0, vibemaquis::PG{0}};
    const ReducedCharge q1{1, 1, vibemaquis::PG{1}};
    ReducedBlockMatrix lhs;
    auto& a = lhs.insert_block(q0, q0, 2U, 2U);
    a(0, 0) = 1.0;
    a(1, 0) = 2.0;
    a(0, 1) = -3.0;
    a(1, 1) = 4.0;
    lhs.insert_block(q1, q1, 1U, 1U)(0, 0) = 5.0;

    ReducedBlockMatrix rhs;
    auto& b = rhs.insert_block(q0, q0, 2U, 2U);
    b(0, 0) = 2.0;
    b(1, 0) = -1.0;
    b(0, 1) = 0.5;
    b(1, 1) = 3.0;

    REQUIRE_THAT(frobenius_inner_product(lhs, rhs), WithinAbs(10.5, 1.0e-14));
    REQUIRE_THAT(frobenius_norm(lhs), WithinAbs(std::sqrt(55.0), 1.0e-14));
}

TEST_CASE("Frobenius norms scale safely across blocks and preserve exceptional values",
          "[vibemaquis][reduced-tensor][norm]") {
    using namespace vibemaquis;
    const ReducedCharge q0{0, 0, {}}, q1{1, 1, {}};
    ReducedBlockMatrix blocks;
    CHECK(frobenius_norm(blocks) == 0.0);
    blocks.insert_block(q0, q0, 1U, 2U);
    blocks.insert_block(q1, q1, 1U, 1U);
    auto& a = *blocks.find_block(q0, q0);
    auto& b = *blocks.find_block(q1, q1);
    CHECK(frobenius_norm(blocks) == 0.0);
    for (const double scale : {1.0, 1e-200, 1e200}) {
        CAPTURE(scale);
        a(0U, 0U) = 2.0 * scale;
        a(0U, 1U) = -3.0 * scale;
        b(0U, 0U) = 6.0 * scale;
        CHECK_THAT(frobenius_norm(blocks) / scale, WithinAbs(7.0, 2e-15));
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    a.fill(0.0);
    b(0U, 0U) = -inf;
    CHECK(frobenius_norm(blocks) == inf);
    a(0U, 0U) = nan;
    CHECK(std::isnan(frobenius_norm(blocks)));
    a(0U, 0U) = inf;
    b(0U, 0U) = nan;
    CHECK(std::isnan(frobenius_norm(blocks)));
    a(0U, 1U) = nan;
    b.fill(0.0);
    CHECK(std::isnan(frobenius_norm(blocks)));
    a = DenseMatrix<double>{};
    CHECK(frobenius_norm(blocks) == 0.0);
    a = DenseMatrix<double>(1024U, 1U);
    for (const auto index : {0U, 511U, 1023U}) {
        a.fill(1.0);
        a.data()[index] = nan;
        CHECK(std::isnan(frobenius_norm(blocks)));
        a.data()[index] = inf;
        CHECK(frobenius_norm(blocks) == inf);
    }
}

TEST_CASE("vibemaquis reduced block BLAS-1 threshold matches scalar operations",
          "[vibemaquis][reduced-tensor][blas]") {
    using namespace vibemaquis;
    const ReducedCharge charge{0, 0, PG{0}};

    for (const std::size_t size : {255U, 256U, 257U}) {
        CAPTURE(size);
        ReducedBlockMatrix x;
        ReducedBlockMatrix y;
        auto& x_block = x.insert_block(charge, charge, size, 1U);
        auto& y_block = y.insert_block(charge, charge, size, 1U);
        std::vector<double> expected_axpy(size);
        std::vector<double> expected_scale(size);
        double expected_dot = 0.0;
        for (std::size_t i = 0; i < size; ++i) {
            x_block.data()[i] = 0.001 * static_cast<double>(i + 1U);
            y_block.data()[i] = 0.25 - 0.0005 * static_cast<double>(i);
            expected_dot += x_block.data()[i] * y_block.data()[i];
            expected_axpy[i] = y_block.data()[i] - 0.75 * x_block.data()[i];
            expected_scale[i] = -0.5 * x_block.data()[i];
        }

        REQUIRE_THAT(frobenius_inner_product(x, y),
                     WithinAbs(expected_dot, 1.0e-12 * std::max(1.0, std::abs(expected_dot))));
        y.axpy(-0.75, x);
        x.scale(-0.5);
        for (std::size_t i = 0; i < size; ++i) {
            REQUIRE_THAT(y_block.data()[i], WithinAbs(expected_axpy[i], 1.0e-15));
            REQUIRE_THAT(x_block.data()[i], WithinAbs(expected_scale[i], 1.0e-15));
        }
    }
}

TEST_CASE("vibemaquis reduced block BLAS-1 preserves scalar nonfinite semantics",
          "[vibemaquis][reduced-tensor][blas]") {
    using namespace vibemaquis;
    const ReducedCharge charge{0, 0, PG{0}};
    constexpr std::size_t size = 256U;
    const std::array<double, 7> special{std::numeric_limits<double>::quiet_NaN(),
                                        std::numeric_limits<double>::infinity(),
                                        -std::numeric_limits<double>::infinity(),
                                        2.0,
                                        -2.0,
                                        0.0,
                                        -0.0};

    ReducedBlockMatrix source;
    ReducedBlockMatrix scaled;
    ReducedBlockMatrix destination;
    auto& source_block = source.insert_block(charge, charge, size, 1U);
    auto& scaled_block = scaled.insert_block(charge, charge, size, 1U);
    auto& destination_block = destination.insert_block(charge, charge, size, 1U);
    std::vector<double> expected_scale(size);
    std::vector<double> expected_axpy(size);
    for (std::size_t i = 0; i < size; ++i) {
        source_block.data()[i] = special[i % special.size()];
        scaled_block.data()[i] = source_block.data()[i];
        destination_block.data()[i] = static_cast<double>(i % 5U) - 2.0;
        expected_scale[i] = scaled_block.data()[i] * 0.0;
        expected_axpy[i] = destination_block.data()[i] + 0.0 * source_block.data()[i];
    }

    const auto axpy_baseline = destination.clone();
    const auto require_scalar_equal = [](double actual, double expected) {
        if (std::isnan(expected)) {
            REQUIRE(std::isnan(actual));
        } else {
            REQUIRE(actual == expected);
            if (expected == 0.0)
                REQUIRE(std::signbit(actual) == std::signbit(expected));
        }
    };

    scaled.scale(0.0);
    destination.axpy(0.0, source);
    for (std::size_t i = 0; i < size; ++i) {
        CAPTURE(i);
        require_scalar_equal(scaled_block.data()[i], expected_scale[i]);
        require_scalar_equal(destination_block.data()[i], expected_axpy[i]);
    }

    for (const double alpha :
         {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        CAPTURE(alpha);
        auto nonfinite_scaled = source.clone();
        auto nonfinite_axpy = axpy_baseline.clone();
        nonfinite_scaled.scale(alpha);
        nonfinite_axpy.axpy(alpha, source);
        const auto& nonfinite_scaled_block = nonfinite_scaled.blocks()[0].values;
        const auto& nonfinite_axpy_block = nonfinite_axpy.blocks()[0].values;
        const auto& baseline_block = axpy_baseline.blocks()[0].values;
        for (std::size_t i = 0; i < size; ++i) {
            CAPTURE(i);
            require_scalar_equal(nonfinite_scaled_block.data()[i], source_block.data()[i] * alpha);
            require_scalar_equal(nonfinite_axpy_block.data()[i],
                                 baseline_block.data()[i] + alpha * source_block.data()[i]);
        }
    }
    REQUIRE(std::isnan(frobenius_inner_product(source, source)));
}

TEST_CASE("vibemaquis reduced block algebra preserves missing and mismatched block failures",
          "[vibemaquis][reduced-tensor]") {
    using namespace vibemaquis;
    const ReducedCharge q0{0, 0, PG{0}};
    const ReducedCharge q1{1, 1, PG{0}};

    ReducedBlockMatrix destination;
    destination.insert_block(q0, q0, 2U, 2U);
    ReducedBlockMatrix missing;
    missing.insert_block(q1, q1, 2U, 2U);
    REQUIRE(frobenius_inner_product(destination, missing) == 0.0);
    REQUIRE(terminates_abnormally([&] { destination.axpy(1.0, missing); }));

    ReducedBlockMatrix mismatched;
    mismatched.insert_block(q0, q0, 1U, 4U);
    REQUIRE(terminates_abnormally([&] { destination.axpy(1.0, mismatched); }));
    REQUIRE(terminates_abnormally([&] { (void)frobenius_inner_product(destination, mismatched); }));
}

TEST_CASE("vibemaquis charge and spin coupling preserve ordered QCMaquis semantics",
          "[vibemaquis][coupling]") {
    using namespace vibemaquis;
    for (const auto angular_momenta :
         {std::array{-1, 0, 0}, std::array{0, -1, 0}, std::array{0, 0, -1}}) {
        CAPTURE(angular_momenta);
        REQUIRE_FALSE(triangle(angular_momenta[0], angular_momenta[1], angular_momenta[2]));
    }

    const ReducedCharge lhs{1, 2, vibemaquis::PG{3}};
    const ReducedCharge rhs{2, -1, vibemaquis::PG{5}};
    REQUIRE_FALSE(fuse_charge(lhs, rhs, 0).has_value());
    const auto fused = fuse_charge(lhs, rhs, 1);
    REQUIRE(fused.has_value());
    REQUIRE(*fused == ReducedCharge{1, 1, vibemaquis::PG{6}});

    REQUIRE(couple(SpinDescriptor{2, -2}, SpinDescriptor{1, 1}) == SpinDescriptor{3, -2});
    REQUIRE(couple(SpinDescriptor{1, 1}, SpinDescriptor{2, -2}) == SpinDescriptor{-1, 1});
    REQUIRE(adjoint(SpinDescriptor{1, 1}) == SpinDescriptor{1, -1});
}

TEST_CASE("vibemaquis QCMaquis coupling factors include dimensions phases and rejection",
          "[vibemaquis][coupling]") {
    using namespace vibemaquis;
    REQUIRE_THAT(mod_coupling(0, 0, 0, 0, 0, 0, 0, 0, 0), WithinAbs(1.0, 1.0e-14));
    REQUIRE(mod_coupling(0, 0, 2, 0, 0, 0, 0, 0, 0) == 0.0);
    REQUIRE_THAT(mod_coupling(1, 1, 0, 1, 1, 0, 0, 0, 0), WithinAbs(0.5, 1.0e-14));
    REQUIRE_THAT(mod_coupling(1, 1, 0, 1, 1, 0, 2, 2, 0), WithinAbs(std::sqrt(3.0) / 2.0, 1.0e-14));
    REQUIRE_THAT(mod_coupling(1, 1, 2, 1, 1, 2, 2, 2, 0), WithinAbs(-0.5, 1.0e-14));
    const auto channels = set_coupling(0, 0, 0, 0, 0, 0, 0, 0, 0, 2.5);
    REQUIRE_THAT(channels[0], WithinAbs(2.5, 1.0e-14));
    REQUIRE(channels[1] == 0.0);
    REQUIRE(channels[2] == 0.0);
    REQUIRE(channels[3] == 0.0);
    REQUIRE_THAT(ordered_mpo_coupling_factor(0, 0, 0, 0, 0, 0), WithinAbs(1.0, 1.0e-14));
    REQUIRE_THAT(ordered_mpo_coupling_factor(1, 0, 1, 1, 1, 0), WithinAbs(-0.5, 1.0e-14));
    REQUIRE_THAT(ordered_mpo_coupling_factor(1, 2, 1, 1, 1, 0),
                 WithinAbs(std::sqrt(3.0) / 2.0, 1.0e-14));
    REQUIRE(ordered_mpo_coupling_factor(0, 0, 0, 1, 0, 0) == 0.0);
}

TEST_CASE("vibemaquis coupling channels match the pinned source corpus",
          "[vibemaquis][coupling][qcmaquis]") {
    using namespace vibemaquis;
    namespace reference = vibemaquis_test::qcmaquis_reference;
    for (const auto& record : reference::wigner_scalars()) {
        const auto& j = record.arguments;
        CAPTURE(record.name);
        REQUIRE_THAT(mod_coupling(j[0], j[1], j[2], j[3], j[4], j[5], j[6], j[7], j[8]),
                     WithinAbs(record.mod_coupling_value, 1.0e-13));
        const auto actual = set_coupling(j[0], j[1], j[2], j[3], j[4], j[5], j[6], j[7], j[8], 1.0);
        for (std::size_t channel = 0; channel < actual.size(); ++channel)
            REQUIRE_THAT(actual[channel], WithinAbs(record.set_coupling_values[channel], 1.0e-13));
    }
}

// The ordered factor (-1)^((jl+jr+sl+sr)/2) sqrt(d_jm d_t) {jl jr t; sr sl jm} is the
// generated tree change T(a, b, c; ab, bc, J) = <((a b)_ab c)_J | (a (b c)_bc)_J> with
// a = jl, b = jr, c = sr, ab = t, bc = jm, J = sl (docs/developer/theory.md (3.5)).
TEST_CASE("vibemaquis ordered MPO factor is the generated tree recoupling",
          "[vibemaquis][coupling][qcmaquis]") {
    using namespace vibemaquis;
    std::size_t admissible = 0U;
    for (int jl = 0; jl <= 2; ++jl)
        for (int jm = 0; jm <= 4; ++jm)
            for (int jr = 0; jr <= 2; ++jr)
                for (int sl = 0; sl <= 2; ++sl)
                    for (int sr = 0; sr <= 2; ++sr)
                        for (int target = 0; target <= 4; ++target) {
                            CAPTURE(jl, jm, jr, sl, sr, target);
                            const double reference =
                                three_factor_recoupling(jl, jr, sr, target, jm, sl);
                            admissible += reference != 0.0;
                            REQUIRE_THAT(ordered_mpo_coupling_factor(jl, jm, jr, sl, sr, target),
                                         WithinAbs(reference, 1.0e-14));
                        }
    REQUIRE(admissible > 50U);
}

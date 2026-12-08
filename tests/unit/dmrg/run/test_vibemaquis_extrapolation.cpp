#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dmrg/run/extrapolation.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <string>
#include <variant>
#include <vector>

namespace {
namespace api = vibemaquis;
namespace detail = vibemaquis::dmrg_detail;

api::ExtrapolationPoint point(std::size_t bond_dim, double discarded, double energy) {
    api::ExtrapolationPoint value;
    value.bond_dim = bond_dim;
    value.discarded_fraction = discarded;
    value.energy = energy;
    return value;
}

// C2 CAS(8,8): a cap of 40 truncates, so its converged state has a discarded weight to fit.
api::DMRGOpts truncated_c2() {
    api::DMRGOpts opts{api::FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                        "tests/data/c2-ccpvdz-cas88.fcidump"},
                       api::Su2Sector{0}};
    opts.max_bond_dims = {16U, 40U};
    opts.max_sweeps = 60U;
    opts.energy_tol = 1.0e-6;
    opts.noise = {1.0e-3, 1.0e-4};
    opts.execution.cpu_threads = 2U;
    return opts;
}

} // namespace

TEST_CASE("extrapolation fit recovers a line and widens its error for curvature",
          "[vibemaquis][extrapolation]") {
    api::Extrapolation line;
    for (const auto& [bond_dim, discarded] : {std::pair{100U, 1.0e-4}, std::pair{80U, 2.0e-4},
                                              std::pair{64U, 4.0e-4}, std::pair{51U, 8.0e-4}})
        line.points.push_back(point(bond_dim, discarded, -10.0 + 3.0 * discarded));
    detail::fit_extrapolation(line, 1e-8);
    REQUIRE(line.energy);
    REQUIRE(*line.energy == Catch::Approx(-10.0).margin(1e-12));
    REQUIRE(*line.slope == Catch::Approx(3.0).epsilon(1e-9));
    REQUIRE(*line.r_squared == Catch::Approx(1.0).margin(1e-12));
    // Exact points: the error is a fifth of the distance from the first point to E0.
    REQUIRE(*line.error == Catch::Approx(3.0e-4 / 5.0).epsilon(1e-6));
    for (const auto& value : line.points)
        REQUIRE(std::abs(*value.residual) < 1e-12);

    auto uncertain = line;
    detail::fit_extrapolation(uncertain, 1e-4);
    REQUIRE(uncertain.energy);
    // The leave-largest-out fit has the larger propagated uncertainty here.
    REQUIRE(*uncertain.error == Catch::Approx(1e-4 * std::sqrt(1.5)).epsilon(1e-9));

    api::Extrapolation curved = line;
    for (auto& value : curved.points)
        value.energy += 2.0e3 * value.discarded_fraction * value.discarded_fraction;
    detail::fit_extrapolation(curved, 1e-8);
    REQUIRE(curved.energy);
    REQUIRE(*curved.r_squared < 1.0);
    // Leaving out the point of largest discarded fraction moves E0; the error covers it.
    REQUIRE(*curved.error > std::abs(*curved.energy - curved.points.front().energy) / 5.0);

    api::Extrapolation few;
    few.points = {point(10U, 1e-3, -1.0), point(8U, 2e-3, -0.9)};
    detail::fit_extrapolation(few, 1e-8);
    REQUIRE_FALSE(few.energy);
    api::Extrapolation flat;
    flat.points = {point(10U, 1e-3, -1.0), point(8U, 1e-3, -0.9), point(6U, 1e-3, -0.8)};
    detail::fit_extrapolation(flat, 1e-8);
    REQUIRE_FALSE(flat.energy);
}

TEST_CASE("extrapolation fit rejects unresolved intercepts and nonfinite outputs",
          "[vibemaquis][extrapolation]") {
    api::Extrapolation fit;
    SECTION("almost equal discarded fractions") {
        fit.points = {point(10U, 1e-6, -100.0), point(8U, 1e-6 + 1e-18, -100.0 + 1e-10),
                      point(6U, 1e-6 + 2e-18, -100.0 + 2e-10)};
    }
    SECTION("relative spread of one part per million amplifies the energy tolerance") {
        fit.points = {point(10U, 1e-6, -100.0), point(8U, 1e-6 + 1e-12, -100.0 + 1e-6),
                      point(6U, 1e-6 + 2e-12, -100.0 + 2e-6)};
    }
    SECTION("nonfinite slope") {
        fit.points = {point(10U, 1e-155, -1e155), point(8U, 2e-155, 0.0), point(6U, 3e-155, 1e155)};
    }
    SECTION("overflowed diagnostics") {
        fit.points = {point(10U, 0.1, -1e200), point(8U, 0.2, 1e200), point(6U, 0.3, -1e200)};
    }
    SECTION("nonfinite energy") {
        fit.points = {point(10U, 0.1, -1.0), point(8U, 0.2, -0.9),
                      point(6U, 0.3, std::numeric_limits<double>::quiet_NaN())};
    }
    // A rejected refit must also clear a previously populated fit.
    fit.energy = fit.slope = fit.r_squared = fit.error = 1.0;
    fit.points.front().residual = 1.0;
    detail::fit_extrapolation(fit, 1e-8);
    REQUIRE_FALSE(fit.energy);
    REQUIRE_FALSE(fit.slope);
    REQUIRE_FALSE(fit.r_squared);
    REQUIRE_FALSE(fit.error);
    for (const auto& value : fit.points)
        REQUIRE_FALSE(value.residual);
}

TEST_CASE("extrapolation rejects an unresolved leave-largest-out fit",
          "[vibemaquis][extrapolation]") {
    api::Extrapolation fit;
    fit.points = {point(10U, 1e-6, -100.0), point(8U, 1e-6 + 1e-18, -100.0 + 1e-10),
                  point(6U, 2e-6, -99.9999)};
    detail::fit_extrapolation(fit, 1e-8);
    REQUIRE_FALSE(fit.energy);
    REQUIRE_FALSE(fit.error);
    for (const auto& value : fit.points)
        REQUIRE_FALSE(value.residual);
}

TEST_CASE("automatic extrapolation points step down by 0.8 without repeats",
          "[vibemaquis][extrapolation]") {
    REQUIRE(detail::automatic_extrapolation_bond_dims(1000U) ==
            std::vector<std::size_t>{800U, 640U, 512U, 409U});
    REQUIRE(detail::automatic_extrapolation_bond_dims(4U) == std::vector<std::size_t>{3U, 2U, 1U});
    REQUIRE(detail::automatic_extrapolation_bond_dims(1U).empty());
}

TEST_CASE("extrapolate rejects invalid points and excited states before solver work",
          "[vibemaquis][extrapolation][validation]") {
    const auto rejected = [](api::DMRGOpts opts, const std::string& message) {
        const auto result = api::run(opts);
        INFO(result.message);
        REQUIRE(result.status == api::Status::validation_failed);
        REQUIRE(result.message.find(message) != std::string::npos);
    };
    auto opts = truncated_c2();
    opts.extrapolate.bond_dims = {30U};
    rejected(opts, "at least two");
    opts.extrapolate.bond_dims = {20U, 30U};
    rejected(opts, "strictly decreasing");
    opts.extrapolate.bond_dims = {40U, 30U};
    rejected(opts, "below the final dmrg.bond_dims.max entry");
    opts.extrapolate.automatic = true;
    opts.extrapolate.bond_dims = {30U, 20U};
    rejected(opts, "either");
    opts = truncated_c2();
    opts.extrapolate.automatic = true;
    opts.nroots = 2U;
    rejected(opts, "valid only for one root");
}

TEST_CASE("extrapolation sweeps below the converged cap and returns the converged state",
          "[vibemaquis][extrapolation]") {
    const auto plain = api::run(truncated_c2());
    INFO(plain.message);
    REQUIRE(plain.status == api::Status::converged);
    REQUIRE_FALSE(plain.roots.front().extrapolation);

    auto opts = truncated_c2();
    opts.extrapolate.bond_dims = {32U, 24U};
    std::vector<std::size_t> announced;
    std::size_t points = 0U;
    opts.progress_callback = [&](const api::ProgressEvent& event) {
        if (const auto* begin = std::get_if<api::ExtrapolationBeginProgress>(&event))
            announced = begin->bond_dimensions;
        if (std::holds_alternative<api::ExtrapolationPointProgress>(event))
            ++points;
    };
    const auto extrapolated = api::run(opts);
    INFO(extrapolated.message);
    REQUIRE(extrapolated.status == api::Status::converged);
    const auto& root = extrapolated.roots.front();
    const auto& reference = plain.roots.front();

    // The run up to convergence is unchanged, and so are the energy and state it returns.
    REQUIRE(*root.energy == *reference.energy);
    const auto rdm_tensor = api::rdm1(*root.wf);
    const auto reference_tensor = api::rdm1(*reference.wf);
    const auto rdm = rdm_tensor.values();
    const auto reference_rdm = reference_tensor.values();
    REQUIRE(rdm.size() == reference_rdm.size());
    for (std::size_t index = 0U; index < rdm.size(); ++index)
        REQUIRE(rdm[index] == Catch::Approx(reference_rdm[index]).margin(1e-12));

    REQUIRE(announced == std::vector<std::size_t>{32U, 24U});
    REQUIRE(points == 2U);
    REQUIRE(root.extrapolation);
    const auto& extrapolation = *root.extrapolation;
    REQUIRE_FALSE(extrapolation.automatic);
    REQUIRE_FALSE(extrapolation.skipped);
    REQUIRE(extrapolation.complete);
    REQUIRE(extrapolation.points.size() == 3U);
    REQUIRE(extrapolation.points[0].bond_dim == 40U);
    REQUIRE(extrapolation.points[0].energy == *reference.energy);
    REQUIRE(extrapolation.points[0].sweeps == reference.sweeps.size());
    REQUIRE(extrapolation.points[1].bond_dim == 32U);
    REQUIRE(extrapolation.points[2].bond_dim == 24U);
    for (std::size_t index = 1U; index < extrapolation.points.size(); ++index) {
        // A smaller cap keeps no more and loses energy.
        REQUIRE(extrapolation.points[index].retained_bond_dim <=
                extrapolation.points[index].bond_dim);
        REQUIRE(extrapolation.points[index].energy > extrapolation.points[0].energy);
        REQUIRE(extrapolation.points[index].sweeps >= 4U);
    }
    REQUIRE(extrapolation.energy);
    REQUIRE(extrapolation.error);
    REQUIRE(*extrapolation.energy < *reference.energy);

    // The extrapolation sweeps follow the run's own, marked, at the points' caps.
    std::size_t marked = 0U;
    for (const auto& sweep : root.sweeps)
        if (sweep.extrapolation) {
            ++marked;
            REQUIRE(sweep.requested_bond_dimension < 40U);
        }
    REQUIRE(marked == root.sweeps.size() - reference.sweeps.size());
    REQUIRE(marked == extrapolation.points[1].sweeps + extrapolation.points[2].sweeps);
}

TEST_CASE("extrapolation skips a state that discarded nothing", "[vibemaquis][extrapolation]") {
    auto opts = truncated_c2();
    opts.max_bond_dims = {200U};
    opts.extrapolate.automatic = true;
    const auto result = api::run(opts);
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    const auto& root = result.roots.front();
    REQUIRE(root.extrapolation);
    REQUIRE(root.extrapolation->skipped);
    REQUIRE(root.extrapolation->points.size() == 1U);
    REQUIRE(*root.extrapolation->energy == *root.energy);
    REQUIRE(*root.extrapolation->error == 0.0);
    for (const auto& sweep : root.sweeps)
        REQUIRE_FALSE(sweep.extrapolation);
}

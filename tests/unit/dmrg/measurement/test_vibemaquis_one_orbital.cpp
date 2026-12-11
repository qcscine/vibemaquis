#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "io/fcidump.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {
namespace api = vibemaquis;

constexpr double one_body = -1.25;
constexpr double repulsion = 0.70;
constexpr double core = 0.40;

std::pair<api::DMRGOpts, api::FcidumpSource> one_orbital_request(int electrons, int ms2) {
    api::FcidumpSource source = api::FcidumpText{"&FCI NORB=1, NELEC=" + std::to_string(electrons) +
                                                 ", MS2=" + std::to_string(ms2) +
                                                 ", ORBSYM=1, ISYM=1 &END\n"
                                                 " 0.70 1 1 1 1\n"
                                                 " -1.25 1 1 0 0\n"
                                                 " 0.40 0 0 0 0\n"};
    api::DMRGOpts request{vibemaquis::FcidumpText{""}, api::Su2Sector{electrons == 1 ? 1 : 0}};
    request.max_bond_dims = {3U};

    request.max_sweeps = 4U;
    request.davidson_max_iterations = 32U;
    request.davidson_tol = 1.0e-12;

    return {std::move(request), std::move(source)};
}

double exact_energy(int electrons) {
    return core + static_cast<double>(electrons) * one_body + (electrons == 2 ? repulsion : 0.0);
}

std::filesystem::path temporary(int electrons) {
    return std::filesystem::temp_directory_path() /
           ("vibemaquis-one-orbital-" + std::to_string(::getpid()) + "-" +
            std::to_string(electrons) + ".h5");
}

void cleanup(const std::filesystem::path& path) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(path.string() + ".tmp", ignored);
}

void require_observables(const api::WF& state, int electrons) {
    const auto rdms = api::rdm12(state);
    REQUIRE(rdms.rdm1.norbitals() == 1U);
    REQUIRE(rdms.rdm1.values().size() == 1U);
    REQUIRE_THAT(rdms.rdm1.values().front(), WithinAbs(static_cast<double>(electrons), 2.0e-12));
    REQUIRE(rdms.rdm2.values().size() == 1U);
    REQUIRE_THAT(rdms.rdm2.values().front(),
                 WithinAbs(static_cast<double>(electrons * (electrons - 1)), 2.0e-12));

    const auto information = api::orb_q_info(state);
    REQUIRE(information.norbitals() == 1U);
    const auto entropy_shape = information.s1().shape();
    REQUIRE(entropy_shape.size() == 1U);
    REQUIRE(entropy_shape.front() == 1U);
    const auto order = information.fiedler_order();
    REQUIRE(order.size() == 1U);
    REQUIRE(order.front() == 0U);
}

} // namespace

TEST_CASE("one-orbital sectors use exact deterministic evaluation for SU2",
          "[vibemaquis][one-orbital]") {
    for (int electrons = 0; electrons <= 2; ++electrons) {
        auto [request, source] = one_orbital_request(electrons, electrons == 1 ? 1 : 0);
        std::vector<api::ProgressStage> stages;
        request.progress_callback = [&](const api::ProgressEvent& event) {
            stages.push_back(api::progress_stage(event));
        };
        const auto first = [&] {
            auto opts = request;
            opts.source = source;
            return vibemaquis::run(opts);
        }();
        const auto second = [&] {
            auto opts = request;
            opts.source = source;
            return vibemaquis::run(opts);
        }();
        INFO(first.message);
        REQUIRE(first.status == api::Status::converged);
        REQUIRE(first.roots.front().updates.empty());
        REQUIRE(first.roots.front().sweeps.empty());
        REQUIRE(first.roots.front().physical_h_napplies == 0U);
        REQUIRE(first.roots.front().energy == second.roots.front().energy);
        REQUIRE(first.roots.front().norm == second.roots.front().norm);
        REQUIRE_THAT(*first.roots.front().energy, WithinAbs(exact_energy(electrons), 2.0e-12));
        REQUIRE_THAT(*first.roots.front().norm, WithinAbs(1.0, 2.0e-12));
        REQUIRE(first.roots.front().wf->valid());
        REQUIRE(first.roots.front().wf->norbitals() == 1U);
        REQUIRE(stages == std::vector<api::ProgressStage>{api::ProgressStage::preflight_complete,
                                                          api::ProgressStage::dmrg_end,
                                                          api::ProgressStage::preflight_complete,
                                                          api::ProgressStage::dmrg_end});
        require_observables(*first.roots.front().wf, electrons);
    }
}

TEST_CASE("SU2 one-orbital terminal callbacks publish atomically",
          "[vibemaquis][one-orbital][su2][callback]") {
    auto [request, source] = one_orbital_request(2, 0);
    request.progress_callback = [](const api::ProgressEvent& event) {
        if (api::progress_stage(event) == api::ProgressStage::dmrg_end)
            throw std::invalid_argument("one-orbital terminal callback sentinel");
    };
    const auto failed = [&] {
        auto opts = request;
        opts.source = source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(failed.status == api::Status::runtime_failed);
    REQUIRE(failed.roots.size() == 1U);
    REQUIRE(failed.roots.front().message == "one-orbital terminal callback sentinel");
    REQUIRE(failed.roots.front().energy.has_value()); // evaluated before the callback failed
    REQUIRE_FALSE(failed.roots.front().wf.has_value());
}

TEST_CASE("one-orbital checkpoints load and restart at the converged exact cursor",
          "[vibemaquis][one-orbital][chkp]") {
    auto [request, source] = one_orbital_request(2, 0);
    const auto path = temporary(2);
    cleanup(path);
    const auto original = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = {}, .output = path};
        return vibemaquis::run(opts);
    }();
    INFO(original.message);
    REQUIRE(original.status == api::Status::converged);
    REQUIRE(std::filesystem::is_regular_file(path));

    auto parsed = api::dmrg_detail::parse_fcidump(std::get<api::FcidumpText>(source).value);
    (void)api::dmrg_detail::normalize_and_validate(request, parsed.integrals);
    const auto identity = api::dmrg_detail::chkp_identity(
        request, api::dmrg_detail::chkp_integral_identity(request, parsed.integrals),
        parsed.integrals.norb);
    const auto cursor = api::dmrg_detail::read_checkpoint(path.string(), &identity);
    REQUIRE(cursor.next_sweep == 0U);
    REQUIRE(cursor.converged);

    const auto loaded = api::load_wf(path.string());
    const auto restarted = [&] {
        auto opts = request;
        opts.source = source;
        opts.chkp = {.restart = path, .output = {}};
        return vibemaquis::run(opts);
    }();
    INFO(restarted.message);
    REQUIRE(restarted.status == api::Status::converged);
    REQUIRE(restarted.roots.front().updates.empty());
    REQUIRE(restarted.roots.front().sweeps.empty());
    REQUIRE(restarted.roots.front().energy == original.roots.front().energy);
    REQUIRE(restarted.roots.front().norm == original.roots.front().norm);
    require_observables(loaded, 2);
    require_observables(*restarted.roots.front().wf, 2);

    {
        request.progress_callback = [](const api::ProgressEvent& event) {
            if (api::progress_stage(event) == api::ProgressStage::dmrg_end)
                throw std::invalid_argument("restart terminal callback sentinel");
        };
        const auto callback_failure = [&] {
            auto opts = request;
            opts.source = source;
            opts.chkp = {.restart = path, .output = {}};
            return vibemaquis::run(opts);
        }();
        REQUIRE(callback_failure.status == api::Status::runtime_failed);
        REQUIRE(callback_failure.roots.front().message == "restart terminal callback sentinel");
        REQUIRE(callback_failure.roots.front().energy.has_value());
        REQUIRE_FALSE(callback_failure.roots.front().wf.has_value());
    }
    cleanup(path);
}

TEST_CASE("invalid and multi-root one-orbital sectors fail before root work",
          "[vibemaquis][one-orbital][validation]") {
    auto [parity, parity_source] = one_orbital_request(1, 0);
    REQUIRE([&] {
        auto opts = parity;
        opts.source = parity_source;
        return vibemaquis::run(opts);
    }()
                .status == api::Status::validation_failed);

    auto [spin, spin_source] = one_orbital_request(0, 0);
    spin.sector = api::Su2Sector{2};
    REQUIRE([&] {
        auto opts = spin;
        opts.source = spin_source;
        return vibemaquis::run(opts);
    }()
                .status == api::Status::validation_failed);

    auto [unreachable, unreachable_source] = one_orbital_request(1, 1);
    auto& text = std::get<api::FcidumpText>(unreachable_source).value;
    text.replace(text.find("ORBSYM=1"), 8U, "ORBSYM=2");
    REQUIRE([&] {
        auto opts = unreachable;
        opts.source = unreachable_source;
        return vibemaquis::run(opts);
    }()
                .status == api::Status::validation_failed);

    auto [request, source] = one_orbital_request(1, 1);
    std::size_t progress = 0U;
    request.progress_callback = [&](const auto&) { ++progress; };
    const auto result = [&] {
        auto opts = request;
        opts.source = source;
        opts.nroots = 2U;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(result.status == api::Status::validation_failed);
    REQUIRE(result.roots.empty());
    REQUIRE(progress == 0U);
}

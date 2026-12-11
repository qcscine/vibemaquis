#include "catch2/catch_message.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"
#include <cstddef>
#include <optional>
#include <utility>

#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/run/multi_root_engine.hpp"
#endif

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

static_assert(std::is_aggregate_v<vibemaquis::RunWarning>);

namespace {
namespace api = vibemaquis;

constexpr const char* three_orbital_fcidump =
    "&FCI NORB=3, NELEC=2, MS2=0, ORBSYM=1,1,1, ISYM=1 &END\n"
    " -1.0 1 1 0 0\n"
    " -1.0 2 2 0 0\n"
    " 0.5 3 3 0 0\n"
    " 0.0 0 0 0 0\n";

api::DMRGOpts opts(api::Su2Sector sector = api::Su2Sector{0}) {
    api::DMRGOpts result{api::FcidumpText{three_orbital_fcidump}, sector};
    result.max_bond_dims = {4U};
    result.max_sweeps = 4U;
    result.noise = {};
    result.stability_check = false;
    result.energy_tol = 1.0e-11;
    result.davidson_max_iterations = 32U;
    result.davidson_tol = 1.0e-12;
    return result;
}

std::pair<api::DMRGOpts, api::FcidumpSource> legacy_opts() {
    api::DMRGOpts result{vibemaquis::FcidumpText{""}, api::Su2Sector{0}};
    result.max_bond_dims = {4U};
    result.max_sweeps = 4U;

    result.energy_tol = 1.0e-11;
    result.davidson_max_iterations = 32U;
    result.davidson_tol = 1.0e-12;

    return {std::move(result), api::FcidumpText{three_orbital_fcidump}};
}

void require_no_wfs(const api::DMRGResult& result) {
    for (const auto& root : result.roots)
        REQUIRE_FALSE(root.wf.has_value());
}

} // namespace

TEST_CASE("unified DMRG validator rejects incompatible controls before solver work",
          "[vibemaquis][dmrg][validation]") {
    REQUIRE(opts().execution.backend == api::Backend::CPU);
    REQUIRE(opts().execution.gpu_devices.empty());
    const auto reject = [](api::DMRGOpts request) {
        std::size_t ncallbacks = 0U;
        request.progress_callback = [&](const auto&) { ++ncallbacks; };
        const auto result = api::run(request);
        REQUIRE(result.status == api::Status::validation_failed);
        REQUIRE(result.roots.empty());
        REQUIRE(ncallbacks == 0U);
    };

    auto request = opts();
    request.nroots = 0U;
    reject(request);

    request = opts();
    request.excited_method = api::MultiRootMethod::state_avg;
    request.weights = {1.0};
    reject(request);

    request = opts();
    request.nroots = 2U;
    request.excited_method = api::MultiRootMethod::sequential;
    request.weights = {0.5, 0.5};
    reject(request);

    request = opts();
    request.nroots = 3U;
    request.excited_method = api::MultiRootMethod::state_avg;
    request.weights = {0.5, 0.5};
    reject(request);
    request.weights = {0.5, -0.5, 1.0};
    reject(request);
    request.weights = {1.0, 0.0, 1.0};
    reject(request);
    request.weights = {0.0, 0.0, 0.0};
    reject(request);
    request.weights = {std::numeric_limits<double>::max(),
                       std::numeric_limits<double>::denorm_min(), 1.0};
    reject(request);

    request = opts();
    request.nroots = std::numeric_limits<std::size_t>::max();
    request.excited_method = api::MultiRootMethod::state_avg;
    std::size_t huge_callbacks = 0U;
    request.progress_callback = [&](const auto&) { ++huge_callbacks; };
    const auto huge = api::run(request);
    REQUIRE(huge.status == api::Status::validation_failed);
    REQUIRE(huge.message.find("exact SU2 sector dimension") != std::string::npos);
    REQUIRE(huge.roots.empty());
    REQUIRE(huge_callbacks == 0U);

    request = opts();
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    request.excited_method = static_cast<api::MultiRootMethod>(255U);
    reject(request);

    request = opts();
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    request.execution.backend = static_cast<api::Backend>(255U);
    reject(request);

#ifdef VM_TEST_CUDA_UNAVAILABLE
    request = opts();
    request.execution.backend = api::Backend::CUDA;
    request.nroots = 2U;
    request.excited_method = api::MultiRootMethod::state_avg;
    reject(request);
#endif

#ifdef VM_TEST_CUDA_UNAVAILABLE
    request = opts();
    request.execution.backend = api::Backend::CUDA;
    reject(request);
#endif
}

TEST_CASE("host DMRG facade covers cheap forwarding and fallback paths",
          "[vibemaquis][dmrg][host][api]") {
    api::DMRGOpts parity_request{
        api::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=1, ORBSYM=1,1, ISYM=1 &END\n"
                         " 0.0 0 0 0 0\n"},
        api::Su2Sector{0}};
    parity_request.max_bond_dims = {1U};
    const auto parity = api::run(parity_request);
    REQUIRE(parity.status == api::Status::validation_failed);
    REQUIRE(parity.message.starts_with("FCIDUMP MS2 projection is impossible for NELEC/NORB"));

    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    REQUIRE(api::to_string(static_cast<api::Sym>(255U)) == "unknown");
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    REQUIRE(api::to_string(static_cast<api::MultiRootMethod>(255U)) == "unknown");
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    REQUIRE(api::to_string(static_cast<api::RootObjective>(255U)) == "unknown");

    REQUIRE_THROWS_AS(api::detail::DMRGFrontendAccess::load_wf("", std::nullopt),
                      std::invalid_argument);
}

TEST_CASE("multi-root runs time every update of every route",
          "[vibemaquis][dmrg][timing][multi-root]") {
    const auto phase_totals = [](const api::dmrg_detail::ScalarPhaseTiming& timing) {
        api::dmrg_detail::ScalarUpdatePhaseWallSeconds total;
        for (const auto& update : timing.updates) {
            total.local_solve += update.phase_wall_seconds.local_solve;
            total.split += update.phase_wall_seconds.split;
            total.boundary += update.phase_wall_seconds.boundary;
            total.update += update.phase_wall_seconds.update;
        }
        return total;
    };

    auto sequential_request = opts();
    sequential_request.nroots = 3U;
    sequential_request.excited_method = api::MultiRootMethod::sequential;
    api::dmrg_detail::ScalarPhaseTiming sequential_timing;
    const auto sequential =
        api::detail::DMRGFrontendAccess::run(sequential_request, &sequential_timing);
    INFO(sequential.message);
    REQUIRE(api::succeeded(sequential.status));
    REQUIRE(sequential.warnings.front().message.starts_with(
        "excited_method \"sequential\" is experimental:"));
    // One record per update of each root, in order and attributed to that root.
    std::size_t record = 0U;
    for (const auto& root : sequential.roots)
        for (const auto& update : root.updates) {
            CAPTURE(root.root_index, record);
            REQUIRE(record < sequential_timing.updates.size());
            const auto& timed = sequential_timing.updates[record++];
            REQUIRE(timed.root == root.root_index);
            REQUIRE(timed.sweep == update.sweep_index);
            REQUIRE(timed.bond == update.bond_index);
            REQUIRE(timed.phase_wall_seconds.update == update.wall_seconds);
        }
    REQUIRE(record == sequential_timing.updates.size());
    const auto sequential_totals = phase_totals(sequential_timing);
    REQUIRE(sequential_totals.local_solve > 0.0);
    REQUIRE(sequential_totals.split > 0.0);
    REQUIRE(sequential_totals.boundary > 0.0);
    REQUIRE(sequential_timing.setup.total_wall_seconds > 0.0);
    REQUIRE(sequential_timing.setup.initial_boundary_wall_seconds > 0.0);
    REQUIRE(sequential_timing.sweep_finalize_wall_seconds > 0.0);
    REQUIRE(sequential_timing.batched_gpu.has_value());
    REQUIRE(sequential_timing.batched_gpu->solves > 0U);

    auto state_avg_request = opts();
    state_avg_request.nroots = 2U;
    state_avg_request.excited_method = api::MultiRootMethod::state_avg;
    state_avg_request.weights = {1.0, 2.0};
    api::dmrg_detail::ScalarPhaseTiming state_avg_timing;
    const auto state_avg =
        api::detail::DMRGFrontendAccess::run(state_avg_request, &state_avg_timing);
    INFO(state_avg.message);
    REQUIRE(api::succeeded(state_avg.status));
    // One shared record per simultaneous update, attributed to no single root.
    const auto& shared_updates = state_avg.roots.front().updates;
    REQUIRE(state_avg_timing.updates.size() == shared_updates.size());
    for (std::size_t update = 0U; update < shared_updates.size(); ++update) {
        CAPTURE(update);
        const auto& timed = state_avg_timing.updates[update];
        REQUIRE_FALSE(timed.root.has_value());
        REQUIRE(timed.sweep == shared_updates[update].sweep_index);
        REQUIRE(timed.bond == shared_updates[update].bond_index);
        REQUIRE(timed.phase_wall_seconds.update == shared_updates[update].wall_seconds);
    }
    for (const auto& root : state_avg.roots) {
        REQUIRE(root.energy == root.sweeps.back().energy);
        std::size_t applies = 0U;
        std::size_t residual_applies = 0U;
        double maximum_residual = 0.0;
        for (const auto& update : root.updates) {
            applies += update.physical_h_napplies;
            residual_applies += update.independent_residual_napplies;
            maximum_residual = std::max(maximum_residual, update.independent_residual_norm);
        }
        REQUIRE(root.physical_h_napplies == applies);
        REQUIRE(root.independent_residual_napplies == residual_applies);
        REQUIRE(root.maximum_independent_residual_norm == maximum_residual);
        REQUIRE(root.norm.has_value());
        REQUIRE(std::abs(*root.norm - 1.0) <= 1.0e-12);
    }
    const auto state_avg_totals = phase_totals(state_avg_timing);
    REQUIRE(state_avg_totals.local_solve > 0.0);
    REQUIRE(state_avg_totals.split > 0.0);
    REQUIRE(state_avg_totals.boundary > 0.0);
    REQUIRE(state_avg_timing.setup.total_wall_seconds > 0.0);
    REQUIRE(state_avg_timing.preparation.input_wall_seconds > 0.0);
    REQUIRE(state_avg_timing.batched_gpu->adjoint_stored_bytes > 0U);
}

// Square H4 triplet under an orbital order whose plain sweeps settle in the first excited
// triplet (-1.5705307616544397 Eh); FCI is -1.921201699003551 Eh (PySCF, FCI benchmark).
constexpr double h4_triplet_fci = -1.921201699003551;

api::DMRGOpts trapped_h4_triplet(api::Backend backend) {
    api::DMRGOpts result{api::FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                          "tests/data/h4_square_r2.0.fcidump"},
                         api::Su2Sector{2}};
    result.orbital_order = {1U, 2U, 3U, 0U};
    result.max_bond_dims = {16U, 64U};
    result.max_sweeps = 12U;
    result.energy_tol = 1.0e-10;
    result.execution.backend = backend;
    return result;
}

double h4_triplet_miss(const api::DMRGResult& result) {
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    REQUIRE(result.roots.front().energy.has_value());
    return *result.roots.front().energy - h4_triplet_fci;
}

TEST_CASE("state-averaged warm-up escapes the square H4 triplet trap without noise",
          "[vibemaquis][dmrg][warmup][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.execution.cpu_threads = 1U;
    const auto plain = api::run(request);
    REQUIRE(h4_triplet_miss(plain) > 0.3);
    REQUIRE_FALSE(plain.warmup);

    // With these deterministic starts, two through four roots retain only excited
    // triplets. Five is the smallest ensemble that includes the ground state.
    for (const auto roots : {2U, 3U, 4U}) {
        request.warmup_roots = roots;
        const auto trapped = api::run(request);
        REQUIRE(h4_triplet_miss(trapped) > 0.3);
    }
    request.warmup_roots = 5U;
    const auto warmed = api::run(request);
    REQUIRE(std::abs(h4_triplet_miss(warmed)) < 1.0e-8);
    REQUIRE(warmed.warmup);
    const auto& warmup = *warmed.warmup;
    REQUIRE(warmup.sweeps.size() == 4U);
    REQUIRE(warmup.bond_dim == request.max_bond_dims.front());
    REQUIRE(warmup.wall_seconds > 0.0);
    for (const auto& sweep : warmup.sweeps) {
        REQUIRE(sweep.energies.size() == 5U);
        REQUIRE(sweep.wall_seconds > 0.0);
    }
    const auto& energies = warmup.sweeps.back().energies;
    REQUIRE(warmup.selected_root ==
            static_cast<std::size_t>(std::min_element(energies.begin(), energies.end()) -
                                     energies.begin()));
    const auto& root = warmed.roots.front();
    REQUIRE(root.sweeps.front().sweep_index == 0U);
    REQUIRE(root.sweeps.front().energy <= energies[warmup.selected_root] + 1.0e-8);
    REQUIRE(root.norm.value() == Catch::Approx(1.0).margin(1.0e-12));
}

TEST_CASE("warm-up selects the lowest endpoint energy even when root zero is higher",
          "[vibemaquis][dmrg][warmup][cpu]") {
    // Short warm-ups of the trapped H4 triplet whose root 0 ends above another root; which ones
    // do depends on rounding, so the first such setting is checked (one must exist).
    bool checked = false;
    for (const auto& [sweeps, dim] : {std::pair{2U, 4U}, std::pair{1U, 4U}, std::pair{1U, 6U},
                                      std::pair{2U, 5U}, std::pair{3U, 6U}, std::pair{2U, 6U}}) {
        auto request = trapped_h4_triplet(api::Backend::CPU);
        request.execution.cpu_threads = 1U;
        request.warmup_roots = 3U;
        request.warmup_bond_dim = dim;
        request.warmup_sweeps = sweeps;
        const auto result = api::run(request);
        INFO(result.message);
        REQUIRE(result.status == api::Status::converged);
        const auto& warmup = *result.warmup;
        const auto& energies = warmup.sweeps.back().energies;
        const auto k = static_cast<std::size_t>(std::min_element(energies.begin(), energies.end()) -
                                                energies.begin());
        if (k == 0U || energies[k] >= energies[0] - 1.0e-4)
            continue;
        CAPTURE(sweeps, dim);
        REQUIRE(warmup.selected_root == k);
        const auto& root = result.roots.front();
        REQUIRE(root.sweeps.front().sweep_index == 0U);
        REQUIRE(root.sweeps.front().energy <= energies[k] + 1.0e-8);
        REQUIRE(root.initial_retained_bond_dimension == request.warmup_bond_dim);
        REQUIRE(root.norm.value() == Catch::Approx(1.0).margin(1.0e-12));
        checked = true;
        break;
    }
    REQUIRE(checked);
}

TEST_CASE("warm-up uses exactly the requested sweeps then restarts the single-root schedule",
          "[vibemaquis][dmrg][warmup][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.execution.cpu_threads = 1U;
    request.warmup_roots = 3U;
    request.warmup_bond_dim = 16U;
    request.warmup_sweeps = GENERATE(1U, 3U, 5U, 6U);
    std::size_t completed_sweeps = 0U;
    request.progress_callback = [&](const api::ProgressEvent& event) {
        if (std::holds_alternative<api::StateAvgSweepCompleteProgress>(event))
            ++completed_sweeps;
    };
    const auto result = api::run(request);
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    REQUIRE(result.warmup->sweeps.size() == request.warmup_sweeps);
    REQUIRE(completed_sweeps == request.warmup_sweeps);
    REQUIRE(result.warmup->bond_dim == 16U);
    REQUIRE(result.roots.front().sweeps.front().sweep_index == 0U);
    REQUIRE(result.roots.front().sweeps.front().requested_bond_dimension == 16U);
    REQUIRE(result.roots.front().updates.front().direction ==
            (request.warmup_sweeps % 2U == 0U ? api::SweepDirection::left_to_right
                                              : api::SweepDirection::right_to_left));
    REQUIRE(result.roots.front().norm.value() == Catch::Approx(1.0).margin(1.0e-12));
}

TEST_CASE("warm-up noise matches StateAvg and the main schedule starts at zero",
          "[vibemaquis][dmrg][warmup][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.execution.cpu_threads = 1U;
    request.max_bond_dims = {16U};
    request.min_bond_dims = {16U};
    request.noise = {1.0e-2, 1.0e-3};
    request.warmup_roots = 3U;
    request.warmup_sweeps = 1U;
    const auto warmed = api::run(request);
    INFO(warmed.message);
    REQUIRE(warmed.status == api::Status::converged);
    REQUIRE(warmed.warmup->sweeps.size() == 1U);
    request.warmup_roots = 1U;
    request.nroots = 3U;
    std::vector<double> first_energies;
    request.progress_callback = [&](const api::ProgressEvent& event) {
        if (const auto* sweep = std::get_if<api::StateAvgSweepCompleteProgress>(&event);
            sweep != nullptr && sweep->sweep_index == 0U)
            first_energies = sweep->energies;
    };
    const auto averaged = api::run(request);
    INFO(averaged.message);
    REQUIRE(averaged.status == api::Status::converged);
    REQUIRE(first_energies == warmed.warmup->sweeps.front().energies);
    REQUIRE(warmed.roots.front().sweeps.front().sweep_index == 0U);
    REQUIRE(warmed.roots.front().sweeps.size() >= 5U);
}

TEST_CASE("warm-up disabled is bitwise identical and invalid controls fail before progress",
          "[vibemaquis][dmrg][warmup][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.execution.cpu_threads = 1U;
    const auto defaults = api::run(request);
    request.warmup_roots = 1U;
    request.warmup_sweeps = 7U;
    request.warmup_bond_dim = 2U;
    const auto disabled = api::run(request);
    REQUIRE(disabled.status == defaults.status);
    REQUIRE_FALSE(disabled.warmup);
    REQUIRE(disabled.roots.front().energy == defaults.roots.front().energy);
    REQUIRE(disabled.roots.front().sweeps.size() == defaults.roots.front().sweeps.size());
    for (std::size_t sweep = 0U; sweep < defaults.roots.front().sweeps.size(); ++sweep)
        REQUIRE(disabled.roots.front().sweeps[sweep].energy ==
                defaults.roots.front().sweeps[sweep].energy);
    bool progress = false;
    request.progress_callback = [&](const api::ProgressEvent&) { progress = true; };
    const auto invalid = [&](const api::DMRGOpts& value, std::string_view message) {
        const auto result = api::run(value);
        REQUIRE(result.status == api::Status::validation_failed);
        REQUIRE(result.message.starts_with(message));
        REQUIRE_FALSE(progress);
    };
    request.warmup_roots = 0U;
    invalid(request, "dmrg.init.warmup.roots must be positive");
    request.warmup_roots = 3U;
    request.nroots = 2U;
    invalid(request, "dmrg.init.warmup.roots >= 2 requires dmrg.roots.count = 1");
    request.nroots = 1U;
    request.warmup_sweeps = 0U;
    invalid(request, "dmrg.init.warmup.sweeps must be positive");
    request.warmup_sweeps = 4U;
    request.warmup_bond_dim = 0U;
    invalid(request, "dmrg.init.warmup.bond_dim must be positive");
}

TEST_CASE("noise and the stability check lead a trapped triplet to its ground state",
          "[vibemaquis][dmrg][noise][stability][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.noise = {};
    request.stability_check = false;
    const auto plain = api::run(request);
    REQUIRE(h4_triplet_miss(plain) > 0.3);
    REQUIRE_FALSE(plain.roots.front().instabilities.has_value());
    REQUIRE(plain.warnings.empty());

    request.noise = {0.0, 0.0};
    const auto zero = api::run(request);
    REQUIRE(zero.roots.front().energy == plain.roots.front().energy);
    REQUIRE(zero.roots.front().updates.size() == plain.roots.front().updates.size());
    for (std::size_t u = 0; u < plain.roots.front().updates.size(); ++u)
        REQUIRE(zero.roots.front().updates[u].energy == plain.roots.front().updates[u].energy);

    request.noise = {1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
    const auto noisy = api::run(request);
    REQUIRE(noisy.warnings.empty());
    REQUIRE(std::abs(h4_triplet_miss(noisy)) < 1.0e-8);
    request.max_sweeps = 24U;
    request.stability_check = true;
    REQUIRE(std::abs(h4_triplet_miss(api::run(request))) < 1.0e-8);
    REQUIRE(noisy.roots.front().sweeps.size() >= 8U);

    request.noise = {};
    request.stability_check = true;
    const auto checked = api::run(request);
    REQUIRE(std::abs(h4_triplet_miss(checked)) < 1.0e-8);
    REQUIRE(checked.roots.front().instabilities.value_or(0U) > 0U);
}

// The two lowest square-H4 triplets: the ground state and the first excited (degenerate) pair.
constexpr std::array<double, 2> h4_triplet_pair_fci{-1.921201699003551, -1.570530761654};

void require_h4_triplet_pair(const api::DMRGResult& result) {
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    REQUIRE(result.roots.size() == 2U);
    for (std::size_t root = 0U; root < 2U; ++root) {
        REQUIRE(result.roots[root].energy.has_value());
        REQUIRE(std::abs(*result.roots[root].energy - h4_triplet_pair_fci[root]) < 1.0e-8);
    }
}

TEST_CASE("noise and the stability check lead a trapped StateAvg triplet pair to its two lowest "
          "states",
          "[vibemaquis][dmrg][noise][stability][state_avg][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.nroots = 2U;
    request.excited_method = api::MultiRootMethod::state_avg;
    request.max_sweeps = 24U;
    request.noise = {};
    request.stability_check = false;
    const auto plain = api::run(request);
    INFO(plain.message);
    REQUIRE(plain.status == api::Status::converged);
    // Both roots settle in the excited pair; the ground state is missed by 0.35 Eh.
    REQUIRE(*plain.roots.front().energy - h4_triplet_pair_fci[0] > 0.3);
    REQUIRE_FALSE(plain.roots.front().instabilities.has_value());
    REQUIRE(plain.warnings.empty());

    request.noise = {1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
    const auto noisy = api::run(request);
    require_h4_triplet_pair(noisy);
    request.stability_check = true;
    require_h4_triplet_pair(api::run(request));
    REQUIRE(noisy.warnings.empty());
    REQUIRE(noisy.roots.front().sweeps.size() >= 8U);

    request.noise = {};
    request.stability_check = true;
    const auto checked = api::run(request);
    require_h4_triplet_pair(checked);
    REQUIRE(checked.warnings.empty());
    for (const auto& root : checked.roots)
        REQUIRE(root.instabilities.value_or(0U) > 0U);
    std::size_t probed = 0U;
    for (const auto& update : checked.roots.front().updates)
        if (update.stability_gap)
            ++probed;
    REQUIRE(probed > 0U);
}

TEST_CASE("random noise also preserves sequential excited-root endpoint constraints",
          "[vibemaquis][dmrg][noise][multi-root]") {
    for (const auto backend : {api::Backend::CPU
#ifndef VM_TEST_CUDA_UNAVAILABLE
                               ,
                               api::Backend::CUDA
#endif
         }) {
        auto request = trapped_h4_triplet(backend);
        request.nroots = 2U;
        request.excited_method = api::MultiRootMethod::sequential;
        request.max_sweeps = 16U;
        request.noise = {0.05, 0.05};
        request.davidson_tol = 1e-5;
        request.davidson_max_iterations = 1000U;
        const auto result = api::run(request);
        require_h4_triplet_pair(result);
        REQUIRE(result.roots[1].absolute_normalized_overlaps.size() == 1U);
        CHECK(result.roots[1].absolute_normalized_overlaps.front() <= 1e-8);
    }
}

TEST_CASE("run warnings name the sweep and bond-dimension limits that were hit",
          "[vibemaquis][dmrg][warnings][cpu]") {
    auto request = trapped_h4_triplet(api::Backend::CPU);
    request.noise = {};
    request.stability_check = false;
    request.max_bond_dims = {1U};
    request.max_sweeps = 1U;
    const auto limited = api::run(request);
    INFO(limited.message);
    REQUIRE(limited.status == api::Status::max_sweeps);
    REQUIRE(limited.warnings.size() == 2U);
    REQUIRE(limited.warnings[0].kind == api::WarningKind::max_sweeps);
    REQUIRE(limited.warnings[1].kind == api::WarningKind::bond_dimension_limit);
    REQUIRE(limited.warnings[0].message ==
            "max sweeps reached (with ΔE = n/a); energy is unconverged");
    REQUIRE(limited.warnings[1].message.starts_with("Bond dim hit max at "));
    REQUIRE(limited.warnings[1].message.find(
                " bonds of the final sweep (with discarded fraction ") != std::string::npos);
    REQUIRE(limited.warnings[1].message.ends_with(
        "); energy may be unconverged, consider increasing it"));

    // A cap that fits the space leaves nothing to report.
    const auto defaults = api::run(trapped_h4_triplet(api::Backend::CPU));
    INFO(defaults.message);
    REQUIRE(defaults.status == api::Status::converged);
    REQUIRE(defaults.warnings.empty());
}

TEST_CASE("CPU backend ignores the GPU device ordinals", "[vibemaquis][dmrg][backend][cpu]") {
    auto request = opts();
    request.execution.backend = api::Backend::CPU;
    request.execution.gpu_devices = {std::numeric_limits<std::size_t>::max(), 0U, 0U};
    const auto result = api::run(request);
    INFO(result.message);
    REQUIRE(api::succeeded(result.status));
    REQUIRE(result.roots.size() == 1U);
    REQUIRE(result.roots.front().wf.has_value());
}

TEST_CASE("scratch_dir takes the stored boundaries beyond max_memory",
          "[vibemaquis][dmrg][backend][cpu]") {
    const auto solve = [](std::size_t max_memory, api::dmrg_detail::ScalarPhaseTiming& timing) {
        auto request = opts();
        request.execution.backend = api::Backend::CPU;
        request.execution.max_memory = max_memory;
        request.execution.scratch_dir = std::filesystem::temp_directory_path().string();
        auto result = api::detail::DMRGFrontendAccess::run(request, &timing);
        INFO(result.message);
        REQUIRE(api::succeeded(result.status));
        REQUIRE(result.roots.front().energy.has_value());
        REQUIRE(timing.batched_gpu.has_value());
        return *result.roots.front().energy;
    };
    api::dmrg_detail::ScalarPhaseTiming free_timing, tight_timing;
    const auto free = solve(1000000U, free_timing); // 1 TB
    const auto tight = solve(0U, tight_timing);
    REQUIRE(free_timing.batched_gpu->disk_spilled_bytes == 0U);
    REQUIRE(tight_timing.batched_gpu->disk_spilled_bytes > 0U);
    REQUIRE(tight == free); // stored values round-trip exactly
}

TEST_CASE("without scratch_dir a run beyond max_memory stops, naming both remedies",
          "[vibemaquis][dmrg][backend][cpu]") {
    auto request = opts();
    request.execution.backend = api::Backend::CPU;
    request.execution.max_memory = 0U;
    const auto result = api::run(request);
    CHECK(result.status == api::Status::runtime_failed);
    CHECK(result.message.find("dmrg.execution.max_memory") != std::string::npos);
    CHECK(result.message.find("dmrg.execution.scratch_dir") != std::string::npos);

    request.execution.scratch_dir = "/nonexistent-vibemaquis-scratch";
    CHECK(api::run(request).status == api::Status::validation_failed);
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("public CUDA backend completes an admitted SU2 two-site root",
          "[vibemaquis][dmrg][backend][cuda]") {
    auto request = opts();
    request.execution.backend = api::Backend::CUDA;
    const auto result = api::run(request);
    INFO(result.message);
    REQUIRE(api::succeeded(result.status));
    REQUIRE(result.roots.size() == 1U);
    REQUIRE(result.roots.front().wf.has_value());

    request = opts();
    request.execution.backend = api::Backend::CUDA;
    request.execution.gpu_devices = {std::numeric_limits<std::size_t>::max()};
    const auto bad_device = api::run(request);
    REQUIRE(bad_device.status == api::Status::validation_failed);
    require_no_wfs(bad_device);

    request = opts();
    request.execution.backend = api::Backend::CUDA;
    request.execution.gpu_devices = {0U, 0U};
    const auto repeated_device = api::run(request);
    REQUIRE(repeated_device.status == api::Status::validation_failed);
    require_no_wfs(repeated_device);

    api::DMRGOpts one_site{api::FcidumpText{"&FCI NORB=1, NELEC=2, MS2=0, ORBSYM=1, ISYM=1 &END\n"
                                            " -1.0 1 1 0 0\n 0.0 0 0 0 0\n"},
                           api::Su2Sector{0}};
    one_site.execution.backend = api::Backend::CUDA;
    const auto one_site_result = api::run(one_site);
    REQUIRE(one_site_result.status == api::Status::validation_failed);
    require_no_wfs(one_site_result);
}

TEST_CASE("CUDA noise and stability check lead a trapped triplet to its ground state",
          "[vibemaquis][dmrg][noise][stability][cuda]") {
    auto request = trapped_h4_triplet(api::Backend::CUDA);
    request.noise = {};
    request.stability_check = true;
    const auto checked = api::run(request);
    REQUIRE(std::abs(h4_triplet_miss(checked)) < 1.0e-8);
    REQUIRE(checked.roots.front().instabilities.value_or(0U) > 0U);

    request.stability_check = false;
    request.noise = {1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
    REQUIRE(std::abs(h4_triplet_miss(api::run(request))) < 1.0e-8);
    request.max_sweeps = 24U;
    request.stability_check = true;
    REQUIRE(std::abs(h4_triplet_miss(api::run(request))) < 1.0e-8);
}

TEST_CASE("CUDA noise and the stability check lead a trapped StateAvg triplet pair to its two "
          "lowest states",
          "[vibemaquis][dmrg][noise][stability][state_avg][cuda]") {
    auto request = trapped_h4_triplet(api::Backend::CUDA);
    request.nroots = 2U;
    request.excited_method = api::MultiRootMethod::state_avg;
    request.max_sweeps = 24U;
    request.noise = {};
    request.stability_check = true;
    const auto checked = api::run(request);
    require_h4_triplet_pair(checked);
    REQUIRE(checked.roots.front().instabilities.value_or(0U) > 0U);

    request.stability_check = false;
    request.noise = {1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
    require_h4_triplet_pair(api::run(request));
    request.stability_check = true;
    require_h4_triplet_pair(api::run(request));
}

TEST_CASE("public CUDA backend solves local problems smaller than one buffer granule",
          "[vibemaquis][dmrg][backend][cuda]") {
    // One electron in two orbitals: the Davidson workspace is under the 256-byte minimum
    // that every device buffer allocates, so the phase must reserve that minimum.
    api::DMRGOpts request{api::FcidumpText{"&FCI NORB=2, NELEC=1, MS2=1, ORBSYM=1,1, ISYM=1 &END\n"
                                           " -1.0 1 1 0 0\n 0.1 2 1 0 0\n -0.5 2 2 0 0\n"
                                           " 0.0 0 0 0 0\n"},
                          api::Su2Sector{1}};
    request.max_bond_dims = {4U};
    request.max_sweeps = 4U;
    request.noise = {};
    request.stability_check = false;
    request.execution.backend = api::Backend::CUDA;
    const auto result = api::run(request);
    INFO(result.message);
    REQUIRE(api::succeeded(result.status));
    REQUIRE(result.roots.size() == 1U);
    REQUIRE(result.roots.front().energy.has_value());
    REQUIRE(std::abs(*result.roots.front().energy - (-0.75 - std::hypot(0.25, 0.1))) <= 1.0e-10);
}

TEST_CASE("public CUDA StateAvg publishes the last batched multi-root sweep",
          "[vibemaquis][dmrg][backend][cuda][state_avg]") {
    auto cpu_request = opts();
    cpu_request.nroots = 2U;
    cpu_request.excited_method = api::MultiRootMethod::state_avg;
    cpu_request.weights = {1.0, 2.0};
    cpu_request.davidson_tol = 1.0e-5;
    cpu_request.davidson_max_iterations = 1000U;
    const auto cpu = api::run(cpu_request);
    INFO(cpu.message);
    REQUIRE(api::succeeded(cpu.status));

    auto cuda_request = cpu_request;
    cuda_request.execution.backend = api::Backend::CUDA;
    api::dmrg_detail::ScalarPhaseTiming timing;
    const auto cuda = api::detail::DMRGFrontendAccess::run(cuda_request, &timing);
    INFO(cuda.message);
    REQUIRE(api::succeeded(cuda.status));
    REQUIRE(cuda.excited_method == api::MultiRootMethod::state_avg);
    // One device session; each simultaneous update records its batched work.
    REQUIRE(timing.batched_gpu.has_value());
    REQUIRE(timing.batched_gpu->sessions == 1U);
    REQUIRE(timing.batched_gpu->solves == cuda.roots.front().updates.size());
    REQUIRE(timing.updates.size() == cuda.roots.front().updates.size());
    for (const auto& update : timing.updates) {
        REQUIRE_FALSE(update.root.has_value());
        REQUIRE(update.gpu_action.has_value());
        REQUIRE(update.gpu_action->applies > 0U);
    }
    REQUIRE(cuda.roots.size() == 2U);
    REQUIRE(cuda.weights == cpu.weights);

    for (std::size_t root = 0U; root < cuda.roots.size(); ++root) {
        CAPTURE(root);
        REQUIRE(cuda.roots[root].wf.has_value());
        REQUIRE(cuda.roots[root].objective_kind == api::RootObjective::state_avg);
        REQUIRE(cuda.roots[root].energy.has_value());
        REQUIRE(cpu.roots[root].energy.has_value());
        REQUIRE(std::abs(*cuda.roots[root].energy - *cpu.roots[root].energy) <= 2.0e-5);
        REQUIRE(cuda.roots[root].objective.has_value());
        REQUIRE(cpu.roots[root].objective.has_value());
        REQUIRE(std::abs(*cuda.roots[root].objective - *cpu.roots[root].objective) <= 2.0e-5);
        REQUIRE(cuda.roots[root].updates.size() == cpu.roots[root].updates.size());
        std::size_t attributed_applies = 0U;
        std::size_t attributed_residual_applies = 0U;
        std::size_t update_iterations = 0U;
        for (std::size_t update = 0U; update < cuda.roots[root].updates.size(); ++update) {
            const auto& actual = cuda.roots[root].updates[update];
            const auto& expected = cpu.roots[root].updates[update];
            CAPTURE(root, update, actual.energy, expected.energy);
            REQUIRE(std::abs(actual.energy - expected.energy) <= 1.0e-8);
            REQUIRE(std::abs(actual.independent_residual_norm -
                             expected.independent_residual_norm) <= 2.0e-5);
            REQUIRE(actual.retained_bond_dimension == expected.retained_bond_dimension);
            REQUIRE(actual.retained_full_bond_dimension == expected.retained_full_bond_dimension);
            REQUIRE(std::abs(actual.discarded_fraction - expected.discarded_fraction) <= 1.0e-8);
            REQUIRE(std::abs(actual.discarded_weight - expected.discarded_weight) <= 1.0e-8);
            REQUIRE(actual.independent_residual_napplies == 1U);
            REQUIRE(actual.local_niterations.has_value());
            REQUIRE(actual.physical_h_napplies ==
                    (root == 0U ? *actual.local_niterations + 1U : 1U));
            attributed_applies += actual.physical_h_napplies;
            attributed_residual_applies += actual.independent_residual_napplies;
            update_iterations += *actual.local_niterations;
        }
        REQUIRE(cuda.roots[root].local_niterations.has_value());
        REQUIRE(*cuda.roots[root].local_niterations == update_iterations);
        REQUIRE(cuda.roots[root].physical_h_napplies == attributed_applies);
        REQUIRE(cuda.roots[root].independent_residual_napplies == attributed_residual_applies);
        REQUIRE(cuda.roots[root].energy == cuda.roots[root].sweeps.back().energy);
    }
    REQUIRE(cuda.roots[1].absolute_normalized_overlaps.size() == 1U);
    REQUIRE(cuda.roots[1].absolute_normalized_overlaps.front() <= 1.0e-8);
    REQUIRE(cpu.roots[1].absolute_normalized_overlaps.size() == 1U);
    REQUIRE(std::abs(cuda.roots[1].absolute_normalized_overlaps.front() -
                     cpu.roots[1].absolute_normalized_overlaps.front()) <= 1.0e-8);

    auto incomplete_request = cuda_request;
    incomplete_request.progress_callback = {};
    incomplete_request.max_sweeps = 1U;
    const auto incomplete = api::run(incomplete_request);
    REQUIRE(incomplete.status == api::Status::max_sweeps); // published unconverged
    for (const auto& root : incomplete.roots)
        REQUIRE(root.wf.has_value());
}

TEST_CASE("public CUDA sequential roots use batched scalar and projected actions",
          "[vibemaquis][dmrg][backend][cuda][sequential]") {
    auto cpu_request = opts();
    cpu_request.nroots = 3U;
    // Retained multiplets of roundoff weight would otherwise be kept or dropped by the
    // order of floating-point sums, which differs between the device and host solvers.
    cpu_request.discarded_weight_cutoff = 1.0e-10;
    cpu_request.excited_method = api::MultiRootMethod::sequential;
    const auto cpu = api::run(cpu_request);
    INFO(cpu.message);
    REQUIRE(api::succeeded(cpu.status));

    auto cuda_request = cpu_request;
    cuda_request.execution.backend = api::Backend::CUDA;
    api::dmrg_detail::ScalarPhaseTiming timing;
    const auto cuda = api::detail::DMRGFrontendAccess::run(cuda_request, &timing);
    INFO(cuda.message);
    REQUIRE(api::succeeded(cuda.status));
    REQUIRE(cuda.excited_method == api::MultiRootMethod::sequential);
    // One device session per root, combined; each update records its root and batched work.
    REQUIRE(timing.batched_gpu.has_value());
    REQUIRE(timing.batched_gpu->sessions == 3U);
    REQUIRE(timing.setup.device_wall_seconds > 0.0);
    for (const auto& update : timing.updates) {
        REQUIRE(update.root.has_value());
        REQUIRE(update.gpu_action.has_value());
        REQUIRE(update.gpu_action->applies > 0U);
    }
    REQUIRE(cuda.roots.size() == 3U);
    REQUIRE(cuda.roots.size() == cpu.roots.size());
    std::size_t expected_routes = 0U;
    for (std::size_t root = 0U; root < cuda.roots.size(); ++root) {
        CAPTURE(root);
        const auto& actual = cuda.roots[root];
        const auto& expected = cpu.roots[root];
        REQUIRE(actual.wf.has_value());
        REQUIRE(actual.objective_kind ==
                (root == 0U ? api::RootObjective::physical : api::RootObjective::constrained));
        REQUIRE(actual.energy.has_value());
        REQUIRE(expected.energy.has_value());
        REQUIRE(std::abs(*actual.energy - *expected.energy) <= 1.0e-9);
        REQUIRE(actual.updates.size() == expected.updates.size());
        expected_routes += actual.updates.size();
        for (std::size_t index = 0U; index < actual.updates.size(); ++index) {
            const auto& update = actual.updates[index];
            const auto& reference = expected.updates[index];
            CAPTURE(root, index, update.energy, reference.energy);
            REQUIRE(std::abs(update.energy - reference.energy) <= 1.0e-9);
            REQUIRE(std::abs(update.independent_residual_norm -
                             reference.independent_residual_norm) <= 1.0e-9);
            REQUIRE(update.retained_bond_dimension == reference.retained_bond_dimension);
            REQUIRE(update.retained_full_bond_dimension == reference.retained_full_bond_dimension);
            if (root == 0U) {
                REQUIRE_FALSE(update.nconstraints.has_value());
                REQUIRE_FALSE(update.numerical_constraint_rank.has_value());
                REQUIRE_FALSE(update.maximum_constraint_leakage.has_value());
            } else {
                REQUIRE(update.nconstraints == root);
                REQUIRE(update.numerical_constraint_rank == root);
                REQUIRE(update.maximum_constraint_leakage.has_value());
                REQUIRE(*update.maximum_constraint_leakage <= 1.0e-10);
            }
        }
    }
    REQUIRE_FALSE(cuda.roots[1].absolute_normalized_overlaps.empty());
    REQUIRE(cuda.roots[1].absolute_normalized_overlaps.front() <= 1.0e-8);
    REQUIRE(cuda.roots[1].updates.front().nconstraints == 1U);
    REQUIRE(cuda.roots[1].updates.front().numerical_constraint_rank == 1U);
    REQUIRE(cuda.roots[2].absolute_normalized_overlaps.size() == 2U);
    REQUIRE(*std::max_element(cuda.roots[2].absolute_normalized_overlaps.begin(),
                              cuda.roots[2].absolute_normalized_overlaps.end()) <= 1.0e-8);
    REQUIRE(cuda.roots[2].updates.front().nconstraints == 2U);
    REQUIRE(cuda.roots[2].updates.front().numerical_constraint_rank == 2U);
    REQUIRE(timing.updates.size() == expected_routes);
    REQUIRE(timing.batched_gpu->solves == expected_routes);
}

TEST_CASE("CUDA multi-root sweeps keep the CPU trajectory",
          "[vibemaquis][dmrg][backend][cuda][multi-root]") {
    // C2 CAS(8,8) below its complete space: the projected and the state-averaged sweeps keep
    // the host route's energies and retained dimensions. The discard cutoff sits between genuine
    // weights and roundoff, so the retained spaces agree with the host route.
    api::DMRGOpts request{api::FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                           "tests/data/c2-ccpvdz-cas88.fcidump"},
                          api::Su2Sector{0}};
    request.max_bond_dims = {32U};
    request.max_sweeps = 12U;
    request.energy_tol = 1.0e-4;
    request.discarded_weight_cutoff = 1.0e-10;
    request.davidson_tol = 1.0e-10;
    request.davidson_max_iterations = 1000U;
    request.execution.cpu_threads = 2U;
    request.nroots = 2U;
    for (const auto method : {api::MultiRootMethod::sequential, api::MultiRootMethod::state_avg}) {
        CAPTURE(api::to_string(method));
        request.excited_method = method;
        request.execution.backend = api::Backend::CPU;
        const auto cpu = api::run(request);
        request.execution.backend = api::Backend::CUDA;
        api::dmrg_detail::ScalarPhaseTiming timing;
        const auto cuda = api::detail::DMRGFrontendAccess::run(request, &timing);
        INFO(cpu.message);
        INFO(cuda.message);
        // Sequential roots run only after the lower ones converge; the state-averaged
        // trajectory is compared whether or not it converges.
        if (method == api::MultiRootMethod::sequential)
            REQUIRE(api::succeeded(cpu.status));
        REQUIRE(cuda.status == cpu.status);
        REQUIRE(cuda.roots.size() == cpu.roots.size());
        for (std::size_t root = 0U; root < cuda.roots.size(); ++root) {
            const auto& actual = cuda.roots[root].updates;
            const auto& expected = cpu.roots[root].updates;
            REQUIRE(actual.size() == expected.size());
            for (std::size_t update = 0U; update < actual.size(); ++update) {
                CAPTURE(root, update);
                REQUIRE(std::abs(actual[update].energy - expected[update].energy) <= 1.0e-9);
                REQUIRE(actual[update].retained_bond_dimension ==
                        expected[update].retained_bond_dimension);
            }
        }
    }
}
#endif

TEST_CASE("unified callback reentry returns busy without interrupting the outer run",
          "[vibemaquis][dmrg][callback][reentry]") {
    auto request = opts();
    std::optional<api::Status> nested_status;
    request.progress_callback = [&](const auto&) {
        if (!nested_status)
            nested_status = api::run(opts()).status;
    };
    const auto outer = api::run(request);
    INFO(outer.message);
    REQUIRE(api::succeeded(outer.status));
    REQUIRE(nested_status == api::Status::busy);
}

TEST_CASE("unified scalar SU2 preserves energy callbacks and lossless scalar trace",
          "[vibemaquis][dmrg][scalar][parity]") {
    auto [legacy, legacy_source] = legacy_opts();
    std::vector<std::string> legacy_events;
    legacy.progress_callback = [&](const auto& event) {
        legacy_events.push_back(api::progress_event_to_json(event));
    };
    const auto expected = [&] {
        auto opts = legacy;
        opts.source = legacy_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(api::succeeded(expected.status));

    auto request = opts();
    request.excited_method = api::MultiRootMethod::state_avg;
    std::vector<std::string> events;
    request.progress_callback = [&](const auto& event) {
        events.push_back(api::progress_event_to_json(event));
    };
    const auto result = api::run(request);
    INFO(result.message);
    REQUIRE(api::succeeded(result.status));
    REQUIRE(result.excited_method == api::MultiRootMethod::sequential);
    REQUIRE(result.weights.empty());
    REQUIRE(result.roots.size() == 1U);
    REQUIRE(result.roots.front().energy == expected.roots.front().energy);
    REQUIRE(result.roots.front().wf.has_value());
    REQUIRE_FALSE(events.empty());

    const auto& trace = result.roots.front();
    const auto& expected_trace = expected.roots.front();
    REQUIRE(trace.updates.size() == expected_trace.updates.size());
    REQUIRE(trace.sweeps.size() == expected_trace.sweeps.size());
    REQUIRE(trace.physical_h_napplies == expected_trace.physical_h_napplies);
    REQUIRE(trace.initial_requested_bond_dimension ==
            expected_trace.initial_requested_bond_dimension);
    for (std::size_t update = 0U; update < trace.updates.size(); ++update) {
        REQUIRE(trace.updates[update].energy == expected_trace.updates[update].energy);
        REQUIRE(trace.updates[update].physical_h_napplies ==
                expected_trace.updates[update].physical_h_napplies);
        REQUIRE(trace.updates[update].nsolves == expected_trace.updates[update].nsolves);
    }
    for (std::size_t sweep = 0U; sweep < trace.sweeps.size(); ++sweep) {
        REQUIRE(trace.sweeps[sweep].maximum_discarded_weight ==
                expected_trace.sweeps[sweep].maximum_discarded_weight);
        REQUIRE(trace.sweeps[sweep].nupdates == expected_trace.sweeps[sweep].nupdates);
    }
}

TEST_CASE("singleton ensemble RDM uses direct SU2 measurement with one weight",
          "[vibemaquis][dmrg][ensemble-rdm][singleton]") {
    const std::array<api::Su2Sector, 1U> sectors{api::Su2Sector{0}};
    for (const auto& sector : sectors) {
        const auto result = api::run(opts(sector));
        REQUIRE(api::succeeded(result.status));
        REQUIRE(result.roots.size() == 1U);
        const auto direct = api::rdm12(*result.roots.front().wf);

        for (const auto& weights : {std::vector<double>{}, std::vector<double>{2.0}}) {
            const auto ensemble = api::rdm12(result, weights);
            REQUIRE(ensemble.rdm1.values().size() == direct.rdm1.values().size());
            REQUIRE(ensemble.rdm2.values().size() == direct.rdm2.values().size());
            for (std::size_t i = 0U; i < direct.rdm1.values().size(); ++i)
                REQUIRE(ensemble.rdm1.values()[i] == direct.rdm1.values()[i]);
            for (std::size_t i = 0U; i < direct.rdm2.values().size(); ++i)
                REQUIRE(ensemble.rdm2.values()[i] == direct.rdm2.values()[i]);
        }

        for (const auto& weights : {std::vector<double>{0.0}, std::vector<double>{-1.0},
                                    std::vector<double>{std::numeric_limits<double>::infinity()},
                                    std::vector<double>{1.0, 1.0}}) {
            REQUIRE_THROWS_AS(api::rdm1(result, weights), std::invalid_argument);
            REQUIRE_THROWS_AS(api::rdm2(result, weights), std::invalid_argument);
            REQUIRE_THROWS_AS(api::rdm12(result, weights), std::invalid_argument);
        }
    }
}

TEST_CASE("unified sequential failure preserves root traces and clears every WF",
          "[vibemaquis][dmrg][sequential][atomicity]") {
    auto request = opts();
    request.nroots = 3U;
    request.excited_method = api::MultiRootMethod::sequential;
    request.progress_callback = [](const auto& event) {
        const auto* begin = std::get_if<api::RootBeginProgress>(&event);
        if (begin != nullptr && begin->root_index == 1U)
            throw std::runtime_error("stop after root zero");
    };
    const auto failed = api::run(request);
    REQUIRE(failed.status == api::Status::runtime_failed);
    REQUIRE(failed.roots.size() == 1U);
    REQUIRE(api::succeeded(failed.roots.front().status));
    REQUIRE(failed.roots.front().energy.has_value());
    REQUIRE_FALSE(failed.roots.front().updates.empty());
    require_no_wfs(failed);

    request.progress_callback = {};
    const auto solved = api::run(request);
    INFO(solved.message);
    REQUIRE(api::succeeded(solved.status));
    REQUIRE(solved.roots.size() == 3U);
    for (const auto& root : solved.roots) {
        REQUIRE(api::succeeded(root.status));
        REQUIRE(root.energy.has_value());
        REQUIRE(root.wf.has_value());
    }
}

TEST_CASE("unified StateAvg publishes normalized weights roots and owned ensemble RDMs",
          "[vibemaquis][dmrg][state_avg][rdm]") {
    auto request = opts();
    request.nroots = 3U;
    request.excited_method = api::MultiRootMethod::state_avg;
    request.weights = {1.0, 2.0, 3.0};
    auto result = api::run(request);
    INFO(result.message);
    REQUIRE(api::succeeded(result.status));
    REQUIRE(result.excited_method == api::MultiRootMethod::state_avg);
    REQUIRE(result.roots.size() == 3U);
    REQUIRE(result.weights.size() == 3U);
    REQUIRE(std::abs(result.weights[0] - 1.0 / 6.0) <= 1.0e-15);
    REQUIRE(std::abs(result.weights[1] - 2.0 / 6.0) <= 1.0e-15);
    REQUIRE(std::abs(result.weights[2] - 3.0 / 6.0) <= 1.0e-15);
    for (const auto& root : result.roots) {
        REQUIRE(root.objective_kind == api::RootObjective::state_avg);
        REQUIRE(root.wf.has_value());
        REQUIRE_FALSE(root.updates.empty());
        REQUIRE_FALSE(root.updates.front().nsolves.has_value());
        REQUIRE_FALSE(root.sweeps.empty());
        REQUIRE(root.sweeps.front().maximum_discarded_weight.has_value());
        REQUIRE_FALSE(root.sweeps.front().nupdates.has_value());
    }

    const auto measured = api::rdm12(result);
    REQUIRE(measured.rdm1.valid());
    REQUIRE(measured.rdm2.valid());

    request.weights.clear();
    const auto equal = api::run(request);
    REQUIRE(api::succeeded(equal.status));
    REQUIRE(equal.weights == std::vector<double>{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0});

    result.status = api::Status::runtime_failed;
    REQUIRE_THROWS_AS(api::rdm1(result), std::runtime_error);
}

TEST_CASE("unified StateAvg boundary execution preserves R2 and R4 scientific results",
          "[vibemaquis][dmrg][state_avg][boundary][threads]") {
    for (const std::size_t nroots : {2U, 4U}) {
        CAPTURE(nroots);
        auto request = opts();
        request.nroots = nroots;
        request.excited_method = api::MultiRootMethod::state_avg;
        request.weights.resize(nroots);
        for (std::size_t root = 0U; root < nroots; ++root)
            request.weights[root] = static_cast<double>(root + 1U);

        request.execution.cpu_threads = 1U;
        const auto serial = api::run(request);
        INFO(serial.message);
        REQUIRE(api::succeeded(serial.status));

        request.execution.cpu_threads = 4U;
        const auto parallel = api::run(request);
        INFO(parallel.message);
        REQUIRE(api::succeeded(parallel.status));
        REQUIRE(serial.roots.size() == nroots);
        REQUIRE(serial.weights.size() == nroots);
        REQUIRE(parallel.roots.size() == nroots);
        REQUIRE(parallel.weights.size() == nroots);

        const double weight_sum = static_cast<double>(nroots * (nroots + 1U)) / 2.0;
        double serial_objective = 0.0;
        double parallel_objective = 0.0;
        bool saw_left_to_right = false;
        bool saw_right_to_left = false;
        for (std::size_t root = 0U; root < nroots; ++root) {
            const auto expected_weight = static_cast<double>(root + 1U) / weight_sum;
            REQUIRE(std::abs(parallel.weights[root] - expected_weight) <= 1.0e-15);
            REQUIRE(parallel.roots[root].energy.has_value());
            REQUIRE(serial.roots[root].energy.has_value());
            REQUIRE(std::abs(*parallel.roots[root].energy - *serial.roots[root].energy) <= 1.0e-10);
            if (root != 0U)
                REQUIRE(*parallel.roots[root - 1U].energy <= *parallel.roots[root].energy + 1.0e-9);

            const auto& serial_trace = serial.roots[root];
            const auto& trace = parallel.roots[root];
            REQUIRE(serial_trace.norm.has_value());
            REQUIRE(trace.norm.has_value());
            REQUIRE(std::abs(*trace.norm - 1.0) <= 1.0e-12);
            REQUIRE(std::abs(*trace.norm - *serial_trace.norm) <= 1.0e-12);
            REQUIRE(trace.maximum_independent_residual_norm.has_value());
            REQUIRE(*trace.maximum_independent_residual_norm <= 1.0e-9);
            REQUIRE(trace.independent_residual_napplies > 0U);
            REQUIRE(trace.absolute_normalized_overlaps.size() ==
                    serial_trace.absolute_normalized_overlaps.size());
            for (std::size_t other = 0U; other < trace.absolute_normalized_overlaps.size();
                 ++other) {
                REQUIRE(trace.absolute_normalized_overlaps[other] <= 1.0e-8);
                REQUIRE(std::abs(trace.absolute_normalized_overlaps[other] -
                                 serial_trace.absolute_normalized_overlaps[other]) <= 1.0e-12);
            }
            REQUIRE(trace.updates.size() == serial_trace.updates.size());
            REQUIRE(trace.physical_h_napplies == serial_trace.physical_h_napplies);
            REQUIRE(trace.independent_residual_napplies ==
                    serial_trace.independent_residual_napplies);
            REQUIRE(trace.local_niterations == serial_trace.local_niterations);
            for (std::size_t item = 0U; item < trace.updates.size(); ++item) {
                const auto& serial_update = serial_trace.updates[item];
                const auto& update = trace.updates[item];
                saw_left_to_right |= update.direction == api::SweepDirection::left_to_right;
                saw_right_to_left |= update.direction == api::SweepDirection::right_to_left;
                REQUIRE(update.root_index == serial_update.root_index);
                REQUIRE(update.sweep_index == serial_update.sweep_index);
                REQUIRE(update.bond_index == serial_update.bond_index);
                REQUIRE(update.direction == serial_update.direction);
                REQUIRE(update.requested_bond_dimension == serial_update.requested_bond_dimension);
                REQUIRE(update.retained_bond_dimension == serial_update.retained_bond_dimension);
                REQUIRE(update.retained_full_bond_dimension ==
                        serial_update.retained_full_bond_dimension);
                REQUIRE(update.objective_kind == serial_update.objective_kind);
                REQUIRE(update.nconstraints == serial_update.nconstraints);
                REQUIRE(update.numerical_constraint_rank ==
                        serial_update.numerical_constraint_rank);
                REQUIRE(update.local_niterations == serial_update.local_niterations);
                REQUIRE(update.physical_h_napplies == serial_update.physical_h_napplies);
                REQUIRE(update.independent_residual_napplies ==
                        serial_update.independent_residual_napplies);
                REQUIRE(update.nsolves == serial_update.nsolves);
                REQUIRE(std::abs(update.energy - serial_update.energy) <= 1.0e-9);
                REQUIRE(std::abs(update.objective - serial_update.objective) <= 1.0e-9);
                REQUIRE(std::abs(update.independent_residual_norm -
                                 serial_update.independent_residual_norm) <= 1.0e-9);
                REQUIRE(update.independent_residual_norm <= 1.0e-9);
                REQUIRE(std::abs(update.discarded_weight - serial_update.discarded_weight) <=
                        1.0e-9);
                REQUIRE(std::abs(update.discarded_fraction - serial_update.discarded_fraction) <=
                        1.0e-9);
                REQUIRE(update.maximum_constraint_leakage.has_value() ==
                        serial_update.maximum_constraint_leakage.has_value());
                if (update.maximum_constraint_leakage)
                    REQUIRE(std::abs(*update.maximum_constraint_leakage -
                                     *serial_update.maximum_constraint_leakage) <= 1.0e-9);
            }
            serial_objective =
                std::fma(serial.weights[root], *serial.roots[root].energy, serial_objective);
            parallel_objective =
                std::fma(parallel.weights[root], *parallel.roots[root].energy, parallel_objective);
        }
        REQUIRE(saw_left_to_right);
        REQUIRE(saw_right_to_left);
        REQUIRE(std::abs(parallel_objective - serial_objective) <= 1.0e-10);
        for (const auto& root : parallel.roots) {
            REQUIRE(root.objective.has_value());
            REQUIRE(std::abs(*root.objective - parallel_objective) <= 1.0e-13);
        }

        request.progress_callback = [](const auto& event) {
            if (api::progress_stage(event) == api::ProgressStage::state_avg_sweep_complete)
                throw std::runtime_error("state-average publication veto");
        };
        const auto failed = api::run(request);
        REQUIRE(failed.status == api::Status::runtime_failed);
        REQUIRE(failed.roots.size() == nroots);
        require_no_wfs(failed);

        request.progress_callback = {};
        const auto reused = api::run(request);
        INFO(reused.message);
        REQUIRE(api::succeeded(reused.status));
        REQUIRE(reused.roots.size() == nroots);
        for (const auto& root : reused.roots)
            REQUIRE(root.wf.has_value());
    }
}

TEST_CASE("Random noise restores a pruned long-range singlet dimer", "[noise][pruning][dmrg]") {
    for (const auto backend : {api::Backend::CPU
#ifndef VM_TEST_CUDA_UNAVAILABLE
                               ,
                               api::Backend::CUDA
#endif
         }) {
        api::DMRGOpts opts{
            api::FcidumpText{"&FCI NORB=4, NELEC=2, MS2=0, ORBSYM=1,1,1,1, ISYM=1 &END\n"
                             " -1.0 4 1 0 0\n 5.0 2 2 0 0\n 6.0 3 3 0 0\n"
                             " 2.0 1 1 1 1\n 2.0 4 4 4 4\n 0.0 0 0 0 0\n"},
            api::Su2Sector{0}};
        opts.execution.backend = backend;
        opts.execution.cpu_threads = 1U;
        opts.init_method = api::InitMethod::occ;
        opts.init_occ = {2.0, 0.0, 0.0, 0.0};
        opts.max_bond_dims = {8U};
        opts.min_bond_dims = {1U};
        opts.max_sweeps = 12U;
        const auto plain = api::run(opts);
        REQUIRE(plain.status == api::Status::converged);
        REQUIRE(std::abs(*plain.roots.front().energy - 2.0) < 1e-12);
        // The active singlet dimer's Hamiltonian is [[0,-2],[-2,2]].
        opts.noise = {1.0, 0.1, 0.01};
        const auto noisy = api::run(opts);
        INFO(noisy.message);
        REQUIRE(noisy.status == api::Status::converged);
        REQUIRE(std::abs(*noisy.roots.front().energy - (1.0 - std::sqrt(5.0))) < 1e-10);
    }
}

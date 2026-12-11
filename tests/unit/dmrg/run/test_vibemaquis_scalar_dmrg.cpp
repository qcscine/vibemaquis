#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dense_contraction.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/run/checkpoint_session.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/multi_root_engine.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/run/su2_dmrg.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "host_engine.hpp"
#include "io/fcidump.hpp"
#include "solver/eigensolver.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"
#include "vibemaquis_allocation_counter.hpp"
#include "vibemaquis_determinant_test_oracles.hpp"
#include "vibemaquis_profile_test_utils.hpp"
#include "vibemaquis_session_comparison.hpp"
#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/device.hpp"
#endif
#include "vibemaquis_su2_test_oracles.hpp"

#include "dmrg/tensor/mps_mpo_operations.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

using vibemaquis::profile_test::ScopedEnvironment;

std::pair<vibemaquis::DMRGOpts, vibemaquis::FcidumpSource> cas22_request() {
    vibemaquis::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    vibemaquis::FcidumpSource source =
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n"
                                " -1.0 2 1 0 0\n"
                                " 0.0 0 0 0 0\n"};
    request.sector = vibemaquis::Su2Sector{0};
    request.max_bond_dims = {3};
    request.max_sweeps = 4;

    request.energy_tol = 1.0e-11;
    request.davidson_max_iterations = 32;
    request.davidson_tol = 1.0e-12;

    return {std::move(request), std::move(source)};
}

std::string interacting_fcidump(std::size_t nsites, int electrons, int ms2, double core = 0.0) {
    std::string text = "&FCI NORB=";
    text += std::to_string(nsites);
    text += ", NELEC=";
    text += std::to_string(electrons);
    text += ", MS2=";
    text += std::to_string(ms2);
    text += ", ORBSYM=";
    for (std::size_t i = 0; i < nsites; ++i) {
        if (i != 0U)
            text += ',';
        text += std::to_string(1U + (i & 1U));
    }
    text += ", ISYM=1 &END\n";
    // Seeded, nonzero diagonal/hopping one-body terms and repulsive two-body
    // terms. Hopping connects equal irreps only; all records obey D2h XOR.
    for (std::size_t i = 0; i < nsites; ++i) {
        const double diagonal = -1.3 + 0.17 * static_cast<double>(i);
        text += ' ';
        text += std::to_string(diagonal);
        text += ' ';
        text += std::to_string(i + 1U);
        text += ' ';
        text += std::to_string(i + 1U);
        text += " 0 0\n";
        const double onsite = 0.41 + 0.03 * static_cast<double>(i);
        text += ' ';
        text += std::to_string(onsite);
        for (std::size_t index = 0U; index < 4U; ++index) {
            text += ' ';
            text += std::to_string(i + 1U);
        }
        text += '\n';
        if (i + 2U < nsites) {
            text += " 0.07 ";
            text += std::to_string(i + 3U);
            text += ' ';
            text += std::to_string(i + 1U);
            text += " 0 0\n";
        }
        if (i + 1U < nsites) {
            text += " 0.09 ";
            text += std::to_string(i + 1U);
            text += ' ';
            text += std::to_string(i + 1U);
            text += ' ';
            text += std::to_string(i + 2U);
            text += ' ';
            text += std::to_string(i + 2U);
            text += '\n';
        }
    }
    text += ' ';
    text += std::to_string(core);
    text += " 0 0 0 0\n";
    return text;
}

std::string event_stage(const auto& event) {
    constexpr std::string_view prefix = "\"stage\":\"";
    const auto begin = event.find(prefix);
    if (begin == std::string_view::npos)
        return {};
    const auto value_begin = begin + prefix.size();
    const auto end = event.find('"', value_begin);
    return end == std::string_view::npos
               ? std::string{}
               : std::string(event.substr(value_begin, end - value_begin));
}

std::optional<std::size_t> event_size(std::string_view event, std::string_view key) {
    std::string prefix = "\"";
    prefix += key;
    prefix += "\":";
    const auto begin = event.find(prefix);
    if (begin == std::string_view::npos)
        return std::nullopt;
    const char* first = event.data() + begin + prefix.size();
    std::size_t value = 0U;
    const auto parsed = std::from_chars(first, event.data() + event.size(), value);
    return parsed.ec == std::errc{} ? std::optional<std::size_t>{value} : std::nullopt;
}

std::pair<vibemaquis::DMRGOpts, vibemaquis::FcidumpSource>
interacting_request(std::size_t nsites, int electrons, int target_spin_twice, int ms2) {
    auto [request, source] = cas22_request();
    source = vibemaquis::FcidumpText{interacting_fcidump(nsites, electrons, ms2)};
    request.sector = vibemaquis::Su2Sector{target_spin_twice};
    request.max_bond_dims = {8U};
    request.max_sweeps = 4U;
    // Use three settling sweeps for the deterministic five-site energy trajectory.

    request.energy_tol = 2.0e-10;
    return {std::move(request), std::move(source)};
}

void require_checkpoint_wavefunction_overlap(const std::filesystem::path& lhs,
                                             const std::filesystem::path& rhs) {
    const auto left = vibemaquis::detail::WFAccess::snapshot(vibemaquis::load_wf(lhs.string()));
    const auto right = vibemaquis::detail::WFAccess::snapshot(vibemaquis::load_wf(rhs.string()));
    REQUIRE(left);
    REQUIRE(right);
    REQUIRE(vibemaquis::dmrg_detail::same_wavefunction_layout(left.metadata(), right.metadata()));
    const auto& left_state = std::get<vibemaquis::dmrg_detail::Su2RetainedState>(left.state());
    const auto& right_state = std::get<vibemaquis::dmrg_detail::Su2RetainedState>(right.state());
    REQUIRE(left_state.irreps == right_state.irreps);
    std::vector<vibemaquis::LocalAlgebra> algebra;
    for (const auto irrep : left_state.irreps)
        algebra.emplace_back(irrep);
    const double left_norm = vibemaquis::dmrg_detail::overlap(host_engine(), left_state.sites,
                                                              left_state.sites, algebra);
    const double right_norm = vibemaquis::dmrg_detail::overlap(host_engine(), right_state.sites,
                                                               right_state.sites, algebra);
    const double cross = vibemaquis::dmrg_detail::overlap(host_engine(), left_state.sites,
                                                          right_state.sites, algebra);
    REQUIRE(std::abs(cross) / std::sqrt(left_norm * right_norm) >= 1.0 - 1.0e-10);
}

void require_root_zero_parity(const vibemaquis::DMRGResult& lhs,
                              const vibemaquis::DMRGResult& rhs) {
    REQUIRE(lhs.status == rhs.status);
    REQUIRE(vibemaquis::succeeded(lhs.status) == vibemaquis::succeeded(rhs.status));
    REQUIRE(lhs.message == rhs.message);
    REQUIRE(lhs.input.nsites == rhs.input.nsites);
    REQUIRE(lhs.input.header_nelec == rhs.input.header_nelec);
    REQUIRE(lhs.input.header_ms2 == rhs.input.header_ms2);
    REQUIRE(lhs.input.orbital_irreps == rhs.input.orbital_irreps);
    REQUIRE(lhs.roots.size() == rhs.roots.size());
    REQUIRE(lhs.roots.size() == 1U);
    const auto& a = lhs.roots.front();
    const auto& b = rhs.roots.front();
    REQUIRE(a.status == b.status);
    REQUIRE(a.message == b.message);
    REQUIRE(a.energy == b.energy);
    REQUIRE(a.norm == b.norm);
    REQUIRE(a.initial_requested_bond_dimension == b.initial_requested_bond_dimension);
    REQUIRE(a.initial_retained_bond_dimension == b.initial_retained_bond_dimension);
    REQUIRE(a.initial_retained_full_bond_dimension == b.initial_retained_full_bond_dimension);
    REQUIRE(a.initial_structural_minimum_exceeded_cap == b.initial_structural_minimum_exceeded_cap);
    REQUIRE(a.physical_h_napplies == b.physical_h_napplies);
    REQUIRE(a.independent_residual_napplies == b.independent_residual_napplies);
    REQUIRE(a.maximum_independent_residual_norm == b.maximum_independent_residual_norm);
    REQUIRE(a.updates.size() == b.updates.size());
    REQUIRE(a.sweeps.size() == b.sweeps.size());
    for (std::size_t update = 0U; update < a.updates.size(); ++update) {
        const auto& x = a.updates[update];
        const auto& y = b.updates[update];
        REQUIRE(x.sweep_index == y.sweep_index);
        REQUIRE(x.direction == y.direction);
        REQUIRE(x.bond_index == y.bond_index);
        REQUIRE(x.requested_bond_dimension == y.requested_bond_dimension);
        REQUIRE(x.retained_bond_dimension == y.retained_bond_dimension);
        REQUIRE(x.retained_full_bond_dimension == y.retained_full_bond_dimension);
        REQUIRE(x.energy == y.energy);
        REQUIRE(x.independent_residual_norm == y.independent_residual_norm);
        REQUIRE(x.discarded_weight == y.discarded_weight);
        REQUIRE(x.discarded_fraction == y.discarded_fraction);
        REQUIRE(x.physical_h_napplies == y.physical_h_napplies);
        REQUIRE(x.independent_residual_napplies == y.independent_residual_napplies);
        REQUIRE(x.nsolves == y.nsolves);
    }
    for (std::size_t sweep = 0U; sweep < a.sweeps.size(); ++sweep) {
        const auto& x = a.sweeps[sweep];
        const auto& y = b.sweeps[sweep];
        REQUIRE(x.sweep_index == y.sweep_index);
        REQUIRE(x.requested_bond_dimension == y.requested_bond_dimension);
        REQUIRE(x.energy == y.energy);
        REQUIRE(x.energy_delta == y.energy_delta);
        REQUIRE(x.maximum_discarded_weight == y.maximum_discarded_weight);
        REQUIRE(x.nupdates == y.nupdates);
        REQUIRE(x.converged == y.converged);
    }
}

void require_root_zero_scientific_agreement(const vibemaquis::DMRGResult& lhs,
                                            const vibemaquis::DMRGResult& rhs) {
    REQUIRE(lhs.status == rhs.status);
    REQUIRE(lhs.roots.size() == 1U);
    REQUIRE(rhs.roots.size() == 1U);
    const auto& left = lhs.roots.front();
    const auto& right = rhs.roots.front();
    REQUIRE(left.status == right.status);
    REQUIRE(left.energy);
    REQUIRE(right.energy);
    REQUIRE_THAT(*left.energy, WithinAbs(*right.energy, 1.0e-10));
    REQUIRE(left.updates.size() == right.updates.size());
    for (std::size_t ordinal = 0U; ordinal < left.updates.size(); ++ordinal) {
        REQUIRE(left.updates[ordinal].sweep_index == right.updates[ordinal].sweep_index);
        REQUIRE(left.updates[ordinal].bond_index == right.updates[ordinal].bond_index);
        REQUIRE(left.updates[ordinal].direction == right.updates[ordinal].direction);
        REQUIRE_THAT(left.updates[ordinal].energy,
                     WithinAbs(right.updates[ordinal].energy, 2.0e-8));
    }
}

void require_su2_state_overlap(const vibemaquis::dmrg_detail::Su2RetainedState& lhs,
                               const vibemaquis::dmrg_detail::Su2RetainedState& rhs) {
    REQUIRE(lhs.irreps == rhs.irreps);
    REQUIRE(lhs.target == rhs.target);
    std::vector<vibemaquis::LocalAlgebra> algebra;
    for (const auto irrep : lhs.irreps)
        algebra.emplace_back(irrep);
    const double lhs_norm =
        vibemaquis::dmrg_detail::overlap(host_engine(), lhs.sites, lhs.sites, algebra);
    const double rhs_norm =
        vibemaquis::dmrg_detail::overlap(host_engine(), rhs.sites, rhs.sites, algebra);
    const double cross =
        vibemaquis::dmrg_detail::overlap(host_engine(), lhs.sites, rhs.sites, algebra);
    REQUIRE(std::abs(cross) / std::sqrt(lhs_norm * rhs_norm) >= 1.0 - 1.0e-10);
}

bool has_spill_file(const std::filesystem::path& root) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
        if (entry.is_regular_file() && entry.path().extension() == ".bin")
            return true;
    return false;
}

bool has_spill_directory(const std::filesystem::path& root) {
    for (const auto& entry : std::filesystem::directory_iterator(root))
        if (entry.is_directory() &&
            entry.path().filename().string().starts_with("vibemaquis-boundary-"))
            return true;
    return false;
}

} // namespace

TEST_CASE("SU2 operator boundaries preserve ordinary and orthogonal sweeps",
          "[vibemaquis][ordinary][su2][boundary-retirement]") {
    const auto require_complete_sweeps = [](const auto& updates) {
        bool left_to_right = false;
        bool right_to_left = false;
        bool left_interior = false;
        bool right_interior = false;
        for (const auto& update : updates) {
            left_to_right |= update.direction == vibemaquis::SweepDirection::left_to_right;
            right_to_left |= update.direction == vibemaquis::SweepDirection::right_to_left;
            const auto bond = [&] {
                if constexpr (requires { update.bond_index_index; })
                    return update.bond_index_index;
                else
                    return update.bond_index;
            }();
            left_interior |=
                update.direction == vibemaquis::SweepDirection::left_to_right && bond == 1U;
            right_interior |=
                update.direction == vibemaquis::SweepDirection::right_to_left && bond == 1U;
        }
        REQUIRE(left_to_right);
        REQUIRE(right_to_left);
        REQUIRE(left_interior);
        REQUIRE(right_interior);
    };

    auto [scalar_request, scalar_request_source] = interacting_request(4U, 2, 0, 0);
    const auto scalar = [&] {
        auto opts = scalar_request;
        opts.source = scalar_request_source;
        return vibemaquis::run(opts);
    }();
    INFO(scalar.message);
    REQUIRE(vibemaquis::succeeded(scalar.status));
    REQUIRE(scalar.roots.front().energy.has_value());
    REQUIRE(scalar.roots.front().norm.has_value());
    require_complete_sweeps(scalar.roots.front().updates);

    const auto sequential = [&] {
        auto opts = scalar_request;
        opts.source = scalar_request_source;
        opts.nroots = 2U;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    INFO(sequential.message);
    REQUIRE(vibemaquis::succeeded(sequential.status));
    REQUIRE(sequential.roots.size() == 2U);
    REQUIRE(sequential.roots.front().energy.has_value());
    REQUIRE(std::abs(*sequential.roots.front().energy - *scalar.roots.front().energy) <= 1.0e-10);
    REQUIRE(sequential.roots[1].objective_kind == vibemaquis::RootObjective::constrained);
    require_complete_sweeps(sequential.roots[1].updates);
}

TEST_CASE("shared local residual gate is exact and energy-shift invariant",
          "[vibemaquis][ordinary][absolute][residual]") {
    using vibemaquis::dmrg_detail::local_residual_accepted;
    constexpr double tolerance = 1.0e-10;
    REQUIRE(local_residual_accepted(true, 0.0, tolerance, tolerance));
    REQUIRE_FALSE(local_residual_accepted(true, 0.0, std::nextafter(tolerance, 1.0), tolerance));
    REQUIRE_FALSE(local_residual_accepted(false, 0.0, tolerance, tolerance));
    REQUIRE_FALSE(local_residual_accepted(true, std::numeric_limits<double>::infinity(), tolerance,
                                          tolerance));
    REQUIRE_FALSE(
        local_residual_accepted(true, 0.0, std::numeric_limits<double>::quiet_NaN(), tolerance));
    REQUIRE_FALSE(local_residual_accepted(true, 0.0, 2.0 * tolerance, tolerance));
    REQUIRE_FALSE(local_residual_accepted(true, 1.0e12, 2.0 * tolerance, tolerance));
}

TEST_CASE("checkpoint root-zero golden covers supported SU2 Davidson routes",
          "[vibemaquis][session][prepared-root][chkp-golden]") {
    namespace api = vibemaquis;
    struct Golden {
        api::Sym symmetry;
    };
    const std::array goldens{
        Golden{api::Sym::su2},
    };

    for (const auto& golden : goldens) {
        auto [request, request_source] = interacting_request(4U, 2, 0, 0);
        request.max_bond_dims = {8U};
        request.sector = api::Su2Sector{0};
        std::vector<api::ProgressEvent> typed_callbacks;
        request.progress_callback = [&](const api::ProgressEvent& event) {
            typed_callbacks.push_back(event);
        };
        request.source = request_source;
        const auto result = api::run(request);
        REQUIRE(api::succeeded(result.status));
        REQUIRE(result.roots.size() == 1U);
        const auto& root = result.roots.front();
        REQUIRE(root.energy.has_value());
        REQUIRE(std::isfinite(*root.energy));
        REQUIRE_THAT(*root.energy, WithinAbs(-2.337488332596986, 2.0e-12));
        REQUIRE(root.maximum_independent_residual_norm.has_value());
        REQUIRE(std::isfinite(*root.maximum_independent_residual_norm));
        REQUIRE(*root.maximum_independent_residual_norm <= request.davidson_tol);
        for (const auto& event : typed_callbacks) {
            if (const auto* update = std::get_if<api::UpdateCompleteProgress>(&event)) {
                REQUIRE(std::isfinite(update->energy));
                REQUIRE(update->energy > -3.0);
                REQUIRE(update->energy < -2.0);
                REQUIRE(std::isfinite(update->independent_residual_norm));
                REQUIRE(update->independent_residual_norm <= request.davidson_tol);
            }
            if (const auto* sweep = std::get_if<api::SweepCompleteProgress>(&event)) {
                REQUIRE(std::isfinite(sweep->energy));
                REQUIRE(sweep->energy > -3.0);
                REQUIRE(sweep->energy < -2.0);
                REQUIRE(std::isfinite(sweep->maximum_independent_residual_norm));
                REQUIRE(sweep->maximum_independent_residual_norm <= request.davidson_tol);
            }
        }
        REQUIRE(
            std::count_if(typed_callbacks.begin(), typed_callbacks.end(), [](const auto& event) {
                return api::progress_stage(event) == api::ProgressStage::update_complete;
            }) == static_cast<std::ptrdiff_t>(root.updates.size()));
        REQUIRE(
            std::count_if(typed_callbacks.begin(), typed_callbacks.end(), [](const auto& event) {
                return api::progress_stage(event) == api::ProgressStage::sweep_complete;
            }) == static_cast<std::ptrdiff_t>(root.sweeps.size()));

        REQUIRE(root.wf->valid());
        REQUIRE(root.wf->symmetry() == golden.symmetry);
    }
}

TEST_CASE("normalized Gram validation and factorization reject invalid root sets",
          "[vibemaquis][multi-root][gram][validation]") {
    namespace detail = vibemaquis::dmrg_detail;
    const std::array<double, 0U> empty{};
    REQUIRE_THROWS_WITH(detail::normalized_gram_has_full_rank(empty, 0U),
                        Catch::Matchers::StartsWith("normalized Gram dimensions mismatch"));

    const std::array<double, 3U> wrong_extent{};
    REQUIRE_THROWS_WITH(detail::normalized_gram_has_full_rank(wrong_extent, 2U),
                        Catch::Matchers::StartsWith("normalized Gram dimensions mismatch"));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::array<double, 4U> nonfinite_factor = {1.0, nan, nan, 1.0};
    REQUIRE_THROWS_WITH(detail::normalized_gram_has_full_rank(nonfinite_factor, 2U),
                        Catch::Matchers::StartsWith("final root-set Gram factor is nonfinite"));

    const std::array<double, 4U> rank_deficient = {1.0, 1.0, 1.0, 1.0};
    REQUIRE_FALSE(detail::normalized_gram_has_full_rank(rank_deficient, 2U));

    const std::array<double, 4U> identity = {1.0, 0.0, 0.0, 1.0};
    REQUIRE(detail::normalized_gram_has_full_rank(identity, 2U));

    const std::array<double, 4U> indefinite = {1.0, 2.0, 2.0, 1.0};
    REQUIRE_FALSE(detail::normalized_gram_has_full_rank(indefinite, 2U));
    const double threshold = 64.0 * std::numeric_limits<double>::epsilon() * 2.0;
    for (const double factor : {0.5, 1.0, 2.0}) {
        CAPTURE(factor);
        const std::array<double, 4U> diagonal = {1.0, 0.0, 0.0, threshold * factor};
        CHECK(detail::normalized_gram_has_full_rank(diagonal, 2U) == (factor > 1.0));
    }
    for (const double factor : {0.5, 2.0}) {
        const double cross = std::sqrt(1.0 - threshold * factor);
        const std::array<double, 4U> normalized = {1.0, cross, cross, 1.0};
        CHECK(detail::normalized_gram_has_full_rank(normalized, 2U) == (factor > 1.0));
    }
    // Only the input's lower triangle is part of the contract.
    const std::array<double, 4U> lower_only = {1.0, nan, 0.0, 1.0};
    REQUIRE(detail::normalized_gram_has_full_rank(lower_only, 2U));
    for (const double invalid : {nan, std::numeric_limits<double>::infinity()}) {
        const std::array<double, 4U> nonfinite = {1.0, 0.0, invalid, 1.0};
        CHECK_THROWS_WITH(detail::normalized_gram_has_full_rank(nonfinite, 2U),
                          Catch::Matchers::StartsWith("final root-set Gram factor is nonfinite"));
    }
    const std::array<double, 4U> overflow = {1.0, 0.0, 1e200, 1.0};
    CHECK_FALSE(detail::normalized_gram_has_full_rank(overflow, 2U));
}

TEST_CASE("final Gram validation normalizes huge tiny and subnormal roots before overlaps",
          "[vibemaquis][multi-root][gram][validation]") {
    using namespace vibemaquis;
    using namespace vibemaquis::dmrg_detail;
    std::vector<LocalAlgebra> algebra;
    for (std::size_t site = 0U; site < 4U; ++site)
        algebra.emplace_back(PG{});
    std::vector<ReducedIndex> physical;
    for (const auto& local : algebra)
        physical.push_back(local.physical_index());
    const ReducedCharge target{0, 2, {}};
    for (const double scale : {1.0, 1e200, 1e-200, 1e-320}) {
        CAPTURE(scale);
        std::vector<StateCapture> roots(2U);
        for (std::size_t root = 0U; root < roots.size(); ++root) {
            auto state = initialize_canonical_mps(physical, target, 4U, 0U, 17U + root);
            state[0].scale(scale);
            // Opposite scaling on another site also must not overflow the intermediate overlap.
            if (scale == 1e200 && root == 1U)
                state[1].scale(1e-200);
            roots[root].state = Su2RetainedState{std::move(state), std::vector<PG>(4U), target};
        }
        const auto before = std::get<Su2RetainedState>(roots[0].state).sites[0].norm();
        REQUIRE_NOTHROW(validate_final_normalized_gram(host_engine(), roots, algebra));
        CHECK(std::get<Su2RetainedState>(roots[0].state).sites[0].norm() == before);
        auto& duplicate = std::get<Su2RetainedState>(roots[1].state).sites;
        duplicate.clear();
        for (const auto& site : std::get<Su2RetainedState>(roots[0].state).sites)
            duplicate.push_back(site.clone());
        CHECK_THROWS_WITH(
            validate_final_normalized_gram(host_engine(), roots, algebra),
            Catch::Matchers::StartsWith("final root-set Gram matrix lost numerical rank"));
    }
}

TEST_CASE("multi-root root-zero result keeps physical objective residual and apply fields distinct",
          "[vibemaquis][session][multi-root][telemetry]") {
    namespace api = vibemaquis;
    const auto [converged_request, converged_source] = cas22_request();
    const auto converged = [&] {
        auto opts = converged_request;
        opts.source = converged_source;
        return api::run(opts);
    }();
    REQUIRE(vibemaquis::succeeded(converged.status));
    REQUIRE(converged.roots.size() == 1U);
    const auto& root = converged.roots.front();
    REQUIRE(root.status == api::Status::converged);
    REQUIRE(root.objective_kind == api::RootObjective::physical);
    REQUIRE(root.energy.has_value());
    REQUIRE(root.objective == root.energy);
    REQUIRE(root.initial_requested_bond_dimension.has_value());
    REQUIRE(root.initial_retained_bond_dimension.has_value());
    REQUIRE(root.initial_retained_full_bond_dimension.has_value());
    REQUIRE(root.initial_structural_minimum_exceeded_cap.has_value());
    REQUIRE_FALSE(root.updates.empty());
    for (const auto& update : root.updates) {
        REQUIRE(update.energy == update.objective);
        REQUIRE(update.objective_kind == api::RootObjective::physical);
        REQUIRE_FALSE(update.maximum_constraint_leakage.has_value());
        REQUIRE_FALSE(update.nconstraints.has_value());
        REQUIRE_FALSE(update.numerical_constraint_rank.has_value());
        REQUIRE(update.independent_residual_napplies == 1U);
        REQUIRE(update.nsolves.has_value());
        REQUIRE(update.local_niterations.has_value());
    }
    REQUIRE_FALSE(root.sweeps.empty());
    for (const auto& sweep : root.sweeps) {
        REQUIRE(sweep.maximum_discarded_weight.has_value());
        REQUIRE(sweep.nupdates.has_value());
    }

    auto [failing_request, failing_request_source] = cas22_request();

    failing_request.max_sweeps = 1U;
    const auto failed = [&] {
        auto opts = failing_request;
        opts.source = failing_request_source;
        return api::run(opts);
    }();
    REQUIRE_FALSE(vibemaquis::succeeded(failed.status));
    REQUIRE(failed.status == api::Status::max_sweeps);
    REQUIRE(failed.roots.size() == 1U);
    REQUIRE_FALSE(failed.roots.front().updates.empty());
    // Stopped at max_sweeps: the last sweep's energy and state are published.
    REQUIRE(failed.roots.front().energy == failed.roots.front().sweeps.back().energy);
    REQUIRE(failed.roots.front().wf.has_value());
}

#ifdef VM_TEST_CUDA_UNAVAILABLE

#endif

TEST_CASE("CPU SU2 update energies repeat bitwise in one process",
          "[vibemaquis][session][su2][operator-boundary][deterministic]") {
    auto [request, source] = cas22_request();
    source = vibemaquis::FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                     "tests/data/h16-sto3g-lowdin-1.8bohr.fcidump"};
    request.max_bond_dims = {32U};
    request.max_sweeps = 1U;

    request.execution.cpu_threads = 4U;
    request.davidson_tol = 1.0e-5;
    request.davidson_max_iterations = 1000;
    std::vector<double> expected;
    for (std::size_t run = 0U; run < 3U; ++run) {
        const auto result = [&] {
            auto opts = request;
            opts.source = source;
            return vibemaquis::run(opts);
        }();
        INFO(result.message);
        REQUIRE((vibemaquis::succeeded(result.status) ||
                 result.status == vibemaquis::Status::max_sweeps));
        const auto& updates = result.roots.front().updates;
        REQUIRE_FALSE(updates.empty());
        if (run == 0U) {
            for (const auto& update : updates)
                expected.push_back(update.energy);
        } else {
            REQUIRE(updates.size() == expected.size());
            for (std::size_t bond = 0U; bond < updates.size(); ++bond) {
                INFO("run=" << run << " update=" << bond);
                REQUIRE(updates[bond].energy == expected[bond]);
            }
        }
    }
}

TEST_CASE("default operator boundaries preserve ground trajectory checkpoint and cleanup",
          "[vibemaquis][session][su2][operator-boundary]") {
    namespace api = vibemaquis;
    std::string directory_name = "vibemaquis-boundary-spill-test-";
    directory_name += std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto root = std::filesystem::temp_directory_path() / directory_name;
    std::filesystem::create_directory(root);
    std::filesystem::permissions(root, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace);
    ScopedEnvironment temporary_root("TMPDIR", root.c_str());
    auto [request, request_source] = interacting_request(4U, 2, 0, 0);

    bool observed_spill = false;
    request.progress_callback = [&](const auto&) { observed_spill |= has_spill_file(root); };
    const auto first = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = root / "first.vmchk"};
        return vibemaquis::run(opts);
    }();
    INFO(first.message);
    REQUIRE(api::succeeded(first.status));
    REQUIRE_FALSE(observed_spill);
    REQUIRE_FALSE(has_spill_directory(root));

    observed_spill = false;
    const auto second = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = root / "second.vmchk"};
        return vibemaquis::run(opts);
    }();
    INFO(second.message);
    REQUIRE(api::succeeded(second.status));
    REQUIRE_FALSE(observed_spill);
    REQUIRE(first.status == second.status);
    REQUIRE(first.roots.size() == second.roots.size());
    REQUIRE(first.roots.front().energy);
    REQUIRE(second.roots.front().energy);
    REQUIRE_THAT(*first.roots.front().energy, WithinAbs(*second.roots.front().energy, 1.0e-10));
    REQUIRE(first.roots.front().updates.size() == second.roots.front().updates.size());
    for (std::size_t update = 0U; update < first.roots.front().updates.size(); ++update) {
        REQUIRE_THAT(first.roots.front().updates[update].energy,
                     WithinAbs(second.roots.front().updates[update].energy, 1.0e-10));
    }
    require_checkpoint_wavefunction_overlap(root / "first.vmchk", root / "second.vmchk");
    REQUIRE_FALSE(has_spill_directory(root));

    request.progress_callback = [&](const auto&) {
        throw std::runtime_error("injected callback failure");
    };
    const auto failed = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(failed.status == api::Status::runtime_failed);
    REQUIRE_FALSE(has_spill_directory(root));
    std::filesystem::remove_all(root);
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("batched CUDA route reproduces the CPU trajectory",
          "[vibemaquis][session][cuda][operator-boundary][batched]") {
    namespace api = vibemaquis;
    std::string directory_name = "vibemaquis-batched-cuda-test-";
    directory_name += std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto root = std::filesystem::temp_directory_path() / directory_name;
    std::filesystem::create_directory(root);
    std::filesystem::permissions(root, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace);
    ScopedEnvironment temporary_root("TMPDIR", root.c_str());
    auto [request, request_source] = interacting_request(4U, 2, 0, 0);
    const auto cpu = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = root / "cpu.vmchk"};
        return vibemaquis::run(opts);
    }();
    INFO(cpu.message);
    REQUIRE(api::succeeded(cpu.status));

    request.execution.backend = api::Backend::CUDA;
    const auto cuda = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = root / "batched.vmchk"};
        return vibemaquis::run(opts);
    }();
    INFO(cuda.message);
    REQUIRE(api::succeeded(cuda.status));
    REQUIRE_FALSE(has_spill_directory(root));
    REQUIRE(cpu.roots.front().updates.size() == cuda.roots.front().updates.size());
    for (std::size_t update = 0U; update < cpu.roots.front().updates.size(); ++update) {
        const auto& expected = cpu.roots.front().updates[update];
        const auto& actual = cuda.roots.front().updates[update];
        CAPTURE(update);
        REQUIRE_THAT(actual.energy, WithinAbs(expected.energy, 1.0e-10));
        REQUIRE(actual.independent_residual_norm <= 1.0e-5);
    }
    REQUIRE_THAT(*cuda.roots.front().energy, WithinAbs(*cpu.roots.front().energy, 1.0e-10));
    require_checkpoint_wavefunction_overlap(root / "cpu.vmchk", root / "batched.vmchk");

    // Interrupt after the first sweep, then resume on the same route.
    const auto interrupted_path = root / "interrupted.vmchk";
    request.progress_callback = [&](const auto& event) {
        if (api::progress_stage(event) == api::ProgressStage::sweep_complete)
            throw std::runtime_error("stop after a complete sweep");
    };
    const auto interrupted = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = {}, .output = interrupted_path};
        return vibemaquis::run(opts);
    }();
    REQUIRE(interrupted.status == api::Status::runtime_failed);
    REQUIRE_FALSE(has_spill_directory(root));
    request.progress_callback = {};
    const auto resumed = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.chkp = {.restart = interrupted_path, .output = {}};
        return vibemaquis::run(opts);
    }();
    INFO(resumed.message);
    REQUIRE(api::succeeded(resumed.status));
    REQUIRE(resumed.roots.front().energy);
    REQUIRE_THAT(*resumed.roots.front().energy, WithinAbs(*cuda.roots.front().energy, 1.0e-10));
    REQUIRE_FALSE(has_spill_directory(root));

    std::filesystem::remove_all(root);
}
#endif

#ifndef VM_TEST_CUDA_UNAVAILABLE
namespace {
// The public run's ground root on the given CUDA devices, past the frontend's checks.
vibemaquis::DMRGResult run_on_cuda_devices(vibemaquis::DMRGOpts opts,
                                           std::vector<std::size_t> devices,
                                           vibemaquis::dmrg_detail::ScalarPhaseTiming& timing) {
    namespace api = vibemaquis;
    opts.execution.gpu_devices = std::move(devices);
    api::DMRGResult output;
    auto runtime = api::dmrg_detail::make_chkp_runtime(&opts.chkp, &opts.source);
    api::dmrg_detail::RootSetControl control(std::chrono::steady_clock::now());
    const auto& input = api::detail::DMRGFrontendAccess::prepared_input(opts);
    const auto prepared = api::dmrg_detail::prepare_su2_dmrg(
        opts,
        api::dmrg_detail::prepare_dmrg_input(opts, input.get(),
                                             api::dmrg_detail::root_method(opts)),
        output.input);
    auto context = api::dmrg_detail::make_run_context(opts, runtime);
    context.phase_timing = &timing;
    output.roots.emplace_back();
    api::dmrg_detail::run_su2_ground_root(prepared, opts, control, output, context);
    return output;
}
} // namespace

// One process of two GPUs (a rank each) runs the distributed sweep (boundaries in slices, NCCL
// exchanges), repeats it to 1e-9, and agrees with one GPU.
TEST_CASE("one process of two CUDA devices runs the distributed sweep",
          "[.][vibemaquis][cuda][distributed]") {
    namespace api = vibemaquis;
    const auto visible = vibemaquis::resolve_cuda_devices({});
    if (visible.size() < 2U)
        SKIP("two GPUs are needed (a rank per GPU)");
    api::DMRGOpts request{api::FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                           "tests/data/h16-sto3g-lowdin-1.8bohr.fcidump"},
                          api::Su2Sector{0}};
    request.max_bond_dims = {512U};
    request.min_bond_dims = {512U};
    request.max_sweeps = 2U;
    request.discarded_weight_cutoff = 0.0;
    request.execution.cpu_threads = 4U;
    request.execution.backend = api::Backend::CUDA;
    const auto energies = [](const api::DMRGResult& result) {
        INFO(result.message);
        REQUIRE(result.roots.size() == 1U);
        std::vector<double> out;
        for (const auto& update : result.roots.front().updates)
            out.push_back(update.energy);
        REQUIRE_FALSE(out.empty());
        return out;
    };
    api::dmrg_detail::ScalarPhaseTiming one_timing, two_timing, again_timing;
    const auto one = energies(run_on_cuda_devices(request, {visible[0]}, one_timing));
    const auto two = energies(run_on_cuda_devices(request, {visible[0], visible[1]}, two_timing));
    const auto again =
        energies(run_on_cuda_devices(request, {visible[0], visible[1]}, again_timing));
    REQUIRE(two_timing.batched_gpu.has_value());
    REQUIRE(two_timing.batched_gpu->devices == 2U); // boundaries in segments, shared actions
    REQUIRE(one_timing.batched_gpu->devices == 1U);
    REQUIRE(two.size() == again.size());
    for (std::size_t update = 0U; update < two.size(); ++update) {
        CAPTURE(update);
        // Repeats need not be bitwise: concurrent boundary scatters add in arrival order.
        REQUIRE_THAT(again[update], WithinAbs(two[update], 1.0e-9));
    }
    REQUIRE(two.size() == one.size());
    for (std::size_t update = 0U; update < one.size(); ++update) {
        CAPTURE(update);
        REQUIRE_THAT(two[update], WithinAbs(one[update], 1.0e-8));
    }
}
#endif

TEST_CASE("SU2 ordinary CUDA execution selects the sole CUDA route",
          "[vibemaquis][session][cuda][route][routing]") {
    namespace api = vibemaquis;
    auto [request, request_source] = interacting_request(4U, 2, 0, 0);
    request.source = request_source;
    const auto cpu = api::run(request);
    REQUIRE(api::succeeded(cpu.status));
    request.execution.backend = api::Backend::CUDA;
    request.execution.gpu_devices = {0U};
    request.execution.max_memory = 1U; // exercise file-backed boundary telemetry
    request.execution.scratch_dir = std::filesystem::temp_directory_path().string();
    api::dmrg_detail::ScalarPhaseTiming timing;
    const auto cuda = api::detail::DMRGFrontendAccess::run(request, &timing);
#ifdef VM_TEST_CUDA_UNAVAILABLE
    REQUIRE(cuda.status == api::Status::validation_failed);
#else
    INFO(cuda.message);
    REQUIRE(api::succeeded(cuda.status));
    REQUIRE(timing.batched_gpu.has_value());
    REQUIRE(timing.batched_gpu->steps > 0U);
    REQUIRE(timing.batched_gpu->solves > 0U);
    const auto field = [](const auto& table, const std::string& key) {
        const auto found = std::find_if(table.begin(), table.end(),
                                        [&](const auto& row) { return row.first == key; });
        REQUIRE(found != table.end());
        return found->second.front();
    };
    double read_bytes = 0.0, write_bytes = 0.0;
    for (const auto& update : timing.updates) {
        REQUIRE(update.gpu_action);
        const auto& action = *update.gpu_action;
        for (const auto* table : {&action.devices, &action.stream_seconds, &action.host_seconds,
                                  &action.flops, &action.bytes, &action.transfer_bytes,
                                  &action.transfer_counts, &action.exchange_stream_seconds,
                                  &action.spill_seconds, &action.spill_bytes, &action.spill_counts})
            for (const auto& [name, values] : *table) {
                CAPTURE(name);
                REQUIRE(values.size() == 1U);
            }
        REQUIRE(action.devices.front().second == std::vector{0.0});
        const auto calls = std::find_if(
            action.transfer_counts.begin(), action.transfer_counts.end(),
            [](const auto& row) { return row.first == "apply_allgather.collectives"; });
        REQUIRE(calls != action.transfer_counts.end());
        REQUIRE(calls->second.front() == double(action.applies));
        REQUIRE(action.transfer_bytes.empty()); // one GPU: no non-self payload
        for (const auto* op :
             {"store_wait", "fetch_wait", "pinned_growth", "file_write", "file_read"}) {
            const double maximum = field(action.spill_seconds, std::string(op) + ".max");
            CHECK(maximum >= 0.0);
            CHECK(field(action.spill_seconds, std::string(op) + ".sum") >= maximum);
        }
        read_bytes += field(action.spill_bytes, "file_read");
        write_bytes += field(action.spill_bytes, "file_write");
    }
    CHECK(read_bytes > 0.0);
    CHECK(write_bytes > 0.0);
#endif
}

#ifndef VM_TEST_CUDA_UNAVAILABLE

#endif

TEST_CASE("prepared SU2 problems own reusable capacity tables for sequential roots and warmup",
          "[vibemaquis][capacity][prepared-root]") {
    for (const bool warmup : {false, true}) {
        auto [request, source] = interacting_request(4U, 2, 0, 0);
        request.source = source;
        request.nroots = warmup ? 1U : 3U;
        request.excited_method = vibemaquis::MultiRootMethod::sequential;
        request.warmup_roots = warmup ? 2U : 1U;
        request.davidson_tol = 1.0e-5;
        request.davidson_max_iterations = 1000U;
        vibemaquis::InputSummary input;
        const auto prepared = vibemaquis::dmrg_detail::prepare_su2_dmrg(
            request,
            vibemaquis::dmrg_detail::prepare_dmrg_input(
                request, nullptr, vibemaquis::dmrg_detail::root_method(request)),
            input);
        vibemaquis::test_allocations::begin();
        const auto* first = &prepared.bond_capacities(1U);
        bool reused = true;
        for (std::size_t root = 0U; root < 3U; ++root)
            reused = reused && first == &prepared.bond_capacities(1U);
        const auto* averaged = warmup ? &prepared.bond_capacities(2U) : nullptr;
        const auto allocations = vibemaquis::test_allocations::end();
        REQUIRE(allocations == 0U);
        REQUIRE(reused);
        REQUIRE(first->suffix.empty());
        REQUIRE(vibemaquis::exact_su2_sector_dimension(prepared.topology()) ==
                vibemaquis::exact_su2_sector_dimension(prepared.physical(), prepared.target()));
        const auto derived = vibemaquis::make_su2_legal_bond_capacities(prepared.topology(), 1U);
        REQUIRE(derived.prefix.size() == first->prefix.size());
        if (warmup) {
            REQUIRE(averaged != first);
            REQUIRE(averaged->prefix.size() == first->prefix.size());
            REQUIRE(averaged->suffix.size() == first->prefix.size());
        }
    }
}

TEST_CASE("noise-free single-root sweeps exclude only roundoff capacity weight",
          "[vibemaquis][capacity][dmrg]") {
    auto [request, source] = interacting_request(4U, 2, 0, 0);
    request.source = source;
    request.nroots = 1U;
    request.noise = {};
    request.stability_check = false;
    request.max_bond_dims = {16U};
    request.min_bond_dims = {16U};
    request.max_sweeps = 2U;
    request.davidson_tol = 1.0e-5;
    request.davidson_max_iterations = 1000U;
    const auto result = vibemaquis::run(request);
    INFO(result.message);
    REQUIRE((result.status == vibemaquis::Status::converged ||
             result.status == vibemaquis::Status::max_sweeps));
    REQUIRE(result.roots.front().updates.size() == 6U);
    for (const auto& update : result.roots.front().updates)
        REQUIRE(update.capacity_discarded_weight <= 64.0 * std::numeric_limits<double>::epsilon());
}

TEST_CASE("SU2 prepared snapshot survives source mutation destruction and reuse",
          "[vibemaquis][session][multi-root][prepared-root][ownership][reuse]") {
    namespace api = vibemaquis;
    auto [request, source] = interacting_request(4U, 2, 0, 0);
    const auto text = std::get<api::FcidumpText>(source).value;
    api::detail::DMRGFrontendAccess::attach_fcidump_input(request,
                                                          api::dmrg_detail::parse_fcidump(text));
    request.source = api::FcidumpText{"destroyed source"};
    const auto first = api::run(request);
    const auto second = api::run(request);
    REQUIRE(api::succeeded(first.status));
    REQUIRE(api::succeeded(second.status));
    require_root_zero_scientific_agreement(first, second);
    const auto first_state = api::detail::WFAccess::snapshot(*first.roots.front().wf);
    const auto second_state = api::detail::WFAccess::snapshot(*second.roots.front().wf);
    require_su2_state_overlap(std::get<api::dmrg_detail::Su2RetainedState>(first_state.state()),
                              std::get<api::dmrg_detail::Su2RetainedState>(second_state.state()));
}

TEST_CASE("independent file sessions overlap and match serial SU2 results",
          "[vibemaquis][session][file][concurrency]") {
    auto [request, request_source] = cas22_request();
    request_source = vibemaquis::FcidumpPath{std::filesystem::path(VM_TEST_SOURCE_DIR) /
                                             "tests/data/frontend/tiny_c1.fcidump"};
    request.sector = vibemaquis::Su2Sector{0};
    request.max_bond_dims = {4U};
    const auto serial = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    INFO(serial.message);
    REQUIRE(vibemaquis::succeeded(serial.status));

    std::mutex mutex;
    std::condition_variable condition;
    bool entered = false;
    bool release = false;
    auto first_request = request;
    const auto first_request_source = request_source;
    first_request.progress_callback = [&](const auto& event) {
        if (vibemaquis::progress_stage(event) != vibemaquis::ProgressStage::update_complete)
            return;
        std::unique_lock lock(mutex);
        entered = true;
        condition.notify_all();
        condition.wait(lock, [&] { return release; });
    };
    vibemaquis::DMRGResult first;
    std::thread worker([&] {
        first = [&] {
            auto opts = first_request;
            opts.source = first_request_source;
            return vibemaquis::run(opts);
        }();
    });
    {
        std::unique_lock lock(mutex);
        if (!condition.wait_for(lock, std::chrono::seconds(5), [&] { return entered; })) {
            release = true;
            condition.notify_all();
            lock.unlock();
            worker.join();
            FAIL("file session did not reach synchronized update callback");
        }
    }
    const auto second = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    {
        std::lock_guard lock(mutex);
        release = true;
    }
    condition.notify_all();
    worker.join();

    require_root_zero_parity(first, serial);
    require_root_zero_parity(second, serial);
}

TEST_CASE("vibemaquis solved SU2 state passes an independent exact Fock residual oracle",
          "[vibemaquis][session][integration][cas22][exact-oracle]") {
    const auto [request, request_source] = cas22_request();
    const auto solved = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    INFO(solved.message);
    REQUIRE(vibemaquis::succeeded(solved.status));
    REQUIRE(solved.status == vibemaquis::Status::converged);
    REQUIRE(solved.roots.front().wf->valid());

    const auto integrals = vibemaquis::dmrg_detail::parse_fcidump(
                               std::get<vibemaquis::FcidumpText>(request_source).value)
                               .integrals;
    const auto exact =
        vibemaquis::su2_test::assess_exact_fock_state(*solved.roots.front().wf, integrals);
    REQUIRE(std::isfinite(exact.norm_squared));
    REQUIRE(std::isfinite(exact.rayleigh_energy));
    REQUIRE(std::isfinite(exact.residual));
    REQUIRE(std::isfinite(exact.variance));
    REQUIRE_THAT(exact.rayleigh_energy, WithinAbs(*solved.roots.front().energy, 2.0e-11));
    REQUIRE(exact.residual < 2.0e-10);
    REQUIRE(exact.variance < 4.0e-20);
}

TEST_CASE("vibemaquis spin-3/2 state passes the exact Fock residual oracle across the pair "
          "ownership switch",
          "[vibemaquis][session][integration][exact-oracle][ownership-switch]") {
    // Eight interacting orbitals, seven electrons, S = 3/2: blocks below the middle carry
    // normal pairs, above it pair complements, and the centre bonds both normal; at full bond
    // dimension the solve is exact, so the independent Fock-space residual must vanish.
    auto [request, request_source] = interacting_request(8U, 7, 3, 3);
    request.max_bond_dims = {256U};
    request.discarded_weight_cutoff = 0.0;
    request.max_sweeps = 6U;

    request.energy_tol = 1.0e-11;
    request.davidson_max_iterations = 1000U;
    request.davidson_tol = 1.0e-10;
    request.execution.cpu_threads = 2U;
    std::vector<vibemaquis::Backend> backends{vibemaquis::Backend::CPU};
#ifndef VM_TEST_CUDA_UNAVAILABLE
    backends.push_back(vibemaquis::Backend::CUDA);
#endif
    std::vector<double> energies;
    for (const auto backend : backends) {
        CAPTURE(static_cast<int>(backend));
        request.execution.backend = backend;
        const auto solved = [&] {
            auto opts = request;
            opts.source = request_source;
            return vibemaquis::run(opts);
        }();
        INFO(solved.message);
        REQUIRE(vibemaquis::succeeded(solved.status));
        REQUIRE(solved.roots.front().wf->valid());
        const auto integrals = vibemaquis::dmrg_detail::parse_fcidump(
                                   std::get<vibemaquis::FcidumpText>(request_source).value)
                                   .integrals;
        const auto exact =
            vibemaquis::su2_test::assess_exact_fock_state(*solved.roots.front().wf, integrals);
        REQUIRE_THAT(exact.rayleigh_energy, WithinAbs(*solved.roots.front().energy, 1.0e-10));
        std::fprintf(stderr, "spin-3/2 backend %d energy %.15g Fock residual %.12g\n",
                     static_cast<int>(backend), exact.rayleigh_energy, exact.residual);
        REQUIRE(exact.residual < 1.0e-8);
        energies.push_back(*solved.roots.front().energy);
    }
    for (const double energy : energies)
        REQUIRE_THAT(energy, WithinAbs(energies.front(), 1.0e-10));
}

TEST_CASE("vibemaquis solves a fully polarized state whose bond spin exceeds 2S = 32",
          "[vibemaquis][session][integration][operator-boundary][high-spin]") {
    // 33 electrons in 33 orbitals with S = 33/2 is one determinant (every orbital singly
    // occupied, all spins aligned), so every bond has dimension one and the solve is cheap.
    // The last two-site step recouples the right bond 2S = 33, above the 2S <= 32 domain of
    // the generated recoupling oracle, so the two-site action must evaluate it at runtime.
    constexpr std::size_t orbitals = 33U;
    auto [request, source] = interacting_request(orbitals, 33, 33, 33);
    request.max_sweeps = 4U;

    const auto solved = [&] {
        auto opts = request;
        opts.source = source;
        return vibemaquis::run(opts);
    }();
    INFO(solved.message);
    REQUIRE(vibemaquis::succeeded(solved.status));
    // Single determinant: E = sum_i h_ii + sum_{i<j} [(ii|jj) - (ij|ji)]. The interacting
    // FCIDUMP has diagonal -1.3 + 0.17 i, nearest-neighbour Coulomb 0.09 and no exchange;
    // hopping and on-site repulsion cannot act on a fully polarized half-filled state.
    double exact = 0.0;
    for (std::size_t i = 0U; i < orbitals; ++i)
        exact += -1.3 + 0.17 * static_cast<double>(i);
    exact += 0.09 * static_cast<double>(orbitals - 1U);
    REQUIRE(solved.roots.front().energy.has_value());
    REQUIRE_THAT(*solved.roots.front().energy, WithinAbs(exact, 1.0e-10));
}

TEST_CASE("vibemaquis CAS(2,2) session is exact and uses one solve per update",
          "[vibemaquis][session][integration][cas22]") {
    const auto [request, source] = cas22_request();
    const auto result = [&] {
        auto opts = request;
        opts.source = source;
        return vibemaquis::run(opts);
    }();
    INFO(result.message);
    REQUIRE(vibemaquis::succeeded(result.status));
    REQUIRE(result.status == vibemaquis::Status::converged);
    REQUIRE(result.roots.front().energy.has_value());
    REQUIRE_THAT(*result.roots.front().energy, WithinAbs(-2.0, 2.0e-10));
    REQUIRE(result.roots.front().norm.has_value());
    REQUIRE_THAT(*result.roots.front().norm, WithinAbs(1.0, 2.0e-10));
    // Convergence compares a sweep with the previous one in the same direction and ends a
    // right-to-left sweep: four sweeps.
    REQUIRE(result.roots.front().sweeps.size() == 4U);
    REQUIRE(result.roots.front().updates.size() == 4U);
    REQUIRE(result.roots.front().sweeps[0].nupdates == 1U);
    REQUIRE(result.roots.front().sweeps[1].nupdates == 1U);
    REQUIRE(result.roots.front().sweeps[2].nupdates == 1U);
    REQUIRE(result.roots.front().sweeps[3].nupdates == 1U);
    REQUIRE(std::all_of(result.roots.front().updates.begin(), result.roots.front().updates.end(),
                        [](const auto& update) {
                            return update.nsolves == 1U && update.physical_h_napplies >= 2U;
                        }));
    REQUIRE(result.roots.front().updates[0].direction == vibemaquis::SweepDirection::left_to_right);
    REQUIRE(result.roots.front().updates[1].direction == vibemaquis::SweepDirection::right_to_left);
    REQUIRE(result.roots.front().updates[2].direction == vibemaquis::SweepDirection::left_to_right);
    REQUIRE(result.roots.front().updates[3].direction == vibemaquis::SweepDirection::right_to_left);
}

TEST_CASE("vibemaquis two-site matvec callback exceptions fail closed",
          "[vibemaquis][session][two-site][two-site][callback]") {
    auto [request, request_source] = interacting_request(5U, 4, 0, 0);
    request.max_bond_dims = {16U};

    request.execution.cpu_threads = 2U;
    request.progress_callback = [](const auto& event) {
        if (vibemaquis::progress_stage(event) == vibemaquis::ProgressStage::matvec_progress)
            throw std::runtime_error("intentional two-site callback failure");
    };
    const auto result = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(result.status == vibemaquis::Status::runtime_failed);
    REQUIRE(std::string_view(result.message).starts_with("intentional two-site callback failure"));
    REQUIRE(result.roots.front().physical_h_napplies >=
            vibemaquis::dmrg_detail::progress_interval_matvecs);

    request.progress_callback = [](const auto& event) {
        if (vibemaquis::progress_stage(event) == vibemaquis::ProgressStage::matvec_progress)
            throw 1;
    };
    const auto unknown = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(unknown.status == vibemaquis::Status::runtime_failed);
    REQUIRE(std::string_view(unknown.message).starts_with("unknown DMRG facade failure"));
    REQUIRE_FALSE(unknown.roots.front().wf.has_value());
}

TEST_CASE("vibemaquis seeded interacting corpus covers 2-6 sites, PGs, and fixed-M spin sectors",
          "[vibemaquis][session][integration][sectors][corpus]") {
    struct Case {
        std::size_t nsites;
        int electrons;
        int spin_twice;
        int ms2;
    };
    // The doublet uses negative fixed M. The triplet is requested from an
    // MS2=0 header, exercising total-S versus projection semantics.
    const Case cases[]{{2U, 2, 0, 0}, {3U, 1, 1, -1}, {4U, 2, 2, 0}, {5U, 2, 0, 0}, {6U, 2, 0, 0}};
    for (const auto spec : cases) {
        auto [request, request_source] =
            interacting_request(spec.nsites, spec.electrons, spec.spin_twice, spec.ms2);
        request.max_bond_dims = {4U, 8U};
        const auto first = [&] {
            auto opts = request;
            opts.source = request_source;
            return vibemaquis::run(opts);
        }();
        const auto second = [&] {
            auto opts = request;
            opts.source = request_source;
            return vibemaquis::run(opts);
        }();
        CAPTURE(spec.nsites, spec.electrons, spec.spin_twice, spec.ms2, first.message,
                first.roots.front().energy.value_or(0.0), first.roots.front().sweeps.size());
        REQUIRE(first.input.one_body_nrecords > 0U);
        REQUIRE(first.input.two_body_nrecords > 0U);
        WARN("interacting corpus sites=" << spec.nsites
                                         << " energy=" << first.roots.front().energy.value_or(0.0));
        REQUIRE(vibemaquis::succeeded(first.status));
        REQUIRE(vibemaquis::succeeded(second.status));
        REQUIRE(first.roots.front().energy);
        REQUIRE(second.roots.front().energy);
        REQUIRE_THAT(*first.roots.front().energy, WithinAbs(*second.roots.front().energy, 1.0e-10));
        REQUIRE(first.roots.front().norm.has_value());
        REQUIRE(second.roots.front().norm.has_value());
        REQUIRE(first.roots.front().updates.size() ==
                first.roots.front().sweeps.size() * (spec.nsites - 1U));
        for (const auto& sweep : first.roots.front().sweeps)
            REQUIRE(sweep.nupdates == spec.nsites - 1U);
        REQUIRE(std::all_of(first.roots.front().updates.begin(), first.roots.front().updates.end(),
                            [](const auto& update) { return update.nsolves == 1U; }));
        const std::size_t directional_updates = spec.nsites - 1U;
        for (std::size_t sweep = 0; sweep < first.roots.front().sweeps.size(); ++sweep) {
            const std::size_t base = directional_updates * sweep;
            const bool left_to_right = sweep % 2U == 0U;
            REQUIRE(first.roots.front().updates[base].requested_bond_dimension ==
                    (sweep == 0U ? 4U : 8U));
            for (std::size_t p = 0; p < directional_updates; ++p) {
                REQUIRE(first.roots.front().updates[base + p].sweep_index == sweep);
                REQUIRE(first.roots.front().updates[base + p].bond_index ==
                        (left_to_right ? p : directional_updates - 1U - p));
                REQUIRE(first.roots.front().updates[base + p].direction ==
                        (left_to_right ? vibemaquis::SweepDirection::left_to_right
                                       : vibemaquis::SweepDirection::right_to_left));
            }
        }
    }
}

TEST_CASE("vibemaquis solver session handles mixed point groups and orbital permutations",
          "[vibemaquis][session][integration][point-group]") {
    for (const auto backend : {vibemaquis::Backend::CPU
#ifndef VM_TEST_CUDA_UNAVAILABLE
                               ,
                               vibemaquis::Backend::CUDA
#endif
         }) {
        vibemaquis::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
        vibemaquis::FcidumpSource request_source =
            vibemaquis::FcidumpText{"&FCI NORB=3, NELEC=1, MS2=1, ORBSYM=2,1,2, ISYM=2 &END\n"
                                    " -0.7 1 1 0 0\n"
                                    " 0.2 3 1 0 0\n"
                                    " 0.0 0 0 0 0\n"};
        request.execution.backend = backend;
        request.sector = vibemaquis::Su2Sector{1, 2};
        request.orbital_order = {2U, 1U, 0U};
        request.max_bond_dims = {4};
        request.max_sweeps = 4;

        request.energy_tol = 1.0e-11;
        request.davidson_max_iterations = 32;
        request.davidson_tol = 1.0e-12;

        const auto result = [&] {
            auto opts = request;
            opts.source = request_source;
            return vibemaquis::run(opts);
        }();
        auto original_request = request;
        const auto& original_request_source = request_source;
        original_request.orbital_order.clear();
        const auto original = [&] {
            auto opts = original_request;
            opts.source = original_request_source;
            return vibemaquis::run(opts);
        }();
        INFO(result.message);
        REQUIRE(vibemaquis::succeeded(result.status));
        REQUIRE(vibemaquis::succeeded(original.status));
        REQUIRE_THAT(*result.roots.front().energy,
                     WithinAbs(*original.roots.front().energy, 2.0e-12));
        REQUIRE(result.input.orbital_order == request.orbital_order);
        REQUIRE(result.input.orbital_irreps == std::vector<unsigned>{2U, 1U, 2U});
        STATIC_REQUIRE(std::is_same_v<decltype(vibemaquis::SchmidtSector::irrep),
                                      decltype(vibemaquis::Su2Sector::irrep)>);
        const auto spectra = vibemaquis::schmidt_spectrum(*result.roots.front().wf);
        for (const auto& cut : spectra)
            for (const auto& sector : cut.sectors) {
                CHECK(sector.irrep >= 1);
                CHECK(sector.irrep <= 8);
                // The electron occupies ORBSYM 2 orbitals; the empty prefix is ORBSYM 1.
                CHECK(sector.irrep == (sector.particle_number == 0 ? 1 : 2));
            }
        const double independent_lowest = (-0.7 - std::sqrt(0.7 * 0.7 + 4.0 * 0.2 * 0.2)) / 2.0;
        REQUIRE_THAT(*result.roots.front().energy, WithinAbs(independent_lowest, 2.0e-10));
    }
}

TEST_CASE(
    "vibemaquis scalable Rayleigh energy is stable under core shifts and orbital permutations",
    "[vibemaquis][session][integration][core-shift][permutation]") {
    auto [base_request, base_request_source] = interacting_request(4U, 2, 0, 0);
    base_request.max_bond_dims = {10U};
    base_request.max_sweeps = 6U;
    base_request.energy_tol = 1.0e-9;
    base_request.davidson_tol = 1.0e-8;
    // The bond cap exceeds this space, so without a cutoff every singular value that is not
    // exactly zero is kept, and roundoff decides whether numerically-zero multiplets survive.
    // Genuine discarded weights here are all above 1e-3 of the total and the noise below
    // 1e-16; 1e-10 sits between, so both runs keep exactly the genuine multiplets.
    base_request.discarded_weight_cutoff = 1.0e-10;
    const auto base_state = [&] {
        auto opts = base_request;
        opts.source = base_request_source;
        return vibemaquis::run(opts);
    }();

    auto shifted_request = base_request;
    auto shifted_request_source = base_request_source;
    constexpr double shift = 1.0e4;
    shifted_request_source = vibemaquis::FcidumpText{interacting_fcidump(4U, 2, 0, shift)};
    const auto shifted_state = [&] {
        auto opts = shifted_request;
        opts.source = shifted_request_source;
        return vibemaquis::run(opts);
    }();

    auto permuted_request = shifted_request;
    const auto permuted_request_source = shifted_request_source;
    permuted_request.orbital_order = {2U, 0U, 3U, 1U};
    const auto permuted = [&] {
        auto opts = permuted_request;
        opts.source = permuted_request_source;
        return vibemaquis::run(opts);
    }();
    const auto& base = base_state;
    const auto& shifted = shifted_state;

    CAPTURE(base.message, shifted.message, permuted.message);
    REQUIRE(vibemaquis::succeeded(base.status));
    REQUIRE(shifted.status == base.status);
    REQUIRE(vibemaquis::succeeded(permuted.status));
    REQUIRE(base.roots.front().physical_h_napplies == shifted.roots.front().physical_h_napplies);
    REQUIRE(base.roots.front().updates.size() == shifted.roots.front().updates.size());
    REQUIRE(base.roots.front().sweeps.size() == shifted.roots.front().sweeps.size());
    for (std::size_t update = 0U; update < base.roots.front().updates.size(); ++update) {
        const auto& lhs = base.roots.front().updates[update];
        const auto& rhs = shifted.roots.front().updates[update];
        REQUIRE(lhs.sweep_index == rhs.sweep_index);
        REQUIRE(lhs.bond_index == rhs.bond_index);
        REQUIRE(lhs.direction == rhs.direction);
        REQUIRE(lhs.retained_bond_dimension == rhs.retained_bond_dimension);
        REQUIRE(lhs.retained_full_bond_dimension == rhs.retained_full_bond_dimension);
        REQUIRE(lhs.physical_h_napplies == rhs.physical_h_napplies);
        REQUIRE(lhs.nsolves == rhs.nsolves);
        REQUIRE_THAT(lhs.independent_residual_norm,
                     WithinAbs(rhs.independent_residual_norm, 1.0e-12));
        REQUIRE_THAT(rhs.energy - lhs.energy, WithinAbs(shift, 1.0e-9));
        REQUIRE_THAT(rhs.objective - lhs.objective, WithinAbs(shift, 1.0e-9));
        REQUIRE((lhs.independent_residual_norm <= base_request.davidson_tol) ==
                (rhs.independent_residual_norm <= base_request.davidson_tol));
    }
    for (std::size_t sweep = 0U; sweep < base.roots.front().sweeps.size(); ++sweep) {
        REQUIRE(base.roots.front().sweeps[sweep].converged ==
                shifted.roots.front().sweeps[sweep].converged);
        REQUIRE_THAT(shifted.roots.front().sweeps[sweep].energy -
                         base.roots.front().sweeps[sweep].energy,
                     WithinAbs(shift, 1.0e-9));
    }
    REQUIRE_THAT(*shifted.roots.front().energy - *base.roots.front().energy,
                 WithinAbs(shift, 1.0e-9));
    REQUIRE_THAT(*permuted.roots.front().energy, WithinAbs(*shifted.roots.front().energy, 3.0e-9));

    const auto base_snapshot = vibemaquis::detail::WFAccess::snapshot(*base_state.roots.front().wf);
    const auto shifted_snapshot =
        vibemaquis::detail::WFAccess::snapshot(*shifted_state.roots.front().wf);
    const auto& base_wf =
        std::get<vibemaquis::dmrg_detail::Su2RetainedState>(base_snapshot.state());
    const auto& shifted_wf =
        std::get<vibemaquis::dmrg_detail::Su2RetainedState>(shifted_snapshot.state());
    std::vector<vibemaquis::LocalAlgebra> algebra;
    algebra.reserve(base_wf.irreps.size());
    for (const auto irrep : base_wf.irreps)
        algebra.emplace_back(irrep);
    const double base_norm =
        vibemaquis::dmrg_detail::overlap(host_engine(), base_wf.sites, base_wf.sites, algebra);
    const double shifted_norm = vibemaquis::dmrg_detail::overlap(host_engine(), shifted_wf.sites,
                                                                 shifted_wf.sites, algebra);
    const double cross =
        vibemaquis::dmrg_detail::overlap(host_engine(), base_wf.sites, shifted_wf.sites, algebra);
    REQUIRE(std::abs(cross) / std::sqrt(base_norm * shifted_norm) >= 1.0 - 1.0e-10);
}

TEST_CASE("vibemaquis reports active FLOP telemetry and scales beyond tiny Fock spaces",
          "[vibemaquis][session][controls][telemetry][h10-screen]") {
    auto [request, request_source] = cas22_request();
    request.execution.cpu_threads = 3U;
    std::vector<std::string> events;
    request.progress_callback = [&](const auto& event) {
        events.emplace_back(vibemaquis::progress_event_to_json(event));
    };
    const auto result = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    INFO(result.message);
    REQUIRE(vibemaquis::succeeded(result.status));
    REQUIRE(static_cast<std::size_t>(
                std::count_if(events.begin(), events.end(), [](const std::string& event) {
                    return event_stage(event) == "effective_hamiltonian_flops";
                })) == result.roots.front().updates.size());
    std::size_t flop_event = 0U;
    for (const auto& event : events) {
        if (event_stage(event) != "effective_hamiltonian_flops")
            continue;
        REQUIRE(flop_event < result.roots.front().updates.size());
        const auto first = event_size(event, "first_stage_mac_per_apply");
        const auto second = event_size(event, "second_stage_mac_per_apply");
        const auto output_nbuckets = event_size(event, "output_nbuckets");
        const auto active_output_nbuckets = event_size(event, "active_output_nbuckets");
        const auto maximum_bucket_cost = event_size(event, "maximum_bucket_cost");
        const auto total_bucket_cost = event_size(event, "total_bucket_cost");
        const auto selected_nlanes = event_size(event, "selected_nlanes");
        const auto predicted_maximum_lane_load = event_size(event, "predicted_maximum_lane_load");
        const auto mac_per_apply = event_size(event, "total_mac_per_apply");
        const auto flops_per_apply = event_size(event, "total_flops_per_apply");
        const auto napplies = event_size(event, "napplies");
        const auto total_mac = event_size(event, "total_mac");
        const auto total_flops = event_size(event, "total_flops");
        REQUIRE((first && *first > 0U));
        REQUIRE((second && *second > 0U));
        REQUIRE((output_nbuckets && *output_nbuckets > 0U));
        REQUIRE((active_output_nbuckets && *active_output_nbuckets > 0U &&
                 *active_output_nbuckets <= *output_nbuckets));
        REQUIRE((maximum_bucket_cost && *maximum_bucket_cost > 0U));
        REQUIRE((total_bucket_cost && *total_bucket_cost >= *maximum_bucket_cost));
        REQUIRE((selected_nlanes && *selected_nlanes == request.execution.cpu_threads));
        REQUIRE((predicted_maximum_lane_load && *predicted_maximum_lane_load > 0U));
        REQUIRE((mac_per_apply && *mac_per_apply == *first + *second));
        REQUIRE((flops_per_apply && *flops_per_apply == 2U * *mac_per_apply));
        REQUIRE((napplies &&
                 *napplies == result.roots.front().updates[flop_event].physical_h_napplies));
        REQUIRE((total_mac && *total_mac == *mac_per_apply * *napplies));
        REQUIRE((total_flops && *total_flops == 2U * *total_mac));
        REQUIRE(event.find("\"convention\":\"multiply_add_is_two_flops\"") != std::string::npos);
        REQUIRE(event.find("\"gflops_per_second\":") != std::string::npos);
        ++flop_event;
    }
    REQUIRE(flop_event == result.roots.front().updates.size());
    // A small-bond 11-orbital one-electron problem must converge in both
    // production backends without constructing an exponentially large vector.
    auto large = request;
    auto large_source = request_source;
    large_source = vibemaquis::FcidumpText{"&FCI NORB=11, NELEC=1, MS2=1, ISYM=1 &END\n"
                                           " -1.0 1 1 0 0\n 0.1 2 1 0 0\n 0 0 0 0 0\n"};
    large.sector = vibemaquis::Su2Sector{1};
    large.max_bond_dims = {4U};
    const auto scalable = [&] {
        auto opts = large;
        opts.source = large_source;
        return vibemaquis::run(opts);
    }();
    INFO(scalable.message);
    REQUIRE(vibemaquis::succeeded(scalable.status));
    REQUIRE(scalable.status == vibemaquis::Status::converged);
    REQUIRE(scalable.roots.front().energy.has_value());
    const double independently_computed_lowest = (-1.0 - std::sqrt(1.0 + 4.0 * 0.1 * 0.1)) / 2.0;
    REQUIRE_THAT(*scalable.roots.front().energy, WithinAbs(independently_computed_lowest, 2.0e-10));
    REQUIRE(scalable.roots.front().norm.has_value());
    REQUIRE(std::isfinite(*scalable.roots.front().norm));
    REQUIRE_FALSE(scalable.roots.front().updates.empty());
    REQUIRE(std::all_of(scalable.roots.front().updates.begin(),
                        scalable.roots.front().updates.end(), [](const auto& update) {
                            return update.nsolves == 1U && update.physical_h_napplies >= 2U;
                        }));
    REQUIRE_FALSE(scalable.roots.front().sweeps.empty());
}

TEST_CASE("vibemaquis validates MS2 as projection compatible with requested total spin",
          "[vibemaquis][session][validation][ms2]") {
    auto [triplet_fixed_m_zero, triplet_fixed_m_zero_source] = interacting_request(4U, 2, 2, 0);
    const auto accepted = [&] {
        auto opts = triplet_fixed_m_zero;
        opts.source = triplet_fixed_m_zero_source;
        return vibemaquis::run(opts);
    }();
    INFO(accepted.message);
    REQUIRE(vibemaquis::succeeded(accepted.status));

    auto incompatible_total_spin = triplet_fixed_m_zero;
    const auto incompatible_total_spin_source = triplet_fixed_m_zero_source;
    incompatible_total_spin.sector = vibemaquis::Su2Sector{1};
    REQUIRE([&] {
        auto opts = incompatible_total_spin;
        opts.source = incompatible_total_spin_source;
        return vibemaquis::run(opts);
    }()
                .status == vibemaquis::Status::validation_failed);

    auto [impossible_projection, impossible_projection_source] = cas22_request();
    impossible_projection_source =
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=1, ORBSYM=1,1, ISYM=1 &END\n"
                                " 0 0 0 0 0\n"};
    REQUIRE([&] {
        auto opts = impossible_projection;
        opts.source = impossible_projection_source;
        return vibemaquis::run(opts);
    }()
                .status == vibemaquis::Status::validation_failed);
}

TEST_CASE("vibemaquis setup boundary progress is aggregate typed and deterministically ordered",
          "[vibemaquis][session][progress][setup]") {
    auto [request, request_source] = cas22_request();
    request.execution.cpu_threads = 3U;
    std::vector<vibemaquis::ProgressEvent> setup_events;
    const auto coordinator = std::this_thread::get_id();
    request.progress_callback = [&](const auto& event) {
        REQUIRE(std::this_thread::get_id() == coordinator);
        const auto stage = vibemaquis::progress_stage(event);
        if (stage == vibemaquis::ProgressStage::right_boundary_step_begin ||
            stage == vibemaquis::ProgressStage::right_boundary_step_complete)
            setup_events.push_back(event);
    };
    const auto callback_on = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    INFO(callback_on.message);
    REQUIRE(vibemaquis::succeeded(callback_on.status));
    // The first sweep reads one right boundary: the step past site 1.
    REQUIRE(setup_events.size() == 2U);
    const auto* begin = std::get_if<vibemaquis::RightBoundaryStepBeginProgress>(&setup_events[0]);
    const auto* complete =
        std::get_if<vibemaquis::RightBoundaryStepCompleteProgress>(&setup_events[1]);
    REQUIRE(begin != nullptr);
    REQUIRE(complete != nullptr);
    REQUIRE(begin->site_index == 1U);
    REQUIRE(complete->site_index == 1U);
    REQUIRE(begin->output_boundary_nblocks == 0U);
    REQUIRE(begin->output_boundary_nscalars == 0U);
    REQUIRE(complete->input_boundary_nblocks == begin->input_boundary_nblocks);
    REQUIRE(complete->output_boundary_nblocks > 0U);
    REQUIRE(complete->output_boundary_nscalars > 0U);

    request.progress_callback = {};
    const auto callback_off = [&] {
        auto opts = request;
        opts.source = request_source;
        return vibemaquis::run(opts);
    }();
    INFO(callback_off.message);
    REQUIRE(vibemaquis::succeeded(callback_off.status));
    require_root_zero_parity(callback_on, callback_off);
}

TEST_CASE("vibemaquis setup callback failure is not reported and prepared executor is reusable",
          "[vibemaquis][session][progress][setup][callback][reuse]") {
    namespace api = vibemaquis;
    auto [request, request_source] = cas22_request();
    request.execution.cpu_threads = 3U;
    const auto coordinator = std::this_thread::get_id();
    std::vector<api::ProgressStage> stages;
    request.progress_callback = [&](const api::ProgressEvent& event) {
        REQUIRE(std::this_thread::get_id() == coordinator);
        const auto stage = api::progress_stage(event);
        stages.push_back(stage);
        if (stage == api::ProgressStage::right_boundary_step_complete)
            throw std::runtime_error("stop after aggregate setup");
    };

    request.source = request_source;
    const auto failed = api::run(request);
    REQUIRE(failed.status == api::Status::runtime_failed);
    REQUIRE(failed.message == "stop after aggregate setup");
    REQUIRE(failed.roots.front().updates.empty());
    REQUIRE(failed.roots.front().sweeps.empty());
    for (const auto& root : failed.roots)
        REQUIRE_FALSE(root.wf);
    REQUIRE(stages.size() >= 2U);
    REQUIRE(stages[stages.size() - 2U] == api::ProgressStage::right_boundary_step_begin);
    REQUIRE(stages.back() == api::ProgressStage::right_boundary_step_complete);

    request.progress_callback = {};
    const auto retry = api::run(request);
    INFO(retry.message);
    REQUIRE(api::succeeded(retry.status));
    REQUIRE(retry.roots.front().wf->valid());
}

TEST_CASE("vibemaquis solver session fails closed on nonconvergence",
          "[vibemaquis][session][controls]") {
    auto [local, local_source] = cas22_request();
    local.davidson_max_iterations = 1;
    const auto local_result = [&] {
        auto opts = local;
        opts.source = local_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE_FALSE(vibemaquis::succeeded(local_result.status));
    REQUIRE(local_result.status == vibemaquis::Status::local_nonconvergence);
    REQUIRE(local_result.roots.front().updates.size() == 1U);
    REQUIRE(local_result.roots.front().updates.front().nsolves == 1U);

    auto [sweep_limited_request, sweep_limited_request_source] = cas22_request();
    sweep_limited_request.max_sweeps = 1;

    const auto sweep_result = [&] {
        auto opts = sweep_limited_request;
        opts.source = sweep_limited_request_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE_FALSE(vibemaquis::succeeded(sweep_result.status));
    REQUIRE(sweep_result.status == vibemaquis::Status::max_sweeps);
    REQUIRE(sweep_result.roots.front().energy.has_value());
    REQUIRE(std::isfinite(*sweep_result.roots.front().energy));
    REQUIRE(sweep_result.roots.front().norm.has_value());
    REQUIRE(std::isfinite(*sweep_result.roots.front().norm));
}

TEST_CASE("vibemaquis DMRG request fails closed on malformed controls",
          "[vibemaquis][session][validation]") {
    auto [malformed, malformed_source] = cas22_request();
    malformed.orbital_order = {0U, 0U};
    const auto direct = [&] {
        auto opts = malformed;
        opts.source = malformed_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE_FALSE(vibemaquis::succeeded(direct.status));
    REQUIRE(direct.status == vibemaquis::Status::validation_failed);

    std::tie(malformed, malformed_source) = cas22_request();
    malformed_source =
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n"
                                " 1.0 3 0 0 0\n"};
    REQUIRE([&] {
        auto opts = malformed;
        opts.source = malformed_source;
        return vibemaquis::run(opts);
    }()
                .status == vibemaquis::Status::validation_failed);

    std::tie(malformed, malformed_source) = cas22_request();
    malformed_source =
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,2, ISYM=1 &END\n"
                                " 0.5 2 1 0 0\n"};
    REQUIRE([&] {
        auto opts = malformed;
        opts.source = malformed_source;
        return vibemaquis::run(opts);
    }()
                .status == vibemaquis::Status::validation_failed);
}

TEST_CASE("a run left without spin and order takes |MS2| and the Fiedler order",
          "[vibemaquis][scalar][fiedler]") {
    // A doublet (MS2 = 1): the default spin 0 of a TOML-less run would be incompatible.
    vibemaquis::DMRGOpts request{vibemaquis::FcidumpText{"&FCI NORB=3, NELEC=3, MS2=1 &END\n"
                                                         " 0.5 1 1 1 1\n 0.5 2 2 2 2\n"
                                                         " 0.5 3 3 3 3\n 0.2 1 1 2 2\n"
                                                         " 0.1 2 2 3 3\n 0.05 1 2 1 2\n"
                                                         " -1.0 1 1 0 0\n -0.8 2 2 0 0\n"
                                                         " -0.5 3 3 0 0\n 0.2 3 1 0 0\n"
                                                         " 0.1 2 1 0 0\n 0.0 0 0 0 0\n"},
                                 vibemaquis::Su2Sector{}};
    request.max_bond_dims = {8};
    request.execution.cpu_threads = 1U;
    request.init_method = vibemaquis::InitMethod::occ;
    request.init_occ = {1.8, 1.0, 0.2};
    request.fiedler_order = true;
    request.fiedler_bond_dim = 4U;
    const auto fiedler = vibemaquis::run(request);
    INFO(fiedler.message);
    REQUIRE(fiedler.status == vibemaquis::Status::converged);
    auto order = fiedler.input.orbital_order;
    REQUIRE(order.size() == 3U);
    std::ranges::sort(order);
    REQUIRE(order == std::vector<std::size_t>{0U, 1U, 2U});

    // The pre-run never exceeds the run's largest bond dimension.
    request.fiedler_bond_dim = 1000U;
    const auto capped = vibemaquis::run(request);
    request.fiedler_bond_dim = 8U;
    REQUIRE(capped.input.orbital_order == vibemaquis::run(request).input.orbital_order);
    REQUIRE(*capped.roots.front().energy ==
            *vibemaquis::run(request).roots.front().energy); // the same pre-run, bit for bit

    request.sector = vibemaquis::Su2Sector{1};
    request.fiedler_order = false;
    request.fiedler_bond_dim.reset();
    request.orbital_order = fiedler.input.orbital_order;
    const auto given = vibemaquis::run(request);
    REQUIRE(given.status == vibemaquis::Status::converged);
    REQUIRE(given.input.orbital_order == fiedler.input.orbital_order);
    REQUIRE_THAT(*given.roots.front().energy, WithinAbs(*fiedler.roots.front().energy, 1e-10));
}

TEST_CASE("occupation prior follows explicit orbital order at preparation", "[occupations]") {
    auto [request, source] = cas22_request();
    request.source = source;
    request.init_method = vibemaquis::InitMethod::occ;
    request.init_occ = {1.8, 0.2};
    request.orbital_order = {1U, 0U};
    vibemaquis::InputSummary input;
    const auto prepared = vibemaquis::dmrg_detail::prepare_su2_dmrg(
        request,
        vibemaquis::dmrg_detail::prepare_dmrg_input(request, nullptr,
                                                    vibemaquis::dmrg_detail::root_method(request)),
        input);
    REQUIRE(std::vector<double>(prepared.init_occ().begin(), prepared.init_occ().end()) ==
            std::vector<double>{0.2, 1.8});
    request.chkp.restart = "unused.vmchk";
    request.init_method = vibemaquis::InitMethod::occ;
    request.init_occ = {std::numeric_limits<double>::quiet_NaN()};
    const auto rejected = vibemaquis::run(request);
    REQUIRE(rejected.status == vibemaquis::Status::validation_failed);
    REQUIRE_THAT(rejected.message,
                 Catch::Matchers::StartsWith(
                     "input.restart requires dmrg.init.method = random and no dmrg.init.occ"));
}

TEST_CASE("occupation prior is validated at the C++ run boundary", "[occupations]") {
    auto [request, source] = cas22_request();
    request.source = source;
    for (const auto& occupations :
         {std::vector<double>{}, std::vector<double>{1.0}, std::vector<double>{-0.1, 2.1},
          std::vector<double>{1.0, 0.9},
          std::vector<double>{std::numeric_limits<double>::infinity(), 0},
          std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 0}}) {
        request.init_method = vibemaquis::InitMethod::occ;
        request.init_occ = occupations;
        const auto result = vibemaquis::run(request);
        REQUIRE(result.status == vibemaquis::Status::validation_failed);
        REQUIRE(result.message.find("dmrg.init.occ") != std::string::npos);
    }
    request.init_method = vibemaquis::InitMethod::occ;
    request.init_occ = {2.0, 0.0};
    request.sector.spin_twice = 2;
    const auto result = vibemaquis::run(request);
    REQUIRE(result.status == vibemaquis::Status::validation_failed);
    REQUIRE(result.message.find("target sector has zero weight") != std::string::npos);
}

TEST_CASE("occupation prior initializes sequential state-averaged and warm-up roots",
          "[occupations]") {
    auto [request, source] = cas22_request();
    request.source = source;
    request.init_method = vibemaquis::InitMethod::occ;
    request.init_occ = {1.8, 0.2};
    request.nroots = 2U;
    for (const auto method :
         {vibemaquis::MultiRootMethod::sequential, vibemaquis::MultiRootMethod::state_avg}) {
        request.excited_method = method;
        const auto result = vibemaquis::run(request);
        INFO(result.message);
        REQUIRE(result.status == vibemaquis::Status::converged);
        REQUIRE(result.roots.size() == 2U);
        REQUIRE(result.roots[0].wf.has_value());
        REQUIRE(result.roots[1].wf.has_value());
    }
    request.nroots = 1U;
    request.warmup_roots = 2U;
    request.warmup_sweeps = 1U;
    const auto result = vibemaquis::run(request);
    INFO(result.message);
    REQUIRE(result.status == vibemaquis::Status::converged);
}

TEST_CASE("C++ initialization method and restart controls must agree", "[occupations]") {
    auto [request, source] = cas22_request();
    request.source = source;
    const auto rejects = [&](std::string_view message) {
        const auto result = vibemaquis::run(request);
        REQUIRE(result.status == vibemaquis::Status::validation_failed);
        REQUIRE(result.message.find(message) != std::string::npos);
    };
    request.init_method = static_cast<vibemaquis::InitMethod>(-1);
    rejects("dmrg.init.method must be random, occ, ci_deas or chkp");
    request.init_method = vibemaquis::InitMethod::random;
    request.init_occ = {1.8, 0.2};
    rejects("dmrg.init.occ requires");
    request.init_method = vibemaquis::InitMethod::occ;
    request.init_occ.clear();
    rejects("dmrg.init.occ is required");
    request.chkp.restart = "unused.vmchk";
    rejects("input.restart requires");
    request.init_occ = {1.8, 0.2};
    rejects("input.restart requires");
    request.init_method = vibemaquis::InitMethod::random;
    rejects("input.restart requires");
}

namespace vibemaquis {

TEST_CASE("CI-DEAS pilot and warm-up are deterministic and limited to the first sweep",
          "[vibemaquis][ci-deas]") {
    DMRGOpts opts{FcidumpText{interacting_fcidump(4U, 4, 0)}, Su2Sector{0}};
    opts.init_method = InitMethod::ci_deas;
    opts.fiedler_bond_dim = 4U;
    SECTION("explicit order") {
        opts.orbital_order = {0, 1, 2, 3}; // pilot without reordering
    }
    SECTION("input order") {} // no orbital_order: CI-DEAS keeps the input order
    opts.max_bond_dims = {8U};
    opts.min_bond_dims = {8U};
    opts.max_sweeps = 3U;
    dmrg_detail::ScalarPhaseTiming timing;
    const auto result = detail::DMRGFrontendAccess::run(opts, &timing);
    INFO(result.message);
    REQUIRE(published(result.status));
    REQUIRE(timing.preparation.ci_deas_pilot_wall_seconds > 0.0);
    REQUIRE(result.input.orbital_order == std::vector<std::size_t>{0U, 1U, 2U, 3U});
    REQUIRE(timing.updates.size() == 9U);
    for (const auto& update : timing.updates) {
        REQUIRE(update.ci_deas.has_value() == (update.sweep == 0U));
        if (update.ci_deas) {
            const auto& ci = *update.ci_deas;
            REQUIRE(ci.candidate_capacity >= std::min<std::size_t>(8U, ci.unrestricted_capacity));
            REQUIRE(ci.environment_size > 0U);
            REQUIRE(ci.boundary_wall_seconds > 0.0);
            REQUIRE(ci.projected_guess == (update.bond != 0U));
            if (ci.projected_guess) {
                REQUIRE(ci.projected_guess_norm > 0.0);
                REQUIRE(ci.projected_guess_norm <= 1.0 + 1e-12);
            } else
                REQUIRE(ci.projected_guess_norm == 0.0);
        }
    }
    dmrg_detail::ScalarPhaseTiming repeat_timing;
    const auto repeat = detail::DMRGFrontendAccess::run(opts, &repeat_timing);
    INFO(repeat.message);
    REQUIRE(published(repeat.status));
    REQUIRE(repeat.roots[0].sweeps.size() == result.roots[0].sweeps.size());
    for (std::size_t s = 0U; s < repeat.roots[0].sweeps.size(); ++s)
        REQUIRE(repeat.roots[0].sweeps[s].energy == result.roots[0].sweeps[s].energy);
    REQUIRE(repeat.roots[0].physical_h_napplies == result.roots[0].physical_h_napplies);
    for (std::size_t i = 0U; i < 3U; ++i) {
        REQUIRE(repeat_timing.updates[i].ci_deas->projected_guess ==
                timing.updates[i].ci_deas->projected_guess);
        REQUIRE(repeat_timing.updates[i].ci_deas->projected_guess_norm ==
                timing.updates[i].ci_deas->projected_guess_norm);
    }
    auto plain = opts;
    plain.init_method = InitMethod::random;
    plain.fiedler_bond_dim.reset(); // the pilot size belongs to CI-DEAS
    const auto normal = run(plain);
    INFO(normal.message);
    REQUIRE(published(normal.status));
    REQUIRE_THAT(*result.roots[0].energy, WithinAbs(*normal.roots[0].energy, 1e-9));
    // Fiedler retains entropy in input order and reuses that same pilot.
    opts.orbital_order.clear();
    opts.fiedler_order = true;
    dmrg_detail::ScalarPhaseTiming fiedler_timing;
    const auto ordered = detail::DMRGFrontendAccess::run(opts, &fiedler_timing);
    INFO(ordered.message);
    REQUIRE(published(ordered.status));
    REQUIRE(fiedler_timing.preparation.ci_deas_pilot_wall_seconds > 0.0);
    REQUIRE(fiedler_timing.preparation.orbital_order_wall_seconds >=
            fiedler_timing.preparation.ci_deas_pilot_wall_seconds);
    const auto ordered_repeat = run(opts);
    REQUIRE(published(ordered_repeat.status));
    REQUIRE(ordered_repeat.input.orbital_order == ordered.input.orbital_order);
    REQUIRE(*ordered_repeat.roots[0].energy == *ordered.roots[0].energy);
}

TEST_CASE("CI-DEAS rejects unsupported configuration before its pilot", "[vibemaquis][ci-deas]") {
    auto [opts, source] = cas22_request();
    opts.source = source;
    opts.init_method = InitMethod::ci_deas;
    SECTION("excited roots") {
        opts.nroots = 2U;
    }
    SECTION("state-averaged warm-up") {
        opts.warmup_roots = 2U;
    }
    SECTION("state-average weights") {
        opts.weights = {1.0};
    }
    SECTION("restart") {
        opts.chkp.restart = "/missing-ci-deas-checkpoint";
    }
    SECTION("occupations") {
        opts.init_occ = {1.8, 0.2};
    }
    SECTION("excitation with random method") {
        opts.init_method = InitMethod::random;
        opts.init_ci_deas_excitation_level = 1;
    }
    SECTION("negative excitation") {
        opts.init_ci_deas_excitation_level = -1;
    }
    SECTION("unknown method") {
        opts.init_method = static_cast<InitMethod>(-1);
    }
    const auto result = run(opts);
    REQUIRE(result.status == Status::validation_failed);
    REQUIRE(result.message.find("pre-run") == std::string::npos);
    REQUIRE((result.message.find("dmrg.init.method") != std::string::npos ||
             result.message.find("ci_deas") != std::string::npos ||
             result.message.find("dmrg.init.occ") != std::string::npos));
}

} // namespace vibemaquis

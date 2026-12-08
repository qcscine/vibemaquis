#include "catch2/catch_message.hpp"
#include "dmrg/roots/root_publication.hpp"
#include "dmrg/roots/root_set_control.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/multi_root_engine.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "host_engine.hpp"
#include "io/fcidump.hpp"
#include "linalg/dense_matrix.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"
#include "vibemaquis_session_comparison.hpp"

#include "dmrg/api/application.hpp"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <optional>
#include <stdexcept>
#include <stdint.h>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace {
namespace api = vibemaquis;
inline constexpr std::size_t publication_nroots = 3U;

std::pair<api::DMRGOpts, api::FcidumpSource> publication_request() {
    api::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    api::FcidumpSource source =
        vibemaquis::FcidumpText{"&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n"
                                " -1.0 2 1 0 0\n"
                                " 0.0 0 0 0 0\n"};
    request.sector = vibemaquis::Su2Sector{0};
    request.max_bond_dims = {3U};
    request.max_sweeps = 4U;

    request.energy_tol = 1.0e-11;
    request.davidson_max_iterations = 32U;
    request.davidson_tol = 1.0e-12;

    return {std::move(request), std::move(source)};
}

std::pair<api::DMRGOpts, api::FcidumpSource> public_four_root_request() {
    api::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    // Orbitals 1 and 2 carry distinct energies so that the reported roots are non-degenerate:
    // equal energies leave the eigensolver free to order those roots by rounding alone, which
    // makes any comparison of an individual root vector across two runs ill posed.
    api::FcidumpSource source =
        vibemaquis::FcidumpText{"&FCI NORB=3, NELEC=2, MS2=0, ORBSYM=1,1,1, ISYM=1 &END\n"
                                " -1.0 1 1 0 0\n"
                                " -0.9 2 2 0 0\n"
                                " 0.5 3 3 0 0\n"
                                " 0.0 0 0 0 0\n"};
    request.sector = vibemaquis::Su2Sector{0};
    request.max_bond_dims = {4U};
    request.max_sweeps = 4U;

    request.energy_tol = 1.0e-11;
    request.davidson_max_iterations = 32U;
    request.davidson_tol = 1.0e-12;

    return {std::move(request), std::move(source)};
}

std::tuple<api::DMRGOpts, api::FcidumpSource, std::size_t>
public_request(api::MultiRootMethod, std::size_t nroots = publication_nroots) {
    auto [parameters, source] = public_four_root_request();
    return {std::move(parameters), std::move(source), nroots};
}

std::vector<std::string> normalized_callbacks(const std::vector<std::string>& events) {
    std::vector<std::string> result;
    result.reserve(events.size());
    for (const auto& event : events)
        result.push_back(api::session_test::normalized_callback(event));
    return result;
}

void require_public_root_zero_equal(const api::RootResult& lhs, const api::RootResult& rhs) {
    REQUIRE(lhs.root_index == rhs.root_index);
    REQUIRE(lhs.status == rhs.status);
    REQUIRE(vibemaquis::succeeded(lhs.status) == vibemaquis::succeeded(rhs.status));
    REQUIRE(lhs.objective_kind == rhs.objective_kind);
    REQUIRE(lhs.message == rhs.message);
    REQUIRE(lhs.energy == rhs.energy);
    REQUIRE(lhs.norm == rhs.norm);
    REQUIRE(lhs.objective == rhs.objective);
    REQUIRE(lhs.maximum_independent_residual_norm == rhs.maximum_independent_residual_norm);
    REQUIRE(lhs.absolute_normalized_overlaps == rhs.absolute_normalized_overlaps);
    REQUIRE(lhs.physical_h_napplies == rhs.physical_h_napplies);
    REQUIRE(lhs.independent_residual_napplies == rhs.independent_residual_napplies);
    REQUIRE(lhs.local_niterations == rhs.local_niterations);
    REQUIRE(lhs.updates.size() == rhs.updates.size());
    for (std::size_t update = 0U; update < lhs.updates.size(); ++update) {
        const auto& a = lhs.updates[update];
        const auto& b = rhs.updates[update];
        REQUIRE(a.root_index == b.root_index);
        REQUIRE(a.sweep_index == b.sweep_index);
        REQUIRE(a.bond_index == b.bond_index);
        REQUIRE(a.direction == b.direction);
        REQUIRE(a.requested_bond_dimension == b.requested_bond_dimension);
        REQUIRE(a.retained_bond_dimension == b.retained_bond_dimension);
        REQUIRE(a.retained_full_bond_dimension == b.retained_full_bond_dimension);
        REQUIRE(a.energy == b.energy);
        REQUIRE(a.objective == b.objective);
        REQUIRE(a.objective_kind == b.objective_kind);
        REQUIRE(a.independent_residual_norm == b.independent_residual_norm);
        REQUIRE(a.nconstraints == b.nconstraints);
        REQUIRE(a.numerical_constraint_rank == b.numerical_constraint_rank);
        REQUIRE(a.maximum_constraint_leakage == b.maximum_constraint_leakage);
        REQUIRE(a.discarded_weight == b.discarded_weight);
        REQUIRE(a.discarded_fraction == b.discarded_fraction);
        REQUIRE(a.local_niterations == b.local_niterations);
        REQUIRE(a.physical_h_napplies == b.physical_h_napplies);
        REQUIRE(a.independent_residual_napplies == b.independent_residual_napplies);
    }
    REQUIRE(lhs.sweeps.size() == rhs.sweeps.size());
    for (std::size_t sweep = 0U; sweep < lhs.sweeps.size(); ++sweep) {
        const auto& a = lhs.sweeps[sweep];
        const auto& b = rhs.sweeps[sweep];
        REQUIRE(a.root_index == b.root_index);
        REQUIRE(a.sweep_index == b.sweep_index);
        REQUIRE(a.requested_bond_dimension == b.requested_bond_dimension);
        REQUIRE(a.energy == b.energy);
        REQUIRE(a.energy_delta == b.energy_delta);
        REQUIRE(a.objective == b.objective);
        REQUIRE(a.objective_delta == b.objective_delta);
        REQUIRE(a.objective_kind == b.objective_kind);
        REQUIRE(a.maximum_independent_residual_norm == b.maximum_independent_residual_norm);
        REQUIRE(a.absolute_normalized_overlaps == b.absolute_normalized_overlaps);
        REQUIRE(a.maximum_absolute_normalized_overlap == b.maximum_absolute_normalized_overlap);
        REQUIRE(a.objective_converged == b.objective_converged);
        REQUIRE(a.residual_accepted == b.residual_accepted);
        REQUIRE(a.overlap_accepted == b.overlap_accepted);
        REQUIRE(a.order_accepted == b.order_accepted);
        REQUIRE(a.converged == b.converged);
    }
}

api::FcidumpSource with_core_shift(api::FcidumpSource source, double shift) {
    auto& text = std::get<api::FcidumpText>(source).value;
    constexpr std::string_view zero_core = " 0.0 0 0 0 0\n";
    const auto position = text.rfind(zero_core);
    REQUIRE(position != std::string::npos);
    std::string replacement = " ";
    replacement += std::to_string(shift);
    replacement += " 0 0 0 0\n";
    text.replace(position, zero_core.size(), replacement);
    return source;
}

void require_shift_invariant(const api::DMRGResult& base, const api::DMRGResult& shifted,
                             double shift, double tolerance) {
    REQUIRE(base.status == shifted.status);
    REQUIRE(base.roots.size() == shifted.roots.size());
    for (std::size_t root = 0U; root < base.roots.size(); ++root) {
        const auto& lhs = base.roots[root];
        const auto& rhs = shifted.roots[root];
        REQUIRE(lhs.status == rhs.status);
        REQUIRE(lhs.objective_kind == rhs.objective_kind);
        REQUIRE(lhs.physical_h_napplies == rhs.physical_h_napplies);
        REQUIRE(lhs.independent_residual_napplies == rhs.independent_residual_napplies);
        REQUIRE(lhs.local_niterations == rhs.local_niterations);
        REQUIRE(lhs.updates.size() == rhs.updates.size());
        REQUIRE(lhs.sweeps.size() == rhs.sweeps.size());
        REQUIRE(std::abs(*rhs.energy - *lhs.energy - shift) <= tolerance);
        for (std::size_t update = 0U; update < lhs.updates.size(); ++update) {
            const auto& a = lhs.updates[update];
            const auto& b = rhs.updates[update];
            REQUIRE(a.sweep_index == b.sweep_index);
            REQUIRE(a.bond_index == b.bond_index);
            REQUIRE(a.direction == b.direction);
            REQUIRE(a.requested_bond_dimension == b.requested_bond_dimension);
            REQUIRE(a.retained_bond_dimension == b.retained_bond_dimension);
            REQUIRE(a.retained_full_bond_dimension == b.retained_full_bond_dimension);
            REQUIRE(a.nconstraints == b.nconstraints);
            REQUIRE(a.numerical_constraint_rank == b.numerical_constraint_rank);
            REQUIRE(a.local_niterations == b.local_niterations);
            REQUIRE(a.physical_h_napplies == b.physical_h_napplies);
            REQUIRE(a.independent_residual_napplies == b.independent_residual_napplies);
            REQUIRE(std::abs(b.energy - a.energy - shift) <= tolerance);
            REQUIRE(std::abs(b.objective - a.objective - shift) <= tolerance);
            REQUIRE((a.independent_residual_norm <= tolerance) ==
                    (b.independent_residual_norm <= tolerance));
        }
        for (std::size_t sweep = 0U; sweep < lhs.sweeps.size(); ++sweep) {
            const auto& a = lhs.sweeps[sweep];
            const auto& b = rhs.sweeps[sweep];
            REQUIRE(a.requested_bond_dimension == b.requested_bond_dimension);
            REQUIRE(a.objective_converged == b.objective_converged);
            REQUIRE(a.residual_accepted == b.residual_accepted);
            REQUIRE(a.overlap_accepted == b.overlap_accepted);
            REQUIRE(a.order_accepted == b.order_accepted);
            REQUIRE(a.converged == b.converged);
            REQUIRE(std::abs(b.energy - a.energy - shift) <= tolerance);
            REQUIRE(std::abs(b.objective - a.objective - shift) <= tolerance);
        }

        const auto left = api::detail::WFAccess::snapshot(*base.roots[root].wf);
        const auto right = api::detail::WFAccess::snapshot(*shifted.roots[root].wf);
        const auto& left_state = std::get<api::dmrg_detail::Su2RetainedState>(left.state());
        const auto& right_state = std::get<api::dmrg_detail::Su2RetainedState>(right.state());
        std::vector<api::LocalAlgebra> algebra;
        algebra.reserve(left_state.irreps.size());
        for (const auto irrep : left_state.irreps)
            algebra.emplace_back(irrep);
        const double left_norm =
            api::dmrg_detail::overlap(host_engine(), left_state.sites, left_state.sites, algebra);
        const double right_norm =
            api::dmrg_detail::overlap(host_engine(), right_state.sites, right_state.sites, algebra);
        const double cross =
            api::dmrg_detail::overlap(host_engine(), left_state.sites, right_state.sites, algebra);
        REQUIRE(std::abs(cross) / std::sqrt(left_norm * right_norm) >= 1.0 - tolerance);
    }
}

void require_scalar_public_root_zero_parity(const api::DMRGResult& scalar,
                                            const std::vector<std::string>& scalar_callbacks,
                                            const api::DMRGResult& multi_root,
                                            const std::vector<std::string>& multi_root_callbacks) {
    REQUIRE(vibemaquis::succeeded(scalar.status));
    REQUIRE(vibemaquis::succeeded(multi_root.status));
    REQUIRE(scalar.roots.size() == 1U);
    REQUIRE_FALSE(multi_root.roots.empty());
    auto scalar_root = scalar.roots.front();
    auto root = multi_root.roots.front();
    REQUIRE(scalar_root.local_niterations == root.local_niterations);
    REQUIRE(scalar_root.initial_requested_bond_dimension == root.initial_requested_bond_dimension);
    REQUIRE(scalar_root.initial_retained_bond_dimension == root.initial_retained_bond_dimension);
    REQUIRE(scalar_root.initial_retained_full_bond_dimension ==
            root.initial_retained_full_bond_dimension);
    REQUIRE(scalar_root.initial_structural_minimum_exceeded_cap ==
            root.initial_structural_minimum_exceeded_cap);
    scalar_root.wf.reset();
    root.wf.reset();
    require_public_root_zero_equal(root, scalar_root);
    REQUIRE(multi_root.input.nsites == scalar.input.nsites);
    REQUIRE(multi_root.input.header_nelec == scalar.input.header_nelec);
    REQUIRE(multi_root.input.header_ms2 == scalar.input.header_ms2);
    REQUIRE(multi_root.input.orbital_irreps == scalar.input.orbital_irreps);
    REQUIRE(multi_root.input.one_body_nrecords == scalar.input.one_body_nrecords);
    REQUIRE(multi_root.input.two_body_nrecords == scalar.input.two_body_nrecords);
    REQUIRE(multi_root.input.orbital_order == scalar.input.orbital_order);

    const auto scalar_snapshot = api::detail::WFAccess::snapshot(*scalar.roots.front().wf);
    REQUIRE(multi_root.roots.front().wf.has_value());
    const auto public_snapshot = api::detail::WFAccess::snapshot(*multi_root.roots.front().wf);
    REQUIRE(scalar_snapshot);
    REQUIRE(public_snapshot);
    REQUIRE(api::session_test::state_fingerprint(
                std::get<api::dmrg_detail::Su2RetainedState>(scalar_snapshot.state())) ==
            api::session_test::state_fingerprint(
                std::get<api::dmrg_detail::Su2RetainedState>(public_snapshot.state())));

    const auto scalar_normalized = normalized_callbacks(scalar_callbacks);
    if (multi_root.roots.size() == 1U) {
        REQUIRE(normalized_callbacks(multi_root_callbacks) == scalar_normalized);
        return;
    }
    const auto accepted = std::find_if(
        multi_root_callbacks.begin(), multi_root_callbacks.end(), [](const std::string& event) {
            return event.find("\"stage\":\"root_accepted\",\"root_index\":0") != std::string::npos;
        });
    REQUIRE(accepted != multi_root_callbacks.end());
    std::vector<std::string> public_root_zero;
    for (auto event = multi_root_callbacks.begin(); event != accepted; ++event) {
        if (event->find("\"stage\":\"root_begin\",\"root_index\":0") == std::string::npos)
            public_root_zero.push_back(api::session_test::normalized_callback(*event));
    }
    REQUIRE(public_root_zero == scalar_normalized);
}

const api::DMRGResult& solved_fixture() {
    static const auto fixture = [] {
        auto [opts, source] = publication_request();
        opts.source = source;
        opts.nroots = publication_nroots;
        opts.excited_method = api::MultiRootMethod::sequential;
        return api::run(opts);
    }();
    return fixture;
}

std::vector<api::dmrg_detail::StateCapture> cloned_captures() {
    const auto& fixture = solved_fixture();
    REQUIRE(vibemaquis::succeeded(fixture.status));
    std::vector<api::dmrg_detail::StateCapture> result;
    result.reserve(fixture.roots.size());
    for (const auto& root : fixture.roots) {
        const auto snapshot = api::detail::WFAccess::snapshot(*root.wf);
        api::dmrg_detail::StateCapture capture;
        capture.metadata = snapshot.metadata();
        const auto& state = std::get<api::dmrg_detail::Su2RetainedState>(snapshot.state());
        api::dmrg_detail::Su2RetainedState cloned;
        for (const auto& site : state.sites)
            cloned.sites.push_back(site.clone());
        cloned.irreps = state.irreps;
        cloned.target = state.target;
        capture.state = std::move(cloned);
        result.push_back(std::move(capture));
    }
    return result;
}

api::DMRGResult publish(std::vector<api::dmrg_detail::StateCapture> captures = cloned_captures(),
                        std::vector<api::RootResult> roots = solved_fixture().roots,
                        double root_order_tolerance = 1.0e-9) {
    api::DMRGResult output;
    output.roots = std::move(roots);
    output.excited_method = api::MultiRootMethod::sequential;
    try {
        api::detail::RootPublication::publish(output, std::move(captures), root_order_tolerance);
    } catch (const std::exception& error) {
        output.status = api::Status::runtime_failed;
        output.message = error.what();
        for (auto& root : output.roots)
            root.wf.reset();
    }
    return output;
}

void require_atomic_failure(const api::DMRGResult& result, std::size_t retained_roots,
                            bool compare_fixture_roots = true) {
    REQUIRE_FALSE(vibemaquis::succeeded(result.status));
    REQUIRE(result.status == api::Status::runtime_failed);
    REQUIRE(result.roots.size() == retained_roots);
    for (const auto& root : result.roots)
        REQUIRE_FALSE(root.wf.has_value());
    if (compare_fixture_roots && retained_roots == solved_fixture().roots.size())
        for (std::size_t root = 0U; root < retained_roots; ++root)
            require_public_root_zero_equal(result.roots[root], solved_fixture().roots[root]);
}

api::dmrg_detail::StateCapture synthetic_capture(api::PG irrep = {},
                                                 api::ReducedCharge target = {}) {
    api::LocalAlgebra algebra(irrep);
    api::ReducedIndex left;
    left.insert({}, 1U);
    api::ReducedIndex right;
    right.insert(target, 1U);
    api::MpsTensor site(algebra.physical_index(), left, right);
    site.element(target, api::ReducedCharge{}, target, 0U, 0U, 0U) = 1.0;

    api::dmrg_detail::StateCapture capture;
    capture.metadata = api::dmrg_detail::make_wavefunction_metadata(
        api::Sym::su2, std::array<std::size_t, 1U>{0U}, std::array<api::PG, 1U>{irrep}, 1.0);
    std::vector<api::MpsTensor> sites;
    sites.push_back(std::move(site));
    capture.state = api::dmrg_detail::Su2RetainedState{std::move(sites), {irrep}, target};
    return capture;
}

api::dmrg_detail::StateCapture synthetic_broken_bond_capture() {
    api::LocalAlgebra algebra(api::PG{});
    api::ReducedIndex vacuum;
    vacuum.insert({}, 1U);
    const api::ReducedCharge pair{0, 2, {}};
    api::ReducedIndex paired;
    paired.insert(pair, 1U);
    api::MpsTensor first(algebra.physical_index(), vacuum, vacuum);
    api::MpsTensor second(algebra.physical_index(), paired, paired);
    first.element({}, {}, {}, 0U, 0U, 0U) = 1.0;
    second.element({}, pair, pair, 0U, 0U, 0U) = 1.0;

    api::dmrg_detail::StateCapture capture;
    capture.metadata = api::dmrg_detail::make_wavefunction_metadata(
        api::Sym::su2, std::array<std::size_t, 2U>{0U, 1U},
        std::array<api::PG, 2U>{api::PG{}, api::PG{}}, 1.0);
    std::vector<api::MpsTensor> sites;
    sites.push_back(std::move(first));
    sites.push_back(std::move(second));
    capture.state =
        api::dmrg_detail::Su2RetainedState{std::move(sites), {api::PG{}, api::PG{}}, pair};
    return capture;
}

std::vector<api::dmrg_detail::StateCapture> synthetic_captures(std::size_t count,
                                                               api::PG irrep = {}) {
    std::vector<api::dmrg_detail::StateCapture> captures;
    captures.reserve(count);
    while (captures.size() < count)
        captures.push_back(synthetic_capture(irrep));
    return captures;
}

std::vector<api::RootResult> synthetic_diagnostics(std::vector<double> energies) {
    std::vector<api::RootResult> roots(energies.size());
    for (std::size_t root = 0U; root < roots.size(); ++root) {
        roots[root].root_index = root;
        roots[root].status = api::Status::converged;
        roots[root].message = "synthetic root ";
        roots[root].message += std::to_string(root);
        roots[root].objective_kind = api::RootObjective::physical;
        roots[root].energy = energies[root];
        roots[root].norm = 1.0;
        roots[root].wf = api::detail::WFAccess::make(synthetic_capture());
    }
    return roots;
}

void require_synthetic_atomic_failure(const api::DMRGResult& result, std::size_t retained_roots) {
    REQUIRE(result.status == api::Status::runtime_failed);
    REQUIRE(result.roots.size() == retained_roots);
    for (std::size_t root = 0U; root < retained_roots; ++root) {
        REQUIRE(result.roots[root].root_index == root);
        REQUIRE(result.roots[root].status == api::Status::converged);
        std::string expected_message = "synthetic root ";
        expected_message += std::to_string(root);
        REQUIRE(result.roots[root].message == expected_message);
        REQUIRE_FALSE(result.roots[root].wf.has_value());
    }
}

} // namespace

TEST_CASE("prepared sequential wrapper rejects a zero-orbital source before DMRG",
          "[vibemaquis][multi-root][prepared][validation]") {
    auto [parameters, source] = publication_request();
    (void)source;
    const auto result = [&] {
        auto opts = parameters;
        vibemaquis::detail::DMRGFrontendAccess::attach_direct_input(
            opts, api::dmrg_detail::ParsedInput{});
        opts.nroots = 1U;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(result.status == api::Status::validation_failed);
    REQUIRE(result.message == "DMRG runs require at least one orbital");
    REQUIRE(result.input.nsites == 0U);
    REQUIRE(result.roots.empty());
}

TEST_CASE("public multi-root facade validates before work with busy precedence",
          "[vibemaquis][multi-root][facade][validation]") {
    REQUIRE(api::to_string(api::MultiRootMethod::sequential) == "sequential");
    REQUIRE(api::to_string(api::MultiRootMethod::state_avg) == "state_avg");
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- invalid ABI value.
    REQUIRE(api::to_string(static_cast<api::MultiRootMethod>(255U)) == "unknown");
    REQUIRE(api::to_string(api::RootObjective::physical) == "physical");
    REQUIRE(api::to_string(api::RootObjective::constrained) == "constrained");
    REQUIRE(api::to_string(api::RootObjective::state_avg) == "state_avg");

    auto [zero_roots, zero_roots_source, zero_roots_nroots] =
        public_request(api::MultiRootMethod::sequential, 0U);
    const auto zero_result = [&] {
        auto opts = zero_roots;
        opts.source = zero_roots_source;
        opts.nroots = zero_roots_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(zero_result.status == api::Status::validation_failed);
    REQUIRE(zero_result.roots.empty());
    auto [malformed, malformed_source, malformed_nroots] =
        public_request(api::MultiRootMethod::sequential, 5U);
    malformed.max_bond_dims.clear();
    {
        api::dmrg_detail::CallbackScope callback;
        const auto busy = [&] {
            auto opts = malformed;
            opts.source = malformed_source;
            opts.nroots = malformed_nroots;
            opts.excited_method = vibemaquis::MultiRootMethod::sequential;
            return vibemaquis::run(opts);
        }();
        REQUIRE(busy.status == api::Status::busy);
        REQUIRE(busy.message == "DMRG calls from a progress callback are not allowed");
        REQUIRE(busy.roots.empty());
    }

    auto [sector, sector_source] = publication_request();
    const auto equality = [&] {
        auto opts = sector;
        opts.source = sector_source;
        opts.nroots = 3U;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    INFO(equality.message);
    REQUIRE(equality.status == api::Status::converged);
    const auto excess = [&] {
        auto opts = sector;
        opts.source = sector_source;
        opts.nroots = 4U;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(excess.status == api::Status::validation_failed);
    REQUIRE(excess.input.nsites == 2U);
    REQUIRE(excess.roots.empty());

    const auto averaged_excess = [&] {
        auto opts = sector;
        opts.source = sector_source;
        opts.nroots = 4U;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = {};
        return vibemaquis::run(opts);
    }();
    REQUIRE(averaged_excess.status == api::Status::validation_failed);
    REQUIRE(averaged_excess.input.nsites == 2U);
    REQUIRE(averaged_excess.roots.empty());
}

TEST_CASE("state-average immediate validation is transactional",
          "[vibemaquis][multi-root][state_avg][validation][host-only]") {
    auto [request, source] = publication_request();
    for (const auto& weights : {std::vector<double>{1.0, 0.0},
                                std::vector<double>{1.0, std::numeric_limits<double>::quiet_NaN()},
                                std::vector<double>{std::numeric_limits<double>::max(),
                                                    std::numeric_limits<double>::denorm_min()}}) {
        auto opts = request;
        opts.source = source;
        opts.nroots = 2U;
        opts.excited_method = api::MultiRootMethod::state_avg;
        opts.weights = weights;
        const auto result = api::run(opts);
        REQUIRE(result.status == api::Status::validation_failed);
        REQUIRE(result.roots.empty());
        REQUIRE(result.input.nsites == 0U);
    }
    const std::vector<double> mismatched_weights{1.0};
    const auto mismatched = [&] {
        auto opts = request;
        opts.source = source;
        opts.nroots = 2U;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = mismatched_weights;
        return vibemaquis::run(opts);
    }();
    REQUIRE(mismatched.status == api::Status::validation_failed);
    REQUIRE(mismatched.message.starts_with("StateAvg weight count must equal nroots"));
    REQUIRE(mismatched.input.nsites == 0U);
    REQUIRE(mismatched.roots.empty());
    REQUIRE(mismatched.weights.empty());
    for (const auto& root : mismatched.roots)
        REQUIRE_FALSE(root.wf.has_value());

    request.max_bond_dims.clear();
    {
        api::dmrg_detail::CallbackScope callback;
        const auto busy = [&] {
            auto opts = request;
            opts.source = source;
            opts.nroots = 2U;
            opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
            opts.weights = mismatched_weights;
            return vibemaquis::run(opts);
        }();
        REQUIRE(busy.status == api::Status::busy);
        REQUIRE(busy.message == "DMRG calls from a progress callback are not allowed");
        REQUIRE(busy.input.nsites == 0U);
        REQUIRE(busy.roots.empty());
        REQUIRE(busy.weights.empty());
        for (const auto& root : busy.roots)
            REQUIRE_FALSE(root.wf.has_value());
    }
}

TEST_CASE("public state-averaged solve publishes normalized authoritative weights",
          "[vibemaquis][multi-root][state_avg]") {
    auto [request, request_source, request_nroots] =
        public_request(api::MultiRootMethod::state_avg, 3U);
    std::vector<double> request_weights{1.0, 2.0, 3.0};
    const auto state_avg = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.nroots = request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = request_weights;
        return vibemaquis::run(opts);
    }();
    const auto& result = state_avg;
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    REQUIRE(result.excited_method == api::MultiRootMethod::state_avg);
    REQUIRE(result.roots.size() == 3U);

    const auto& weights = result.weights;
    REQUIRE(weights.size() == 3U);
    REQUIRE(std::abs(weights[0] - 1.0 / 6.0) <= 1.0e-15);
    REQUIRE(std::abs(weights[1] - 2.0 / 6.0) <= 1.0e-15);
    REQUIRE(std::abs(weights[2] - 3.0 / 6.0) <= 1.0e-15);
    for (const auto& root : result.roots)
        REQUIRE(root.objective_kind == api::RootObjective::state_avg);
    REQUIRE_FALSE(result.roots.front().updates.empty());
    for (std::size_t update = 0U; update < result.roots.front().updates.size(); ++update) {
        double objective = 0.0;
        for (std::size_t root = 0U; root < result.roots.size(); ++root) {
            const auto& item = result.roots[root].updates[update];
            objective = std::fma(weights[root], item.energy, objective);
            REQUIRE(item.objective_kind == api::RootObjective::state_avg);
        }
        for (const auto& root : result.roots)
            REQUIRE(std::abs(root.updates[update].objective - objective) <= 1.0e-13);
    }
    for (std::size_t sweep = 0U; sweep < result.roots.front().sweeps.size(); ++sweep) {
        double objective = 0.0;
        for (std::size_t root = 0U; root < result.roots.size(); ++root)
            objective = std::fma(weights[root], result.roots[root].sweeps[sweep].energy, objective);
        for (const auto& root : result.roots)
            REQUIRE(std::abs(root.sweeps[sweep].objective - objective) <= 1.0e-13);
    }
    double final_objective = 0.0;
    for (std::size_t root = 0U; root < result.roots.size(); ++root) {
        final_objective = std::fma(weights[root], *result.roots[root].energy, final_objective);
        REQUIRE(std::abs(result.roots[root].sweeps.back().energy - *result.roots[root].energy) <=
                2.0e-9);
    }
    for (const auto& root : result.roots) {
        REQUIRE(root.objective.has_value());
        REQUIRE(std::abs(*root.objective - final_objective) <= 1.0e-13);
    }

    std::vector<api::detail::WFAccess::Snapshot> snapshots;
    std::vector<api::LocalAlgebra> algebra;
    for (const auto& root : result.roots) {
        REQUIRE(root.wf.has_value());
        snapshots.push_back(api::detail::WFAccess::snapshot(*root.wf));
        REQUIRE(snapshots.back());
        const auto& retained =
            std::get<api::dmrg_detail::Su2RetainedState>(snapshots.back().state());
        if (algebra.empty())
            for (const auto irrep : retained.irreps)
                algebra.emplace_back(irrep);
        const double norm =
            api::dmrg_detail::overlap(host_engine(), retained.sites, retained.sites, algebra);
        REQUIRE(std::abs(norm - 1.0) <= 1.0e-12);
        REQUIRE(root.norm.has_value());
        REQUIRE(std::abs(*root.norm - std::sqrt(norm)) <= 1.0e-12);
        REQUIRE(root.maximum_independent_residual_norm.has_value());
        REQUIRE(*root.maximum_independent_residual_norm <= 1.0e-9);

        const auto rdms = api::rdm12(*root.wf);
        const std::array<double, 3U> one_body{-1.0, -0.9, 0.5};
        double reconstructed_energy = 0.0;
        double squared_energy = 0.0;
        for (std::size_t orbital = 0U; orbital < one_body.size(); ++orbital) {
            const double occupation = rdms.rdm1.values()[orbital * 3U + orbital];
            const auto diagonal_pair = ((orbital * 3U + orbital) * 3U + orbital) * 3U + orbital;
            reconstructed_energy = std::fma(one_body[orbital], occupation, reconstructed_energy);
            squared_energy =
                std::fma(one_body[orbital] * one_body[orbital],
                         occupation + rdms.rdm2.values()[diagonal_pair], squared_energy);
            for (std::size_t other = orbital + 1U; other < one_body.size(); ++other) {
                const auto cross_pair = ((orbital * 3U + orbital) * 3U + other) * 3U + other;
                squared_energy = std::fma(2.0 * one_body[orbital] * one_body[other],
                                          rdms.rdm2.values()[cross_pair], squared_energy);
            }
        }
        REQUIRE(std::abs(reconstructed_energy - *root.energy) <= 2.0e-9);
        const double independent_residual_squared =
            squared_energy - reconstructed_energy * reconstructed_energy;
        REQUIRE(std::abs(independent_residual_squared) <= 4.0e-9);
    }
    for (std::size_t root = 0U; root < snapshots.size(); ++root) {
        const auto& left = std::get<api::dmrg_detail::Su2RetainedState>(snapshots[root].state());
        for (std::size_t other = 0U; other < root; ++other) {
            const auto& right =
                std::get<api::dmrg_detail::Su2RetainedState>(snapshots[other].state());
            REQUIRE(std::abs(api::dmrg_detail::overlap(host_engine(), left.sites, right.sites,
                                                       algebra)) <= 1.0e-12);
        }
    }

    for (const auto& invalid_weights :
         {std::vector<double>{1.0, 0.0, 1.0}, std::vector<double>{0.0, 0.0, 0.0}}) {
        request_weights = invalid_weights;
        const auto invalid = [&] {
            auto opts = request;
            opts.source = request_source;
            opts.nroots = request_nroots;
            opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
            opts.weights = request_weights;
            return vibemaquis::run(opts);
        }();
        REQUIRE(invalid.status == api::Status::validation_failed);
        REQUIRE(invalid.roots.empty());
    }
    request_weights = {std::numeric_limits<double>::max(),
                       std::numeric_limits<double>::denorm_min(), 1.0};
    const auto underflow = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.nroots = request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = request_weights;
        return vibemaquis::run(opts);
    }();
    REQUIRE(underflow.status == api::Status::validation_failed);
    REQUIRE(underflow.message.starts_with("StateAvg normalized weight underflowed to zero"));
    REQUIRE(underflow.roots.empty());

    const auto [scalar_request, scalar_source, scalar_nroots] =
        public_request(api::MultiRootMethod::sequential, 1U);
    const auto scalar = [&] {
        auto opts = scalar_request;
        opts.source = scalar_source;
        opts.nroots = scalar_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    const auto [one_request, one_source, one_nroots] =
        public_request(api::MultiRootMethod::state_avg, 1U);
    const auto one_state_avg = [&] {
        auto opts = one_request;
        opts.source = one_source;
        opts.nroots = one_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = {};
        return vibemaquis::run(opts);
    }();
    const auto& one = one_state_avg;
    REQUIRE(one.status == api::Status::converged);
    REQUIRE(one.weights.empty());
    require_public_root_zero_equal(one.roots.front(), scalar.roots.front());
}

TEST_CASE("state averaging runs interacting CAS(4,4) and CAS(8,8) layouts",
          "[vibemaquis][multi-root][state_avg][interacting]") {
    struct Case {
        const char* path;
        int electrons;
        std::size_t bond_dimension;
    };
    for (const auto& item : {
             Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas44.fcidump", 4, 4U},
             Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas88.fcidump", 8, 64U},
         }) {
        CAPTURE(item.path, item.bond_dimension);
        api::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
        const api::FcidumpSource source = vibemaquis::FcidumpPath{item.path};
        request.max_bond_dims = {item.bond_dimension};

        request.max_sweeps = 4U;
        request.energy_tol = 1.0e9;
        request.discarded_weight_cutoff = 0.0;
        request.davidson_max_iterations = 96U;
        request.davidson_tol = 1.0e-10;

        const std::vector<double> weights{0.5, 0.5};

        const auto solved = [&] {
            auto opts = request;
            opts.source = source;
            opts.nroots = 2U;
            opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
            opts.weights = weights;
            return vibemaquis::run(opts);
        }();
        INFO(solved.message);
        REQUIRE(solved.status == api::Status::converged);
        REQUIRE(solved.roots.size() == 2U);
        const auto& updates = solved.roots.front().updates;
        const auto final_sweep = updates.back().sweep_index;
        for (const auto& root : solved.roots) {
            REQUIRE(root.wf.has_value());
            const auto snapshot = api::detail::WFAccess::snapshot(*root.wf);
            const auto& state =
                std::get<api::dmrg_detail::Su2RetainedState>(snapshot.state()).sites;
            for (std::size_t bond = 0U; bond + 1U < state.size(); ++bond) {
                const auto retained =
                    std::find_if(updates.begin(), updates.end(), [&](const auto& update) {
                        return update.sweep_index == final_sweep && update.bond_index == bond;
                    });
                REQUIRE(retained != updates.end());
                REQUIRE(api::reduced_bond_dimension(state[bond].right_index()) <=
                        retained->retained_bond_dimension);
            }
        }
        for (const auto& diagnostic : solved.roots) {
            REQUIRE(diagnostic.status == api::Status::converged);
            REQUIRE(diagnostic.maximum_independent_residual_norm.has_value());
            REQUIRE(*diagnostic.maximum_independent_residual_norm <= 1.0e-8);
        }
    }
}

TEST_CASE("public state-average sweep failure publishes ordered diagnostics atomically",
          "[vibemaquis][multi-root][state_avg][failure]") {
    auto [request, request_source, request_nroots] =
        public_request(api::MultiRootMethod::state_avg, 3U);

    request.max_sweeps = 1U;

    const auto result = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.nroots = request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = {};
        return vibemaquis::run(opts);
    }();
    INFO(result.message);
    REQUIRE(result.status == api::Status::max_sweeps);
    REQUIRE(result.roots.size() == request_nroots);
    for (std::size_t root = 0U; root < result.roots.size(); ++root) { // published unconverged
        REQUIRE(result.roots[root].root_index == root);
        REQUIRE(result.roots[root].status == api::Status::max_sweeps);
        REQUIRE(result.roots[root].energy == result.roots[root].sweeps.back().energy);
        REQUIRE(result.roots[root].wf.has_value());
    }
}

TEST_CASE("state-averaged callback failures remain atomic after Gram and the final sweep",
          "[vibemaquis][multi-root][state_avg][progress][failure]") {
    for (const auto stage : {api::ProgressStage::state_avg_gram_complete,
                             api::ProgressStage::state_avg_sweep_complete}) {
        auto [request, request_source, request_nroots] =
            public_request(api::MultiRootMethod::state_avg, 3U);
        request.progress_callback = [stage](const auto& event) {
            if (api::progress_stage(event) == stage)
                throw std::runtime_error("state-average phase callback veto");
        };
        const auto result = [&] {
            auto opts = request;
            opts.source = request_source;
            opts.nroots = request_nroots;
            opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
            opts.weights = {};
            return vibemaquis::run(opts);
        }();
        CAPTURE(stage);
        REQUIRE(result.status == api::Status::runtime_failed);
        REQUIRE(result.weights == std::vector<double>(3U, 1.0 / 3.0));
        for (const auto& root : result.roots)
            REQUIRE_FALSE(root.wf.has_value());
        if (stage == api::ProgressStage::state_avg_sweep_complete)
            for (const auto& root : result.roots)
                REQUIRE(root.energy.has_value()); // the completed sweep's
        request.progress_callback = {};
        const auto reused = [&] {
            auto opts = request;
            opts.source = request_source;
            opts.nroots = request_nroots;
            opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
            opts.weights = {};
            return vibemaquis::run(opts);
        }();
        REQUIRE(api::succeeded(reused.status));
        REQUIRE(reused.roots.size() == 3U);
        for (const auto& root : reused.roots)
            REQUIRE(root.wf.has_value());
    }
}

TEST_CASE("projected and state-averaged consumers keep decisions and vectors under core shifts",
          "[vibemaquis][multi-root][absolute][shift][residual]") {
    constexpr double shift = 1.0e4;
    constexpr double tolerance = 1.0e-8;

    auto [sequential_request, sequential_request_source, sequential_request_nroots] =
        public_request(api::MultiRootMethod::sequential, 3U);
    sequential_request.discarded_weight_cutoff = 1.0e-12;
    sequential_request.davidson_tol = tolerance;
    const auto sequential = [&] {
        auto opts = sequential_request;
        opts.source = sequential_request_source;
        opts.nroots = sequential_request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    sequential_request_source = with_core_shift(sequential_request_source, shift);
    const auto shifted_sequential = [&] {
        auto opts = sequential_request;
        opts.source = sequential_request_source;
        opts.nroots = sequential_request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    INFO(sequential.message);
    INFO(shifted_sequential.message);
    REQUIRE(api::succeeded(sequential.status));
    REQUIRE(api::succeeded(shifted_sequential.status));
    require_shift_invariant(sequential, shifted_sequential, shift, tolerance);

    auto [state_avg, state_avg_source, state_avg_nroots] =
        public_request(api::MultiRootMethod::state_avg, 3U);
    const std::vector<double> weights{1.0, 2.0, 3.0};
    state_avg.discarded_weight_cutoff = 1.0e-12;
    state_avg.davidson_tol = tolerance;
    const auto averaged = [&] {
        auto opts = state_avg;
        opts.source = state_avg_source;
        opts.nroots = state_avg_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = weights;
        return vibemaquis::run(opts);
    }();
    state_avg_source = with_core_shift(state_avg_source, shift);
    const auto shifted_averaged = [&] {
        auto opts = state_avg;
        opts.source = state_avg_source;
        opts.nroots = state_avg_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = weights;
        return vibemaquis::run(opts);
    }();
    INFO(averaged.message);
    INFO(shifted_averaged.message);
    REQUIRE(api::succeeded(averaged.status));
    REQUIRE(api::succeeded(shifted_averaged.status));
    require_shift_invariant(averaged, shifted_averaged, shift, tolerance);
}

TEST_CASE("one-root state-average late failure accounts for its retained state",
          "[vibemaquis][multi-root][state_avg][resource][failure]") {
    auto [request, request_source, request_nroots] =
        public_request(api::MultiRootMethod::state_avg, 1U);
    request.progress_callback = [](const auto& event) {
        if (api::progress_stage(event) == api::ProgressStage::dmrg_end)
            throw std::runtime_error("late one-root callback fault");
    };

    const auto failed = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.nroots = request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::state_avg;
        opts.weights = {};
        return vibemaquis::run(opts);
    }();
    REQUIRE(failed.status == api::Status::runtime_failed);
    for (const auto& root : failed.roots)
        REQUIRE_FALSE(root.wf.has_value());
}

TEST_CASE("public root zero exactly preserves scalar state telemetry and callbacks",
          "[vibemaquis][multi-root][facade][root-zero][parity]") {
    for (const auto method : {api::MultiRootMethod::sequential}) {
        auto [scalar_request, scalar_request_source] = public_four_root_request();

        std::vector<std::string> scalar_callbacks;
        scalar_request.progress_callback = [&](const auto& event) {
            scalar_callbacks.emplace_back(vibemaquis::progress_event_to_json(event));
        };
        const auto scalar = [&] {
            auto opts = scalar_request;
            opts.source = scalar_request_source;
            return vibemaquis::run(opts);
        }();
        INFO(scalar.message);
        REQUIRE(vibemaquis::succeeded(scalar.status));

        std::optional<api::RootResult> one_root;
        for (const auto nroots : {1U, 3U}) {
            auto [request, request_source, request_nroots] = public_request(method, nroots);
            request = scalar_request;
            request_source = scalar_request_source;
            std::vector<std::string> multi_root_callbacks;
            request.progress_callback = [&](const auto& event) {
                multi_root_callbacks.emplace_back(vibemaquis::progress_event_to_json(event));
            };
            const auto multi_root = [&] {
                auto opts = request;
                opts.source = request_source;
                opts.nroots = request_nroots;
                opts.excited_method = vibemaquis::MultiRootMethod::sequential;
                return vibemaquis::run(opts);
            }();
            INFO(multi_root.message);
            INFO(static_cast<unsigned>(method));
            INFO(nroots);
            require_scalar_public_root_zero_parity(scalar, scalar_callbacks, multi_root,
                                                   multi_root_callbacks);
            if (nroots == 1U)
                one_root = multi_root.roots.front();
            else {
                REQUIRE(one_root.has_value());
                require_public_root_zero_equal(*one_root, multi_root.roots.front());
            }
        }
    }
}

TEST_CASE("large one-root requests reach scalar execution without forecasting",
          "[vibemaquis][multi-root][facade][root-zero][resource]") {
    for (const auto method : {api::MultiRootMethod::sequential}) {
        api::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
        const api::FcidumpSource source = vibemaquis::FcidumpPath{
            VM_TEST_SOURCE_DIR "/tests/data/h16-sto3g-lowdin-1.8bohr.fcidump"};
        request.max_bond_dims = {512U};

        request.max_sweeps = 2U;
        request.progress_callback = [](const auto& event) {
            if (api::progress_stage(event) == api::ProgressStage::preflight_complete)
                throw std::runtime_error("root execution reached");
        };
        const auto result = [&] {
            auto opts = request;
            opts.source = source;
            opts.nroots = 1U;
            opts.excited_method = vibemaquis::MultiRootMethod::sequential;
            return vibemaquis::run(opts);
        }();
        INFO(static_cast<unsigned>(method));
        REQUIRE(result.status == api::Status::runtime_failed);
        REQUIRE(result.message == "root execution reached");
        REQUIRE(result.roots.size() == 1U);
        REQUIRE(result.roots.front().updates.empty());
    }
}

TEST_CASE("public facade keeps later failures atomic with ordered diagnostics",
          "[vibemaquis][multi-root][facade][failure]") {
    auto [request, request_source, request_nroots] =
        public_request(api::MultiRootMethod::sequential, 3U);
    bool root_zero_accepted = false;
    request.progress_callback = [&](const auto& event) {
        if (const auto* accepted = std::get_if<api::RootAcceptedProgress>(&event);
            accepted != nullptr && accepted->root_index == 0U)
            root_zero_accepted = true;
        if (const auto* matvec = std::get_if<api::UpdateCompleteProgress>(&event);
            matvec != nullptr && root_zero_accepted)
            throw std::runtime_error("public projected callback fault");
    };
    const auto failed = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.nroots = request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(root_zero_accepted);
    REQUIRE(failed.roots.size() == 2U);
    REQUIRE(failed.roots[0].root_index == 0U);
    REQUIRE(vibemaquis::succeeded(failed.roots[0].status));
    REQUIRE(failed.roots[1].root_index == 1U);
    REQUIRE(failed.roots[1].status == api::Status::runtime_failed);
    REQUIRE(
        std::string_view(failed.roots[1].message).starts_with("public projected callback fault"));
    REQUIRE(failed.status == failed.roots[1].status);
    REQUIRE(failed.message == failed.roots[1].message);
    for (const auto& root : failed.roots)
        REQUIRE_FALSE(root.wf.has_value());

    request.progress_callback = {};
    const auto reused = [&] {
        auto opts = request;
        opts.source = request_source;
        opts.nroots = request_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(api::succeeded(reused.status));
    REQUIRE(reused.roots.size() == 3U);
    require_public_root_zero_equal(failed.roots[0], reused.roots[0]);
    for (const auto& root : reused.roots)
        REQUIRE(root.wf.has_value());

    const auto [scalar_request, scalar_source] = public_four_root_request();
    const auto scalar = [&] {
        auto opts = scalar_request;
        opts.source = scalar_source;
        return vibemaquis::run(opts);
    }();
    REQUIRE(vibemaquis::succeeded(scalar.status));
    const auto [root_zero_request, root_zero_source, root_zero_nroots] =
        public_request(api::MultiRootMethod::sequential, 1U);
    const auto root_zero = [&] {
        auto opts = root_zero_request;
        opts.source = root_zero_source;
        opts.nroots = root_zero_nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    REQUIRE(root_zero.roots.front().updates.front().independent_residual_napplies == 1U);
    REQUIRE(root_zero.roots.front().updates.front().nsolves == 1U);
    REQUIRE(scalar.roots.front().updates.front().nsolves > 0U);
}

TEST_CASE("public multi-root methods publish R1 through R4 with truthful telemetry",
          "[vibemaquis][multi-root][facade][science][telemetry]") {
    for (const auto method : {api::MultiRootMethod::sequential}) {
        const auto [scalar_request, scalar_source] = public_four_root_request();
        const auto scalar = [&] {
            auto opts = scalar_request;
            opts.source = scalar_source;
            return vibemaquis::run(opts);
        }();
        REQUIRE(vibemaquis::succeeded(scalar.status));
        for (const auto nroots : {1U, 3U, 4U}) {
            auto [request, request_source, request_nroots] = public_request(method, nroots);
            const auto result = [&] {
                auto opts = request;
                opts.source = request_source;
                opts.nroots = request_nroots;
                opts.excited_method = vibemaquis::MultiRootMethod::sequential;
                return vibemaquis::run(opts);
            }();
            INFO(result.message);
            INFO(static_cast<unsigned>(method));
            INFO(nroots);
            REQUIRE(result.status == api::Status::converged);
            REQUIRE(vibemaquis::succeeded(result.status));
            REQUIRE(result.excited_method == api::MultiRootMethod::sequential);
            REQUIRE(result.roots.size() == nroots);

            REQUIRE(result.roots.front().energy == scalar.roots.front().energy);
            const auto& ground = result.roots.front();
            REQUIRE(ground.objective_kind == api::RootObjective::physical);
            REQUIRE(ground.absolute_normalized_overlaps.empty());
            for (const auto& update : ground.updates)
                REQUIRE(update.independent_residual_napplies == 1U);
            for (std::size_t root = 0U; root < nroots; ++root) {
                const auto& diagnostic = result.roots[root];
                std::size_t physical = 0U;
                std::size_t residual = 0U;
                std::size_t niterations = 0U;
                double maximum_residual = 0.0;
                for (const auto& update : diagnostic.updates) {
                    physical += update.physical_h_napplies;
                    residual += update.independent_residual_napplies;
                    REQUIRE(update.local_niterations.has_value());
                    niterations += *update.local_niterations;
                    maximum_residual = std::max(maximum_residual, update.independent_residual_norm);
                }
                REQUIRE(diagnostic.physical_h_napplies == physical);
                REQUIRE(diagnostic.independent_residual_napplies == residual);
                REQUIRE(diagnostic.local_niterations.has_value());
                REQUIRE(*diagnostic.local_niterations == niterations);
                REQUIRE(diagnostic.maximum_independent_residual_norm == maximum_residual);
                REQUIRE(diagnostic.absolute_normalized_overlaps.size() == root);
                for (const auto& update : diagnostic.updates) {
                    REQUIRE(update.local_niterations.has_value());
                    REQUIRE(update.nsolves.has_value() == (root == 0U));
                }
                for (const auto& sweep : diagnostic.sweeps) {
                    REQUIRE(sweep.maximum_discarded_weight.has_value());
                    REQUIRE(sweep.nupdates.has_value() == (root == 0U));
                }
                if (root != 0U) {
                    REQUIRE(diagnostic.objective_kind == api::RootObjective::constrained);
                    for (const auto& update : diagnostic.updates) {
                        REQUIRE(update.nconstraints == root);
                        REQUIRE(update.numerical_constraint_rank.has_value());
                        REQUIRE(update.maximum_constraint_leakage.has_value());
                    }
                }
            }
        }
    }
}

TEST_CASE("every public retained root composes lazily with state-specific measurements",
          "[vibemaquis][multi-root][facade][measurement]") {
    const auto [request, source, nroots] = public_request(api::MultiRootMethod::sequential, 4U);
    auto result = [&] {
        auto opts = request;
        opts.source = source;
        opts.nroots = nroots;
        opts.excited_method = vibemaquis::MultiRootMethod::sequential;
        return vibemaquis::run(opts);
    }();
    INFO(result.message);
    REQUIRE(vibemaquis::succeeded(result.status));
    std::vector<api::WF> roots;
    for (const auto& root : result.roots) {
        REQUIRE(root.wf.has_value());
        roots.push_back(*root.wf);
    }
    result = {};

    for (const auto& root : roots) {
        const auto rdms = api::rdm12(root);
        REQUIRE(rdms.rdm1.valid());
        REQUIRE(rdms.rdm2.valid());
        REQUIRE(api::orb_q_info(root).valid());
    }

    const auto first_snapshot = api::detail::WFAccess::snapshot(roots[0U]);
    REQUIRE(first_snapshot);
    {
        api::dmrg_detail::MeasurementLease first_lease(first_snapshot.measurement_mutex());
        REQUIRE(first_lease.acquired());
        const std::string busy =
            "wavefunction is already being measured or measurement was reentered from a callback";
        auto same_root = std::async(std::launch::async, [&] { return api::rdm1(roots[0U]); });
        auto same_root_information =
            std::async(std::launch::async, [&] { return api::orb_q_info(roots[0U]); });
        auto different_root = std::async(std::launch::async, [&] { return api::rdm1(roots[1U]); });
        REQUIRE_THROWS_MATCHES(same_root.get(), std::runtime_error,
                               Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(busy)));
        REQUIRE_THROWS_MATCHES(same_root_information.get(), std::runtime_error,
                               Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(busy)));
        REQUIRE(different_root.get().valid());
    }
    REQUIRE(api::rdm1(roots[0U]).valid());
    REQUIRE(api::orb_q_info(roots[0U]).valid());

    auto owned_rdms = api::rdm12(roots.back());
    auto owned_information = api::orb_q_info(roots.back());
    roots.clear();
    REQUIRE_FALSE(owned_rdms.rdm1.values().empty());
    REQUIRE_FALSE(owned_rdms.rdm2.values().empty());
    REQUIRE_FALSE(owned_information.s1().values().empty());
}

TEST_CASE("multi-root producers fold every update into each public sweep residual",
          "[vibemaquis][multi-root][ownership][telemetry]") {
    const auto& roots = solved_fixture().roots;
    REQUIRE(roots.size() > 1U);
    for (const auto& root : roots) {
        REQUIRE_FALSE(root.updates.empty());
        REQUIRE_FALSE(root.sweeps.empty());
        for (const auto& sweep : root.sweeps) {
            bool found = false;
            double independent_maximum = 0.0;
            for (const auto& update : root.updates) {
                if (update.sweep_index != sweep.sweep_index)
                    continue;
                independent_maximum =
                    found ? std::max(independent_maximum, update.independent_residual_norm)
                          : update.independent_residual_norm;
                found = true;
            }
            REQUIRE(found);
            REQUIRE(sweep.maximum_independent_residual_norm == independent_maximum);
        }
    }
}

TEST_CASE("multi-root publication is reusable after late candidate validation failure",
          "[vibemaquis][multi-root][ownership][transaction]") {
    auto roots = solved_fixture().roots;
    roots[1U].root_index = 0U;
    api::DMRGResult output;
    output.roots = std::move(roots);
    output.excited_method = api::MultiRootMethod::sequential;
    REQUIRE_THROWS(api::detail::RootPublication::publish(output, cloned_captures(), 1.0e-9));
    for (auto& root : output.roots)
        root.wf.reset();
    require_atomic_failure(output, publication_nroots, false);

    output.roots = solved_fixture().roots;
    api::detail::RootPublication::publish(output, cloned_captures(), 1.0e-9);
    REQUIRE(api::succeeded(output.status));
    REQUIRE(output.roots.size() == publication_nroots);
    for (const auto& root : output.roots)
        REQUIRE(root.wf.has_value());
}

TEST_CASE("multi-root publication rejects an invalid objective",
          "[vibemaquis][multi-root][ownership][validation]") {
    auto roots = solved_fixture().roots;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- malformed result.
    roots[1U].objective_kind = static_cast<api::RootObjective>(255U);
    const auto result = publish(cloned_captures(), std::move(roots));
    require_atomic_failure(result, publication_nroots, false);
    REQUIRE(result.message.starts_with("unsupported multi-root objective in publication"));
}

TEST_CASE("multi-root publication keeps a root stopped at max_sweeps",
          "[vibemaquis][multi-root][ownership]") {
    auto roots = solved_fixture().roots;
    roots[1U].status = api::Status::max_sweeps;
    const auto result = publish(cloned_captures(), std::move(roots));
    REQUIRE(result.status == api::Status::max_sweeps);
    for (const auto& root : result.roots)
        REQUIRE(root.wf.has_value());
}

TEST_CASE("multi-root publication rejects malformed ownership and consistency",
          "[vibemaquis][multi-root][ownership][validation]") {
    const auto reject = [](std::vector<api::dmrg_detail::StateCapture> captures,
                           std::vector<api::RootResult> roots,
                           std::size_t retained = publication_nroots) {
        auto result = publish(std::move(captures), std::move(roots));
        require_atomic_failure(result, retained, false);
    };
    const auto reject_diagnostic = [](std::vector<api::RootResult> roots, std::string_view message,
                                      double tolerance = 1.0e-9) {
        auto result = publish(cloned_captures(), std::move(roots), tolerance);
        require_atomic_failure(result, publication_nroots, false);
        REQUIRE(result.message.starts_with(message));
    };

    reject({}, {}, 0U);
    {
        auto captures = cloned_captures();
        captures.pop_back();
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        captures[1U].state = std::monostate{};
        reject(std::move(captures), solved_fixture().roots);
    }

    {
        auto captures = cloned_captures();
        captures[1U].metadata.internal_to_original = {1U, 0U};
        captures[1U].metadata.original_to_internal = {1U, 0U};
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        captures[0U].metadata.internal_to_original = {0U, 0U};
        captures[0U].metadata.original_to_internal = {0U, 1U};
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).target.spin_twice += 2;
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        captures[1U].metadata.internal_irreps[0U] = api::PG{7U};
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        auto& state = std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state);
        const auto& original = state.sites.front();
        state.sites.front() = api::MpsTensor(api::LocalAlgebra(api::PG{7U}).physical_index(),
                                             original.left_index(), original.right_index());
        auto result = publish(std::move(captures), solved_fixture().roots);
        require_atomic_failure(result, publication_nroots, false);
        REQUIRE(std::string_view(result.message)
                    .starts_with("multi-root retained local basis is invalid"));
    }
    for (const double norm : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        auto captures = cloned_captures();
        captures[1U].metadata.norm_squared = norm;
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).sites.clear();
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        auto& sites = std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).sites;
        sites[0U] = api::MpsTensor{};
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        auto& sites = std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).sites;
        sites[1U] = sites[0U].clone();
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        auto& sites = std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).sites;
        auto blocks = sites[0U].data().blocks();
        REQUIRE(sites[0U].right_index().sectors().size() > 1U);
        blocks.front().target = sites[0U].right_index().sectors()[1U].charge;
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        auto& sites = std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).sites;
        auto blocks = sites[0U].data().blocks();
        REQUIRE(blocks.size() > 1U);
        const auto duplicate_charge = blocks.front().source;
        const auto duplicate_rows = blocks.front().values.rows();
        const auto duplicate_columns = blocks.front().values.cols();
        blocks[1U].source = duplicate_charge;
        blocks[1U].target = duplicate_charge;
        blocks[1U].values = api::DenseMatrix<double>(duplicate_rows, duplicate_columns);
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto captures = cloned_captures();
        auto& sites = std::get<api::dmrg_detail::Su2RetainedState>(captures[1U].state).sites;
        sites[0U].data().blocks().front().values = api::DenseMatrix<double>(7U, 7U);
        reject(std::move(captures), solved_fixture().roots);
    }
    {
        auto roots = solved_fixture().roots;
        roots[1U].root_index = 0U;
        reject_diagnostic(std::move(roots), "multi-root root diagnostic is inconsistent");
    }
    {
        auto roots = solved_fixture().roots;
        roots[1U].status = api::Status::runtime_failed;
        reject_diagnostic(std::move(roots), "multi-root root diagnostic is inconsistent");
    }
    {
        auto roots = solved_fixture().roots;
        roots[1U].energy.reset();
        reject_diagnostic(std::move(roots), "published multi-root root has no physical energy");
    }
    {
        auto roots = solved_fixture().roots;
        roots[1U].energy = std::numeric_limits<double>::quiet_NaN();
        reject_diagnostic(std::move(roots), "multi-root physical energy is nonfinite");
    }
    {
        auto roots = solved_fixture().roots;
        roots[1U].energy = *roots[0U].energy - 1.0e-5;
        reject_diagnostic(std::move(roots), "multi-root physical energies are nonmonotone");
    }
    {
        auto roots = solved_fixture().roots;
        roots[1U].norm.reset();
        reject_diagnostic(std::move(roots), "multi-root diagnostic norm is invalid");
    }
}

TEST_CASE("root publication host validation rejects unsupported contracts transactionally",
          "[vibemaquis][multi-root][ownership][validation][host-only]") {
    constexpr auto sequential = api::MultiRootMethod::sequential;
    constexpr auto state_avg = api::MultiRootMethod::state_avg;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) -- invalid ABI value.
    constexpr auto invalid_engine = static_cast<api::MultiRootMethod>(255U);
    const std::vector<double> energies{-2.0, -1.0};

    const auto reject_publish =
        [&](api::MultiRootMethod method, std::vector<api::dmrg_detail::StateCapture> captures,
            std::vector<double> physical_energies, std::vector<double> weights = {},
            double publication_tolerance = 1.0e-9) {
            const auto retained_roots = physical_energies.size();
            api::DMRGResult output;
            output.excited_method = method;
            output.weights = std::move(weights);
            output.roots = synthetic_diagnostics(std::move(physical_energies));
            REQUIRE_THROWS(api::detail::RootPublication::publish(output, std::move(captures),
                                                                 publication_tolerance));
            for (auto& root : output.roots)
                root.wf.reset();
            require_synthetic_atomic_failure(output, retained_roots);
        };

    SECTION("engine and cardinality") {
        reject_publish(invalid_engine, synthetic_captures(2U), energies);
        reject_publish(sequential, synthetic_captures(1U), energies);
        reject_publish(sequential, {}, {});
    }

    SECTION("optimizer weight size") {
        reject_publish(state_avg, synthetic_captures(2U), energies, {1.0});
        reject_publish(sequential, synthetic_captures(2U), energies, {0.5, 0.5});
    }

    SECTION("optimizer weight values and sum") {
        for (const auto& weights :
             {std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 0.5},
              std::vector<double>{std::numeric_limits<double>::infinity(), 0.5},
              std::vector<double>{0.0, 1.0}, std::vector<double>{-0.5, 1.5},
              std::vector<double>{0.25, 0.25}}) {
            reject_publish(state_avg, synthetic_captures(2U), energies, weights);
        }
        reject_publish(state_avg, synthetic_captures(2U), energies,
                       {std::numeric_limits<double>::max(), std::numeric_limits<double>::max()});
    }

    SECTION("physical energies") {
        for (const double nonfinite :
             {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            reject_publish(sequential, synthetic_captures(2U), {-2.0, nonfinite});
        }
        reject_publish(sequential, synthetic_captures(2U), {-1.0, -2.0});
    }

    SECTION("publication tolerance") {
        for (const double invalid_tolerance : {-1.0, std::numeric_limits<double>::quiet_NaN()}) {
            reject_publish(sequential, synthetic_captures(2U), energies, {}, invalid_tolerance);
        }
    }

    SECTION("metadata cardinality") {
        auto internal_to_original = synthetic_captures(1U);
        internal_to_original.front().metadata.internal_to_original.clear();
        reject_publish(sequential, std::move(internal_to_original), {-2.0});

        auto original_to_internal = synthetic_captures(1U);
        original_to_internal.front().metadata.original_to_internal.clear();
        reject_publish(sequential, std::move(original_to_internal), {-2.0});

        auto internal_irreps = synthetic_captures(1U);
        internal_irreps.front().metadata.internal_irreps.clear();
        reject_publish(sequential, std::move(internal_irreps), {-2.0});
    }

    SECTION("retained tensor layout") {
        auto default_tensor = synthetic_captures(1U);
        auto& state = std::get<api::dmrg_detail::Su2RetainedState>(default_tensor.front().state);
        state.sites.front() = api::MpsTensor{};
        reject_publish(sequential, std::move(default_tensor), {-2.0});

        auto empty_blocks = synthetic_captures(1U);
        auto& empty_state =
            std::get<api::dmrg_detail::Su2RetainedState>(empty_blocks.front().state);
        empty_state.sites.front().data() = api::ReducedBlockMatrix{};
        reject_publish(sequential, std::move(empty_blocks), {-2.0});

        std::vector<api::dmrg_detail::StateCapture> broken_bond;
        broken_bond.push_back(synthetic_broken_bond_capture());
        reject_publish(sequential, std::move(broken_bond), {-2.0});
    }

    SECTION("owners layouts and target sectors") {
        auto captures = synthetic_captures(1U);
        auto other_captures = synthetic_captures(1U, api::PG{1U});
        captures.push_back(std::move(other_captures.front()));
        reject_publish(sequential, std::move(captures), energies);

        const api::ReducedCharge pair{0, 2, {}};
        std::vector<api::dmrg_detail::StateCapture> different_sector_captures;
        different_sector_captures.push_back(synthetic_capture());
        different_sector_captures.push_back(synthetic_capture(api::PG{}, pair));
        reject_publish(sequential, std::move(different_sector_captures), energies);
    }
}

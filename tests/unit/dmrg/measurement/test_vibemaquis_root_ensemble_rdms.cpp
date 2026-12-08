#include "catch2/catch_message.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"

#include "dmrg/api/application.hpp"
#include "vibemaquis/progress.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {
namespace api = vibemaquis;

std::pair<api::DMRGOpts, api::FcidumpSource> ensemble_request() {
    api::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    api::FcidumpSource source =
        vibemaquis::FcidumpText{"&FCI NORB=3, NELEC=2, MS2=0, ORBSYM=1,1,1, ISYM=1 &END\n"
                                " -1.0 1 1 0 0\n"
                                " -1.0 2 2 0 0\n"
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

const api::DMRGResult& solved() {
    static const auto result = [] {
        const auto [request, source] = ensemble_request();
        return [&] {
            auto opts = request;
            opts.source = source;
            opts.nroots = 5U;
            opts.excited_method = vibemaquis::MultiRootMethod::sequential;
            return vibemaquis::run(opts);
        }();
    }();
    return result;
}

api::DMRGResult prefix(std::size_t nroots) {
    auto result = solved();
    if (!vibemaquis::succeeded(result.status) || result.roots.size() < nroots)
        throw std::runtime_error("five-root ensemble fixture did not converge");
    result.roots.resize(nroots);
    return result;
}

api::DMRGResult phase_flipped(const api::DMRGResult& source) {
    auto result = source;
    for (auto& root : result.roots) {
        const auto snapshot = api::detail::WFAccess::snapshot(*root.wf);
        if (!snapshot ||
            !std::holds_alternative<api::dmrg_detail::Su2RetainedState>(snapshot.state()))
            throw std::runtime_error("phase fixture root is invalid");
        api::dmrg_detail::StateCapture capture;
        capture.metadata = snapshot.metadata();
        const auto& original = std::get<api::dmrg_detail::Su2RetainedState>(snapshot.state());
        api::dmrg_detail::Su2RetainedState clone;
        clone.irreps = original.irreps;
        clone.target = original.target;
        clone.sites.reserve(original.sites.size());
        for (const auto& site : original.sites)
            clone.sites.push_back(site.clone());
        clone.sites.front().scale(-1.0);
        capture.state = std::move(clone);
        root.wf = api::detail::WFAccess::make(std::move(capture));
    }
    return result;
}

void require_close(std::span<const double> actual, std::span<const double> expected,
                   double tolerance = 2.0e-12) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t element = 0U; element < actual.size(); ++element) {
        INFO(element);
        REQUIRE(std::abs(actual[element] - expected[element]) <= tolerance);
    }
}

std::vector<double> direct_sum(const api::DMRGResult& states, std::span<const double> weights,
                               bool rank_two) {
    std::vector<double> result;
    for (std::size_t root = 0U; root < states.roots.size(); ++root) {
        const auto& wf = *states.roots[root].wf;
        const auto measured = rank_two ? api::rdm2(wf) : api::rdm1(wf);
        const auto values = measured.values();
        if (result.empty())
            result.assign(values.size(), 0.0);
        for (std::size_t i = 0U; i < values.size(); ++i)
            result[i] = std::fma(weights[root], values[i], result[i]);
    }
    return result;
}

// Every root-ensemble front door rejects the request with `message`.
void require_rejected(const api::DMRGResult& result, std::span<const double> weights,
                      std::string_view message) {
    const auto matcher = Catch::Matchers::MessageMatches(
        Catch::Matchers::ContainsSubstring(std::string(message), Catch::CaseSensitive::Yes));
    // Bad weights are invalid arguments, a bad result a runtime error.
    REQUIRE_THROWS_MATCHES(api::rdm1(result, weights), std::exception, matcher);
    REQUIRE_THROWS_MATCHES(api::rdm2(result, weights), std::exception, matcher);
    REQUIRE_THROWS_MATCHES(api::rdm12(result, weights), std::exception, matcher);
}

} // namespace

TEST_CASE("root ensemble RDM matches independently weighted roots and rank semantics",
          "[vibemaquis][multi-root][ensemble-rdm][science]") {
    const auto states = prefix(3U);
    const std::array<double, 3U> raw{2.0, 3.0, 5.0};
    const std::array<double, 3U> normalized{0.2, 0.3, 0.5};
    const auto one = api::rdm1(states, raw);
    const auto two = api::rdm2(states, raw);
    const auto both = api::rdm12(states, raw);
    require_close(one.values(), direct_sum(states, normalized, false));
    require_close(two.values(), direct_sum(states, normalized, true));
    require_close(both.rdm1.values(), one.values());
    require_close(both.rdm2.values(), two.values());

    const auto equal = api::rdm12(states);
    const std::array<double, 3U> thirds{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    require_close(equal.rdm1.values(), direct_sum(states, thirds, false));
    require_close(equal.rdm2.values(), direct_sum(states, thirds, true));
    const auto serial = api::rdm12(states, raw, {.cpu_threads = 1U});
    for (const std::size_t threads : {0U, 1U, 2U, 4U}) {
        const auto threaded = api::rdm12(states, raw, {.cpu_threads = threads});
        require_close(threaded.rdm1.values(), serial.rdm1.values());
        require_close(threaded.rdm2.values(), serial.rdm2.values());
    }
}

TEST_CASE("root ensemble RDM rejects malformed requests before measuring roots",
          "[vibemaquis][multi-root][ensemble-rdm][validation]") {
    const auto states = prefix(3U);
    const std::array<double, 1U> wrong_count{1.0};
    const std::array<double, 3U> negative{1.0, -1.0, 1.0};
    const std::array<double, 3U> nan{1.0, std::numeric_limits<double>::quiet_NaN(), 1.0};
    const std::array<double, 3U> infinity{1.0, std::numeric_limits<double>::infinity(), 1.0};
    const std::array<double, 3U> zero{0.0, 0.0, 0.0};
    require_rejected(states, wrong_count, "weight count does not match");
    require_rejected(states, negative, "weights must be finite and nonnegative");
    require_rejected(states, nan, "weights must be finite and nonnegative");
    require_rejected(states, infinity, "weights must be finite and nonnegative");
    require_rejected(states, zero, "weights must have positive support");
}

TEST_CASE("DMRGResult ensemble RDM host validation is transactional",
          "[vibemaquis][multi-root][ensemble-rdm][host-validation]") {
    SECTION("unsuccessful and successful empty results") {
        const api::DMRGResult unsuccessful;
        require_rejected(unsuccessful, {}, "requires published roots");

        api::DMRGResult empty;
        empty.status = api::Status::converged;
        require_rejected(empty, {}, "requires published roots");
    }

    SECTION("incomplete root publication") {
        auto incomplete = solved();
        incomplete.roots[1U].wf.reset();
        require_rejected(incomplete, {}, "does not own every valid ordered root WF");
    }

    SECTION("invalid single-root weights") {
        auto singleton = solved();
        singleton.roots.resize(1U);
        const std::array<double, 1U> zero{0.0};
        const std::array<double, 2U> wrong_count{1.0, 1.0};
        require_rejected(singleton, zero, "single-root ensemble RDM weight is invalid");
        require_rejected(singleton, wrong_count, "single-root ensemble RDM weight is invalid");
    }

    SECTION("valid single-root requests match direct measurement") {
        auto singleton = solved();
        singleton.roots.resize(1U);
        const std::array<double, 1U> weight{2.0};
        const auto direct = api::rdm12(*singleton.roots.front().wf);
        const auto facade = api::rdm12(singleton, weight);
        require_close(facade.rdm1.values(), direct.rdm1.values());
        require_close(facade.rdm2.values(), direct.rdm2.values());
    }

    SECTION("invalid ordering and duplicate owners") {
        auto nonfinite = solved();
        nonfinite.roots[1U].energy = std::numeric_limits<double>::quiet_NaN();
        require_rejected(nonfinite, {}, "does not own every valid ordered root WF");

        auto nonmonotone = solved();
        nonmonotone.roots[1U].energy = *nonmonotone.roots[0U].energy - 1.0;
        require_rejected(nonmonotone, {}, "does not own every valid ordered root WF");

        auto misindexed = solved();
        misindexed.roots[1U].root_index = 0U;
        require_rejected(misindexed, {}, "does not own every valid ordered root WF");

        auto duplicate = prefix(3U);
        duplicate.roots[1U].wf = duplicate.roots[0U].wf;
        const std::array<double, 3U> supported{0.5, 0.0, 0.5};
        require_rejected(duplicate, supported, "root owners are not unique");
    }

    SECTION("invalid optimizer weights") {
        auto malformed = prefix(3U);
        malformed.excited_method = api::MultiRootMethod::state_avg;
        malformed.weights = {0.5, 0.5, 0.0};
        require_rejected(malformed, {}, "state-average optimizer weights are invalid");
    }
}

TEST_CASE("root ensemble group lease is support-only, rollback-safe, and reusable",
          "[vibemaquis][multi-root][ensemble-rdm][concurrency]") {
    const auto states = prefix(3U);
    const auto first = api::detail::WFAccess::snapshot(*states.roots[0U].wf);
    const auto second = api::detail::WFAccess::snapshot(*states.roots[1U].wf);
    REQUIRE(first);
    REQUIRE(second);
    auto* first_mutex = &first.measurement_mutex();
    auto* second_mutex = &second.measurement_mutex();

    {
        api::dmrg_detail::MeasurementLease held(*first_mutex);
        REQUIRE(held.acquired());
        require_rejected(states, {}, "one or more wavefunctions are already being measured");
    }
    {
        api::dmrg_detail::MeasurementLease held(*second_mutex);
        REQUIRE(held.acquired());
        const std::array<double, 3U> support{0.5, 0.0, 0.5};
        REQUIRE(api::rdm12(states, support).rdm1.valid());
    }

    REQUIRE(first_mutex->try_lock());
    std::array<std::mutex*, 2U> reversed{second_mutex, first_mutex};
    {
        api::dmrg_detail::MeasurementGroupLease failed(reversed);
        REQUIRE_FALSE(failed.acquired());
    }
    REQUIRE(second_mutex->try_lock());
    second_mutex->unlock();
    first_mutex->unlock();
    {
        api::dmrg_detail::MeasurementGroupLease acquired(reversed);
        REQUIRE(acquired.acquired());
    }
    REQUIRE(api::rdm12(states).rdm1.valid());
}

TEST_CASE("root ensemble RDM is invariant to independent real root phases",
          "[vibemaquis][multi-root][ensemble-rdm][science][phase]") {
    const auto states = prefix(3U);
    const auto flipped = phase_flipped(states);
    const std::array<double, 3U> weights{0.2, 0.3, 0.5};
    const auto reference = api::rdm12(states, weights);
    const auto measured = api::rdm12(flipped, weights);
    require_close(measured.rdm1.values(), reference.rdm1.values());
    require_close(measured.rdm2.values(), reference.rdm2.values());
}

#include "catch2/matchers/catch_matchers_string.hpp"
#include "dmrg/backend/planning_backend.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "vibemaquis/dmrg.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace api = vibemaquis;

api::WF converged(const std::string& fixture, int spin_twice, std::vector<std::size_t> order = {}) {
    api::DMRGOpts opts{api::FcidumpPath{std::string(VM_TEST_SOURCE_DIR) + "/tests/data/" + fixture},
                       api::Su2Sector{spin_twice}};
    opts.max_bond_dims = {128U};
    opts.max_sweeps = 12U;
    opts.energy_tol = 1.0e-11;
    opts.execution.cpu_threads = 1U;
    opts.orbital_order = std::move(order);
    auto result = api::run(opts);
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    return *result.roots.front().wf;
}

// Every element of `rank` measured both ways; returns the largest deviation.
double compare_rank(const api::WF& wf, std::uint8_t rank) {
    const auto k = wf.norbitals();
    std::vector<api::measurement_detail::SweepElement> elements;
    std::vector<api::RDMIndex> probes;
    std::array<std::size_t, 8> axes{};
    const auto naxes = 2U * rank;
    std::size_t total = 1U;
    for (std::size_t i = 0; i < naxes; ++i)
        total *= k;
    for (std::size_t flat = 0; flat < total; ++flat) {
        auto q = flat;
        for (std::size_t i = naxes; i-- > 0U;) {
            axes[i] = q % k;
            q /= k;
        }
        api::measurement_detail::SweepElement e;
        e.rank = rank;
        e.axes = axes;
        e.slot = elements.size();
        elements.push_back(e);
        if (rank == 3U)
            probes.emplace_back(
                std::array<std::size_t, 6>{axes[0], axes[1], axes[2], axes[3], axes[4], axes[5]});
    }
    const auto swept = api::measurement_detail::measure_rdm_sweep(
        wf, {.elements = elements, .nslots = elements.size(), .engine = {.cpu_threads = 2U}});
    std::vector<double> reference;
    if (rank == 3U)
        reference = api::selected_rdms(wf, probes);
    else {
        const auto [one, two] = api::rdm12(wf);
        const auto values = rank == 1U ? one.values() : two.values();
        reference.assign(values.begin(), values.end());
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i)
        worst = std::max(worst, std::abs(swept.values[i] - reference[i]));
    return worst;
}

} // namespace

TEST_CASE("retained wavefunction overlaps preserve norms and root diagnostics",
          "[rdm_sweep][overlap]") {
    api::DMRGOpts opts{
        api::FcidumpPath{std::string(VM_TEST_SOURCE_DIR) + "/tests/data/frontend/tiny_c1.fcidump"},
        api::Su2Sector{0}};
    opts.max_bond_dims = {4U};
    opts.max_sweeps = 4U;
    opts.noise = {};
    opts.execution.cpu_threads = 1U;
    opts.nroots = 2U;
    opts.excited_method = api::MultiRootMethod::sequential;
    const auto result = api::run(opts);
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    const auto& a = *result.roots[0].wf;
    const auto& b = *result.roots[1].wf;
    REQUIRE(api::overlap(a, a) == Catch::Approx(1.0).margin(1.0e-12));
    const auto copied = a;
    REQUIRE(api::overlap(a, copied) == Catch::Approx(1.0).margin(1.0e-12));
    const auto cross = api::overlap(a, b, {.cpu_threads = 2U});
    REQUIRE(cross == Catch::Approx(api::overlap(b, a)).margin(1.0e-12));
    const auto& reported = result.roots[1].absolute_normalized_overlaps;
    REQUIRE(reported.size() == 1U);
    REQUIRE(std::abs(cross) == Catch::Approx(reported.front()).margin(1.0e-10));
    const auto compressed = api::compress(a, 1U);
    const auto truncated = api::overlap(a, compressed);
    REQUIRE(truncated > 0.0);
    REQUIRE(truncated < 1.0);
    REQUIRE(truncated == Catch::Approx(api::overlap(compressed, a)).margin(1.0e-12));
    REQUIRE(api::overlap(compressed, compressed) == Catch::Approx(1.0).margin(1.0e-12));

    opts.nroots = 1U;
    opts.orbital_order = {1U, 0U};
    const auto reordered = api::run(opts);
    REQUIRE(reordered.status == api::Status::converged);
    REQUIRE_THROWS_AS(api::overlap(a, *reordered.roots[0].wf), std::invalid_argument);
    REQUIRE_THROWS_AS(api::transition_rdm12(a, *reordered.roots[0].wf), std::invalid_argument);
    opts.orbital_order = {};
    opts.sector = api::Su2Sector{2};
    const auto triplet = api::run(opts);
    REQUIRE(triplet.status == api::Status::converged);
    REQUIRE_THROWS_AS(api::overlap(a, *triplet.roots[0].wf), std::invalid_argument);
    REQUIRE_THROWS_AS(api::transition_rdm12(a, *triplet.roots[0].wf), std::invalid_argument);
}

TEST_CASE("RDM sweep matches dense ranks one and two and selected rank three", "[rdm_sweep]") {
    const auto wf = converged("c2-ccpvdz-cas44.fcidump", 0);
    REQUIRE(compare_rank(wf, 1U) < 1.0e-10);
    REQUIRE(compare_rank(wf, 2U) < 1.0e-10);
    REQUIRE(compare_rank(wf, 3U) < 1.0e-10);
}

TEST_CASE("RDM sweep handles high spin and a permuted orbital order", "[rdm_sweep]") {
    const auto wf = converged("c2-ccpvdz-cas44.fcidump", 2, {2U, 0U, 3U, 1U});
    REQUIRE(compare_rank(wf, 2U) < 1.0e-10);
    REQUIRE(compare_rank(wf, 3U) < 1.0e-10);
}

TEST_CASE("packed 3-RDM and Fock-contracted 4-RDM match selected oracles", "[rdm_sweep]") {
    const auto wf = converged("c2-ccpvdz-cas44.fcidump", 0);
    const auto k = wf.norbitals();
    const std::vector<double> e{-0.7, -0.3, 0.2, 0.9};
    const auto measured = api::rdm3_fock(wf, e, {.cpu_threads = 2U});
    REQUIRE(measured.rdm3.norbitals() == k);
    std::vector<api::RDMIndex> probes;
    std::vector<std::array<std::size_t, 6>> elements;
    for (std::size_t t = 0; t < k; ++t)
        for (std::size_t u = 0; u < k; ++u)
            for (std::size_t v = 0; v < k; ++v)
                for (std::size_t x = 0; x < k; ++x)
                    for (std::size_t y = 0; y < k; ++y)
                        for (std::size_t z = 0; z < k; ++z) {
                            elements.push_back({t, u, v, x, y, z});
                            probes.emplace_back(std::array<std::size_t, 6>{t, u, v, x, y, z});
                            for (std::size_t w = 0; w < k; ++w)
                                probes.emplace_back(
                                    std::array<std::size_t, 8>{t, u, v, x, y, z, w, w});
                        }
    const auto reference = api::selected_rdms(wf, probes);
    double worst_g3 = 0.0, worst_f3 = 0.0;
    std::size_t i = 0;
    for (const auto& a : elements) {
        const double g3 = reference[i++];
        double f3 = 0.0;
        for (std::size_t w = 0; w < k; ++w)
            f3 += e[w] * reference[i++];
        worst_g3 =
            std::max(worst_g3, std::abs(measured.rdm3(a[0], a[1], a[2], a[3], a[4], a[5]) - g3));
        worst_f3 = std::max(
            worst_f3,
            std::abs(measured.fock_contracted_rdm4(a[0], a[1], a[2], a[3], a[4], a[5]) - f3));
    }
    REQUIRE(worst_g3 < 1.0e-10);
    REQUIRE(worst_f3 < 1.0e-9);
}

TEST_CASE("Fock-contracted 4-RDM with unit energies is (N-3) times the 3-RDM", "[rdm_sweep]") {
    const auto wf = converged("c2-ccpvdz-cas66.fcidump", 0);
    const auto k = wf.norbitals();
    const std::vector<double> ones(k, 1.0);
    const auto measured = api::rdm3_fock(wf, ones, {.cpu_threads = 4U});
    const auto g3 = measured.rdm3.values();
    const auto f3 = measured.fock_contracted_rdm4.values();
    double worst = 0.0, largest = 0.0;
    for (std::size_t i = 0; i < g3.size(); ++i) {
        worst = std::max(worst, std::abs(f3[i] - 3.0 * g3[i]));
        largest = std::max(largest, std::abs(g3[i]));
    }
    REQUIRE(largest > 0.1);
    REQUIRE(worst < 1.0e-9);
    // Partial trace: Σ_y G3[t,u,v,x,y,y] = (N-2) G2[t,u,v,x].
    const auto [one, two] = api::rdm12(wf);
    const auto g2 = two.values();
    double trace = 0.0;
    for (std::size_t t = 0; t < k; ++t)
        for (std::size_t u = 0; u < k; ++u)
            for (std::size_t v = 0; v < k; ++v)
                for (std::size_t x = 0; x < k; ++x) {
                    double sum = 0.0;
                    for (std::size_t y = 0; y < k; ++y)
                        sum += measured.rdm3(t, u, v, x, y, y);
                    trace =
                        std::max(trace, std::abs(sum - 4.0 * g2[((t * k + u) * k + v) * k + x]));
                }
    REQUIRE(trace < 1.0e-9);
}

namespace {
// The roots of one converged state-averaged solve.
std::vector<api::WF> state_averaged(const std::string& fixture, std::size_t nroots,
                                    int spin_twice = 0) {
    api::DMRGOpts opts{api::FcidumpPath{std::string(VM_TEST_SOURCE_DIR) + "/tests/data/" + fixture},
                       api::Su2Sector{spin_twice}};
    opts.max_bond_dims = {128U};
    opts.max_sweeps = 16U;
    opts.energy_tol = 1.0e-11;
    opts.execution.cpu_threads = 1U;
    opts.nroots = nroots;
    opts.excited_method = api::MultiRootMethod::state_avg;
    auto result = api::run(opts);
    INFO(result.message);
    REQUIRE(result.status == api::Status::converged);
    std::vector<api::WF> roots;
    for (auto& root : result.roots)
        roots.push_back(*root.wf);
    return roots;
}
} // namespace

TEST_CASE("public transition RDMs of state-averaged roots satisfy their identities",
          "[rdm_sweep][transition]") {
    const auto roots = state_averaged("c2-ccpvdz-cas66.fcidump", 3U);
    const std::size_t k = roots.front().norbitals();
    constexpr double n = 6.0;
    const auto [one_0, two_0] = api::rdm12(roots[0]);
    const auto [one_00, two_00] = api::transition_rdm12(roots[0], roots[0], {.cpu_threads = 2U});
    double diagonal = 0.0;
    for (std::size_t i = 0; i < one_0.values().size(); ++i)
        diagonal = std::max(diagonal, std::abs(one_0.values()[i] - one_00.values()[i]));
    for (std::size_t i = 0; i < two_0.values().size(); ++i)
        diagonal = std::max(diagonal, std::abs(two_0.values()[i] - two_00.values()[i]));
    REQUIRE(diagonal < 1.0e-10);

    for (std::size_t a = 0; a < roots.size(); ++a)
        for (std::size_t b = 0; b < roots.size(); ++b) {
            CAPTURE(a, b);
            const auto rdms = api::transition_rdm12(roots[a], roots[b], {.cpu_threads = 2U});
            const auto reversed12 = api::transition_rdm12(roots[b], roots[a], {.cpu_threads = 2U});
            const auto one = [&](std::size_t p, std::size_t q) {
                return rdms.rdm1.values()[p * k + q];
            };
            const auto one_t = [&](std::size_t p, std::size_t q) {
                return reversed12.rdm1.values()[p * k + q];
            };
            const auto two = [&](std::size_t p, std::size_t q, std::size_t r, std::size_t s2) {
                return rdms.rdm2.values()[((p * k + q) * k + r) * k + s2];
            };
            // Tr gamma = N <a|b>; sum_r Gamma2[p,s,r,r] = (N - 1) gamma[p,s]; transposition.
            double trace = 0.0, partial = 0.0, hermitian = 0.0, largest = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                trace += one(p, p);
                for (std::size_t s = 0; s < k; ++s) {
                    double sum = 0.0;
                    for (std::size_t r = 0; r < k; ++r)
                        sum += two(p, s, r, r);
                    partial = std::max(partial, std::abs(sum - (n - 1.0) * one(p, s)));
                    hermitian = std::max(hermitian, std::abs(one(p, s) - one_t(s, p)));
                    largest = std::max(largest, std::abs(one(p, s)));
                }
            }
            REQUIRE(trace == Catch::Approx(a == b ? n : 0.0).margin(1.0e-9));
            REQUIRE(partial < 1.0e-9);
            REQUIRE(hermitian < 1.0e-10);
            REQUIRE(largest > 1.0e-3);
            if (b <= a)
                continue;
            // Rank 3: sum_y G3[t,u,v,x,y,y] = (N - 2) Gamma2[t,u,v,x]; unit energies give
            // F3 = (N - 3) G3; the reversed transition transposes every pair.
            const std::vector<double> ones(k, 1.0);
            const auto measured =
                api::transition_rdm3_fock(roots[a], roots[b], ones, {.cpu_threads = 2U});
            const auto reversed = api::transition_rdm3(roots[b], roots[a], {.cpu_threads = 2U});
            double g3_trace = 0.0, f3_unit = 0.0, g3_hermitian = 0.0;
            for (std::size_t t = 0; t < k; ++t)
                for (std::size_t u = 0; u < k; ++u)
                    for (std::size_t v = 0; v < k; ++v)
                        for (std::size_t x = 0; x < k; ++x) {
                            double sum = 0.0;
                            for (std::size_t y = 0; y < k; ++y)
                                sum += measured.rdm3(t, u, v, x, y, y);
                            g3_trace =
                                std::max(g3_trace, std::abs(sum - (n - 2.0) * two(t, u, v, x)));
                            for (std::size_t y = 0; y < k; ++y)
                                for (std::size_t z = 0; z < k; ++z) {
                                    const double g = measured.rdm3(t, u, v, x, y, z);
                                    f3_unit = std::max(
                                        f3_unit,
                                        std::abs(measured.fock_contracted_rdm4(t, u, v, x, y, z) -
                                                 (n - 3.0) * g));
                                    g3_hermitian = std::max(
                                        g3_hermitian, std::abs(g - reversed(u, t, x, v, z, y)));
                                }
                        }
            REQUIRE(g3_trace < 1.0e-9);
            REQUIRE(f3_unit < 1.0e-9);
            REQUIRE(g3_hermitian < 1.0e-10);
        }

    const auto triplet = state_averaged("c2-ccpvdz-cas66.fcidump", 1U, 2);
    REQUIRE_THROWS_AS(api::transition_rdm12(roots[0], triplet[0]), std::invalid_argument);
}

namespace {
namespace md = api::measurement_detail;
// Every density CASPT2 needs (G1, G2, G3 and the Fock-contracted G4) of each pair, in one call.
std::vector<md::RDMValues> pt2_densities(std::span<const md::SweepPair> pairs,
                                         std::span<const double> energies,
                                         const vibemaquis::Execution& execution) {
    return md::rdm_densities(pairs, 3U, true, energies, execution);
}
// Largest difference between two lists of PT2 densities.
double pt2_difference(std::span<const md::RDMValues> a, std::span<const md::RDMValues> b) {
    REQUIRE(a.size() == b.size());
    double out = 0.0;
    const auto compare = [&](std::span<const double> x, std::span<const double> y) {
        REQUIRE(x.size() == y.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            // A NaN counts as infinitely far; std::max would drop it.
            out = std::max(out, std::isnan(x[i] - y[i]) ? HUGE_VAL : std::abs(x[i] - y[i]));
    };
    for (std::size_t p = 0; p < a.size(); ++p) {
        compare(a[p].rdm1, b[p].rdm1);
        compare(a[p].rdm2, b[p].rdm2);
        compare(a[p].rdm3->values(), b[p].rdm3->values());
        compare(a[p].fock_contracted_rdm4->values(), b[p].fock_contracted_rdm4->values());
    }
    return out;
}
} // namespace

TEST_CASE("one sweep call measures diagonal and transition pairs as separate calls do",
          "[rdm_sweep]") {
    const auto roots = state_averaged("c2-ccpvdz-cas66.fcidump", 2U);
    const std::vector<double> energies{-0.9, -0.4, -0.1, 0.3, 0.7, 1.1};
    const std::vector<md::SweepPair> diagonal{{&roots[0], &roots[0]}, {&roots[1], &roots[1]}};
    const std::vector<md::SweepPair> transition{{&roots[1], &roots[0]}};
    auto mixed_pairs = diagonal;
    mixed_pairs.push_back(transition.front());
    const auto mixed = pt2_densities(mixed_pairs, energies, {.cpu_threads = 2U});
    const auto apart = pt2_densities(diagonal, energies, {.cpu_threads = 2U});
    const auto pair = pt2_densities(transition, energies, {.cpu_threads = 2U});
    CHECK(pt2_difference(std::span(mixed).first(2), apart) < 1.0e-12);
    CHECK(pt2_difference(std::span(mixed).last(1), pair) < 1.0e-12);
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
#include "dmrg/backend/cuda/device.hpp"

namespace {
// Both roots of a state-averaged CAS(6,6) pair and their transition, in one call on `devices`.
struct Pt2OnDevices {
    std::vector<vibemaquis::WF> roots = state_averaged("c2-ccpvdz-cas66.fcidump", 2U);
    std::vector<double> energies{-0.9, -0.4, -0.1, 0.3, 0.7, 1.1};
    std::vector<md::SweepPair> pairs{
        {&roots[0], &roots[0]}, {&roots[1], &roots[1]}, {&roots[0], &roots[1]}};
    [[nodiscard]] std::vector<md::RDMValues> on(std::vector<std::size_t> devices) const {
        return pt2_densities(pairs, energies,
                             {.backend = vibemaquis::Backend::CUDA,
                              .gpu_devices = std::move(devices),
                              .cpu_threads = 2U});
    }
};
} // namespace

TEST_CASE("PT2 densities on one GPU match the host", "[rdm_sweep][cuda]") {
    const Pt2OnDevices pt2;
    const auto host = pt2_densities(pt2.pairs, pt2.energies, {.cpu_threads = 2U});
    CHECK(pt2_difference(pt2.on({vibemaquis::resolve_cuda_devices({}).front()}), host) < 1.0e-10);
}

TEST_CASE("PT2 densities on every GPU match one GPU", "[rdm_sweep][cuda]") {
    const auto devices = vibemaquis::resolve_cuda_devices({});
    if (devices.size() < 2U)
        SKIP("two GPUs are needed for the distributed sweep (a rank per GPU)");
    // One engine over every GPU: its steps and inner products split over the ranks.
    const Pt2OnDevices pt2;
    CHECK(pt2_difference(pt2.on(devices), pt2.on({devices.front()})) < 1.0e-12);
}

TEST_CASE("the public measurements and compress on a GPU match the host", "[rdm_sweep][cuda]") {
    const auto wf = state_averaged("c2-ccpvdz-cas66.fcidump", 1U).front();
    const api::Execution host{.cpu_threads = 2U};
    const api::Execution gpu{.backend = api::Backend::CUDA,
                             .gpu_devices = {vibemaquis::resolve_cuda_devices({}).front()},
                             .cpu_threads = 2U};
    const auto largest = [](std::span<const double> a, std::span<const double> b) {
        REQUIRE(a.size() == b.size());
        double out = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            out = std::max(out, std::isnan(a[i] - b[i]) ? HUGE_VAL : std::abs(a[i] - b[i]));
        return out;
    };
    const auto on_host = api::rdm12(wf, host), on_gpu = api::rdm12(wf, gpu);
    CHECK(largest(on_host.rdm1.values(), on_gpu.rdm1.values()) < 1.0e-10);
    CHECK(largest(on_host.rdm2.values(), on_gpu.rdm2.values()) < 1.0e-10);
    CHECK(largest(api::orb_q_info(wf, host).mutual_info().values(),
                  api::orb_q_info(wf, gpu).mutual_info().values()) < 1.0e-10);
    // Truncated on cuSOLVER and on the host: the same state, so the same densities.
    const auto small_host = api::compress(wf, 4U, host), small_gpu = api::compress(wf, 4U, gpu);
    CHECK(largest(api::rdm1(small_host, host).values(), api::rdm1(small_gpu, host).values()) <
          1.0e-8);
}

#endif

TEST_CASE("shape-only RDM gauges match numerical thin QR bonds", "[rdm_sweep][planning]") {
    using namespace vibemaquis;
    const LocalAlgebra algebra(PG{});
    const std::vector<ReducedIndex> physical(8U, algebra.physical_index());
    auto bonds = make_charge_legal_bonds(physical, ReducedCharge{0, 8, {}}, 16U);
    // Include bonds wider than their neighbours can support, so both directions shrink them.
    for (std::size_t i = 1; i + 1U < bonds.size(); ++i) {
        ReducedIndex wider;
        for (const auto& sector : bonds[i].sectors())
            wider.insert(sector.charge, 3U * sector.reduced_dimension);
        bonds[i] = std::move(wider);
    }
    std::vector<MpsTensor> numerical, shapes;
    for (std::size_t i = 0; i < physical.size(); ++i) {
        auto site = MpsTensor::from_exact_bonds(physical[i], bonds[i], bonds[i + 1U]);
        site.fill_random(i + 1U);
        shapes.push_back(site.zero_like());
        numerical.push_back(std::move(site));
    }
    const auto compare = [&] {
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            CHECK(detail::same_index(shapes[i].left_index(), numerical[i].left_index()));
            CHECK(detail::same_index(shapes[i].right_index(), numerical[i].right_index()));
            CHECK(shapes[i].qr_shapes(true) == numerical[i].qr_shapes(true));
            CHECK(shapes[i].qr_shapes(false) == numerical[i].qr_shapes(false));
        }
    };
    for (std::size_t i = shapes.size(); i-- > 1U;) {
        planning::normalize_shapes(shapes[i], shapes[i - 1U], false, nullptr, {});
        const auto gauge = numerical[i].right_normalize();
        numerical[i - 1U].absorb_right_gauge(gauge);
        compare();
    }
    for (std::size_t i = 0; i + 1U < shapes.size(); ++i) {
        planning::normalize_shapes(shapes[i], shapes[i + 1U], true, nullptr, {});
        const auto gauge = numerical[i].left_normalize();
        numerical[i + 1U].absorb_left_gauge(gauge);
        compare();
    }
}

namespace {
// H16 after one sweep at D16 and every rank-two element of it.
struct H16Rank2 { // not copyable: `pairs` points at `wf`
    vibemaquis::DMRGResult solved = [] {
        vibemaquis::DMRGOpts opts{
            vibemaquis::FcidumpPath{std::string(VM_TEST_SOURCE_DIR) +
                                    "/tests/data/h16-sto3g-lowdin-1.8bohr.fcidump"},
            vibemaquis::Su2Sector{0}};
        opts.max_bond_dims = {16U};
        opts.max_sweeps = 1U;
        opts.execution.cpu_threads = 2U;
        return vibemaquis::run(opts);
    }();
    const vibemaquis::WF& wf = *solved.roots.front().wf;
    std::vector<md::SweepElement> elements = [&] {
        std::vector<md::SweepElement> out;
        const auto k = wf.norbitals();
        for (std::size_t p = 0; p < k; ++p)
            for (std::size_t q = 0; q < k; ++q)
                for (std::size_t r = 0; r < k; ++r)
                    for (std::size_t s = 0; s < k; ++s)
                        out.push_back({2U, {p, q, r, s}, out.size()});
        return out;
    }();
    std::array<md::SweepPair, 1> pairs{{{&wf, &wf}}};
};
} // namespace

TEST_CASE("exact RDM planning bisects H16 passes and rejects an unsplittable group",
          "[rdm_sweep][planning]") {
    using namespace vibemaquis;
    const H16Rank2 h16;
    REQUIRE(h16.solved.status == Status::max_sweeps);
    const auto& pairs = h16.pairs;
    md::SweepTiming timing;
    md::SweepRequest request{.elements = h16.elements,
                             .nslots = h16.elements.size(),
                             .engine = {.cpu_threads = 2U},
                             .timing = &timing};
    auto backend = make_engine(request.engine);
    planning::PlanningBackend planner(1U, backend->chunk_elements(), 0U, 0U);
    planner.replay = true;
    planner.capacity = std::numeric_limits<std::size_t>::max();
    (void)md::measure_rdm_sweeps(pairs, request, planner);
    const auto peak = planner.peak[0];
    const auto count = [&] {
        return std::ranges::find(timing.counts, "passes", &std::pair<std::string, double>::first)
            ->second;
    };
    CHECK(count() == 1.0);
    const auto one = md::measure_rdm_sweeps(pairs, request, *backend);
    const std::array<std::size_t, 1> capacity{peak - 1U};
    const auto many = md::measure_rdm_sweeps(pairs, request, *backend, capacity);
    CHECK(count() > 1.0);
    REQUIRE(one[0].values.size() == many[0].values.size());
    for (std::size_t i = 0; i < one[0].values.size(); ++i)
        REQUIRE(std::abs(one[0].values[i] - many[0].values[i]) <= 1e-12);
    const std::array<std::size_t, 1> impossible{0U};
    const auto steps = backend->statistics().steps;
    REQUIRE_THROWS_WITH(
        md::measure_rdm_sweeps(pairs, request, *backend, impossible),
        Catch::Matchers::ContainsSubstring("first-site group 0 device 0 requires") &&
            Catch::Matchers::ContainsSubstring("capacity 0 bytes"));
    CHECK(backend->statistics().steps == steps);
}

#ifndef VM_TEST_CUDA_UNAVAILABLE
TEST_CASE("the planned RDM peak is the GPU engine's measured peak", "[rdm_sweep][cuda]") {
    const H16Rank2 h16;
    md::SweepTiming timing;
    md::SweepRequest request{
        .elements = h16.elements,
        .nslots = h16.elements.size(),
        .engine = {.backend = api::Backend::CUDA,
                   .gpu_devices = {vibemaquis::resolve_cuda_devices({}).front()},
                   .cpu_threads = 2U},
        .timing = &timing};
    auto backend = vibemaquis::make_engine(request.engine);
    vibemaquis::planning::PlanningBackend planner(1U, backend->chunk_elements(), 0U, 1U);
    planner.replay = true;
    planner.capacity = std::numeric_limits<std::size_t>::max();
    (void)md::measure_rdm_sweeps(
        h16.pairs,
        {.elements = h16.elements, .nslots = h16.elements.size(), .engine = request.engine},
        planner);
    (void)md::measure_rdm_sweeps(h16.pairs, request, *backend);
    const auto& peak = std::ranges::find(timing.report.bytes, "peak",
                                         &std::pair<std::string, std::vector<double>>::first)
                           ->second;
    // Explicit arenas are checked separately; this fixture also sees small Thrust scan scratch.
    CHECK(planner.peak[0] > std::size_t{1} << 20U);
    INFO("explicit owner payload " << planner.peak[0] << ", measured pool peak " << peak.front());
    CHECK(peak.front() >= double(planner.peak[0]));
    CHECK(peak.front() - double(planner.peak[0]) <= 4096.0);
    const auto bytes = [&](const char* name) {
        const auto row = std::ranges::find(timing.report.bytes, name,
                                           &std::pair<std::string, std::vector<double>>::first);
        REQUIRE(row != timing.report.bytes.end());
        REQUIRE(row->second.size() == 1);
        return row->second.front();
    };
    CHECK(bytes("report_device_used") >= bytes("report_pool_reserved"));
    CHECK(bytes("report_pool_reserved") >= bytes("report_pool_used"));
    CHECK(bytes("open_device_used") >= bytes("open_pool_reserved"));
    CHECK(bytes("device_total") >= bytes("report_device_used"));
    CHECK(bytes("action_chunk_bytes") == double(backend->chunk_elements() * sizeof(double)));
    CHECK(bytes("step_live_device_used") >= bytes("step_live_pool_reserved"));
    CHECK(bytes("step_live_pool_reserved") >= bytes("step_live_pool_used"));
    CHECK(bytes("step_live_pool_used") > 0);
}
#endif

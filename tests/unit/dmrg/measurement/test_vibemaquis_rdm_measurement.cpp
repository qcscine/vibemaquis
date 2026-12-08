#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dense_contraction.hpp"
#include "dmrg/backend/planning_backend.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/dense_rdm_tensor_access.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/lane_schedule.hpp"
#include "execution/task_executor.hpp"
#include "generic_contraction_oracle.hpp"
#include "mpo.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis_dense_test_utils.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
namespace api = vibemaquis;
namespace {
api::WF product(std::vector<int> occupation, std::vector<int> spins = {},
                std::vector<api::PG> pg = {}, std::vector<std::size_t> internal_to_original = {}) {
    const auto k = occupation.size();
    if (pg.empty())
        pg.assign(k, api::PG{});
    if (spins.empty())
        spins.assign(k, 0);
    if (internal_to_original.empty()) {
        internal_to_original.resize(k);
        std::iota(internal_to_original.begin(), internal_to_original.end(), 0U);
    }
    std::vector<api::MpsTensor> sites;
    api::ReducedCharge left{};
    int n = 0;
    api::PG total{};
    for (std::size_t i = 0; i < k; ++i) {
        api::LocalAlgebra a(pg[i]);
        auto physical =
            *std::find_if(a.physical_index().sectors().begin(), a.physical_index().sectors().end(),
                          [&](const auto& s) { return s.charge.particle_number == occupation[i]; });
        n += occupation[i];
        total = total + physical.charge.point_group;
        api::ReducedCharge right{spins[i], n, total};
        api::ReducedIndex li, ri;
        li.insert(left, 1);
        ri.insert(right, 1);
        api::MpsTensor x(a.physical_index(), li, ri);
        x.element(physical.charge, left, right, 0, 0, 0) = 1.0;
        sites.push_back(std::move(x));
        left = right;
    }
    api::dmrg_detail::StateCapture c;
    c.metadata.symmetry = api::Sym::su2;
    c.metadata.norbitals = k;
    c.metadata.internal_to_original = internal_to_original;
    c.metadata.original_to_internal.resize(k);
    for (std::size_t i = 0; i < k; ++i)
        c.metadata.original_to_internal[internal_to_original[i]] = i;
    c.metadata.internal_irreps = pg;
    c.metadata.norm_squared = 1;
    c.state = api::dmrg_detail::Su2RetainedState{std::move(sites), pg, left};
    return api::detail::WFAccess::make(std::move(c));
}
api::WF mutate_su2(const api::WF& w,
                   const std::function<void(api::dmrg_detail::StateCapture&)>& f) {
    const auto snapshot = api::detail::WFAccess::snapshot(w);
    api::dmrg_detail::StateCapture c;
    c.metadata = snapshot.metadata();
    const auto& s = std::get<api::dmrg_detail::Su2RetainedState>(snapshot.state());
    std::vector<api::MpsTensor> sites;
    sites.reserve(s.sites.size());
    for (const auto& t : s.sites)
        sites.push_back(t.clone());
    c.state = api::dmrg_detail::Su2RetainedState{std::move(sites), s.irreps, s.target};
    f(c);
    return api::detail::WFAccess::make(std::move(c));
}
std::vector<int> high_spins(const std::vector<int>& o) {
    std::vector<int> s;
    int n = 0;
    for (auto x : o) {
        if (x == 1)
            ++n;
        s.push_back(n);
    }
    return s;
}
// Dense ranks (bit r-1 of `mask` selects rank r), row-major over original orbitals: ranks 1/2
// from the public rdm1/rdm2, ranks 3/4 element by element from one RDM sweep.
std::array<std::vector<double>, 4> dense(const api::WF& w, unsigned mask) {
    std::array<std::vector<double>, 4> out;
    if (mask & 1U) {
        const auto one = api::rdm1(w);
        out[0].assign(one.values().begin(), one.values().end());
    }
    if (mask & 2U) {
        const auto two = api::rdm2(w);
        out[1].assign(two.values().begin(), two.values().end());
    }
    const auto k = w.norbitals();
    std::vector<api::measurement_detail::SweepElement> elements;
    std::array<std::size_t, 4> base{};
    std::size_t nslots = 0U;
    for (unsigned rank = 3U; rank <= 4U; ++rank) {
        if (!(mask & (1U << (rank - 1U))))
            continue;
        base[rank - 1U] = nslots;
        std::size_t count = 1U;
        for (unsigned i = 0; i < 2U * rank; ++i)
            count *= k;
        for (std::size_t o = 0; o < count; ++o) {
            api::measurement_detail::SweepElement e;
            e.rank = static_cast<std::uint8_t>(rank);
            auto q = o;
            for (std::size_t i = 2U * rank; i-- > 0U;) {
                e.axes[i] = q % k;
                q /= k;
            }
            e.slot = nslots + o;
            elements.push_back(e);
        }
        nslots += count;
        out[rank - 1U].resize(count);
    }
    if (elements.empty())
        return out;
    const auto values =
        api::measurement_detail::measure_rdm_sweep(
            w, {.elements = elements, .nslots = nslots, .engine = {.cpu_threads = 1U}})
            .values;
    for (unsigned rank = 3U; rank <= 4U; ++rank)
        std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(base[rank - 1U]),
                    out[rank - 1U].size(), out[rank - 1U].begin());
    return out;
}
std::vector<double> direct(const std::vector<int>& o, const std::vector<std::size_t>& map,
                           unsigned rank) {
    const auto k = o.size();
    std::size_t source = 0;
    for (std::size_t i = 0; i < k; ++i) {
        if (o[i])
            source |= std::size_t{1} << (2U * i);
        if (o[i] == 2)
            source |= std::size_t{1} << (2U * i + 1U);
    }
    std::size_t count = 1;
    for (unsigned i = 0; i < 2U * rank; ++i)
        count *= k;
    std::vector<double> v(count);
    std::vector<std::size_t> a(std::size_t{2} * rank);
    for (std::size_t out = 0; out < count; ++out) {
        auto q = out;
        for (std::size_t i = a.size(); i-- > 0;) {
            a[i] = map[q % k];
            q /= k;
        }
        for (std::size_t spins = 0; spins < (std::size_t{1} << rank); ++spins) {
            std::vector<std::pair<bool, std::size_t>> word;
            for (unsigned i = 0; i < rank; ++i)
                word.emplace_back(true,
                                  std::size_t{2} * a[std::size_t{2} * i] + ((spins >> i) & 1U));
            for (unsigned i = rank; i-- > 0;)
                word.emplace_back(false, 2U * a[2U * i + 1U] + ((spins >> i) & 1U));
            auto state = source;
            int phase = 1;
            for (auto [create, mode] : std::ranges::reverse_view(word)) {
                bool occupied = (state >> mode) & 1U;
                if (occupied == create) {
                    phase = 0;
                    break;
                }
                if (std::popcount(state & ((std::size_t{1} << mode) - 1U)) & 1U)
                    phase = -phase;
                state ^= std::size_t{1} << mode;
            }
            if (state == source)
                v[out] += phase;
        }
    }
    return v;
}
int digit(api::ReducedCharge q, int m) {
    return q.particle_number == 0 ? 0 : q.particle_number == 2 ? 3 : m == 1 ? 1 : 2;
}
std::vector<double> expand(const api::WF& w) {
    const auto snapshot = api::detail::WFAccess::snapshot(w);
    const auto& s = std::get<api::dmrg_detail::Su2RetainedState>(snapshot.state());
    auto& sites = s.sites;
    std::vector<double> v(vibemaquis_test::fock_dimension(sites.size()));
    std::vector<int> local(sites.size());
    std::function<void(std::size_t, api::ReducedCharge, std::size_t, int, double)> go;
    go = [&](std::size_t i, api::ReducedCharge l, std::size_t lo, int lm, double a) {
        if (i == sites.size()) {
            if (l == s.target && lo == 0 && lm == s.target.spin_twice)
                v[vibemaquis_test::state_index(local)] += a;
            return;
        }
        for (const auto& p : sites[i].physical_index().sectors())
            for (int pm = -p.charge.spin_twice; pm <= p.charge.spin_twice; pm += 2) {
                local[i] = digit(p.charge, pm);
                for (const auto& r : sites[i].right_index().sectors()) {
                    if (!sites[i].left_product_basis().find(p.charge, l, r.charge))
                        continue;
                    int rm = lm + pm;
                    if (std::abs(rm) > r.charge.spin_twice)
                        continue;
                    double cg = vibemaquis_test::clebsch_gordan(
                        l.spin_twice, lm, p.charge.spin_twice, pm, r.charge.spin_twice, rm);
                    for (std::size_t pi = 0; pi < p.reduced_dimension; ++pi)
                        for (std::size_t ro = 0; ro < r.reduced_dimension; ++ro) {
                            double x = sites[i].element(p.charge, l, r.charge, pi, lo, ro);
                            if (x != 0.0 && cg != 0.0)
                                go(i + 1, r.charge, ro, rm, a * x * cg);
                        }
                }
            }
    };
    go(0, {}, 0, 0, 1);
    return v;
}
// <bra| word |ket> / sqrt(<bra|bra><ket|ket>) for every word of `rank` in original order.
std::vector<double> direct_transition(const std::vector<double>& bra,
                                      const std::vector<double>& psi, std::size_t k,
                                      const std::vector<std::size_t>& map, unsigned rank) {
    std::size_t count = 1;
    for (unsigned i = 0; i < 2U * rank; ++i)
        count *= k;
    std::vector<double> v(count);
    double norm = std::sqrt(std::inner_product(psi.begin(), psi.end(), psi.begin(), 0.0) *
                            std::inner_product(bra.begin(), bra.end(), bra.begin(), 0.0));
    std::vector<std::size_t> a(std::size_t{2} * rank);
    for (std::size_t out = 0; out < count; ++out) {
        auto q = out;
        for (std::size_t i = a.size(); i-- > 0;) {
            a[i] = map[q % k];
            q /= k;
        }
        for (std::size_t spins = 0; spins < (std::size_t{1} << rank); ++spins)
            for (std::size_t source = 0; source < psi.size(); ++source)
                if (psi[source] != 0.0) {
                    std::vector<std::pair<bool, std::size_t>> word;
                    for (unsigned i = 0; i < rank; ++i)
                        word.emplace_back(true, std::size_t{2} * a[std::size_t{2} * i] +
                                                    ((spins >> i) & 1));
                    for (unsigned i = rank; i-- > 0;)
                        word.emplace_back(false, 2 * a[2 * i + 1] + ((spins >> i) & 1));
                    auto state = source;
                    int phase = 1;
                    for (auto [c, m] : std::ranges::reverse_view(word)) {
                        bool o = (state >> m) & 1;
                        if (o == c) {
                            phase = 0;
                            break;
                        }
                        if (std::popcount(state & ((std::size_t{1} << m) - 1)) & 1)
                            phase = -phase;
                        state ^= std::size_t{1} << m;
                    }
                    if (phase)
                        v[out] += psi[source] * bra[state] * phase / norm;
                }
    }
    return v;
}
std::vector<double> direct_state(const std::vector<double>& psi, std::size_t k,
                                 const std::vector<std::size_t>& map, unsigned rank) {
    return direct_transition(psi, psi, k, map, rank);
}
api::WF correlated(std::size_t k, api::ReducedCharge target, std::vector<api::PG> pg = {},
                   std::vector<std::size_t> map = {}, std::uint64_t seed = 0x12345678,
                   std::size_t cap = 10) {
    if (pg.empty())
        pg.resize(k);
    if (map.empty()) {
        map.resize(k);
        std::iota(map.begin(), map.end(), 0U);
    }
    std::vector<api::ReducedIndex> physical;
    physical.reserve(pg.size());
    for (auto x : pg)
        physical.push_back(api::LocalAlgebra(x).physical_index());
    // A cap of 10 keeps every exact sector of these K <= 4 fixtures, including
    // the dimension-3 pair sector at the centre of the K = 4 singlet.
    auto sites = api::initialize_canonical_mps(physical, target, cap, 0, seed);
    auto left = api::Boundary::identity(sites.front().left_index());
    for (std::size_t i = 0; i < k; ++i) {
        api::LocalAlgebra a(pg[i]);
        api::MpoTensor mpo{{{0, 0}}, {{0, 0}}, {{0, 0, api::LocalOperatorKind::identity, 1}}};
        left = api::left_boundary_step(sites[i], sites[i], left, mpo, a);
    }
    const auto* block = left[0].find_block(target, target);
    REQUIRE(block != nullptr);
    double norm = (*block)(0, 0);
    api::dmrg_detail::StateCapture c;
    c.metadata.symmetry = api::Sym::su2;
    c.metadata.norbitals = k;
    c.metadata.internal_to_original = map;
    c.metadata.original_to_internal.resize(k);
    for (std::size_t i = 0; i < k; ++i)
        c.metadata.original_to_internal[map[i]] = i;
    c.metadata.internal_irreps = pg;
    c.metadata.norm_squared = norm;
    c.state = api::dmrg_detail::Su2RetainedState{std::move(sites), pg, target};
    return api::detail::WFAccess::make(std::move(c));
}
} // namespace
TEST_CASE("particle RDM lane assignment is stable and least loaded", "[vibemaquis][rdm-parallel]") {
    const std::array<std::size_t, 4U> costs{2U, 9U, 5U, 9U};
    REQUIRE(vm::execution::lane_schedule(costs, 2U) ==
            std::vector<std::vector<std::size_t>>{{1U, 2U}, {3U, 0U}});
    REQUIRE_THROWS_AS(vm::execution::lane_schedule(costs, 0U), std::invalid_argument);
}

TEST_CASE("generic SU2 evaluator matches independent determinant action",
          "[vibemaquis][generic-su2][evaluator]") {
    for (const auto& o : {std::vector<int>{0, 0}, std::vector<int>{1, 0}, std::vector<int>{2, 0},
                          std::vector<int>{1, 1}, std::vector<int>{2, 1}, std::vector<int>{2, 2}}) {
        std::vector<std::size_t> map{1, 0};
        auto w = product(o, high_spins(o), {api::PG{1}, api::PG{1}}, map);
        const auto r = dense(w, 0x0f);
        for (unsigned rank = 1; rank <= 4; ++rank) {
            auto expected = direct(o, map, rank);
            REQUIRE(r[rank - 1].size() == expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
                REQUIRE(r[rank - 1][i] == Catch::Approx(expected[i]).margin(3e-11));
        }
    }
    std::vector<int> o{2, 0, 0, 1};
    std::vector<std::size_t> map{3, 2, 1, 0};
    const auto r = dense(product(o, high_spins(o), {}, map), 3);
    for (unsigned rank = 1; rank <= 2; ++rank) {
        auto expected = direct(o, map, rank);
        for (std::size_t i = 0; i < expected.size(); ++i)
            REQUIRE(r[rank - 1][i] == Catch::Approx(expected[i]).margin(3e-11));
    }
}
TEST_CASE("generic SU2 evaluator matches factorial CG correlated magnetic action",
          "[vibemaquis][generic-su2][evaluator]") {
    for (std::size_t k = 1; k <= 3; ++k)
        for (int n = 0; n <= int(2 * k); ++n)
            for (int s = n & 1; s <= std::min(n, int(2 * k) - n); s += 2) {
                auto w = correlated(k, {s, n, {}});
                auto psi = expand(w);
                INFO(k << "," << n << "," << s);
                const auto r = dense(w, 0x0f);
                std::vector<std::size_t> map(k);
                std::iota(map.begin(), map.end(), 0);
                for (unsigned rank = 1; rank <= 4; ++rank) {
                    auto e = direct_state(psi, k, map, rank);
                    REQUIRE(r[rank - 1].size() == e.size());
                    for (std::size_t i = 0; i < e.size(); ++i)
                        REQUIRE(r[rank - 1][i] == Catch::Approx(e[i]).margin(3e-9));
                }
            }
    auto high = correlated(4, {3, 3, {}});
    auto psi = expand(high);
    const auto r = dense(high, 7);
    for (unsigned rank = 1; rank <= 3; ++rank) {
        auto e = direct_state(psi, 4, {0, 1, 2, 3}, rank);
        for (std::size_t i = 0; i < e.size(); ++i)
            REQUIRE(r[rank - 1][i] == Catch::Approx(e[i]).margin(4e-9));
    }
    std::vector<api::PG> pg{api::PG{1}, api::PG{2}, api::PG{1}};
    std::vector<std::size_t> ito{1, 2, 0};
    auto mixed = correlated(3, {1, 1, api::PG{1}}, pg, ito);
    auto mv = expand(mixed);
    const auto mr = dense(mixed, 5);
    std::vector<std::size_t> oti{2, 0, 1};
    for (unsigned rank : {1U, 3U}) {
        auto e = direct_state(mv, 3, oti, rank);
        for (std::size_t i = 0; i < e.size(); ++i)
            REQUIRE(mr[rank - 1][i] == Catch::Approx(e[i]).margin(4e-9));
    }
}
TEST_CASE("public selected SU2 rank-3/4 RDMs match independent dense anchors and order",
          "[vibemaquis][rdm][selected][science]") {
    using Index = api::RDMIndex;
    const std::vector<std::size_t> internal_to_original{2U, 0U, 1U};
    auto wavefunction = correlated(3U, {0, 4, {}}, {}, internal_to_original);
    const auto state = expand(wavefunction);
    const std::vector<std::size_t> original_to_internal{1U, 2U, 0U};
    const auto dense_three = direct_state(state, 3U, original_to_internal, 3U);
    const auto dense_four = direct_state(state, 3U, original_to_internal, 4U);
    const std::array<Index, 5U> indices{
        std::array<std::size_t, 6U>{0U, 0U, 1U, 1U, 2U, 2U},
        std::array<std::size_t, 8U>{0U, 0U, 1U, 1U, 2U, 2U, 0U, 0U},
        std::array<std::size_t, 6U>{2U, 2U, 0U, 0U, 1U, 1U},
        std::array<std::size_t, 8U>{1U, 1U, 0U, 0U, 2U, 2U, 1U, 1U},
        std::array<std::size_t, 8U>{0U, 0U, 1U, 1U, 2U, 2U, 0U, 0U}};
    const auto measured = api::selected_rdms(wavefunction, indices, {.cpu_threads = 2U});
    REQUIRE(measured.size() == indices.size());
    for (std::size_t request = 0; request < indices.size(); ++request) {
        const auto expected = std::visit(
            [&](const auto& axes) {
                std::size_t offset = 0U;
                for (const auto axis : axes)
                    offset = 3U * offset + axis;
                if constexpr (std::tuple_size_v<std::decay_t<decltype(axes)>> == 6U)
                    return dense_three[offset];
                else
                    return dense_four[offset];
            },
            indices[request]);
        REQUIRE(measured[request] == Catch::Approx(expected).margin(5e-9));
    }
    REQUIRE(measured[1U] == Catch::Approx(measured[4U]));
}

TEST_CASE("public dense RDM facades preserve measured values and contracts",
          "[vibemaquis][rdm][public]") {
    const auto wavefunction = correlated(3U, {0, 2, {}});
    const auto one = api::rdm1(wavefunction);
    const auto two = api::rdm2(wavefunction);
    const auto both = api::rdm12(wavefunction);
    const auto equal = []<class Left, class Right>(const Left& left, const Right& right) {
        return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin());
    };

    REQUIRE(one.valid());
    REQUIRE(one.particle_rank() == 1U);
    REQUIRE(one.norbitals() == 3U);
    REQUIRE(equal(one.shape(), std::array<std::size_t, 2U>{3U, 3U}));
    REQUIRE(equal(one.byte_strides(),
                  std::array<std::size_t, 2U>{3U * sizeof(double), sizeof(double)}));
    REQUIRE(equal(one.values(), both.rdm1.values()));
    REQUIRE(equal(two.values(), both.rdm2.values()));
    REQUIRE(two.particle_rank() == 2U);
    REQUIRE(both.rdm2.particle_rank() == 2U);
    REQUIRE(equal(both.rdm2.shape(), std::array<std::size_t, 4U>{3U, 3U, 3U, 3U}));
    REQUIRE(equal(both.rdm2.byte_strides(),
                  std::array<std::size_t, 4U>{27U * sizeof(double), 9U * sizeof(double),
                                              3U * sizeof(double), sizeof(double)}));

    REQUIRE(equal(api::rdm1(wavefunction, {.cpu_threads = 1U}).values(), one.values()));
    REQUIRE(equal(api::rdm2(wavefunction, {.cpu_threads = 1U}).values(), two.values()));
    REQUIRE(equal(api::rdm12(wavefunction, {.cpu_threads = 1U}).rdm1.values(), both.rdm1.values()));
}

TEST_CASE("dense RDM value semantics and validation preserve facade contracts",
          "[vibemaquis][rdm][public][validation]") {
    // Messages append the values that caused them: match the leading text.
    const auto Message = [](const std::string& prefix) {
        return Catch::Matchers::MessageMatches(Catch::Matchers::StartsWith(prefix));
    };

    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
    const std::array<std::size_t, 2U> shape{2U, 2U};
    const std::array<std::size_t, 2U> strides{2U * sizeof(double), sizeof(double)};
    const auto require_tensor = [&](const api::DenseRDMTensor& tensor) {
        REQUIRE(tensor.valid());
        REQUIRE(tensor.particle_rank() == 1U);
        REQUIRE(tensor.norbitals() == 2U);
        REQUIRE(tensor.values().size() == values.size());
        REQUIRE(tensor.shape().size() == shape.size());
        REQUIRE(tensor.byte_strides().size() == strides.size());
        REQUIRE(std::equal(tensor.values().begin(), tensor.values().end(), values.begin()));
        REQUIRE(std::equal(tensor.shape().begin(), tensor.shape().end(), shape.begin()));
        REQUIRE(std::equal(tensor.byte_strides().begin(), tensor.byte_strides().end(),
                           strides.begin()));
    };

    REQUIRE_THROWS_MATCHES(api::detail::DenseRDMTensorAccess::make(std::vector<double>{}, 0U, 4U),
                           std::invalid_argument, Message("dense RDM tensor rank is invalid"));
    REQUIRE_THROWS_MATCHES(api::detail::DenseRDMTensorAccess::make(std::vector<double>(3U), 2U, 1U),
                           std::invalid_argument,
                           Message("dense RDM tensor storage has wrong size"));
    REQUIRE_THROWS_MATCHES(api::detail::DenseRDMTensorAccess::make(
                               std::vector<double>{}, std::numeric_limits<std::size_t>::max(), 1U),
                           std::length_error, Message("dense RDM tensor shape overflow"));

    const auto tensor = api::detail::DenseRDMTensorAccess::make(
        std::vector<double>(values.begin(), values.end()), 2U, 1U);
    const api::DenseRDMTensor& copied(tensor);
    require_tensor(copied);

    auto copy_assigned = api::detail::DenseRDMTensorAccess::make(std::vector<double>(16U), 2U, 2U);
    copy_assigned = tensor;
    require_tensor(copy_assigned);

    auto move_source = tensor;
    auto move_assigned = api::detail::DenseRDMTensorAccess::make(std::vector<double>(16U), 2U, 2U);
    move_assigned = std::move(move_source);
    require_tensor(move_assigned);

    const auto wavefunction = product({2, 0, 0});
    const std::array<api::RDMIndex, 1U> request{
        std::array<std::size_t, 6U>{0U, 0U, 1U, 1U, 2U, 2U}};
    auto moved_from = product({2, 0, 0});
    auto owner = std::move(moved_from);
    REQUIRE(owner.valid());
    const auto invalid_state = api::detail::WFAccess::make({});
    REQUIRE_THROWS_MATCHES(
        api::selected_rdms(invalid_state, request), std::runtime_error,
        Message("selected particle RDM measurement requires a valid wavefunction"));
    REQUIRE_THROWS_MATCHES(api::rdm12(invalid_state), std::runtime_error,
                           Message("particle RDM measurement requires a valid wavefunction"));

    const std::array<api::RDMIndex, 1U> out_of_range{
        std::array<std::size_t, 6U>{0U, 0U, 1U, 1U, 2U, 3U}};
    REQUIRE_THROWS_MATCHES(api::selected_rdms(wavefunction, out_of_range), std::invalid_argument,
                           Message("selected particle RDM orbital index is out of range"));

    const auto nonfinite = mutate_su2(wavefunction, [](auto& capture) {
        auto& state = std::get<api::dmrg_detail::Su2RetainedState>(capture.state);
        state.sites.front().scale(std::numeric_limits<double>::quiet_NaN());
    });
    REQUIRE_THROWS_MATCHES(api::selected_rdms(nonfinite, request), std::runtime_error,
                           Message("retained SU2 state is nonfinite"));
    REQUIRE_THROWS_MATCHES(api::rdm12(nonfinite), std::runtime_error,
                           Message("retained SU2 state is nonfinite"));

    const std::array<api::RDMIndex, 0U> empty{};
    REQUIRE(api::selected_rdms(wavefunction, empty).empty());

    const std::string busy =
        "wavefunction is already being measured or measurement was reentered from a callback";
    {
        const auto snapshot = api::detail::WFAccess::snapshot(wavefunction);
        api::dmrg_detail::MeasurementLease lease(snapshot.measurement_mutex());
        REQUIRE(lease.acquired());
        REQUIRE_THROWS_MATCHES(api::selected_rdms(wavefunction, request), std::runtime_error,
                               Message(busy));
        REQUIRE_THROWS_MATCHES(api::rdm12(wavefunction), std::runtime_error, Message(busy));
        REQUIRE_THROWS_MATCHES(api::orb_q_info(wavefunction), std::runtime_error, Message(busy));
    }
    REQUIRE(api::selected_rdms(wavefunction, request).size() == 1U);
}

TEST_CASE("generic SU2 correlated tensors satisfy independent fermion identities",
          "[vibemaquis][generic-su2][evaluator]") {
    const auto r = dense(correlated(3, {1, 3, {}}), 0x0f);
    auto ix = [](const std::vector<std::size_t>& a) {
        std::size_t o = 0;
        for (auto x : a)
            o = 3 * o + x;
        return o;
    };
    for (unsigned rank = 1; rank <= 4; ++rank) {
        const auto& v = r[rank - 1];
        std::vector<std::size_t> a(std::size_t{2} * rank);
        for (std::size_t o = 0; o < v.size(); ++o) {
            auto q = o;
            for (std::size_t i = a.size(); i-- > 0;) {
                a[i] = q % 3;
                q /= 3;
            }
            for (unsigned i = 0; i < rank; ++i)
                for (unsigned j = i + 1; j < rank; ++j) {
                    auto c = a;
                    std::swap(c[std::size_t{2} * i], c[std::size_t{2} * j]);
                    std::swap(c[std::size_t{2} * i + 1U], c[std::size_t{2} * j + 1U]);
                    REQUIRE(v[o] == Catch::Approx(v[ix(c)]).margin(5e-9));
                }
        }
        double tr = 0;
        std::vector<std::size_t> d(std::size_t{2} * rank);
        std::function<void(unsigned)> sum = [&](unsigned i) {
            if (i == rank) {
                tr += v[ix(d)];
                return;
            }
            for (std::size_t x = 0; x < 3; ++x) {
                d[std::size_t{2} * i] = d[std::size_t{2} * i + 1U] = x;
                sum(i + 1);
            }
        };
        sum(0);
        double fall = 1;
        for (unsigned i = 0; i < rank; ++i)
            fall *= 3 - int(i);
        REQUIRE(tr == Catch::Approx(fall).margin(8e-8));
    }
}

TEST_CASE("orbital information facade supports copy and move assignment",
          "[vibemaquis][orb_q_info][semantics]") {
    const std::optional<api::OrbQInfo> measured = api::orb_q_info(product({1, 1}, {1, 0}));

    api::OrbQInfoTensor tensor;
    tensor = measured->s1();
    REQUIRE(tensor.valid());
    REQUIRE(tensor.values().data() == measured->s1().values().data());
    api::OrbQInfoTensor moved_tensor;
    moved_tensor = std::move(tensor);
    REQUIRE(moved_tensor.valid());
    const auto moved_from_tensor = std::exchange(tensor, {});
    REQUIRE_FALSE(moved_from_tensor.valid());
    REQUIRE(moved_from_tensor.values().empty());

    auto information = api::orb_q_info(product({2, 0, 0}));
    REQUIRE(information.norbitals() == 3U);
    REQUIRE(information.s1().values().size() == 3U);
    const auto* old_values = information.s1().values().data();
    information = *measured;
    REQUIRE(information.valid());
    REQUIRE(information.norbitals() == 2U);
    REQUIRE(information.s1().values().size() == 2U);
    REQUIRE(information.s1().values().data() != old_values);
    REQUIRE(information.s1().values().data() == measured->s1().values().data());
    auto moved_information = *measured;
    moved_information = std::move(information);
    REQUIRE(moved_information.valid());
}

TEST_CASE("orbital information reports its symmetry, convention and row-major layout",
          "[vibemaquis][orb_q_info][semantics]") {
    auto triplet = api::orb_q_info(product({1, 1}, {1, 2}));
    REQUIRE(triplet.symmetry() == api::Sym::su2);
    REQUIRE(triplet.convention() == api::OrbQInfoConvention::su2_multiplet_average);
    REQUIRE(api::to_string(*triplet.convention()) == "su2_multiplet_average");
    REQUIRE(triplet.total_spin_twice() == 2);
    const auto as_vector = [](std::span<const std::size_t> values) {
        return std::vector<std::size_t>(values.begin(), values.end());
    };
    const auto s1 = triplet.s1();
    REQUIRE(as_vector(s1.shape()) == std::vector<std::size_t>{2U});
    REQUIRE(as_vector(s1.byte_strides()) == std::vector<std::size_t>{sizeof(double)});
    const auto s2 = triplet.s2();
    REQUIRE(as_vector(s2.shape()) == std::vector<std::size_t>{2U, 2U});
    REQUIRE(as_vector(s2.byte_strides()) ==
            std::vector<std::size_t>{2U * sizeof(double), sizeof(double)});
    // Copies share the measured storage.
    api::OrbQInfoTensor copy;
    copy = s2;
    REQUIRE(copy.values().data() == s2.values().data());
    REQUIRE(as_vector(copy.byte_strides()) == as_vector(s2.byte_strides()));

    // A moved-from handle holds no measurement and reports none.
    const auto moved = std::move(triplet);
    REQUIRE(moved.valid());
    REQUIRE_FALSE(triplet.valid()); // NOLINT(bugprone-use-after-move): the moved-from contract
    REQUIRE_FALSE(triplet.symmetry());
    REQUIRE_FALSE(triplet.convention());
    REQUIRE_FALSE(triplet.total_spin_twice());
    REQUIRE(triplet.s1().byte_strides().empty());
}

TEST_CASE("orbital information preserves analytic SU2 multiplet and fixed-M anchors",
          "[vibemaquis][orb_q_info][science]") {
    const double l2 = std::log(2.0);
    const double l3 = std::log(3.0);
    const auto check_pair = [&](const api::WF& state, double pair_entropy, double mutual_info) {
        const auto measured = api::orb_q_info(state);
        REQUIRE(measured.s1().values()[0] == Catch::Approx(l2).margin(3e-9));
        REQUIRE(measured.s2().values()[1] == Catch::Approx(pair_entropy).margin(3e-9));
        REQUIRE(measured.mutual_info().values()[1] == Catch::Approx(mutual_info).margin(3e-9));
    };

    check_pair(product({1, 0}, {1, 1}), l2, 0.0);           // SU2 doublet multiplet average
    check_pair(product({1, 1}, {1, 0}), 0.0, l2);           // singlet and half-MI convention
    check_pair(product({1, 1}, {1, 2}), l3, l2 - 0.5 * l3); // triplet multiplet
}

TEST_CASE("SU2 orbital information repairs different point-group irreps",
          "[vibemaquis][orb_q_info][science][point-group]") {
    const auto measured = api::orb_q_info(product({1, 1}, {1, 0}, {api::PG{1}, api::PG{2}}));
    const auto s1 = measured.s1().values();
    const auto s2 = measured.s2().values();
    const auto mutual_info = measured.mutual_info().values();
    for (const auto values : {s1, s2, mutual_info})
        for (const double value : values)
            REQUIRE(std::isfinite(value));

    const double l2 = std::log(2.0);
    REQUIRE(s1[0] == Catch::Approx(l2).margin(3e-9));
    REQUIRE(s1[1] == Catch::Approx(l2).margin(3e-9));
    REQUIRE(s2[1] == Catch::Approx(0.0).margin(3e-9));
    REQUIRE(s2[1] == Catch::Approx(s2[2]).margin(3e-9));
    REQUIRE(mutual_info[0] == 0.0);
    REQUIRE(mutual_info[3] == 0.0);
    REQUIRE(mutual_info[1] == Catch::Approx(mutual_info[2]).margin(3e-9));
    REQUIRE(mutual_info[1] == Catch::Approx(l2).margin(3e-9));
}

TEST_CASE("SU2 particle RDMs satisfy marginals and one-body positivity",
          "[vibemaquis][rdm][science]") {
    const auto measured = api::rdm12(correlated(3, {0, 2, {}}));
    const auto one = measured.rdm1.values();
    const auto two = measured.rdm2.values();
    constexpr std::size_t k = 3U;
    double trace = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
        trace += one[p * k + p];
        REQUIRE(one[p * k + p] >= -2e-10);
        for (std::size_t q = 0; q < k; ++q) {
            REQUIRE(one[p * k + q] == Catch::Approx(one[q * k + p]).margin(2e-10));
            double marginal = 0.0;
            for (std::size_t x = 0; x < k; ++x)
                marginal += two[((p * k + q) * k + x) * k + x];
            REQUIRE(marginal == Catch::Approx(one[p * k + q]).margin(5e-9));
        }
    }
    REQUIRE(trace == Catch::Approx(2.0).margin(3e-9));
    for (const std::array<double, k> vector :
         {std::array<double, k>{1.0, 2.0, -1.0}, std::array<double, k>{-2.0, 1.0, 3.0}}) {
        double quadratic = 0.0;
        for (std::size_t p = 0; p < k; ++p)
            for (std::size_t q = 0; q < k; ++q)
                quadratic += vector[p] * one[p * k + q] * vector[q];
        REQUIRE(quadratic >= -2e-9);
    }
}

TEST_CASE("SU2 retained metadata uses norm squared and RDMs are scaling invariant",
          "[vibemaquis][rdm][normalization]") {
    auto base = correlated(3, {0, 2, {}});
    const auto reference = api::rdm12(base);
    auto scaled = mutate_su2(base, [](auto& capture) {
        auto& state = std::get<api::dmrg_detail::Su2RetainedState>(capture.state);
        state.sites.front().scale(3.0);
        capture.metadata.norm_squared *= 9.0;
    });
    const auto measured = api::rdm12(scaled);
    for (const auto& [actual, expected] :
         {std::pair{measured.rdm1.values(), reference.rdm1.values()},
          std::pair{measured.rdm2.values(), reference.rdm2.values()}}) {
        REQUIRE(actual.size() == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            REQUIRE(actual[i] == Catch::Approx(expected[i]).margin(3e-10));
    }
}

TEST_CASE("degenerate zero-MI Fiedler recommendation preserves public result invariants",
          "[vibemaquis][orb_q_info][fiedler]") {
    const auto measured = api::orb_q_info(product({0, 0, 0}));
    REQUIRE(measured.valid());
    REQUIRE(measured.norbitals() == 3U);

    const auto mutual_info = measured.mutual_info();
    REQUIRE(mutual_info.valid());
    REQUIRE(std::all_of(mutual_info.values().begin(), mutual_info.values().end(),
                        [](double value) { return value == 0.0; }));
    auto order =
        std::vector<std::size_t>(measured.fiedler_order().begin(), measured.fiedler_order().end());
    std::sort(order.begin(), order.end());
    REQUIRE(order == std::vector<std::size_t>{0U, 1U, 2U});
    REQUIRE(std::all_of(mutual_info.values().begin(), mutual_info.values().end(),
                        [](double value) { return value == 0.0; }));
}

TEST_CASE("transition RDMs match determinant expansions including padded bond shapes",
          "[vibemaquis][rdm][transition]") {
    namespace md = api::measurement_detail;
    struct Case {
        std::size_t k;
        api::ReducedCharge target;
        std::vector<api::PG> pg;
        std::vector<std::size_t> internal_to_original;
        std::size_t ket_cap;
    };
    const std::vector<Case> cases{
        {4U, {0, 4, {}}, {}, {}, 10U},
        {4U, {0, 4, {}}, {}, {2U, 0U, 3U, 1U}, 2U},
        {4U, {2, 4, {}}, {}, {}, 2U},
        {3U, {1, 3, api::PG{1}}, {api::PG{1}, api::PG{2}, api::PG{1}}, {1U, 2U, 0U}, 10U}};
    for (const auto& c : cases) {
        CAPTURE(c.k, c.target.spin_twice, c.target.particle_number, c.ket_cap);
        const auto bra = correlated(c.k, c.target, c.pg, c.internal_to_original, 0x1234U, 10U);
        const auto ket =
            correlated(c.k, c.target, c.pg, c.internal_to_original, 0x9876U, c.ket_cap);
        const auto bra_psi = expand(bra);
        const auto ket_psi = expand(ket);
        std::vector<std::size_t> original_to_internal(c.k);
        auto internal_to_original = c.internal_to_original;
        if (internal_to_original.empty()) {
            internal_to_original.resize(c.k);
            std::iota(internal_to_original.begin(), internal_to_original.end(), 0U);
        }
        for (std::size_t i = 0; i < c.k; ++i)
            original_to_internal[internal_to_original[i]] = i;
        std::vector<double> energies(c.k);
        for (std::size_t w = 0; w < c.k; ++w)
            energies[w] = -0.6 + 0.37 * static_cast<double>(w);

        // Every element of ranks 1-3, slots in rank then row-major order.
        std::vector<md::SweepElement> elements;
        std::vector<std::size_t> base;
        std::size_t nslots = 0U;
        for (std::uint8_t rank = 1U; rank <= 3U; ++rank) {
            base.push_back(nslots);
            std::size_t count = 1U;
            for (unsigned i = 0; i < 2U * rank; ++i)
                count *= c.k;
            for (std::size_t flat = 0; flat < count; ++flat) {
                md::SweepElement e;
                e.rank = rank;
                auto q = flat;
                for (std::size_t i = 2U * rank; i-- > 0U;) {
                    e.axes[i] = q % c.k;
                    q /= c.k;
                }
                e.slot = nslots + flat;
                elements.push_back(e);
            }
            nslots += count;
        }
        const std::array<md::SweepPair, 3> pairs{
            md::SweepPair{&bra, &ket}, md::SweepPair{&ket, &bra}, md::SweepPair{&ket, &ket}};
        const auto measured = md::measure_rdm_sweeps(pairs,
                                                     {.elements = elements,
                                                      .nslots = nslots,
                                                      .fock_diagonal = energies,
                                                      .engine = {.cpu_threads = 2U}},
                                                     *api::make_engine({.cpu_threads = 2U}));
        REQUIRE(measured.size() == 3U);
        // Split the padded transition and Fock traversal, then compare every slot to one pass.
        if (&c == &cases.front()) {
            auto backend = api::make_engine({.cpu_threads = 2U});
            api::planning::PlanningBackend planner(1U, backend->chunk_elements(), 0U, 0U);
            planner.replay = true;
            planner.capacity = std::numeric_limits<std::size_t>::max();
            md::SweepTiming timing;
            const md::SweepRequest request{.elements = elements,
                                           .nslots = nslots,
                                           .fock_diagonal = energies,
                                           .engine = {.cpu_threads = 2U},
                                           .timing = &timing};
            (void)md::measure_rdm_sweeps(pairs, request, planner);
            const std::array<std::size_t, 1> capacity{planner.peak[0] - 1U};
            const auto split = md::measure_rdm_sweeps(pairs, request, *backend, capacity);
            const auto passes =
                std::ranges::find(timing.counts, "passes", &std::pair<std::string, double>::first);
            REQUIRE(passes != timing.counts.end());
            CHECK(passes->second > double(pairs.size()));
            for (std::size_t p = 0; p < pairs.size(); ++p)
                for (std::size_t i = 0; i < nslots; ++i) {
                    REQUIRE(std::abs(split[p].values[i] - measured[p].values[i]) <= 1e-12);
                    REQUIRE(std::abs(split[p].fock_values[i] - measured[p].fock_values[i]) <=
                            1e-12);
                }
        }
        const std::array<std::pair<const std::vector<double>*, const std::vector<double>*>, 3>
            states{std::pair{&bra_psi, &ket_psi}, std::pair{&ket_psi, &bra_psi},
                   std::pair{&ket_psi, &ket_psi}};
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            CAPTURE(p);
            const auto& [b, kt] = states[p];
            double worst = 0.0, largest = 0.0;
            for (unsigned rank = 1U; rank <= 3U; ++rank) {
                const auto expected = direct_transition(*b, *kt, c.k, original_to_internal, rank);
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    worst = std::max(
                        worst, std::abs(measured[p].values[base[rank - 1U] + i] - expected[i]));
                    largest = std::max(largest, std::abs(expected[i]));
                }
            }
            REQUIRE(largest > 1.0e-3);
            REQUIRE(worst < 3.0e-9);
            // F3 = <O F> - (e_u + e_x + e_z) <O> against sum_w e_w Gamma4[..., w, w].
            const auto four = direct_transition(*b, *kt, c.k, original_to_internal, 4U);
            const auto k = c.k;
            double worst_f = 0.0;
            for (std::size_t flat = 0; flat < k * k * k * k * k * k; ++flat) {
                std::array<std::size_t, 6> a{};
                auto q = flat;
                for (std::size_t i = 6U; i-- > 0U;) {
                    a[i] = q % k;
                    q /= k;
                }
                double expected = 0.0;
                for (std::size_t w = 0; w < k; ++w)
                    expected += energies[w] * four[(flat * k + w) * k + w];
                const auto slot = base[2] + flat;
                const double f3 =
                    measured[p].fock_values[slot] -
                    (energies[a[1]] + energies[a[3]] + energies[a[5]]) * measured[p].values[slot];
                worst_f = std::max(worst_f, std::abs(f3 - expected));
            }
            REQUIRE(worst_f < 3.0e-9);
        }
        // Hermitian: <ket|O|bra> is <bra|O|ket> with every pair transposed.
        const auto k = c.k;
        double hermitian = 0.0;
        for (std::size_t p = 0; p < k; ++p)
            for (std::size_t q = 0; q < k; ++q)
                hermitian = std::max(hermitian, std::abs(measured[0].values[p * k + q] -
                                                         measured[1].values[q * k + p]));
        REQUIRE(hermitian < 1.0e-12);
    }
}

TEST_CASE("transition RDM sweeps reject incompatible wavefunctions",
          "[vibemaquis][rdm][transition][validation]") {
    namespace md = api::measurement_detail;
    const auto singlet = correlated(4U, {0, 4, {}});
    const auto triplet = correlated(4U, {2, 4, {}});
    const auto reordered = correlated(4U, {0, 4, {}}, {}, {1U, 0U, 2U, 3U});
    md::SweepElement e;
    e.rank = 1U;
    const std::array<md::SweepElement, 1> elements{e};
    for (const auto* other : {&triplet, &reordered}) {
        const std::array<md::SweepPair, 1> pairs{md::SweepPair{&singlet, other}};
        REQUIRE_THROWS_AS(md::measure_rdm_sweeps(
                              pairs,
                              {.elements = elements, .nslots = 1U, .engine = {.cpu_threads = 1U}},
                              *api::make_engine({.cpu_threads = 1U})),
                          std::invalid_argument);
    }
}

TEST_CASE("bond spectra preserve stored dimensions and normalized spin weights",
          "[vibemaquis][schmidt-spectrum]") {
    const std::vector<std::size_t> order{2U, 0U, 3U, 1U};
    for (const auto target : {api::ReducedCharge{0, 4, {}}, api::ReducedCharge{1, 3, {}}}) {
        const auto wf = correlated(4U, target, {}, order, 19U, 8U);
        const auto information = api::orb_q_info(wf);
        const auto before = api::rdm1(wf);
        const auto dims = wf.bond_dims();
        REQUIRE(dims.size() == wf.norbitals() - 1U);
        for (const auto threads : {1U, 2U}) {
            const auto spectra = api::schmidt_spectrum(wf, {.cpu_threads = threads});
            REQUIRE(spectra.size() == dims.size());
            for (std::size_t cut = 0U; cut < dims.size(); ++cut) {
                CHECK(dims[cut] <= 8U);
                CHECK(spectra[cut].reduced_dim == dims[cut]);
                double total = 0.0;
                std::size_t reduced = 0U, full = 0U;
                for (const auto& sector : spectra[cut].sectors) {
                    const auto degeneracy = static_cast<std::size_t>(sector.spin_twice + 1);
                    CHECK(std::is_sorted(sector.weights.rbegin(), sector.weights.rend()));
                    reduced += sector.weights.size();
                    full += degeneracy * sector.weights.size();
                    for (const double p : sector.weights) {
                        CHECK(p >= 0.0);
                        total += static_cast<double>(degeneracy) * p;
                    }
                }
                CHECK(total == Catch::Approx(1.0).margin(1e-12));
                CHECK(reduced == dims[cut]);
                CHECK(full == spectra[cut].full_dim);
            }
            CHECK(spectra.front().entropy ==
                  Catch::Approx(information.s1().values()[order.front()]).margin(1e-10));
            if (target.spin_twice == 0)
                CHECK(spectra.back().entropy ==
                      Catch::Approx(information.s1().values()[order.back()]).margin(1e-10));
        }
        const auto after = api::rdm1(wf);
        CHECK(std::ranges::equal(before.values(), after.values()));
        CHECK(wf.bond_dims() == dims);
    }
}

TEST_CASE("bond spectra distinguish charge products from spin-coupled D1 states",
          "[vibemaquis][schmidt-spectrum]") {
    for (const auto& cut : api::schmidt_spectrum(product({2, 0, 2, 0}))) {
        CHECK(cut.reduced_dim == 1U);
        CHECK(cut.full_dim == 1U);
        CHECK(std::abs(cut.entropy) < 1e-12);
    }
    const auto singlet = api::schmidt_spectrum(product({1, 1}, {1, 0}));
    REQUIRE(singlet.size() == 1U);
    CHECK(singlet[0].reduced_dim == 1U);
    CHECK(singlet[0].full_dim == 2U);
    CHECK(singlet[0].entropy == Catch::Approx(std::log(2.0)).margin(1e-12));
    CHECK(api::schmidt_spectrum(product({2})).empty());
}

TEST_CASE("bond spectra reject invalid numerical states and measurement contention",
          "[vibemaquis][schmidt-spectrum]") {
    auto wf = product({2, 0});
    const auto invalid = mutate_su2(wf, [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state).sites.front().scale(0.0);
    });
    CHECK_THROWS_AS(api::schmidt_spectrum(invalid), std::runtime_error);
    const auto nonfinite = mutate_su2(wf, [](auto& capture) {
        std::get<api::dmrg_detail::Su2RetainedState>(capture.state)
            .sites.front()
            .scale(std::numeric_limits<double>::infinity());
    });
    CHECK_THROWS_AS(api::schmidt_spectrum(nonfinite), std::runtime_error);
    const auto snapshot = api::detail::WFAccess::snapshot(wf);
    const api::dmrg_detail::MeasurementLease lease(snapshot.measurement_mutex());
    CHECK_THROWS_AS(api::schmidt_spectrum(wf), std::runtime_error);
    const auto moved = std::move(wf);
    CHECK(wf.bond_dims().empty()); // NOLINT(bugprone-use-after-move): moved-from contract
    CHECK_THROWS_AS(api::schmidt_spectrum(wf), std::invalid_argument);
    CHECK(moved.bond_dims() == std::vector<std::size_t>{1U});
}

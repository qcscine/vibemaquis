#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "io/direct_integrals.hpp"
#include "io/fcidump.hpp"
#include "io/integral_identity.hpp"
#include "linalg/dense_matrix.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"
#include "vibemaquis_dense_test_utils.hpp"

#include <catch2/catch_test_macros.hpp>

#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <string_view>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <limits>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using Catch::Matchers::WithinAbs;
using vibemaquis::dmrg_detail::canonicalize_direct_integrals;
using vibemaquis::dmrg_detail::direct_pair_index;
using vibemaquis::dmrg_detail::DirectEriLayout;
using vibemaquis::dmrg_detail::DirectIntegralInput;
using vibemaquis::dmrg_detail::StridedDoubleView;

namespace {

using Index4 = std::array<std::size_t, 4>;

std::pair<std::size_t, std::size_t> decode_pair(std::size_t packed) {
    std::size_t a = 0;
    while ((a + 1U) * (a + 2U) / 2U <= packed)
        ++a;
    return {a, packed - a * (a + 1U) / 2U};
}

std::array<Index4, 8> orbit(std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
    return {{{i, j, k, l},
             {j, i, k, l},
             {i, j, l, k},
             {j, i, l, k},
             {k, l, i, j},
             {l, k, i, j},
             {k, l, j, i},
             {l, k, j, i}}};
}

std::size_t full_index(std::size_t n, const Index4& x) {
    return ((x[0] * n + x[1]) * n + x[2]) * n + x[3];
}

struct IntegralCorpus {
    std::size_t n = 3;
    std::size_t npair = n * (n + 1U) / 2U;
    std::size_t n8 = npair * (npair + 1U) / 2U;
    std::vector<double> h1_c = std::vector<double>(n * n, 0.0);
    std::vector<double> h1_f = std::vector<double>(n * n, 0.0);
    std::vector<double> full = std::vector<double>(n * n * n * n, 0.0);
    std::vector<double> four = std::vector<double>(npair * npair, 0.0);
    std::vector<double> eight = std::vector<double>(n8, 0.0);

    IntegralCorpus() {
        for (std::size_t packed = 0; packed < npair; ++packed) {
            const auto [a, b] = decode_pair(packed);
            // Binary rationals keep this identity fixture independent of
            // compiler contraction and constant-folding choices.
            const double value =
                packed == 0U ? -0.0 : static_cast<double>(static_cast<int>(packed) - 6) / 8.0;
            h1_c[b * n + a] = h1_c[a * n + b] = value;
            h1_f[b + a * n] = h1_f[a + b * n] = value;
        }
        std::size_t packed8 = 0;
        for (std::size_t high = 0; high < npair; ++high) {
            const auto [i, j] = decode_pair(high);
            for (std::size_t low = 0; low <= high; ++low, ++packed8) {
                const auto [k, l] = decode_pair(low);
                const double value =
                    packed8 == 0U ? -0.0 : static_cast<double>(packed8 + 1U) / 256.0;
                eight[packed8] = value;
                four[low * npair + high] = value;
                four[high * npair + low] = value;
                for (const auto& x : orbit(i, j, k, l))
                    full[full_index(n, x)] = value;
            }
        }
    }
};

StridedDoubleView h1_view(const IntegralCorpus& data, bool fortran) {
    return {fortran ? static_cast<const void*>(data.h1_f.data())
                    : static_cast<const void*>(data.h1_c.data()),
            {data.n, data.n},
            fortran ? std::vector<std::int64_t>{8, static_cast<std::int64_t>(8 * data.n)}
                    : std::vector<std::int64_t>{static_cast<std::int64_t>(8 * data.n), 8},
            true,
            data.n * data.n * sizeof(double)};
}

StridedDoubleView eri_view(const IntegralCorpus& data, DirectEriLayout layout) {
    if (layout == DirectEriLayout::full)
        return {data.full.data(),
                {data.n, data.n, data.n, data.n},
                {static_cast<std::int64_t>(8 * data.n * data.n * data.n),
                 static_cast<std::int64_t>(8 * data.n * data.n),
                 static_cast<std::int64_t>(8 * data.n), 8},
                false,
                data.n * data.n * data.n * data.n * sizeof(double)};
    if (layout == DirectEriLayout::fourfold)
        return {data.four.data(),
                {data.npair, data.npair},
                {static_cast<std::int64_t>(8 * data.npair), 8},
                true,
                data.npair * data.npair * sizeof(double)};
    return {data.eight.data(), {data.n8}, {8}, true, data.n8 * sizeof(double)};
}

DirectIntegralInput direct_input(const IntegralCorpus& data, DirectEriLayout layout,
                                 bool fortran_h1 = false) {
    DirectIntegralInput input;
    input.norb = data.n;
    input.nelec = 2;
    input.ms2 = 0;
    input.orbsym.assign(data.n, 1);
    input.ecore = 0.375;
    input.group_name = "c1";
    input.target_spin_twice = 0;
    input.h1e = h1_view(data, fortran_h1);
    input.eri = eri_view(data, layout);
    return input;
}

std::string corpus_fcidump(const IntegralCorpus& data) {
    std::ostringstream out;
    out << "&FCI NORB=" << data.n << ", NELEC=2, MS2=0, ORBSYM=1,1,1, ISYM=1 &END\n"
        << std::setprecision(17);
    for (std::size_t packed = 0; packed < data.npair; ++packed) {
        const auto [a, b] = decode_pair(packed);
        out << data.h1_c[b * data.n + a] << ' ' << b + 1U << ' ' << a + 1U << " 0 0\n";
    }
    std::size_t packed8 = 0;
    for (std::size_t high = 0; high < data.npair; ++high) {
        const auto [i, j] = decode_pair(high);
        for (std::size_t low = 0; low <= high; ++low, ++packed8) {
            const auto [k, l] = decode_pair(low);
            out << data.eight[packed8] << ' ' << i + 1U << ' ' << j + 1U << ' ' << k + 1U << ' '
                << l + 1U << '\n';
        }
    }
    out << "0.375 0 0 0 0\n";
    return out.str();
}

void require_same_integrals(const vibemaquis::FcidumpData& lhs,
                            const vibemaquis::FcidumpData& rhs) {
    REQUIRE(lhs.norb == rhs.norb);
    REQUIRE(lhs.nelec == rhs.nelec);
    REQUIRE(lhs.ms2 == rhs.ms2);
    REQUIRE(lhs.orbsym == rhs.orbsym);
    REQUIRE(lhs.core_energy == rhs.core_energy);
    for (std::size_t i = 0; i < lhs.norb; ++i)
        for (std::size_t j = 0; j < lhs.norb; ++j)
            REQUIRE(lhs.one_body(i, j) == rhs.one_body(i, j));
    REQUIRE(lhs.two_body.data == rhs.two_body.data);
}

int apply_car(std::size_t& state, std::size_t spinor, bool create) {
    const std::size_t mask = std::size_t{1} << spinor;
    const bool occupied = (state & mask) != 0U;
    if (occupied == create)
        return 0;
    const int sign = (std::popcount(state & (mask - 1U)) & 1U) ? -1 : 1;
    state = create ? state | mask : state & ~mask;
    return sign;
}

// Test-owned bitstring CAR oracle.  This expected path consumes the raw corpus
// and never calls production lowering, MPO construction, or local operators.
vibemaquis::DenseMatrix<double>
independent_hamiltonian(const IntegralCorpus& raw, std::span<const vibemaquis::PG> irreps,
                        double one_body_scale = 1.0, double two_body_scale = 1.0,
                        double core_shift = 0.0, bool suppress_fermion_sign = false) {
    const auto dim = vibemaquis_test::fock_dimension(raw.n);
    vibemaquis::DenseMatrix<double> matrix(dim, dim);
    matrix.fill(0.0);
    for (std::size_t column = 0; column < dim; ++column) {
        matrix(column, column) += 0.375 + core_shift;
        for (std::size_t p = 0; p < raw.n; ++p)
            for (std::size_t q = 0; q < raw.n; ++q) {
                if (irreps[p] + irreps[q] != vibemaquis::PG{0})
                    continue;
                for (std::size_t spin = 0; spin < 2U; ++spin) {
                    std::size_t target = column;
                    int sign = apply_car(target, 2U * q + spin, false);
                    if (sign)
                        sign *= apply_car(target, 2U * p + spin, true);
                    if (sign)
                        matrix(target, column) += one_body_scale * sign * raw.h1_c[p * raw.n + q];
                }
            }
        for (std::size_t p = 0; p < raw.n; ++p)
            for (std::size_t q = 0; q < raw.n; ++q)
                for (std::size_t r = 0; r < raw.n; ++r)
                    for (std::size_t s = 0; s < raw.n; ++s) {
                        if (irreps[p] + irreps[q] + irreps[r] + irreps[s] != vibemaquis::PG{0})
                            continue;
                        const double value = raw.full[full_index(raw.n, {p, q, r, s})];
                        for (std::size_t sigma = 0; sigma < 2U; ++sigma)
                            for (std::size_t tau = 0; tau < 2U; ++tau) {
                                std::size_t target = column;
                                int sign = apply_car(target, 2U * q + sigma, false);
                                if (sign)
                                    sign *= apply_car(target, 2U * s + tau, false);
                                if (sign)
                                    sign *= apply_car(target, 2U * r + tau, true);
                                if (sign)
                                    sign *= apply_car(target, 2U * p + sigma, true);
                                if (sign)
                                    matrix(target, column) += 0.5 * two_body_scale *
                                                              (suppress_fermion_sign ? 1.0 : sign) *
                                                              value;
                            }
                    }
    }
    return matrix;
}

vibemaquis::DenseMatrix<double> production_hamiltonian(const vibemaquis::FcidumpData& integrals,
                                                       std::span<const vibemaquis::PG> irreps) {
    return vibemaquis_test::dense_tagged_terms(irreps,
                                               vibemaquis::lower_integrals(integrals, irreps));
}

void require_same_matrix(const vibemaquis::DenseMatrix<double>& actual,
                         const vibemaquis::DenseMatrix<double>& expected,
                         double tolerance = 3.0e-12) {
    REQUIRE(actual.rows() == expected.rows());
    REQUIRE(actual.cols() == expected.cols());
    for (std::size_t row = 0; row < actual.rows(); ++row)
        for (std::size_t column = 0; column < actual.cols(); ++column)
            REQUIRE_THAT(actual(row, column), WithinAbs(expected(row, column), tolerance));
}

bool matrices_differ(const vibemaquis::DenseMatrix<double>& lhs,
                     const vibemaquis::DenseMatrix<double>& rhs, double tolerance = 1.0e-10) {
    for (std::size_t row = 0; row < lhs.rows(); ++row)
        for (std::size_t column = 0; column < lhs.cols(); ++column)
            if (std::abs(lhs(row, column) - rhs(row, column)) > tolerance)
                return true;
    return false;
}

IntegralCorpus correlated_cas22_corpus() {
    IntegralCorpus data;
    data.n = 2;
    data.npair = 3;
    data.n8 = 6;
    data.h1_c = {-1.2, 0.0, 0.0, -0.6};
    data.h1_f = data.h1_c;
    data.eight = {0.70, 0.0, 0.18, 0.25, 0.0, 0.50};
    data.four.assign(9, 0.0);
    data.full.assign(16, 0.0);
    std::size_t packed8 = 0;
    for (std::size_t high = 0; high < data.npair; ++high) {
        const auto [i, j] = decode_pair(high);
        for (std::size_t low = 0; low <= high; ++low, ++packed8) {
            const auto [k, l] = decode_pair(low);
            const double value = data.eight[packed8];
            data.four[low * data.npair + high] = value;
            data.four[high * data.npair + low] = value;
            for (const auto& x : orbit(i, j, k, l))
                data.full[full_index(data.n, x)] = value;
        }
    }
    return data;
}

std::string correlated_cas22_fcidump(double ecore = 0.31) {
    const auto data = correlated_cas22_corpus();
    std::ostringstream out;
    out << "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,2, ISYM=1 &END\n" << std::setprecision(17);
    for (std::size_t p = 0; p < data.n; ++p)
        out << data.h1_c[p * data.n + p] << ' ' << p + 1U << ' ' << p + 1U << " 0 0\n";
    std::size_t packed8 = 0;
    for (std::size_t high = 0; high < data.npair; ++high) {
        const auto [i, j] = decode_pair(high);
        for (std::size_t low = 0; low <= high; ++low, ++packed8) {
            if (data.eight[packed8] == 0.0)
                continue;
            const auto [k, l] = decode_pair(low);
            out << data.eight[packed8] << ' ' << i + 1U << ' ' << j + 1U << ' ' << k + 1U << ' '
                << l + 1U << '\n';
        }
    }
    out << ecore << " 0 0 0 0\n";
    return out.str();
}

vibemaquis::DMRGOpts cas22_request() {
    vibemaquis::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    request.sector = vibemaquis::Su2Sector{0};
    request.max_bond_dims = {4};
    request.max_sweeps = 4;

    request.energy_tol = 1.0e-11;
    request.davidson_max_iterations = 48;
    request.davidson_tol = 1.0e-12;

    return request;
}

vibemaquis::dmrg_detail::ParsedInput cas22_direct(double ecore = 0.31) {
    const auto data = correlated_cas22_corpus();
    auto input = direct_input(data, DirectEriLayout::eightfold);
    input.orbsym = {1, 2};
    input.ecore = ecore;
    input.group_name = "c2";
    return canonicalize_direct_integrals(input);
}

vibemaquis::RDM12 require_rdms(const vibemaquis::WF& state) {
    auto result = vibemaquis::rdm12(state);
    REQUIRE(result.rdm1.valid());
    REQUIRE(result.rdm2.valid());
    REQUIRE(result.rdm1.particle_rank() == 1U);
    REQUIRE(result.rdm2.particle_rank() == 2U);
    REQUIRE(result.rdm1.norbitals() == 2U);
    REQUIRE(result.rdm2.norbitals() == 2U);
    REQUIRE(result.rdm1.shape().size() == 2U);
    REQUIRE(std::all_of(result.rdm1.shape().begin(), result.rdm1.shape().end(),
                        [](std::size_t extent) { return extent == 2U; }));
    REQUIRE(result.rdm2.shape().size() == 4U);
    REQUIRE(std::all_of(result.rdm2.shape().begin(), result.rdm2.shape().end(),
                        [](std::size_t extent) { return extent == 2U; }));
    REQUIRE(result.rdm1.values().size() == 4U);
    REQUIRE(result.rdm2.values().size() == 16U);
    return result;
}

void require_same_rdms(const vibemaquis::WF& lhs, const vibemaquis::WF& rhs,
                       double tolerance = 0.0) {
    const auto a = require_rdms(lhs);
    const auto b = require_rdms(rhs);
    REQUIRE(a.rdm1.shape().size() == b.rdm1.shape().size());
    REQUIRE(std::equal(a.rdm1.shape().begin(), a.rdm1.shape().end(), b.rdm1.shape().begin()));
    REQUIRE(a.rdm2.shape().size() == b.rdm2.shape().size());
    REQUIRE(std::equal(a.rdm2.shape().begin(), a.rdm2.shape().end(), b.rdm2.shape().begin()));
    for (std::size_t i = 0; i < a.rdm1.values().size(); ++i)
        REQUIRE_THAT(a.rdm1.values()[i], WithinAbs(b.rdm1.values()[i], tolerance));
    for (std::size_t i = 0; i < a.rdm2.values().size(); ++i)
        REQUIRE_THAT(a.rdm2.values()[i], WithinAbs(b.rdm2.values()[i], tolerance));
}

void require_same_run_science(const vibemaquis::DMRGResult& lhs,
                              const vibemaquis::DMRGResult& rhs) {
    REQUIRE(lhs.status == rhs.status);
    REQUIRE(vibemaquis::succeeded(lhs.status) == vibemaquis::succeeded(rhs.status));
    REQUIRE(lhs.symmetry == rhs.symmetry);
    REQUIRE(lhs.roots.size() == 1U);
    REQUIRE(rhs.roots.size() == 1U);
    const auto& a = lhs.roots.front();
    const auto& b = rhs.roots.front();
    REQUIRE(a.energy == b.energy);
    REQUIRE(a.norm == b.norm);
    REQUIRE(a.updates.size() == b.updates.size());
    REQUIRE(a.sweeps.size() == b.sweeps.size());
    REQUIRE(a.physical_h_napplies == b.physical_h_napplies);
    for (std::size_t i = 0; i < a.updates.size(); ++i) {
        REQUIRE(a.updates[i].physical_h_napplies == b.updates[i].physical_h_napplies);
        REQUIRE(a.updates[i].nsolves == b.updates[i].nsolves);
    }
    REQUIRE(a.wf->valid());
    REQUIRE(b.wf->valid());
    REQUIRE(a.wf->norbitals() == 2U);
    REQUIRE(b.wf->norbitals() == 2U);
    REQUIRE(a.wf->symmetry() == b.wf->symmetry());
    require_same_rdms(*a.wf, *b.wf);
}

double reconstruct_energy(const IntegralCorpus& raw, double ecore, const vibemaquis::RDM12& rdms) {
    double energy = ecore;
    for (std::size_t p = 0; p < raw.n; ++p)
        for (std::size_t q = 0; q < raw.n; ++q)
            energy += raw.h1_c[p * raw.n + q] * rdms.rdm1.values()[p * raw.n + q];
    for (std::size_t p = 0; p < raw.n; ++p)
        for (std::size_t q = 0; q < raw.n; ++q)
            for (std::size_t r = 0; r < raw.n; ++r)
                for (std::size_t s = 0; s < raw.n; ++s)
                    energy += 0.5 * raw.full[full_index(raw.n, {p, q, r, s})] *
                              rdms.rdm2.values()[full_index(raw.n, {p, q, r, s})];
    return energy;
}

void require_no_state_or_rdm(const vibemaquis::DMRGResult& failed) {
    for (const auto& root : failed.roots)
        REQUIRE_FALSE(root.wf.has_value());
}

} // namespace

vibemaquis::DMRGResult run_prepared(const vibemaquis::DMRGOpts& request,
                                    vibemaquis::dmrg_detail::ParsedInput&& input) {
    return [&] {
        auto opts = request;
        vibemaquis::detail::DMRGFrontendAccess::attach_direct_input(opts, std::move(input));
        return vibemaquis::run(opts);
    }();
}

TEST_CASE("direct integral layouts canonicalize exactly to FCIDUMP ownership and action",
          "[vibemaquis][direct-integrals][layout]") {
    IntegralCorpus corpus;
    const auto parsed = vibemaquis::dmrg_detail::parse_fcidump(corpus_fcidump(corpus));
    const std::vector<vibemaquis::PG> c1_irreps(corpus.n);
    const auto oracle = independent_hamiltonian(corpus, c1_irreps);
    require_same_matrix(production_hamiltonian(parsed.integrals, c1_irreps), oracle);
    for (const auto layout :
         {DirectEriLayout::full, DirectEriLayout::fourfold, DirectEriLayout::eightfold}) {
        for (const bool fortran : {false, true}) {
            const auto result =
                canonicalize_direct_integrals(direct_input(corpus, layout, fortran));
            require_same_integrals(result.integrals, parsed.integrals);
            require_same_matrix(production_hamiltonian(result.integrals, c1_irreps), oracle);
            REQUIRE(result.integrals.core_energy == 0.375);
            REQUIRE(std::all_of(result.integrals.one_body.data(),
                                result.integrals.one_body.data() + 9,
                                [](double x) { return x != 0.0 || !std::signbit(x); }));
            REQUIRE(std::all_of(result.integrals.two_body.data.begin(),
                                result.integrals.two_body.data.end(),
                                [](double x) { return x != 0.0 || !std::signbit(x); }));
        }
    }
}

TEST_CASE("raw CAR oracle pins signs coefficients core and nontrivial PG sectors",
          "[vibemaquis][direct-integrals][action-oracle]") {
    IntegralCorpus corpus;
    const std::array<vibemaquis::PG, 3> irreps{vibemaquis::PG{0}, vibemaquis::PG{1},
                                               vibemaquis::PG{1}};
    const auto expected = independent_hamiltonian(corpus, irreps);
    const auto parsed = vibemaquis::dmrg_detail::parse_fcidump(corpus_fcidump(corpus));
    require_same_matrix(production_hamiltonian(parsed.integrals, irreps), expected);
    for (const auto layout :
         {DirectEriLayout::full, DirectEriLayout::fourfold, DirectEriLayout::eightfold}) {
        auto input = direct_input(corpus, layout);
        input.group_name = "c2";
        input.orbsym = {1, 2, 2};
        const auto direct = canonicalize_direct_integrals(input);
        require_same_matrix(production_hamiltonian(direct.integrals, irreps), expected);
    }

    REQUIRE(matrices_differ(expected, independent_hamiltonian(corpus, irreps, -1.0, 1.0, 0.0)));
    REQUIRE(matrices_differ(expected, independent_hamiltonian(corpus, irreps, 1.0, 2.0, 0.0)));
    REQUIRE(matrices_differ(expected, independent_hamiltonian(corpus, irreps, 1.0, 1.0, 0.125)));
    REQUIRE(
        matrices_differ(expected, independent_hamiltonian(corpus, irreps, 1.0, 1.0, 0.0, true)));

    bool nontrivial_sector_action = false;
    for (std::size_t column = 0; column < expected.cols(); ++column) {
        vibemaquis::PG column_pg{};
        const auto digits = vibemaquis_test::digits(column, corpus.n);
        for (std::size_t site = 0; site < corpus.n; ++site)
            if (digits[site] == 1 || digits[site] == 2)
                column_pg = column_pg + irreps[site];
        for (std::size_t row = 0; row < expected.rows(); ++row) {
            vibemaquis::PG row_pg{};
            const auto row_digits = vibemaquis_test::digits(row, corpus.n);
            for (std::size_t site = 0; site < corpus.n; ++site)
                if (row_digits[site] == 1 || row_digits[site] == 2)
                    row_pg = row_pg + irreps[site];
            if (row_pg != column_pg)
                REQUIRE_THAT(expected(row, column), WithinAbs(0.0, 3.0e-12));
            else if (column_pg == vibemaquis::PG{1} && row != column &&
                     std::abs(expected(row, column)) > 1.0e-8)
                nontrivial_sector_action = true;
        }
    }
    REQUIRE(nontrivial_sector_action);
}

TEST_CASE("direct integral pair formula and mutations are lethal",
          "[vibemaquis][direct-integrals][mutation]") {
    REQUIRE(direct_pair_index(0, 0) == 0U);
    REQUIRE(direct_pair_index(1, 0) == 1U);
    REQUIRE(direct_pair_index(1, 1) == 2U);
    REQUIRE(direct_pair_index(2, 0) == 3U);
    REQUIRE(direct_pair_index(2, 1) == 4U);
    REQUIRE(direct_pair_index(2, 2) == 5U);

    IntegralCorpus corpus;
    const auto baseline =
        canonicalize_direct_integrals(direct_input(corpus, DirectEriLayout::eightfold));

    auto factor = corpus;
    factor.eight[7] *= 2.0;
    const auto factored =
        canonicalize_direct_integrals(direct_input(factor, DirectEriLayout::eightfold));
    REQUIRE(factored.integrals.two_body.data != baseline.integrals.two_body.data);

    auto swapped = corpus;
    std::swap(swapped.eight[direct_pair_index(4, 1)], swapped.eight[direct_pair_index(5, 1)]);
    const auto swapped_result =
        canonicalize_direct_integrals(direct_input(swapped, DirectEriLayout::eightfold));
    REQUIRE(swapped_result.integrals.two_body.data != baseline.integrals.two_body.data);

    auto omitted_exchange = corpus;
    omitted_exchange.four[1] += 1.0e-4;
    REQUIRE_THROWS(
        canonicalize_direct_integrals(direct_input(omitted_exchange, DirectEriLayout::fourfold)));

    auto physicists = corpus;
    for (std::size_t i = 0; i < corpus.n; ++i)
        for (std::size_t j = 0; j < corpus.n; ++j)
            for (std::size_t k = 0; k < corpus.n; ++k)
                for (std::size_t l = 0; l < corpus.n; ++l)
                    physicists.full[((i * corpus.n + j) * corpus.n + k) * corpus.n + l] =
                        corpus.full[((i * corpus.n + k) * corpus.n + j) * corpus.n + l];
    REQUIRE_THROWS(canonicalize_direct_integrals(direct_input(physicists, DirectEriLayout::full)));

    auto plus_zero = corpus;
    plus_zero.h1_c[0] = plus_zero.h1_f[0] = 0.0;
    plus_zero.eight[0] = 0.0;
    const auto zero =
        canonicalize_direct_integrals(direct_input(plus_zero, DirectEriLayout::eightfold));
    require_same_integrals(zero.integrals, baseline.integrals);
}

TEST_CASE("direct integral validation pins ranks extents finite values and tolerance",
          "[vibemaquis][direct-integrals][validation]") {
    IntegralCorpus corpus;
    auto throws = [&](const DirectIntegralInput& input) {
        REQUIRE_THROWS(canonicalize_direct_integrals(input));
    };

    auto h1_conflict = corpus;
    h1_conflict.h1_c[1] += 1.0e-6;
    throws(direct_input(h1_conflict, DirectEriLayout::eightfold));
    auto full_conflict = corpus;
    full_conflict.full[full_index(corpus.n, {1, 0, 0, 0})] += 1.0e-6;
    throws(direct_input(full_conflict, DirectEriLayout::full));
    auto four_conflict = corpus;
    four_conflict.four[1] += 1.0e-6;
    throws(direct_input(four_conflict, DirectEriLayout::fourfold));

    for (const double delta : {0.5e-12, 1.0e-12}) {
        auto close_h1 = corpus;
        close_h1.h1_c[1] = 0.0;
        close_h1.h1_c[3] = delta;
        const auto accepted =
            canonicalize_direct_integrals(direct_input(close_h1, DirectEriLayout::eightfold));
        REQUIRE(accepted.integrals.one_body(0, 1) == 0.0);
        REQUIRE(accepted.integrals.one_body(1, 0) == 0.0);

        auto close_full = corpus;
        for (const auto& x : orbit(1, 0, 0, 0))
            close_full.full[full_index(corpus.n, x)] = 0.0;
        close_full.full[full_index(corpus.n, {1, 0, 0, 0})] = delta;
        const auto full_accepted =
            canonicalize_direct_integrals(direct_input(close_full, DirectEriLayout::full));
        REQUIRE(full_accepted.integrals.two_body(0, 0, 0, 1) == 0.0);

        auto close_four = corpus;
        close_four.four[1] = 0.0;
        close_four.four[corpus.npair] = delta;
        const auto four_accepted =
            canonicalize_direct_integrals(direct_input(close_four, DirectEriLayout::fourfold));
        REQUIRE(four_accepted.integrals.two_body(0, 0, 0, 1) == 0.0);
    }
    const double outside = std::nextafter(1.0e-12, std::numeric_limits<double>::infinity());
    auto outside_h1 = corpus;
    outside_h1.h1_c[1] = 0.0;
    outside_h1.h1_c[3] = outside;
    throws(direct_input(outside_h1, DirectEriLayout::eightfold));
    auto outside_full = corpus;
    for (const auto& x : orbit(1, 0, 0, 0))
        outside_full.full[full_index(corpus.n, x)] = 0.0;
    outside_full.full[full_index(corpus.n, {1, 0, 0, 0})] = outside;
    throws(direct_input(outside_full, DirectEriLayout::full));
    auto outside_four = corpus;
    outside_four.four[1] = 0.0;
    outside_four.four[corpus.npair] = outside;
    throws(direct_input(outside_four, DirectEriLayout::fourfold));

    auto nonfinite_h1 = corpus;
    nonfinite_h1.h1_c[0] = std::numeric_limits<double>::infinity();
    throws(direct_input(nonfinite_h1, DirectEriLayout::eightfold));
    auto nonfinite_full = corpus;
    nonfinite_full.full[0] = std::numeric_limits<double>::quiet_NaN();
    throws(direct_input(nonfinite_full, DirectEriLayout::full));
    auto nonfinite_four = corpus;
    nonfinite_four.four[0] = std::numeric_limits<double>::infinity();
    throws(direct_input(nonfinite_four, DirectEriLayout::fourfold));
    auto nonfinite_eight = corpus;
    nonfinite_eight.eight[2] = std::numeric_limits<double>::infinity();
    throws(direct_input(nonfinite_eight, DirectEriLayout::eightfold));
    auto reject_input = [&](DirectEriLayout layout, auto&& mutate) {
        auto input = direct_input(corpus, layout);
        mutate(input);
        throws(input);
    };
    using Input = DirectIntegralInput;
    reject_input(DirectEriLayout::eightfold,
                 [](Input& x) { x.ecore = std::numeric_limits<double>::quiet_NaN(); });
    reject_input(DirectEriLayout::eightfold, [&](Input& x) {
        x.h1e.shape = {corpus.n * corpus.n};
        x.h1e.byte_strides = {8};
    });
    reject_input(DirectEriLayout::eightfold, [](Input& x) { x.h1e.byte_length -= sizeof(double); });
    reject_input(DirectEriLayout::eightfold, [](Input& x) { x.h1e.byte_strides = {-24, 8}; });
    reject_input(DirectEriLayout::eightfold, [](Input& x) { x.h1e.byte_strides = {8, 8}; });
    reject_input(DirectEriLayout::full, [&](Input& x) {
        x.eri.shape = {corpus.n, corpus.n, corpus.n};
        x.eri.byte_strides = {72, 24, 8};
    });
    reject_input(DirectEriLayout::fourfold,
                 [&](Input& x) { x.eri.shape = {corpus.npair, corpus.npair + 1U}; });
    reject_input(DirectEriLayout::eightfold, [&](Input& x) { x.eri.shape = {corpus.n8 + 1U}; });
    for (const auto layout :
         {DirectEriLayout::full, DirectEriLayout::fourfold, DirectEriLayout::eightfold})
        reject_input(layout, [](Input& x) { x.eri.byte_length -= sizeof(double); });
    reject_input(DirectEriLayout::fourfold, [](Input& x) { x.eri.byte_strides = {8, 8}; });
    reject_input(DirectEriLayout::eightfold, [](Input& x) { x.norb = 33; });
    reject_input(DirectEriLayout::eightfold, [&](Input& x) {
        x.h1e.data = reinterpret_cast<const std::byte*>(corpus.h1_c.data()) + 1;
    });
    reject_input(DirectEriLayout::eightfold, [](Input& x) { x.group_name = "D2h"; });
    for (const int orbsym : {0, 9})
        reject_input(DirectEriLayout::eightfold, [=](Input& x) { x.orbsym[0] = orbsym; });
}

TEST_CASE("direct integral semantic validation gaps have stable diagnostics",
          "[vibemaquis][direct-integrals][validation]") {
    IntegralCorpus corpus;
    using Mutate = void (*)(DirectIntegralInput&);
    struct InvalidInput {
        const char* name;
        DirectEriLayout layout;
        Mutate mutate;
        const char* diagnostic;
    };
    const std::array cases{
        InvalidInput{"null pointer", DirectEriLayout::eightfold,
                     [](auto& input) { input.h1e.data = nullptr; }, "h1e buffer pointer is null"},
        InvalidInput{"malformed shape/stride rank", DirectEriLayout::eightfold,
                     [](auto& input) { input.h1e.byte_strides.pop_back(); },
                     "h1e shape/stride rank is malformed"},
        InvalidInput{"zero extent", DirectEriLayout::eightfold,
                     [](auto& input) { input.h1e.shape[1] = 0U; }, "h1e buffer has an empty axis"},
        InvalidInput{"zero NORB", DirectEriLayout::eightfold, [](auto& input) { input.norb = 0U; },
                     "direct NORB must be positive"},
        InvalidInput{"NORB beyond int32", DirectEriLayout::eightfold,
                     [](auto& input) {
                         input.norb =
                             static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) +
                             1U;
                     },
                     "direct NORB exceeds the internal charge representation"},
        InvalidInput{"negative NELEC", DirectEriLayout::eightfold,
                     [](auto& input) { input.nelec = -1; },
                     "direct NELEC is outside the active-space range"},
        InvalidInput{"NELEC beyond active space", DirectEriLayout::eightfold,
                     [](auto& input) { input.nelec = 7; },
                     "direct NELEC is outside the active-space range"},
        InvalidInput{"negative target spin", DirectEriLayout::eightfold,
                     [](auto& input) { input.target_spin_twice = -1; },
                     "direct target spin must be nonnegative"},
        InvalidInput{"invalid full ERI final stride", DirectEriLayout::full,
                     [](auto& input) { input.eri.byte_strides.back() = 16; },
                     "full ERI must be nonoverlapping C-contiguous"},
        InvalidInput{"invalid eightfold ERI stride", DirectEriLayout::eightfold,
                     [](auto& input) { input.eri.byte_strides.front() = 16; },
                     "eightfold ERI must be contiguous"},
    };

    auto require_validation_error = [](auto&& operation, std::string_view diagnostic) {
        try {
            operation();
            FAIL("expected direct-integral validation failure");
        } catch (const vibemaquis::dmrg_detail::ValidationError& error) {
            REQUIRE(std::string_view(error.what()).starts_with(diagnostic));
        } catch (const std::exception& error) {
            FAIL("unexpected exception type: " << error.what());
        }
    };
    for (const auto& test : cases) {
        DYNAMIC_SECTION(test.name) {
            auto input = direct_input(corpus, test.layout);
            test.mutate(input);
            require_validation_error([&] { canonicalize_direct_integrals(input); },
                                     test.diagnostic);
        }
    }

    vibemaquis::FcidumpData inaccessible;
    inaccessible.norb = std::numeric_limits<std::size_t>::max();
    require_validation_error(
        [&] { vibemaquis::dmrg_detail::integral_identity(inaccessible, "c1", 0, 1); },
        "identity pair size overflows");
}

TEST_CASE("prepared point-group normalization zeroes only forbidden tolerance noise",
          "[vibemaquis][direct-integrals][prepared][point-group]") {
    auto request = cas22_request();
    constexpr double tolerance = vibemaquis::dmrg_detail::forbidden_integral_zero_tolerance;

    for (const double forbidden : {tolerance, std::nextafter(tolerance, 0.0)}) {
        auto data = correlated_cas22_corpus();
        data.h1_c[1] = data.h1_c[2] = forbidden;
        data.h1_f = data.h1_c;
        data.eight[1] = forbidden; // (10|00), forbidden by C2 XOR.
        auto input = direct_input(data, DirectEriLayout::eightfold);
        input.orbsym = {1, 2};
        input.group_name = "c2";
        input.ecore = 0.31;
        auto prepared = canonicalize_direct_integrals(input);
        const auto result = run_prepared(request, std::move(prepared));
        INFO(result.message);
        REQUIRE(vibemaquis::succeeded(result.status));
    }

    auto conflict = correlated_cas22_corpus();
    conflict.h1_c[1] = conflict.h1_c[2] =
        std::nextafter(tolerance, std::numeric_limits<double>::infinity());
    conflict.h1_f = conflict.h1_c;
    auto conflict_input = direct_input(conflict, DirectEriLayout::eightfold);
    conflict_input.orbsym = {1, 2};
    conflict_input.group_name = "c2";
    conflict_input.ecore = 0.31;
    auto prepared = canonicalize_direct_integrals(conflict_input);
    const auto rejected = run_prepared(request, std::move(prepared));
    REQUIRE(rejected.status == vibemaquis::Status::validation_failed);
    require_no_state_or_rdm(rejected);

    auto eri_conflict = cas22_direct();
    eri_conflict.integrals.two_body(1, 0, 0, 0) =
        std::nextafter(tolerance, std::numeric_limits<double>::infinity());
    const auto eri_rejected = run_prepared(request, std::move(eri_conflict));
    REQUIRE(eri_rejected.status == vibemaquis::Status::validation_failed);
    require_no_state_or_rdm(eri_rejected);
}
TEST_CASE("correlated prepared sessions match FCIDUMP for SU2",
          "[vibemaquis][direct-integrals][prepared][session]") {
    const auto raw = correlated_cas22_corpus();
    for ([[maybe_unused]] const auto symmetry : {vibemaquis::Sym::su2}) {
        auto source_request = cas22_request();
        source_request.sector = vibemaquis::Su2Sector{0};
        const vibemaquis::FcidumpSource source_input =
            vibemaquis::FcidumpText{correlated_cas22_fcidump()};
        const auto source = [&] {
            auto opts = source_request;
            opts.source = source_input;
            return vibemaquis::run(opts);
        }();
        INFO(source.message);
        REQUIRE(vibemaquis::succeeded(source.status));
        auto prepared_request = source_request;

        auto direct = cas22_direct();
        const auto prepared = run_prepared(prepared_request, std::move(direct));
        INFO(prepared.message);
        REQUIRE(vibemaquis::succeeded(prepared.status));
        require_same_run_science(source, prepared);
        REQUIRE(prepared.input.one_body_nrecords == 3U);
        REQUIRE(prepared.input.two_body_nrecords == 6U);
        REQUIRE(prepared.input.orbital_irreps == std::vector<unsigned>{1U, 2U});
        REQUIRE(prepared.input.orbital_order == std::vector<std::size_t>{0U, 1U});

        const auto rdms = require_rdms(*prepared.roots.front().wf);
        REQUIRE_THAT(reconstruct_energy(raw, 0.31, rdms),
                     WithinAbs(*prepared.roots.front().energy, 3.0e-10));

        auto shifted_input = cas22_direct(0.48);
        const auto shifted = run_prepared(prepared_request, std::move(shifted_input));
        INFO(shifted.message);
        REQUIRE(vibemaquis::succeeded(shifted.status));
        REQUIRE_THAT(*shifted.roots.front().energy - *prepared.roots.front().energy,
                     WithinAbs(0.17, 3.0e-11));
        require_same_rdms(*prepared.roots.front().wf, *shifted.roots.front().wf, 3.0e-11);
        const auto shifted_rdms = require_rdms(*shifted.roots.front().wf);
        REQUIRE_THAT(reconstruct_energy(raw, 0.48, shifted_rdms),
                     WithinAbs(*shifted.roots.front().energy, 3.0e-10));

        const std::vector<double> old_one(rdms.rdm1.values().begin(), rdms.rdm1.values().end());
        const auto old_again = vibemaquis::rdm1(*prepared.roots.front().wf);
        REQUIRE(std::equal(old_one.begin(), old_one.end(), old_again.values().begin()));
    }
}
TEST_CASE("independent prepared direct solves overlap and match serial SU2 results",
          "[vibemaquis][direct-integrals][prepared][concurrency]") {
    for ([[maybe_unused]] const auto symmetry : {vibemaquis::Sym::su2}) {
        auto request = cas22_request();
        request.sector = vibemaquis::Su2Sector{0};
        auto serial_input = cas22_direct();
        const auto serial = run_prepared(request, std::move(serial_input));
        REQUIRE(vibemaquis::succeeded(serial.status));

        std::mutex mutex;
        std::condition_variable condition;
        bool entered = false;
        bool release = false;
        auto first_request = request;
        first_request.progress_callback = [&](const auto& event) {
            if (vibemaquis::progress_stage(event) != vibemaquis::ProgressStage::update_complete)
                return;
            std::unique_lock lock(mutex);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&] { return release; });
        };
        auto first_input = cas22_direct();
        vibemaquis::DMRGResult first;
        std::thread worker([&] { first = run_prepared(first_request, std::move(first_input)); });
        {
            std::unique_lock lock(mutex);
            if (!condition.wait_for(lock, std::chrono::seconds(5), [&] { return entered; })) {
                release = true;
                condition.notify_all();
                lock.unlock();
                worker.join();
                FAIL("prepared solve did not reach synchronized update callback");
            }
        }
        auto second_input = cas22_direct();
        const auto second = run_prepared(request, std::move(second_input));
        {
            std::lock_guard lock(mutex);
            release = true;
        }
        condition.notify_all();
        worker.join();

        CAPTURE(static_cast<unsigned>(symmetry));
        require_same_run_science(first, serial);
        require_same_run_science(second, serial);
    }
}

TEST_CASE("prepared input is reusable and failures retain no state",
          "[vibemaquis][direct-integrals][prepared][lifecycle]") {
    auto request = cas22_request();
    auto direct = cas22_direct();
    vibemaquis::detail::DMRGFrontendAccess::attach_direct_input(request, std::move(direct));
    const auto first = vibemaquis::run(request);
    REQUIRE(vibemaquis::succeeded(first.status));
    const auto second = vibemaquis::run(request);
    REQUIRE(vibemaquis::succeeded(second.status));
    REQUIRE(first.roots.front().energy == second.roots.front().energy);
    auto reordered = request;
    reordered.orbital_order = {1, 0};
    const auto reordered_result = vibemaquis::run(reordered);
    REQUIRE(vibemaquis::succeeded(reordered_result.status));
    REQUIRE_THAT(*first.roots.front().energy,
                 WithinAbs(*reordered_result.roots.front().energy, 1.0e-12));

    for ([[maybe_unused]] const auto symmetry : {vibemaquis::Sym::su2}) {
        auto callback_request = request;
        callback_request.sector = vibemaquis::Su2Sector{0};
        callback_request.progress_callback = [](const auto& event) {
            if (vibemaquis::progress_stage(event) == vibemaquis::ProgressStage::update_complete)
                throw std::runtime_error("prepared callback failure");
        };
        auto callback_input = cas22_direct();
        const auto callback = run_prepared(callback_request, std::move(callback_input));
        REQUIRE(callback.status == vibemaquis::Status::runtime_failed);
        require_no_state_or_rdm(callback);
    }

    for ([[maybe_unused]] const auto symmetry : {vibemaquis::Sym::su2}) {
        auto zero_request = request;
        zero_request.sector = vibemaquis::Su2Sector{0};
        zero_request.max_bond_dims = {1};
        zero_request.energy_tol = 1.0e6;

        IntegralCorpus zero_corpus;
        for (auto* values : {&zero_corpus.h1_c, &zero_corpus.h1_f, &zero_corpus.full,
                             &zero_corpus.four, &zero_corpus.eight})
            std::fill(values->begin(), values->end(), 0.0);
        for (std::size_t i = 0U; i < zero_corpus.n; ++i)
            zero_corpus.h1_c[i * zero_corpus.n + i] = zero_corpus.h1_f[i * zero_corpus.n + i] =
                -1.0;
        auto zero_input =
            canonicalize_direct_integrals(direct_input(zero_corpus, DirectEriLayout::eightfold));
        const auto zero = run_prepared(zero_request, std::move(zero_input));
        INFO(static_cast<int>(symmetry));
        INFO(zero.message);
        REQUIRE(zero.status == vibemaquis::Status::converged);
        REQUIRE(vibemaquis::succeeded(zero.status));
        REQUIRE(zero.roots.front().wf->valid());
    }

    vibemaquis::dmrg_detail::CallbackScope callback;
    auto busy_input = cas22_direct();
    const auto busy = run_prepared(request, std::move(busy_input));
    REQUIRE(busy.status == vibemaquis::Status::busy);
    REQUIRE(busy.message == "DMRG calls from a progress callback are not allowed");
    REQUIRE(busy.roots.empty());
}

TEST_CASE("direct integral input accepts NORB 33 with checked sparse ownership",
          "[vibemaquis][direct-integrals][size]") {
    constexpr std::size_t n = 33U;
    constexpr std::size_t npair = n * (n + 1U) / 2U;
    constexpr std::size_t n8 = npair * (npair + 1U) / 2U;
    std::vector<double> h1(n * n, 0.0);
    std::vector<double> eri(n8, 0.0);
    DirectIntegralInput input;
    input.norb = n;
    input.nelec = 2;
    input.ms2 = 0;
    input.orbsym.assign(n, 1);
    input.group_name = "c1";
    input.target_spin_twice = 0;
    input.h1e = {h1.data(),
                 {n, n},
                 {static_cast<std::int64_t>(n * sizeof(double)), 8},
                 true,
                 h1.size() * sizeof(double)};
    input.eri = {eri.data(), {n8}, {8}, true, eri.size() * sizeof(double)};
    const auto canonical = canonicalize_direct_integrals(input);
    REQUIRE(canonical.integrals.norb == n);
    REQUIRE(canonical.integrals.two_body.data.size() == n * n * n * n);
}

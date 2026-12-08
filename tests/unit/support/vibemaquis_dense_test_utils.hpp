#include "generic_mpo_oracle.hpp"
#pragma once

#include "mpo.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <functional>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

namespace vibemaquis_test {

inline bool doubled_triangle(int a, int b, int c) {
    return a >= 0 && b >= 0 && c >= 0 && std::abs(a - b) <= c && c <= a + b &&
           ((a + b + c) & 1) == 0;
}

inline long double factorial(int value) {
    return std::tgamma(static_cast<long double>(value) + 1.0L);
}

// Independent Racah factorial formula.  The dense Fock oracle deliberately
// does not call production triangle/Wigner routines used by fused contraction.
inline double clebsch_gordan(int j1, int m1, int j2, int m2, int j, int m) {
    if (m1 + m2 != m || !doubled_triangle(j1, j2, j) || std::abs(m1) > j1 || std::abs(m2) > j2 ||
        std::abs(m) > j || ((j1 - m1) & 1) != 0 || ((j2 - m2) & 1) != 0 || ((j - m) & 1) != 0)
        return 0.0;

    const std::array triangle_factorials{(j + j1 - j2) / 2, (j - j1 + j2) / 2, (j1 + j2 - j) / 2,
                                         (j1 + j2 + j) / 2 + 1};
    const std::array magnetic_factorials{(j + m) / 2,   (j - m) / 2,   (j1 - m1) / 2,
                                         (j1 + m1) / 2, (j2 - m2) / 2, (j2 + m2) / 2};
    long double prefactor = static_cast<long double>(j + 1);
    prefactor *= factorial(triangle_factorials[0]) * factorial(triangle_factorials[1]) *
                 factorial(triangle_factorials[2]);
    prefactor /= factorial(triangle_factorials[3]);
    for (const int argument : magnetic_factorials)
        prefactor *= factorial(argument);

    long double sum = 0.0L;
    const int maximum_k = (j1 + j2 - j) / 2;
    for (int k = 0; k <= maximum_k; ++k) {
        const std::array denominator_arguments{k,
                                               (j1 + j2 - j) / 2 - k,
                                               (j1 - m1) / 2 - k,
                                               (j2 + m2) / 2 - k,
                                               (j - j2 + m1) / 2 + k,
                                               (j - j1 - m2) / 2 + k};
        if (std::any_of(denominator_arguments.begin(), denominator_arguments.end(),
                        [](int argument) { return argument < 0; }))
            continue;
        long double denominator = 1.0L;
        for (const int argument : denominator_arguments)
            denominator *= factorial(argument);
        sum += (k & 1 ? -1.0L : 1.0L) / denominator;
    }
    return static_cast<double>(std::sqrt(prefactor) * sum);
}

inline std::size_t fock_dimension(std::size_t nsites) {
    if (nsites > 10)
        throw std::invalid_argument("dense vibemaquis test utility is intentionally tiny");
    return std::size_t{1} << (2U * nsites);
}

inline std::vector<int> digits(std::size_t state, std::size_t nsites) {
    std::vector<int> out(nsites);
    for (std::size_t site = 0; site < nsites; ++site)
        out[site] = static_cast<int>((state >> (2U * site)) & 3U);
    return out;
}

inline std::size_t state_index(std::span<const int> local) {
    std::size_t out = 0;
    for (std::size_t site = 0; site < local.size(); ++site)
        out |= static_cast<std::size_t>(local[site]) << (2U * site);
    return out;
}

inline int spin_twice(int local) {
    return local == 1 || local == 2 ? 1 : 0;
}
inline int two_m(int local) {
    return local == 1 ? +1 : (local == 2 ? -1 : 0);
}
inline int particles(int local) {
    return local == 3 ? 2 : (local == 0 ? 0 : 1);
}

inline vibemaquis::ReducedCharge charge(int local, vibemaquis::PG irrep) {
    return {spin_twice(local), particles(local), particles(local) == 1 ? irrep : vibemaquis::PG{0}};
}

template <class Callback>
void local_transitions(const vibemaquis::SiteOperator& op, vibemaquis::PG irrep, int source,
                       Callback&& callback) {
    const int source_spin = spin_twice(source);
    const int source_m = two_m(source);
    for (int target = 0; target < 4; ++target) {
        const double rme = op.element(charge(source, irrep), charge(target, irrep));
        if (rme == 0.0)
            continue;
        const int q = two_m(target) - source_m;
        if (std::abs(q) > op.spin.two_rank || ((op.spin.two_rank - q) & 1) != 0)
            continue;
        const double local_cg = clebsch_gordan(source_spin, source_m, op.spin.two_rank, q,
                                               spin_twice(target), two_m(target));
        if (local_cg != 0.0)
            callback(target, q, rme * local_cg);
    }
}

inline vibemaquis::DenseMatrix<double>
dense_tagged_terms(std::span<const vibemaquis::PG> irreps,
                   std::span<const vibemaquis::TaggedTerm> terms) {
    const std::size_t dim = fock_dimension(irreps.size());
    vibemaquis::DenseMatrix<double> matrix(dim, dim);
    matrix.fill(0.0);
    std::vector<vibemaquis::LocalAlgebra> algebras;
    for (const auto irrep : irreps)
        algebras.emplace_back(irrep);

    for (const auto& term : terms) {
        for (std::size_t column = 0; column < dim; ++column) {
            const auto source = digits(column, irreps.size());
            auto target = source;
            std::function<void(std::size_t, int, double)> visit;
            visit = [&](std::size_t factor_index, int running_m, double amplitude) {
                const auto factors = term.active_factors();
                if (factor_index > factors.back().site) {
                    if (running_m == 0)
                        matrix(state_index(target), column) += term.coefficient * amplitude;
                    return;
                }
                const auto factor = vibemaquis::factor_at(term, factor_index);
                const auto active_index = static_cast<std::size_t>(
                    std::lower_bound(
                        factors.begin(), factors.end(), factor_index,
                        [](const auto& entry, std::size_t site) { return entry.site < site; }) -
                    factors.begin());
                const auto& op = algebras[factor.site][factor.kind];
                const int left_rank = term.bond_spins[active_index].two_rank;
                const int right_rank =
                    term.bond_spins[active_index + (factor.explicit_carrier ? 0U : 1U)].two_rank;
                local_transitions(
                    op, irreps[factor.site], source[factor.site],
                    [&](int local_target, int q, double local_amplitude) {
                        const int right_m = running_m + q;
                        if (std::abs(right_m) > right_rank)
                            return;
                        const double coupling = clebsch_gordan(
                            left_rank, running_m, op.spin.two_rank, q, right_rank, right_m);
                        if (coupling == 0.0)
                            return;
                        const int saved = target[factor.site];
                        target[factor.site] = local_target;
                        visit(factor_index + 1U, right_m, amplitude * local_amplitude * coupling);
                        target[factor.site] = saved;
                    });
            };
            visit(term.active_factors().front().site, 0, 1.0);
        }
    }
    return matrix;
}

inline vibemaquis::DenseMatrix<double> dense_mpo(std::span<const vibemaquis::PG> irreps,
                                                 const vibemaquis::TaggedMpo& mpo) {
    if (mpo.nsites != irreps.size() || mpo.tensors.size() != irreps.size())
        throw std::invalid_argument("dense MPO utility received inconsistent lattice sizes");
    const std::size_t dim = fock_dimension(irreps.size());
    vibemaquis::DenseMatrix<double> matrix(dim, dim);
    matrix.fill(0.0);
    std::vector<vibemaquis::LocalAlgebra> algebras;
    for (const auto irrep : irreps)
        algebras.emplace_back(irrep);

    for (std::size_t column = 0; column < dim; ++column) {
        const auto source = digits(column, irreps.size());
        auto target = source;
        std::function<void(std::size_t, std::size_t, int, double)> visit;
        visit = [&](std::size_t site, std::size_t left_state, int left_m, double amplitude) {
            if (site == irreps.size()) {
                if (left_state == 0 && left_m == 0)
                    matrix(state_index(target), column) += amplitude;
                return;
            }
            const auto& tensor = mpo.tensors[site];
            for (const auto& edge : tensor.entries) {
                if (edge.left != left_state)
                    continue;
                const auto& op = algebras[site][edge.kind];
                const int left_rank = tensor.left_spins[edge.left].two_rank;
                const int right_rank = tensor.right_spins[edge.right].two_rank;
                local_transitions(
                    op, irreps[site], source[site],
                    [&](int local_target, int q, double local_amplitude) {
                        const int right_m = left_m + q;
                        if (std::abs(right_m) > right_rank)
                            return;
                        const double coupling = clebsch_gordan(left_rank, left_m, op.spin.two_rank,
                                                               q, right_rank, right_m);
                        if (coupling == 0.0)
                            return;
                        const int saved = target[site];
                        target[site] = local_target;
                        visit(site + 1U, edge.right, right_m,
                              amplitude * edge.coefficient * local_amplitude * coupling);
                        target[site] = saved;
                    });
            }
        };
        visit(0, 0, 0, 1.0);
    }
    return matrix;
}

inline bool apply_fermion(std::size_t& state, std::size_t mode, bool create, double& phase) {
    const std::size_t mask = std::size_t{1} << mode;
    const bool occupied = (state & mask) != 0;
    if (occupied == create)
        return false;
    if (std::popcount(state & (mask - 1U)) & 1U)
        phase = -phase;
    state ^= mask;
    return true;
}

inline void add_monomial(vibemaquis::DenseMatrix<double>& matrix, double coefficient,
                         std::span<const std::pair<std::size_t, bool>> applied_order) {
    for (std::size_t column = 0; column < matrix.cols(); ++column) {
        std::size_t row = column;
        double phase = coefficient;
        bool valid = true;
        for (const auto& [mode, create] : applied_order)
            valid = valid && apply_fermion(row, mode, create, phase);
        if (valid)
            matrix(row, column) += phase;
    }
}

inline std::set<std::array<int, 4>> chemist_orbit(std::array<int, 4> x) {
    const auto [i, j, k, l] = x;
    return {{i, j, k, l}, {j, i, k, l}, {i, j, l, k}, {j, i, l, k},
            {k, l, i, j}, {l, k, i, j}, {k, l, j, i}, {l, k, j, i}};
}

inline vibemaquis::DenseMatrix<double>
dense_second_quantized(std::size_t nsites, std::span<const vibemaquis::IntegralRecord> records) {
    const std::size_t dim = fock_dimension(nsites);
    vibemaquis::DenseMatrix<double> matrix(dim, dim);
    matrix.fill(0.0);
    for (const auto& record : records) {
        const auto index = record.indices;
        if (index == std::array<int, 4>{-1, -1, -1, -1}) {
            for (std::size_t diagonal = 0; diagonal < dim; ++diagonal)
                matrix(diagonal, diagonal) += record.coefficient;
        } else if (index[2] == -1 && index[3] == -1) {
            const int i = index[0];
            const int j = index[1];
            for (int spin = 0; spin < 2; ++spin) {
                const std::array<std::pair<std::size_t, bool>, 2> forward{
                    {{2U * static_cast<std::size_t>(j) + static_cast<std::size_t>(spin), false},
                     {2U * static_cast<std::size_t>(i) + static_cast<std::size_t>(spin), true}}};
                add_monomial(matrix, record.coefficient, forward);
                if (i != j) {
                    const std::array<std::pair<std::size_t, bool>, 2> reverse{
                        {{2U * static_cast<std::size_t>(i) + static_cast<std::size_t>(spin), false},
                         {2U * static_cast<std::size_t>(j) + static_cast<std::size_t>(spin),
                          true}}};
                    add_monomial(matrix, record.coefficient, reverse);
                }
            }
        } else {
            for (const auto& [i, j, k, l] : chemist_orbit(index)) {
                for (int sigma = 0; sigma < 2; ++sigma) {
                    for (int tau = 0; tau < 2; ++tau) {
                        const std::array<std::pair<std::size_t, bool>, 4> ops{
                            {{2U * static_cast<std::size_t>(j) + static_cast<std::size_t>(sigma),
                              false},
                             {2U * static_cast<std::size_t>(l) + static_cast<std::size_t>(tau),
                              false},
                             {2U * static_cast<std::size_t>(k) + static_cast<std::size_t>(tau),
                              true},
                             {2U * static_cast<std::size_t>(i) + static_cast<std::size_t>(sigma),
                              true}}};
                        add_monomial(matrix, 0.5 * record.coefficient, ops);
                    }
                }
            }
        }
    }
    return matrix;
}

inline double max_difference(const vibemaquis::DenseMatrix<double>& lhs,
                             const vibemaquis::DenseMatrix<double>& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols())
        return INFINITY;
    double out = 0.0;
    for (std::size_t p = 0; p < lhs.size(); ++p)
        out = std::max(out, std::abs(lhs.data()[p] - rhs.data()[p]));
    return out;
}

inline double hermiticity_error(const vibemaquis::DenseMatrix<double>& matrix) {
    double out = 0.0;
    for (std::size_t row = 0; row < matrix.rows(); ++row)
        for (std::size_t column = 0; column < matrix.cols(); ++column)
            out = std::max(out, std::abs(matrix(row, column) - matrix(column, row)));
    return out;
}

} // namespace vibemaquis_test

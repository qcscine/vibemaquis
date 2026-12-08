#include "canonical_projection.hpp"

#include "dmrg/tensor/reduced_tensor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

bool doubled_triangle(int a, int b, int c) noexcept {
    return a >= 0 && b >= 0 && c >= 0 && std::abs(a - b) <= c && c <= a + b &&
           ((a + b + c) & 1) == 0;
}

long double factorial(int value) {
    long double result = 1.0L;
    for (int factor = 2; factor <= value; ++factor)
        result *= static_cast<long double>(factor);
    return result;
}

// Independent Condon--Shortley factorial sum. This is an offline compiler
// transform, not the numerical boundary recurrence.
double clebsch_gordan(int j1, int m1, int j2, int m2, int j, int m) {
    const std::array key{j1, m1, j2, m2, j, m};
    static thread_local std::map<std::array<int, 6U>, double> cache;
    const auto cached = cache.find(key);
    if (cached != cache.end())
        return cached->second;
    if (m1 + m2 != m || !doubled_triangle(j1, j2, j) || std::abs(m1) > j1 || std::abs(m2) > j2 ||
        std::abs(m) > j || ((j1 - m1) & 1) != 0 || ((j2 - m2) & 1) != 0 || ((j - m) & 1) != 0) {
        cache.emplace(key, 0.0);
        return 0.0;
    }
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
    for (int k = 0; k <= (j1 + j2 - j) / 2; ++k) {
        const std::array denominator{k,
                                     (j1 + j2 - j) / 2 - k,
                                     (j1 - m1) / 2 - k,
                                     (j2 + m2) / 2 - k,
                                     (j - j2 + m1) / 2 + k,
                                     (j - j1 - m2) / 2 + k};
        if (std::any_of(denominator.begin(), denominator.end(),
                        [](int argument) { return argument < 0; }))
            continue;
        long double divisor = 1.0L;
        for (const int argument : denominator)
            divisor *= factorial(argument);
        // physics-literal: Racah (-1)^k; matches the frozen projection table (frozen cut
        // projection test, test_operator_boundary.cpp)
        sum += (k & 1 ? -1.0L : 1.0L) / divisor;
    }
    const double result = static_cast<double>(std::sqrt(prefactor) * sum);
    cache.emplace(key, result);
    return result;
}

std::vector<std::vector<int>> fusion_paths(std::span<const int> ranks) {
    if (ranks.empty())
        return {{0}};
    std::vector<std::vector<int>> paths{{ranks.front()}};
    for (std::size_t factor = 1U; factor < ranks.size(); ++factor) {
        std::vector<std::vector<int>> next;
        for (const auto& path : paths)
            for (int target = std::abs(path.back() - ranks[factor]);
                 target <= path.back() + ranks[factor]; target += 2) {
                next.push_back(path);
                next.back().push_back(target);
            }
        paths = std::move(next);
    }
    return paths;
}

void component_assignments(std::span<const int> ranks,
                           const std::function<void(std::span<const int>)>& callback) {
    std::vector<int> components(ranks.size(), 0);
    std::function<void(std::size_t)> visit = [&](std::size_t factor) {
        if (factor == ranks.size()) {
            callback(components);
            return;
        }
        for (int component = -ranks[factor]; component <= ranks[factor]; component += 2) {
            components[factor] = component;
            visit(factor + 1U);
        }
    };
    visit(0U);
}

std::pair<double, int> side_amplitude(std::span<const int> ranks, std::span<const int> path,
                                      std::span<const int> components) {
    if (ranks.empty())
        return {1.0, 0};
    double amplitude = 1.0;
    int magnetic = components.front();
    for (std::size_t factor = 1U; factor < ranks.size(); ++factor) {
        const int target_magnetic = magnetic + components[factor];
        amplitude *= clebsch_gordan(path[factor - 1U], magnetic, ranks[factor], components[factor],
                                    path[factor], target_magnetic);
        magnetic = target_magnetic;
    }
    return {amplitude, magnetic};
}

void validate_path(std::span<const int> ranks, std::span<const int> path, int root) {
    if (ranks.empty()) {
        if (path.size() != 1U || path.front() != 0 || root != 0)
            throw std::invalid_argument("empty canonical factor path must be scalar");
        return;
    }
    if (path.size() != ranks.size() || path.front() != ranks.front() || path.back() != root)
        throw std::invalid_argument("canonical factor path has inconsistent endpoints");
    for (std::size_t factor = 1U; factor < ranks.size(); ++factor)
        if (!doubled_triangle(path[factor - 1U], ranks[factor], path[factor]))
            throw std::invalid_argument("canonical factor path violates a spin triangle");
}

} // namespace

std::vector<CanonicalProjectedPath>
project_canonical_tagged_path(const TaggedTerm& term, std::size_t spatial_cut,
                              std::span<const PG> orbital_irreps) {
    if (spatial_cut > orbital_irreps.size())
        throw std::out_of_range("canonical projection cut is outside the lattice");
    if (term.active_factors().empty() || term.bond_spins.front().two_rank != 0 ||
        term.bond_spins[term.factor_count].two_rank != 0)
        throw std::invalid_argument("canonical projection requires one scalar TaggedTerm path");
    std::vector<int> ranks;
    std::vector<int> global_path;
    ranks.reserve(term.active_factors().size());
    global_path.reserve(term.active_factors().size());
    std::size_t factor_cut = 0U;
    std::size_t previous = 0U;
    for (std::size_t factor = 0U; factor < term.active_factors().size(); ++factor) {
        const auto& tagged = term.active_factors()[factor];
        if (tagged.site >= orbital_irreps.size())
            throw std::out_of_range("canonical projection factor is outside the lattice");
        if (factor != 0U && tagged.site <= previous)
            throw std::invalid_argument("canonical projection requires ordered active factors");
        previous = tagged.site;
        const LocalAlgebra algebra(orbital_irreps[tagged.site]);
        ranks.push_back(algebra[tagged.kind].spin.two_rank);
        global_path.push_back(term.bond_spins[factor + 1U].two_rank);
        factor_cut += tagged.site < spatial_cut ? 1U : 0U;
    }
    validate_path(ranks, global_path, 0);

    const std::span<const int> left_ranks{ranks.begin(), factor_cut};
    const std::span<const int> right_ranks{ranks.begin() + static_cast<std::ptrdiff_t>(factor_cut),
                                           ranks.end()};
    std::vector<int> left_path;
    if (factor_cut == 0U)
        left_path = {0};
    else
        left_path.assign(global_path.begin(),
                         global_path.begin() + static_cast<std::ptrdiff_t>(factor_cut));
    const int cut_rank = left_path.back();
    validate_path(left_ranks, left_path, cut_rank);

    std::vector<CanonicalProjectedPath> result;
    for (auto right_path : fusion_paths(right_ranks)) {
        if (right_path.back() != cut_rank)
            continue;
        validate_path(right_ranks, right_path, cut_rank);
        long double overlap = 0.0L;
        component_assignments(ranks, [&](std::span<const int> components) {
            const auto [source, source_magnetic] = side_amplitude(ranks, global_path, components);
            if (source == 0.0 || source_magnetic != 0)
                return;
            const auto [left, left_magnetic] =
                side_amplitude(left_ranks, left_path, components.first(factor_cut));
            const auto [right, right_magnetic] =
                side_amplitude(right_ranks, right_path, components.subspan(factor_cut));
            overlap += static_cast<long double>(source * left * right) *
                       clebsch_gordan(cut_rank, left_magnetic, cut_rank, right_magnetic, 0, 0);
        });
        const double weight = static_cast<double>(overlap);
        if (std::abs(weight) > 1.0e-14) // numeric-literal: exact-zero rounding cutoff
            result.push_back({cut_rank, left_path, std::move(right_path), weight});
    }
    if (result.empty())
        throw std::logic_error("canonical projection produced no component");
    double norm = 0.0;
    for (const auto& edge : result)
        norm += edge.weight * edge.weight;
    if (std::abs(norm - 1.0) > 2.0e-13) // numeric-literal: unitarity tolerance
        throw std::logic_error("canonical projection is not unitary");
    return result;
}

double canonical_three_factor_recoupling(int a, int b, int c, int ab, int bc, int total) {
    if (!doubled_triangle(a, b, ab) || !doubled_triangle(ab, c, total) ||
        !doubled_triangle(b, c, bc) || !doubled_triangle(a, bc, total))
        return 0.0;
    const int magnetic = total;
    long double result = 0.0L;
    for (int ma = -a; ma <= a; ma += 2)
        for (int mb = -b; mb <= b; mb += 2)
            for (int mc = -c; mc <= c; mc += 2) {
                const int mab = ma + mb;
                const int mbc = mb + mc;
                if (mab + mc != magnetic || ma + mbc != magnetic)
                    continue;
                result += static_cast<long double>(clebsch_gordan(a, ma, b, mb, ab, mab)) *
                          clebsch_gordan(ab, mab, c, mc, total, magnetic) *
                          clebsch_gordan(b, mb, c, mc, bc, mbc) *
                          clebsch_gordan(a, ma, bc, mbc, total, magnetic);
            }
    return static_cast<double>(result);
}

} // namespace vibemaquis

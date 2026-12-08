#include "canonical_projection.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/symmetry/wigner.hpp"
#include "su2_coupling_reference.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

using Matrix = std::vector<long double>;

constexpr long double tolerance = 2.0e-12L;

bool triangle(int a, int b, int c) {
    return a >= 0 && b >= 0 && c >= 0 && std::abs(a - b) <= c && c <= a + b &&
           ((a + b + c) % 2 == 0);
}

long double factorial(int n) {
    return n < 0 ? 0.0L : std::tgammal(static_cast<long double>(n) + 1.0L);
}

int phase(int exponent) {
    return exponent % 2 == 0 ? 1 : -1;
}

// Condon--Shortley CG coefficient from the factorial sum, independent of the
// production Wigner implementation. All arguments use doubled integers.
long double cg(int a, int ma, int b, int mb, int c, int mc) {
    if (ma + mb != mc || !triangle(a, b, c) || std::abs(ma) > a || std::abs(mb) > b ||
        std::abs(mc) > c || ((a + ma) % 2 != 0) || ((b + mb) % 2 != 0) || ((c + mc) % 2 != 0))
        return 0.0L;

    const int x1 = (a + b - c) / 2;
    const int x2 = (a - ma) / 2;
    const int x3 = (b + mb) / 2;
    const int y1 = (c - b + ma) / 2;
    const int y2 = (c - a - mb) / 2;
    const int low = std::max({0, -y1, -y2});
    const int high = std::min({x1, x2, x3});
    if (low > high)
        return 0.0L;

    const long double first =
        std::sqrt((static_cast<long double>(c) + 1.0L) * factorial((c + a - b) / 2) *
                  factorial((c - a + b) / 2) * factorial(x1) / factorial((a + b + c) / 2 + 1));
    const long double second =
        std::sqrt(factorial((c + mc) / 2) * factorial((c - mc) / 2) * factorial((a - ma) / 2) *
                  factorial((a + ma) / 2) * factorial((b - mb) / 2) * factorial((b + mb) / 2));
    long double sum = 0.0L;
    for (int z = low; z <= high; ++z) {
        sum += static_cast<long double>(phase(z)) /
               (factorial(z) * factorial(x1 - z) * factorial(x2 - z) * factorial(x3 - z) *
                factorial(y1 + z) * factorial(y2 + z));
    }
    return first * second * sum;
}

std::vector<int> projections(int two_j) {
    std::vector<int> result;
    for (int m = -two_j; m <= two_j; m += 2)
        result.push_back(m);
    return result;
}

Matrix zero(std::size_t dimension) {
    return Matrix(dimension * dimension, 0.0L);
}

long double& at(Matrix& value, std::size_t dimension, std::size_t row, std::size_t column) {
    return value[row * dimension + column];
}

long double at(const Matrix& value, std::size_t dimension, std::size_t row, std::size_t column) {
    return value[row * dimension + column];
}

Matrix multiply(const Matrix& lhs, const Matrix& rhs, std::size_t dimension) {
    Matrix result = zero(dimension);
    for (std::size_t row = 0; row < dimension; ++row)
        for (std::size_t column = 0; column < dimension; ++column)
            for (std::size_t inner = 0; inner < dimension; ++inner)
                at(result, dimension, row, column) +=
                    at(lhs, dimension, row, inner) * at(rhs, dimension, inner, column);
    return result;
}

Matrix transpose(const Matrix& value, std::size_t dimension) {
    Matrix result = zero(dimension);
    for (std::size_t row = 0; row < dimension; ++row)
        for (std::size_t column = 0; column < dimension; ++column)
            at(result, dimension, row, column) = at(value, dimension, column, row);
    return result;
}

Matrix add(Matrix lhs, const Matrix& rhs, long double scale = 1.0L) {
    for (std::size_t i = 0; i < lhs.size(); ++i)
        lhs[i] += scale * rhs[i];
    return lhs;
}

Matrix scaled(Matrix value, long double scale) {
    for (long double& element : value)
        element *= scale;
    return value;
}

void require_matrix(const Matrix& actual, const Matrix& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        CAPTURE(i);
        REQUIRE_THAT(static_cast<double>(actual[i]),
                     WithinAbs(static_cast<double>(expected[i]), static_cast<double>(tolerance)));
    }
}

Matrix fermion_operator(std::size_t modes, std::size_t mode, bool creation) {
    const std::size_t dimension = std::size_t{1} << modes;
    Matrix result = zero(dimension);
    for (std::size_t source = 0; source < dimension; ++source) {
        const bool occupied = ((source >> mode) & 1U) != 0U;
        if (occupied == creation)
            continue;
        const std::size_t target =
            creation ? source | (std::size_t{1} << mode) : source & ~(std::size_t{1} << mode);
        const auto earlier = source & ((std::size_t{1} << mode) - 1U);
        const int sign = phase(static_cast<int>(std::popcount(earlier)));
        at(result, dimension, target, source) = static_cast<long double>(sign);
    }
    return result;
}

std::array<Matrix, 2> creation_spinor(std::size_t orbitals, std::size_t orbital) {
    return {fermion_operator(2U * orbitals, 2U * orbital + 1U, true),
            fermion_operator(2U * orbitals, 2U * orbital, true)};
}

std::array<Matrix, 2> tilde_spinor(std::size_t orbitals, std::size_t orbital) {
    return {scaled(fermion_operator(2U * orbitals, 2U * orbital, false), -1.0L),
            fermion_operator(2U * orbitals, 2U * orbital + 1U, false)};
}

// Component arrays are ordered by doubled projection -k,-k+2,...,+k.
std::vector<Matrix> tensor_adjoint(const std::vector<Matrix>& tensor, int two_rank,
                                   std::size_t dimension) {
    std::vector<Matrix> result;
    result.reserve(tensor.size());
    for (int q = -two_rank; q <= two_rank; q += 2) {
        const auto source = static_cast<std::size_t>((two_rank - q) / 2);
        result.push_back(scaled(transpose(tensor[source], dimension),
                                static_cast<long double>(phase((two_rank - q) / 2))));
    }
    return result;
}

std::vector<Matrix> coupled(const std::vector<Matrix>& lhs, int lhs_rank,
                            const std::vector<Matrix>& rhs, int rhs_rank, int target_rank,
                            std::size_t dimension) {
    std::vector<Matrix> result(static_cast<std::size_t>(target_rank + 1), zero(dimension));
    for (int q = -lhs_rank; q <= lhs_rank; q += 2)
        for (int r = -rhs_rank; r <= rhs_rank; r += 2) {
            const int m = q + r;
            if (std::abs(m) > target_rank)
                continue;
            const auto destination = static_cast<std::size_t>((m + target_rank) / 2);
            const auto left = static_cast<std::size_t>((q + lhs_rank) / 2);
            const auto right = static_cast<std::size_t>((r + rhs_rank) / 2);
            result[destination] =
                add(std::move(result[destination]), multiply(lhs[left], rhs[right], dimension),
                    cg(lhs_rank, q, rhs_rank, r, target_rank, m));
        }
    return result;
}

std::vector<Matrix> pair_tensor(std::size_t orbitals, std::size_t p, std::size_t q, int rank) {
    const std::size_t dimension = std::size_t{1} << (2U * orbitals);
    const auto left = creation_spinor(orbitals, p);
    const auto right = creation_spinor(orbitals, q);
    return coupled({left[0], left[1]}, 1, {right[0], right[1]}, 1, rank, dimension);
}

std::vector<Matrix> particle_hole_tensor(std::size_t orbitals, std::size_t p, std::size_t q,
                                         int rank) {
    const std::size_t dimension = std::size_t{1} << (2U * orbitals);
    const auto left = creation_spinor(orbitals, p);
    const auto right = tilde_spinor(orbitals, q);
    return coupled({left[0], left[1]}, 1, {right[0], right[1]}, 1, rank, dimension);
}

long double projected_rme(const std::vector<Matrix>& tensor, int rank, int ket_spin, int bra_spin,
                          const std::vector<std::pair<int, std::size_t>>& ket_states,
                          const std::vector<std::pair<int, std::size_t>>& bra_states,
                          std::size_t dimension) {
    long double numerator = 0.0L;
    long double denominator = 0.0L;
    for (const auto& [m, ket] : ket_states)
        for (int q = -rank; q <= rank; q += 2)
            for (const auto& [mp, bra] : bra_states) {
                const long double weight = cg(ket_spin, m, rank, q, bra_spin, mp);
                numerator += weight * at(tensor[static_cast<std::size_t>((q + rank) / 2)],
                                         dimension, bra, ket);
                denominator += weight * weight;
            }
    REQUIRE(denominator != 0.0L);
    return numerator / denominator;
}

long double direct_same_space_rme(int ket, int intermediate, int bra, int left_rank, int right_rank,
                                  int target_rank) {
    long double numerator = 0.0L;
    long double denominator = 0.0L;
    for (int m : projections(ket))
        for (int projection = -target_rank; projection <= target_rank; projection += 2) {
            const int mp = m + projection;
            if (std::abs(mp) <= bra)
                denominator += std::pow(cg(ket, m, target_rank, projection, bra, mp), 2);
        }
    if (denominator == 0.0L)
        return 0.0L;

    for (int m : projections(ket))
        for (int r : projections(right_rank)) {
            const int middle_m = m + r;
            if (std::abs(middle_m) > intermediate)
                continue;
            const long double right = cg(ket, m, right_rank, r, intermediate, middle_m);
            for (int q : projections(left_rank)) {
                const int mp = middle_m + q;
                const int projection = q + r;
                if (std::abs(mp) > bra || std::abs(projection) > target_rank)
                    continue;
                numerator += cg(intermediate, middle_m, left_rank, q, bra, mp) * right *
                             cg(left_rank, q, right_rank, r, target_rank, projection) *
                             cg(ket, m, target_rank, projection, bra, mp);
            }
        }
    return numerator / denominator;
}

long double direct_product_rme(int ket_first, int ket_second, int ket_total, int first_rank,
                               int second_rank, int target_rank, int bra_first, int bra_second,
                               int bra_total, bool odd_second, int ket_first_particles) {
    long double numerator = 0.0L;
    long double denominator = 0.0L;
    for (int m : projections(ket_total))
        for (int projection : projections(target_rank)) {
            const int mp = m + projection;
            if (std::abs(mp) <= bra_total)
                denominator +=
                    std::pow(cg(ket_total, m, target_rank, projection, bra_total, mp), 2);
        }
    if (denominator == 0.0L)
        return 0.0L;

    for (int m1 : projections(ket_first))
        for (int m2 : projections(ket_second)) {
            const int m = m1 + m2;
            if (std::abs(m) > ket_total)
                continue;
            const long double ket_coupling = cg(ket_first, m1, ket_second, m2, ket_total, m);
            for (int q : projections(first_rank)) {
                const int mp1 = m1 + q;
                if (std::abs(mp1) > bra_first)
                    continue;
                const long double first = cg(ket_first, m1, first_rank, q, bra_first, mp1);
                for (int r : projections(second_rank)) {
                    const int mp2 = m2 + r;
                    const int projection = q + r;
                    const int mp = mp1 + mp2;
                    if (std::abs(mp2) > bra_second || std::abs(projection) > target_rank ||
                        std::abs(mp) > bra_total)
                        continue;
                    numerator += ket_coupling * first *
                                 cg(ket_second, m2, second_rank, r, bra_second, mp2) *
                                 cg(first_rank, q, second_rank, r, target_rank, projection) *
                                 cg(bra_first, mp1, bra_second, mp2, bra_total, mp) *
                                 cg(ket_total, m, target_rank, projection, bra_total, mp);
                }
            }
        }
    const int grading = odd_second ? phase(ket_first_particles) : 1;
    return static_cast<long double>(grading) * numerator / denominator;
}

long double product_formula(int ket_first, int ket_second, int ket_total, int first_rank,
                            int second_rank, int target_rank, int bra_first, int bra_second,
                            int bra_total, bool odd_second, int ket_first_particles) {
    const int grading = odd_second ? phase(ket_first_particles) : 1;
    const long double dimensions = std::sqrt(static_cast<long double>(
        (bra_first + 1) * (bra_second + 1) * (ket_total + 1) * (target_rank + 1)));
    return static_cast<long double>(grading) * dimensions *
           vibemaquis::wigner_9j(ket_first, ket_second, ket_total, first_rank, second_rank,
                                 target_rank, bra_first, bra_second, bra_total);
}

std::size_t elementary_arity(vibemaquis::IntegralTopology topology) {
    using T = vibemaquis::IntegralTopology;
    switch (topology) {
    case T::core:
        return 0U;
    case T::one_body_diagonal:
    case T::one_body_hopping:
        return 2U;
    case T::two_body_iiii:
    case T::two_body_three_same:
    case T::two_body_density:
    case T::two_body_pair_hopping:
    case T::two_body_exchange:
    case T::two_body_three_index_pair:
    case T::two_body_three_index_mixed:
    case T::two_body_four_distinct:
        return 4U;
    }
    FAIL("unknown integral topology");
    return 0U;
}

bool valid_topology(vibemaquis::IntegralTopology topology, const std::array<int, 4>& x) {
    using T = vibemaquis::IntegralTopology;
    const auto [i, j, k, l] = x;
    switch (topology) {
    case T::core:
        return x == std::array<int, 4>{-1, -1, -1, -1};
    case T::one_body_diagonal:
        return i >= 0 && i == j && k == -1 && l == -1;
    case T::one_body_hopping:
        return i >= 0 && j >= 0 && i != j && k == -1 && l == -1;
    case T::two_body_iiii:
        return i == j && j == k && k == l;
    case T::two_body_three_same:
        return (i == j && j == k && k != l) || (i != j && j == k && k == l);
    case T::two_body_density:
        return i == j && k == l && j != k;
    case T::two_body_pair_hopping:
    case T::two_body_exchange:
        return i == k && j == l && i != j;
    case T::two_body_three_index_pair:
        return (i == j && j != k && k != l) || (k == l && i != j && j != k);
    case T::two_body_three_index_mixed:
        return ((i == k && j != l) || j == k || (j == l && i != k)) && i != j && k != l;
    case T::two_body_four_distinct:
        return i != j && j != k && k != l && i != k && j != l;
    }
    return false;
}

std::array<unsigned, 4> elementary_multiplicity(const vibemaquis::TaggedTerm& term) {
    std::array<unsigned, 4> result{};
    const auto arity = elementary_arity(term.topology);
    REQUIRE(valid_topology(term.topology, term.source_indices));
    for (std::size_t leg = 0; leg < arity; ++leg) {
        REQUIRE(term.source_indices[leg] >= 0);
        REQUIRE(term.source_indices[leg] < static_cast<int>(result.size()));
        ++result[static_cast<std::size_t>(term.source_indices[leg])];
    }
    for (std::size_t leg = arity; leg < term.source_indices.size(); ++leg)
        REQUIRE(term.source_indices[leg] == -1);
    return result;
}

struct LocalRecipe {
    int rank;
    int action;
    int particle_delta;
    std::vector<Matrix> components;
};

LocalRecipe local_recipe(vibemaquis::LocalOperatorKind kind) {
    using K = vibemaquis::LocalOperatorKind;
    constexpr std::size_t dimension = 4U;
    const auto create_array = creation_spinor(1U, 0U);
    const auto tilde_array = tilde_spinor(1U, 0U);
    const std::vector<Matrix> create{create_array[0], create_array[1]};
    const std::vector<Matrix> tilde{tilde_array[0], tilde_array[1]};
    Matrix identity = zero(dimension);
    Matrix parity = zero(dimension);
    Matrix number = zero(dimension);
    Matrix pair_projector = zero(dimension);
    for (std::size_t state = 0; state < dimension; ++state) {
        const int occupation =
            static_cast<int>((state & 1U) != 0U) + static_cast<int>((state & 2U) != 0U);
        at(identity, dimension, state, state) = 1.0L;
        at(parity, dimension, state, state) = phase(occupation);
        at(number, dimension, state, state) = static_cast<long double>(occupation);
    }
    at(pair_projector, dimension, 3U, 3U) = 1.0L;
    const auto multiply_components = [&](const std::vector<Matrix>& lhs, const Matrix& rhs,
                                         long double scale = 1.0L) {
        std::vector<Matrix> result;
        result.reserve(lhs.size());
        for (const auto& component : lhs)
            result.push_back(scaled(multiply(component, rhs, dimension), scale));
        return result;
    };
    const auto left_multiply_components = [&](const Matrix& lhs, const std::vector<Matrix>& rhs,
                                              long double scale = 1.0L) {
        std::vector<Matrix> result;
        result.reserve(rhs.size());
        for (const auto& component : rhs)
            result.push_back(scaled(multiply(lhs, component, dimension), scale));
        return result;
    };

    switch (kind) {
    case K::identity:
    case K::identity_full:
        return {0, 0, 0, {identity}};
    case K::fill:
        return {0, 0, 0, {parity}};
    case K::create_fill:
        return {1, 1, 1, multiply_components(create, parity)};
    case K::create:
        return {1, -1, 1, multiply_components(create, identity, -1.0L)};
    case K::destroy_fill:
        return {1, 1, -1, left_multiply_components(parity, tilde)};
    case K::destroy:
        return {1, -1, -1, multiply_components(tilde, identity, -1.0L)};
    case K::create_fill_couple_down:
        return {1, -1, 1, multiply_components(create, parity)};
    case K::destroy_fill_couple_down:
        return {1, -1, -1, left_multiply_components(parity, tilde)};
    case K::create_couple_up:
        return {1, 1, 1, multiply_components(create, identity, -1.0L)};
    case K::destroy_couple_up:
        return {1, 1, -1, multiply_components(tilde, identity, -1.0L)};
    case K::create_fill_count:
        return {1, 1, 1, multiply_components(create, number, -1.0L)};
    case K::create_count:
        return {1, -1, 1, multiply_components(create, number, -1.0L)};
    case K::destroy_fill_count:
        return {1, 1, -1, multiply_components(tilde, pair_projector, -1.0L)};
    case K::destroy_count:
        return {1, -1, -1, multiply_components(tilde, pair_projector, -1.0L)};
    case K::count:
        return {0, 0, 0, {number}};
    case K::double_occupancy:
        return {0, 0, 0, {pair_projector}};
    case K::empty_to_double: {
        auto pair = pair_tensor(1U, 0U, 0U, 0);
        return {0, 0, 2, {scaled(std::move(pair[0]), 1.0L / std::sqrt(2.0L))}};
    }
    case K::double_to_empty: {
        auto pair = pair_tensor(1U, 0U, 0U, 0);
        return {0, 0, -2, {scaled(transpose(pair[0], dimension), 1.0L / std::sqrt(2.0L))}};
    }
    case K::count_fill:
        return {0, 0, 0, {multiply(number, parity, dimension)}};
    case K::flip_flat:
        return {2, 0, 0, multiply_components(particle_hole_tensor(1U, 0U, 0U, 2), identity, -1.0L)};
    case K::flip_up:
        return {2, 2, 0, multiply_components(particle_hole_tensor(1U, 0U, 0U, 2), identity, -1.0L)};
    case K::flip_down:
        return {2, -2, 0,
                multiply_components(particle_hole_tensor(1U, 0U, 0U, 2), identity, -1.0L)};
    }
    FAIL("unknown local operator kind");
    return {};
}

} // namespace

TEST_CASE("CAR and spinor conventions reconstruct the local truth table", "[su2-algebra][g0]") {
    constexpr std::size_t dimension = 4U;
    const auto create = creation_spinor(1U, 0U);
    const auto tilde = tilde_spinor(1U, 0U);
    const Matrix create_alpha = create[1];
    const Matrix create_beta = create[0];
    const Matrix annihilate_alpha = transpose(create_alpha, dimension);
    const Matrix annihilate_beta = transpose(create_beta, dimension);

    Matrix identity = zero(dimension);
    Matrix parity = zero(dimension);
    for (std::size_t i = 0; i < dimension; ++i) {
        at(identity, dimension, i, i) = 1.0L;
        at(parity, dimension, i, i) = i == 1U || i == 2U ? -1.0L : 1.0L;
    }
    require_matrix(add(multiply(annihilate_alpha, create_alpha, dimension),
                       multiply(create_alpha, annihilate_alpha, dimension)),
                   identity);
    require_matrix(add(multiply(annihilate_beta, create_beta, dimension),
                       multiply(create_beta, annihilate_beta, dimension)),
                   identity);
    require_matrix(add(multiply(annihilate_alpha, create_beta, dimension),
                       multiply(create_beta, annihilate_alpha, dimension)),
                   zero(dimension));
    require_matrix(multiply(create_alpha, create_alpha, dimension), zero(dimension));
    require_matrix(
        add(multiply(parity, create_alpha, dimension), multiply(create_alpha, parity, dimension)),
        zero(dimension));
    require_matrix(tilde[1], annihilate_beta);
    require_matrix(tilde[0], scaled(annihilate_alpha, -1.0L));

    const std::vector<Matrix> creation{create[0], create[1]};
    const auto adjoint = tensor_adjoint(creation, 1, dimension);
    require_matrix(adjoint[0], tilde[0]);
    require_matrix(adjoint[1], tilde[1]);
    const auto double_adjoint = tensor_adjoint(adjoint, 1, dimension);
    require_matrix(double_adjoint[0], scaled(creation[0], -1.0L));
    require_matrix(double_adjoint[1], scaled(creation[1], -1.0L));

    const std::vector<std::pair<int, std::size_t>> vacuum{{0, 0U}};
    const std::vector<std::pair<int, std::size_t>> single{{-1, 2U}, {1, 1U}};
    const std::vector<std::pair<int, std::size_t>> pair{{0, 3U}};
    REQUIRE_THAT(static_cast<double>(projected_rme(creation, 1, 0, 1, vacuum, single, dimension)),
                 WithinAbs(1.0, 1.0e-13));
    REQUIRE_THAT(static_cast<double>(projected_rme(creation, 1, 1, 0, single, pair, dimension)),
                 WithinAbs(-std::sqrt(2.0), 1.0e-13));
    REQUIRE_THAT(static_cast<double>(projected_rme(adjoint, 1, 1, 0, single, vacuum, dimension)),
                 WithinAbs(-std::sqrt(2.0), 1.0e-13));
    REQUIRE_THAT(static_cast<double>(projected_rme(adjoint, 1, 0, 1, pair, single, dimension)),
                 WithinAbs(-1.0, 1.0e-13));
}

TEST_CASE("component recipes reconstruct every VibeMaquis local semantic path",
          "[su2-algebra][g1]") {
    using namespace vibemaquis;
    struct Sector {
        ReducedCharge charge;
        std::vector<std::pair<int, std::size_t>> states;
    };
    const PG orbital_irrep{3U};
    const std::array sectors{
        Sector{{0, 0, PG{}}, {{0, 0U}}},
        Sector{{1, 1, orbital_irrep}, {{-1, 2U}, {1, 1U}}},
        Sector{{0, 2, PG{}}, {{0, 3U}}},
    };
    const LocalAlgebra algebra(orbital_irrep);
    REQUIRE(algebra.operators().size() == local_operator_index(LocalOperatorKind::flip_down) + 1U);
    for (std::size_t ordinal = 0; ordinal < algebra.operators().size(); ++ordinal) {
        const auto kind = static_cast<LocalOperatorKind>(ordinal);
        const auto recipe = local_recipe(kind);
        const auto& actual = algebra[kind];
        CAPTURE(actual.name);
        REQUIRE(actual.spin == SpinDescriptor{recipe.rank, recipe.action});
        REQUIRE(actual.particle_delta == recipe.particle_delta);
        REQUIRE(actual.point_group_delta ==
                (recipe.particle_delta % 2 == 0 ? PG{} : orbital_irrep));
        std::size_t expected_blocks = 0U;
        for (const auto& source : sectors)
            for (const auto& target : sectors) {
                long double expected = 0.0L;
                if (target.charge.particle_number - source.charge.particle_number ==
                        recipe.particle_delta &&
                    ::triangle(source.charge.spin_twice, recipe.rank, target.charge.spin_twice)) {
                    expected =
                        projected_rme(recipe.components, recipe.rank, source.charge.spin_twice,
                                      target.charge.spin_twice, source.states, target.states, 4U);
                }
                if (std::abs(expected) > tolerance)
                    ++expected_blocks;
                REQUIRE_THAT(actual.element(source.charge, target.charge),
                             WithinAbs(static_cast<double>(expected), 2.0e-13));
            }
        REQUIRE(actual.blocks.size() == expected_blocks);
    }

    constexpr std::size_t nsites = 4U;
    const std::array<PG, nsites> irreps{};
    std::vector<TaggedTerm> terms = lower_core(nsites, irreps, 0.25);
    for (int p = 0; p < static_cast<int>(nsites); ++p)
        for (int q = 0; q < static_cast<int>(nsites); ++q) {
            auto one = lower_one_body(nsites, irreps, p, q, 0.25);
            terms.insert(terms.end(), one.begin(), one.end());
            for (int r = 0; r < static_cast<int>(nsites); ++r)
                for (int s = 0; s < static_cast<int>(nsites); ++s) {
                    auto two = lower_two_body(nsites, irreps, p, q, r, s, 0.25);
                    terms.insert(terms.end(), two.begin(), two.end());
                }
        }
    std::vector<bool> seen(algebra.operators().size(), false);
    for (const auto& term : terms) {
        REQUIRE(term.bond_spins.front() == SpinDescriptor{});
        int running_rank = 0;
        for (std::size_t factor = 0; factor < term.active_factors().size(); ++factor) {
            const auto& tagged = term.factors[factor];
            const auto& local = algebra[tagged.kind];
            seen[local_operator_index(tagged.kind)] = true;
            running_rank += local.spin.action;
            REQUIRE(term.bond_spins[factor + 1U] == SpinDescriptor{running_rank, 0});
            if (tagged.explicit_carrier)
                REQUIRE((tagged.kind == LocalOperatorKind::identity ||
                         tagged.kind == LocalOperatorKind::identity_full ||
                         tagged.kind == LocalOperatorKind::fill));
        }
        REQUIRE(running_rank == 0);
        for (auto site = term.active_factors().front().site;
             site <= term.active_factors().back().site; ++site)
            seen[local_operator_index(factor_at(term, site).kind)] = true;
    }
    REQUIRE(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }));
}

TEST_CASE("source indices totally classify elementary support after lowering",
          "[su2-algebra][u7]") {
    using namespace vibemaquis;
    constexpr std::size_t nsites = 4U;
    const std::array<PG, nsites> irreps{};
    using Word = std::vector<std::tuple<std::size_t, int>>;
    std::map<Word, std::array<unsigned, nsites>> word_multiplicity;
    std::map<IntegralTopology, std::set<std::pair<unsigned, unsigned>>> cut_classes;

    const auto check = [&](const TaggedTerm& term) {
        const auto multiplicity = elementary_multiplicity(term);
        Word word;
        for (const auto& factor : term.active_factors())
            word.emplace_back(factor.site, static_cast<int>(factor.kind));
        const auto [where, inserted] = word_multiplicity.try_emplace(word, multiplicity);
        REQUIRE((inserted || where->second == multiplicity));
        for (std::size_t cut = 0; cut <= nsites; ++cut) {
            unsigned left = 0U;
            for (std::size_t site = 0; site < cut; ++site)
                left += multiplicity[site];
            const auto arity = static_cast<unsigned>(elementary_arity(term.topology));
            REQUIRE(left <= arity);
            cut_classes[term.topology].emplace(left, arity - left);
        }
    };

    for (const auto& term : lower_core(nsites, irreps, 0.25))
        check(term);
    for (int i = 0; i < static_cast<int>(nsites); ++i)
        for (int j = 0; j < static_cast<int>(nsites); ++j) {
            for (const auto& term : lower_one_body(nsites, irreps, i, j, 0.25))
                check(term);
            for (int k = 0; k < static_cast<int>(nsites); ++k)
                for (int l = 0; l < static_cast<int>(nsites); ++l)
                    for (const auto& term : lower_two_body(nsites, irreps, i, j, k, l, 0.25))
                        check(term);
        }

    using T = IntegralTopology;
    REQUIRE(cut_classes[T::core] == std::set<std::pair<unsigned, unsigned>>{{0U, 0U}});
    REQUIRE(cut_classes[T::one_body_diagonal] ==
            std::set<std::pair<unsigned, unsigned>>{{0U, 2U}, {2U, 0U}});
    REQUIRE(cut_classes[T::one_body_hopping] ==
            std::set<std::pair<unsigned, unsigned>>{{0U, 2U}, {1U, 1U}, {2U, 0U}});
    REQUIRE(cut_classes[T::two_body_iiii] ==
            std::set<std::pair<unsigned, unsigned>>{{0U, 4U}, {4U, 0U}});
    REQUIRE(cut_classes[T::two_body_three_same] ==
            std::set<std::pair<unsigned, unsigned>>{{0U, 4U}, {1U, 3U}, {3U, 1U}, {4U, 0U}});
    const std::set<std::pair<unsigned, unsigned>> paired{{0U, 4U}, {2U, 2U}, {4U, 0U}};
    REQUIRE(cut_classes[T::two_body_density] == paired);
    REQUIRE(cut_classes[T::two_body_pair_hopping] == paired);
    REQUIRE(cut_classes[T::two_body_exchange] == paired);
    const std::set<std::pair<unsigned, unsigned>> unrestricted{
        {0U, 4U}, {1U, 3U}, {2U, 2U}, {3U, 1U}, {4U, 0U}};
    REQUIRE(cut_classes[T::two_body_three_index_pair] == unrestricted);
    REQUIRE(cut_classes[T::two_body_three_index_mixed] == unrestricted);
    REQUIRE(cut_classes[T::two_body_four_distinct] == unrestricted);
}

TEST_CASE("coupled pair and particle-hole tensors obey the fixed phases", "[su2-algebra][g0]") {
    constexpr std::size_t orbitals = 2U;
    constexpr std::size_t dimension = 16U;
    for (int rank : {0, 2}) {
        const auto a01 = pair_tensor(orbitals, 0U, 1U, rank);
        const auto a10 = pair_tensor(orbitals, 1U, 0U, rank);
        const long double exchange = rank == 0 ? 1.0L : -1.0L;
        for (std::size_t component = 0; component < a01.size(); ++component)
            require_matrix(a10[component], scaled(a01[component], exchange));

        const auto b01 = particle_hole_tensor(orbitals, 0U, 1U, rank);
        const auto b10 = particle_hole_tensor(orbitals, 1U, 0U, rank);
        const auto b01_adjoint = tensor_adjoint(b01, rank, dimension);
        const long double adjoint_phase = rank == 0 ? 1.0L : -1.0L;
        for (std::size_t component = 0; component < b01.size(); ++component)
            require_matrix(b01_adjoint[component], scaled(b10[component], adjoint_phase));
    }

    const auto a00_singlet = pair_tensor(orbitals, 0U, 0U, 0);
    const auto a00_triplet = pair_tensor(orbitals, 0U, 0U, 2);
    require_matrix(a00_triplet[0], zero(dimension));
    require_matrix(a00_triplet[1], zero(dimension));
    require_matrix(a00_triplet[2], zero(dimension));
    REQUIRE_THAT(static_cast<double>(at(a00_singlet[0], dimension, 3U, 0U)),
                 WithinAbs(std::sqrt(2.0), 1.0e-13));

    const auto b00_scalar = particle_hole_tensor(orbitals, 0U, 0U, 0);
    for (std::size_t state = 0; state < dimension; ++state) {
        const int occupation =
            static_cast<int>((state & 1U) != 0U) + static_cast<int>((state & 2U) != 0U);
        REQUIRE_THAT(static_cast<double>(at(b00_scalar[0], dimension, state, state)),
                     WithinAbs(-static_cast<double>(occupation) / std::sqrt(2.0), 1.0e-13));
    }
}

TEST_CASE("three-leg doublets span the final-spin-half space and adjoint exactly",
          "[su2-algebra][g1]") {
    constexpr std::size_t orbitals = 3U;
    constexpr std::size_t dimension = 64U;
    const auto create_a = creation_spinor(orbitals, 0U);
    const auto create_b = creation_spinor(orbitals, 1U);
    const auto create_c = creation_spinor(orbitals, 2U);
    const auto tilde_c = tilde_spinor(orbitals, 2U);
    std::array<std::vector<Matrix>, 2> doublets;

    for (int intermediate : {0, 2}) {
        const auto pair = pair_tensor(orbitals, 0U, 1U, intermediate);
        const auto s = coupled(pair, intermediate, {tilde_c[0], tilde_c[1]}, 1, 1, dimension);
        std::vector<Matrix> direct{zero(dimension), zero(dimension)};
        for (int ma : {-1, 1})
            for (int mb : {-1, 1})
                for (int mc : {-1, 1}) {
                    const int pair_m = ma + mb;
                    const int total_m = pair_m + mc;
                    if (std::abs(pair_m) > intermediate || std::abs(total_m) > 1)
                        continue;
                    const long double weight = cg(1, ma, 1, mb, intermediate, pair_m) *
                                               cg(intermediate, pair_m, 1, mc, 1, total_m);
                    const auto word = multiply(
                        create_a[static_cast<std::size_t>((ma + 1) / 2)],
                        multiply(create_b[static_cast<std::size_t>((mb + 1) / 2)],
                                 tilde_c[static_cast<std::size_t>((mc + 1) / 2)], dimension),
                        dimension);
                    const auto component = static_cast<std::size_t>((total_m + 1) / 2);
                    direct[component] = add(std::move(direct[component]), word, weight);
                }
        require_matrix(s[0], direct[0]);
        require_matrix(s[1], direct[1]);

        const auto bar_a = tensor_adjoint(pair, intermediate, dimension);
        const auto expected_f =
            coupled({create_c[0], create_c[1]}, 1, bar_a, intermediate, 1, dimension);
        const auto f = tensor_adjoint(s, 1, dimension);
        const long double outer_phase = phase(intermediate / 2 + 1);
        require_matrix(f[0], scaled(expected_f[0], outer_phase));
        require_matrix(f[1], scaled(expected_f[1], outer_phase));
        const auto f_adjoint = tensor_adjoint(f, 1, dimension);
        require_matrix(f_adjoint[0], scaled(s[0], -1.0L));
        require_matrix(f_adjoint[1], scaled(s[1], -1.0L));
        doublets[static_cast<std::size_t>(intermediate / 2)] = s;
    }

    for (int total_m : {-1, 1}) {
        std::array<std::array<long double, 8>, 2> left_coefficients{};
        std::array<std::array<long double, 8>, 2> alternate_coefficients{};
        std::size_t raw = 0U;
        for (int ma : {-1, 1})
            for (int mb : {-1, 1})
                for (int mc : {-1, 1}) {
                    for (int intermediate : {0, 2}) {
                        const int pair_m = ma + mb;
                        if (pair_m + mc == total_m)
                            left_coefficients[static_cast<std::size_t>(intermediate / 2)][raw] =
                                cg(1, ma, 1, mb, intermediate, pair_m) *
                                cg(intermediate, pair_m, 1, mc, 1, total_m);
                        const int alternate_m = mb + mc;
                        if (ma + alternate_m == total_m)
                            alternate_coefficients[static_cast<std::size_t>(intermediate /
                                                                            2)][raw] =
                                cg(1, mb, 1, mc, intermediate, alternate_m) *
                                cg(1, ma, intermediate, alternate_m, 1, total_m);
                    }
                    ++raw;
                }
        for (std::size_t row = 0; row < 2U; ++row) {
            long double norm = 0.0L;
            long double overlap = 0.0L;
            for (std::size_t column = 0; column < left_coefficients[row].size(); ++column) {
                norm += left_coefficients[row][column] * left_coefficients[row][column];
                overlap += left_coefficients[0][column] * left_coefficients[1][column];
            }
            REQUIRE_THAT(static_cast<double>(norm), WithinAbs(1.0, 2.0e-13));
            REQUIRE_THAT(static_cast<double>(overlap), WithinAbs(0.0, 2.0e-13));

            std::array<long double, 2> transform{};
            for (std::size_t basis = 0; basis < 2U; ++basis)
                for (std::size_t column = 0; column < left_coefficients[basis].size(); ++column)
                    transform[basis] +=
                        alternate_coefficients[row][column] * left_coefficients[basis][column];
            for (std::size_t column = 0; column < left_coefficients[row].size(); ++column) {
                const long double reconstructed = transform[0] * left_coefficients[0][column] +
                                                  transform[1] * left_coefficients[1][column];
                REQUIRE_THAT(static_cast<double>(alternate_coefficients[row][column]),
                             WithinAbs(static_cast<double>(reconstructed), 2.0e-13));
            }
        }
    }
}

TEST_CASE("same-space 6j recurrence matches direct CG sums", "[su2-algebra][g0]") {
    std::size_t checked = 0U;
    for (int ket = 0; ket <= 4; ++ket)
        for (int intermediate = 0; intermediate <= 4; ++intermediate)
            for (int bra = 0; bra <= 4; ++bra)
                for (int left_rank = 0; left_rank <= 4; ++left_rank)
                    for (int right_rank = 0; right_rank <= 4; ++right_rank)
                        for (int target_rank = 0; target_rank <= 4; ++target_rank) {
                            if (!triangle(ket, right_rank, intermediate) ||
                                !triangle(intermediate, left_rank, bra) ||
                                !triangle(left_rank, right_rank, target_rank) ||
                                !triangle(ket, target_rank, bra))
                                continue;
                            const long double direct = direct_same_space_rme(
                                ket, intermediate, bra, left_rank, right_rank, target_rank);
                            const long double formula =
                                static_cast<long double>(phase((ket + bra + target_rank) / 2)) *
                                std::sqrt(static_cast<long double>((intermediate + 1) *
                                                                   (target_rank + 1))) *
                                vibemaquis::wigner_6j(bra, left_rank, intermediate, right_rank, ket,
                                                      target_rank);
                            CAPTURE(ket, intermediate, bra, left_rank, right_rank, target_rank);
                            REQUIRE_THAT(static_cast<double>(direct),
                                         WithinAbs(static_cast<double>(formula), 2.0e-12));
                            ++checked;
                        }
    REQUIRE(checked > 100U);
}

TEST_CASE("left and right 9j recurrences match direct graded CG sums", "[su2-algebra][g0]") {
    std::size_t checked = 0U;
    for (int ket_first = 0; ket_first <= 4; ++ket_first)
        for (int ket_second = 0; ket_second <= 4; ++ket_second)
            for (int ket_total = 0; ket_total <= 4; ++ket_total)
                for (int first_rank = 0; first_rank <= 4; ++first_rank)
                    for (int second_rank = 0; second_rank <= 4; ++second_rank)
                        for (int target_rank = 0; target_rank <= 4; ++target_rank)
                            for (int bra_first = 0; bra_first <= 4; ++bra_first)
                                for (int bra_second = 0; bra_second <= 4; ++bra_second)
                                    for (int bra_total = 0; bra_total <= 4; ++bra_total) {
                                        if (!triangle(ket_first, ket_second, ket_total) ||
                                            !triangle(ket_first, first_rank, bra_first) ||
                                            !triangle(ket_second, second_rank, bra_second) ||
                                            !triangle(first_rank, second_rank, target_rank) ||
                                            !triangle(bra_first, bra_second, bra_total) ||
                                            !triangle(ket_total, target_rank, bra_total))
                                            continue;
                                        for (const bool odd_second : {false, true})
                                            for (const int ket_first_particles : {0, 1}) {
                                                const long double direct = direct_product_rme(
                                                    ket_first, ket_second, ket_total, first_rank,
                                                    second_rank, target_rank, bra_first, bra_second,
                                                    bra_total, odd_second, ket_first_particles);
                                                const long double formula = product_formula(
                                                    ket_first, ket_second, ket_total, first_rank,
                                                    second_rank, target_rank, bra_first, bra_second,
                                                    bra_total, odd_second, ket_first_particles);
                                                CAPTURE(ket_first, ket_second, ket_total,
                                                        first_rank, second_rank, target_rank,
                                                        bra_first, bra_second, bra_total,
                                                        odd_second, ket_first_particles);
                                                REQUIRE_THAT(static_cast<double>(direct),
                                                             WithinAbs(static_cast<double>(formula),
                                                                       3.0e-12));
                                            }
                                        ++checked;
                                    }
    REQUIRE(checked > 1000U);
}

TEST_CASE("graded braid maps canonical right product order", "[su2-algebra][g0]") {
    std::size_t checked = 0U;
    for (int site_spin = 0; site_spin <= 4; ++site_spin)
        for (int block_spin = 0; block_spin <= 4; ++block_spin)
            for (int total_spin = 0; total_spin <= 4; ++total_spin) {
                if (!triangle(site_spin, block_spin, total_spin))
                    continue;
                for (const int site_particles : {0, 1})
                    for (const int block_particles : {0, 1}) {
                        const int braid = phase(site_particles * block_particles +
                                                (site_spin + block_spin - total_spin) / 2);
                        const int graded_swap = phase(site_particles * block_particles);
                        for (int site_m : projections(site_spin))
                            for (int block_m : projections(block_spin)) {
                                const int total_m = site_m + block_m;
                                if (std::abs(total_m) > total_spin)
                                    continue;
                                const long double canonical =
                                    cg(site_spin, site_m, block_spin, block_m, total_spin, total_m);
                                const long double reordered =
                                    static_cast<long double>(graded_swap) *
                                    cg(block_spin, block_m, site_spin, site_m, total_spin, total_m);
                                CAPTURE(site_spin, block_spin, total_spin, site_particles,
                                        block_particles, site_m, block_m);
                                REQUIRE_THAT(
                                    static_cast<double>(canonical),
                                    WithinAbs(static_cast<double>(braid * reordered), 2.0e-12));
                            }
                        ++checked;
                    }
            }
    REQUIRE(checked > 100U);
}

TEST_CASE("C++ projector consumes actual final TaggedTerm paths coefficient-free",
          "[su2-algebra][g2][projection]") {
    using namespace vibemaquis;
    constexpr std::size_t nsites = 4U;
    const std::vector<PG> irreps(nsites, PG{});
    const std::array<std::array<int, 4>, 17> rows{{
        {{-1, -1, -1, -1}},
        {{2, 2, -1, -1}},
        {{3, 0, -1, -1}},
        {{0, 0, 0, 0}},
        {{1, 0, 0, 0}},
        {{1, 1, 0, 0}},
        {{1, 0, 1, 0}},
        {{2, 1, 0, 0}},
        {{2, 1, 1, 0}},
        {{3, 2, 1, 0}},
        {{2, 3, 1, 0}},
        {{3, 2, 0, 1}},
        {{2, 3, 0, 1}},
        {{1, 0, 3, 2}},
        {{0, 1, 3, 2}},
        {{1, 0, 2, 3}},
        {{0, 1, 2, 3}},
    }};
    std::set<IntegralTopology> topologies;
    std::size_t fanout = 0U;
    for (const auto& row : rows) {
        const std::array records{IntegralRecord{row, 1.0}};
        auto terms = lower_integrals(nsites, irreps, records);
        REQUIRE_FALSE(terms.empty());
        for (auto& term : terms) {
            topologies.insert(term.topology);
            for (std::size_t cut = 0U; cut <= nsites; ++cut) {
                const auto edges = project_canonical_tagged_path(term, cut, irreps);
                REQUIRE_FALSE(edges.empty());
                if (edges.size() == 1U) {
                    REQUIRE_THAT(edges.front().weight, WithinAbs(1.0, 1.0e-13));
                } else {
                    REQUIRE(edges.size() == 2U);
                    std::array weights{edges[0].weight, edges[1].weight};
                    std::sort(weights.begin(), weights.end());
                    REQUIRE_THAT(weights[0], WithinAbs(-0.5, 1.0e-13));
                    REQUIRE_THAT(weights[1], WithinAbs(std::sqrt(3.0) / 2.0, 1.0e-13));
                    ++fanout;
                }
                const auto saved = term.coefficient;
                term.coefficient = -17.25;
                REQUIRE(project_canonical_tagged_path(term, cut, irreps) == edges);
                term.coefficient = saved;
            }
        }
    }
    REQUIRE(fanout > 0U);
    REQUIRE(topologies.size() == 11U);

    auto invalid = lower_two_body(nsites, irreps, 3, 2, 1, 0, 1.0).front();
    invalid.bond_spins[invalid.factor_count].two_rank = 2;
    REQUIRE_THROWS_AS(project_canonical_tagged_path(invalid, 2U, irreps), std::invalid_argument);
}

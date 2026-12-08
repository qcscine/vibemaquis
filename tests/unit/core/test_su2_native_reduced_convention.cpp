#include "dmrg/tensor/reduced_tensor.hpp"
#include "su2_coupling_reference.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

using Matrix = std::vector<long double>;
using State = std::vector<long double>;

constexpr long double tolerance = 2.0e-12L;

bool triangle(int a, int b, int c) {
    return a >= 0 && b >= 0 && c >= 0 && std::abs(a - b) <= c && c <= a + b &&
           ((a + b + c) & 1) == 0;
}

long double factorial(int value) {
    return std::tgammal(static_cast<long double>(value) + 1.0L);
}

int phase(int exponent) {
    return (exponent & 1) == 0 ? 1 : -1;
}

// Independent Condon--Shortley factorial sum. This proof deliberately does not
// call production Wigner, local-operator, MPO, boundary, or recurrence code.
long double cg(int a, int ma, int b, int mb, int c, int mc) {
    if (ma + mb != mc || !triangle(a, b, c) || std::abs(ma) > a || std::abs(mb) > b ||
        std::abs(mc) > c || ((a + ma) & 1) != 0 || ((b + mb) & 1) != 0 || ((c + mc) & 1) != 0)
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
    for (int z = low; z <= high; ++z)
        sum += static_cast<long double>(phase(z)) /
               (factorial(z) * factorial(x1 - z) * factorial(x2 - z) * factorial(x3 - z) *
                factorial(y1 + z) * factorial(y2 + z));
    return first * second * sum;
}

long double& at(Matrix& matrix, std::size_t dimension, std::size_t row, std::size_t column) {
    return matrix[row * dimension + column];
}

long double at(const Matrix& matrix, std::size_t dimension, std::size_t row, std::size_t column) {
    return matrix[row * dimension + column];
}

Matrix zero(std::size_t dimension) {
    return Matrix(dimension * dimension, 0.0L);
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

Matrix transpose(const Matrix& matrix, std::size_t dimension) {
    Matrix result = zero(dimension);
    for (std::size_t row = 0; row < dimension; ++row)
        for (std::size_t column = 0; column < dimension; ++column)
            at(result, dimension, row, column) = at(matrix, dimension, column, row);
    return result;
}

Matrix scaled(Matrix matrix, long double factor) {
    for (auto& value : matrix)
        value *= factor;
    return matrix;
}

Matrix fermion(std::size_t modes, std::size_t mode, bool create) {
    const std::size_t dimension = std::size_t{1} << modes;
    Matrix result = zero(dimension);
    for (std::size_t source = 0; source < dimension; ++source) {
        const bool occupied = ((source >> mode) & 1U) != 0U;
        if (occupied == create)
            continue;
        const std::size_t target = source ^ (std::size_t{1} << mode);
        const auto lower = source & ((std::size_t{1} << mode) - 1U);
        at(result, dimension, target, source) = phase(static_cast<int>(std::popcount(lower)));
    }
    return result;
}

std::array<Matrix, 2> creation_spinor(std::size_t orbitals, std::size_t orbital) {
    // Component order is doubled projection -1,+1: beta,alpha.
    return {fermion(2U * orbitals, 2U * orbital + 1U, true),
            fermion(2U * orbitals, 2U * orbital, true)};
}

std::vector<Matrix> pair_tensor(std::size_t orbitals, std::size_t first, std::size_t second,
                                int two_rank) {
    const std::size_t dimension = std::size_t{1} << (2U * orbitals);
    const auto lhs = creation_spinor(orbitals, first);
    const auto rhs = creation_spinor(orbitals, second);
    std::vector<Matrix> result(static_cast<std::size_t>(two_rank + 1), zero(dimension));
    for (int q = -1; q <= 1; q += 2)
        for (int r = -1; r <= 1; r += 2) {
            const int magnetic = q + r;
            if (std::abs(magnetic) > two_rank)
                continue;
            const auto destination = static_cast<std::size_t>((magnetic + two_rank) / 2);
            const auto left = static_cast<std::size_t>((q + 1) / 2);
            const auto right = static_cast<std::size_t>((r + 1) / 2);
            const auto product = multiply(lhs[left], rhs[right], dimension);
            const auto coefficient = cg(1, q, 1, r, two_rank, magnetic);
            for (std::size_t element = 0; element < product.size(); ++element)
                result[destination][element] += coefficient * product[element];
        }
    return result;
}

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

State basis(std::size_t dimension, std::size_t index) {
    State result(dimension, 0.0L);
    result[index] = 1.0L;
    return result;
}

long double matrix_element(const State& bra, const Matrix& op, const State& ket) {
    const std::size_t dimension = bra.size();
    long double result = 0.0L;
    for (std::size_t row = 0; row < dimension; ++row)
        for (std::size_t column = 0; column < dimension; ++column)
            result += bra[row] * at(op, dimension, row, column) * ket[column];
    return result;
}

struct MagneticState {
    int two_m = 0;
    State amplitudes;
};

long double projected_rme(const std::vector<Matrix>& tensor, int two_rank, int ket_spin,
                          int bra_spin, const std::vector<MagneticState>& ket,
                          const std::vector<MagneticState>& bra) {
    long double numerator = 0.0L;
    long double denominator = 0.0L;
    for (const auto& ket_state : ket)
        for (int q = -two_rank; q <= two_rank; q += 2)
            for (const auto& bra_state : bra) {
                const auto coefficient =
                    cg(ket_spin, ket_state.two_m, two_rank, q, bra_spin, bra_state.two_m);
                numerator += coefficient *
                             matrix_element(bra_state.amplitudes,
                                            tensor[static_cast<std::size_t>((q + two_rank) / 2)],
                                            ket_state.amplitudes);
                denominator += coefficient * coefficient;
            }
    REQUIRE(std::abs(denominator) > tolerance);
    return numerator / denominator;
}

long double left_rme(const std::vector<Matrix>& tensor, int two_rank, int source_spin,
                     int target_spin, const std::vector<MagneticState>& physical_source,
                     const std::vector<MagneticState>& physical_target) {
    return projected_rme(tensor, two_rank, source_spin, target_spin, physical_source,
                         physical_target);
}

long double right_rme(const std::vector<Matrix>& tensor, int two_rank, int stored_source_spin,
                      int stored_target_spin,
                      const std::vector<MagneticState>& physical_source_suffix,
                      const std::vector<MagneticState>& physical_target_suffix) {
    // Prefix source/target labels are complementary to suffix particle numbers.
    // The stored value is <source_suffix|T|target_suffix>, so the target suffix
    // is the magnetic ket and couples with T into the source suffix.
    return projected_rme(tensor, two_rank, stored_target_spin, stored_source_spin,
                         physical_target_suffix, physical_source_suffix);
}

vibemaquis::ReducedBlock native_block(vibemaquis::ReducedCharge source,
                                      vibemaquis::ReducedCharge target, long double value) {
    vibemaquis::DenseMatrix<double> matrix(1U, 1U);
    matrix(0U, 0U) = static_cast<double>(value);
    return {source, target, std::move(matrix)};
}

int particle_number(std::size_t state, std::size_t orbitals) {
    int result = 0;
    for (std::size_t mode = 0; mode < 2U * orbitals; ++mode)
        result += static_cast<int>((state >> mode) & 1U);
    return result;
}

unsigned point_group(std::size_t state, std::span<const unsigned> irreps) {
    unsigned result = 0U;
    for (std::size_t orbital = 0; orbital < irreps.size(); ++orbital) {
        const auto occupation =
            ((state >> (2U * orbital)) & 1U) + ((state >> (2U * orbital + 1U)) & 1U);
        if ((occupation & 1U) != 0U)
            result ^= irreps[orbital];
    }
    return result;
}

void require_close(long double actual, long double expected) {
    REQUIRE_THAT(static_cast<double>(actual),
                 WithinAbs(static_cast<double>(expected), static_cast<double>(tolerance)));
}

} // namespace

TEST_CASE("standalone CAR fixes the native left and right reduced convention",
          "[su2-native-convention]") {
    SECTION("one-site onsite singlet fixes normalization flux and right storage") {
        constexpr std::size_t orbitals = 1U;
        constexpr std::size_t dimension = 4U;
        const auto singlet = pair_tensor(orbitals, 0U, 0U, 0);
        const std::vector<MagneticState> vacuum{{0, basis(dimension, 0U)}};
        const std::vector<MagneticState> pair{{0, basis(dimension, 3U)}};

        const auto left = left_rme(singlet, 0, 0, 0, vacuum, pair);
        const auto right = right_rme(singlet, 0, 0, 0, pair, vacuum);
        require_close(left, std::sqrt(2.0L));
        require_close(right, std::sqrt(2.0L));

        const auto left_block =
            native_block({0, 0, vibemaquis::PG{}}, {0, 2, vibemaquis::PG{}}, left);
        // Right prefix charges retain the same positive source->target flux. Physically,
        // their suffix states are reversed: <source_suffix(pair)|S0|target_suffix(vacuum)>.
        const auto right_block =
            native_block({0, 0, vibemaquis::PG{}}, {0, 2, vibemaquis::PG{}}, right);
        REQUIRE(left_block.target.particle_number - left_block.source.particle_number == 2);
        REQUIRE(right_block.target.particle_number - right_block.source.particle_number == 2);
        require_close(left_block.values(0U, 0U), std::sqrt(2.0L));
        require_close(right_block.values(0U, 0U), std::sqrt(2.0L));

        const auto unit_local_alias = scaled(singlet.front(), 1.0L / std::sqrt(2.0L));
        require_close(
            matrix_element(pair.front().amplitudes, unit_local_alias, vacuum.front().amplitudes),
            1.0L);
        const auto adjoint = tensor_adjoint(singlet, 0, dimension);
        require_close(right_rme(adjoint, 0, 0, 0, pair, vacuum), 0.0L);
    }

    SECTION("two-site distinct singlet fixes direct right orientation") {
        constexpr std::size_t orbitals = 2U;
        constexpr std::size_t dimension = 16U;
        const auto singlet = pair_tensor(orbitals, 0U, 1U, 0);
        const std::vector<MagneticState> vacuum{{0, basis(dimension, 0U)}};
        State pair_state(dimension, 0.0L);
        pair_state[6U] = -1.0L / std::sqrt(2.0L);
        pair_state[9U] = +1.0L / std::sqrt(2.0L);
        const std::vector<MagneticState> pair{{0, std::move(pair_state)}};

        const auto left = left_rme(singlet, 0, 0, 0, vacuum, pair);
        // Right storage uses the same direct physical matrix element, with prefix
        // source/target labels corresponding to physical suffix bra/ket respectively.
        const auto right = right_rme(singlet, 0, 0, 0, pair, vacuum);
        require_close(left, 1.0L);
        require_close(right, 1.0L);
        require_close(right_rme(tensor_adjoint(singlet, 0, dimension), 0, 0, 0, pair, vacuum),
                      0.0L);
    }

    SECTION("three-site carry fixes fermion braid and XOR flux") {
        constexpr std::size_t orbitals = 3U;
        constexpr std::size_t dimension = 64U;
        const auto singlet = pair_tensor(orbitals, 0U, 2U, 0);
        const std::vector<MagneticState> source{
            {-1, basis(dimension, 8U)},
            {+1, basis(dimension, 4U)},
        };

        State target_down(dimension, 0.0L);
        target_down[26U] = +1.0L / std::sqrt(2.0L);
        target_down[41U] = -1.0L / std::sqrt(2.0L);
        State target_up(dimension, 0.0L);
        target_up[22U] = +1.0L / std::sqrt(2.0L);
        target_up[37U] = -1.0L / std::sqrt(2.0L);
        const std::vector<MagneticState> target{
            {-1, std::move(target_down)},
            {+1, std::move(target_up)},
        };

        const auto left = left_rme(singlet, 0, 1, 1, source, target);
        const auto right = right_rme(singlet, 0, 1, 1, target, source);
        require_close(left, 1.0L);
        require_close(right, 1.0L);

        State missing_braid_down(dimension, 0.0L);
        missing_braid_down[26U] = -1.0L / std::sqrt(2.0L);
        missing_braid_down[41U] = +1.0L / std::sqrt(2.0L);
        State missing_braid_up(dimension, 0.0L);
        missing_braid_up[22U] = -1.0L / std::sqrt(2.0L);
        missing_braid_up[37U] = +1.0L / std::sqrt(2.0L);
        const std::vector<MagneticState> wrong_target{
            {-1, std::move(missing_braid_down)},
            {+1, std::move(missing_braid_up)},
        };
        require_close(left_rme(singlet, 0, 1, 1, source, wrong_target), -1.0L);

        constexpr std::array<unsigned, orbitals> irreps{1U, 2U, 3U};
        REQUIRE(particle_number(4U, orbitals) == 1);
        REQUIRE(particle_number(22U, orbitals) == 3);
        REQUIRE(point_group(4U, irreps) == 2U);
        REQUIRE(point_group(22U, irreps) == 0U);
        constexpr unsigned pair_flux = irreps[0] ^ irreps[2];
        REQUIRE((point_group(4U, irreps) ^ pair_flux) == point_group(22U, irreps));

        const auto left_block =
            native_block({1, 1, vibemaquis::PG{2U}}, {1, 3, vibemaquis::PG{0U}}, left);
        REQUIRE(left_block.target.particle_number - left_block.source.particle_number == 2);
        REQUIRE((left_block.source.point_group.irrep ^ pair_flux) ==
                left_block.target.point_group.irrep);

        // With terminal (N,PG)=(3,0), prefix source/target labels are complements
        // of physical suffix source/target labels and still carry positive pair flux.
        const auto right_block =
            native_block({1, 0, vibemaquis::PG{0U}}, {1, 2, vibemaquis::PG{2U}}, right);
        REQUIRE(right_block.target.particle_number - right_block.source.particle_number == 2);
        REQUIRE((right_block.source.point_group.irrep ^ pair_flux) ==
                right_block.target.point_group.irrep);
        require_close(right_block.values(0U, 0U), 1.0L);
    }
}

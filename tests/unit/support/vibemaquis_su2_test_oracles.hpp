#pragma once

#include "dmrg/measurement/su2/fusion.hpp"
#include "dmrg/measurement/su2/su2_rdm_tables.inc"
#include "dmrg/symmetry/wigner.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis_dense_test_utils.hpp"
#include "vibemaquis_determinant_test_oracles.hpp"

#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vibemaquis::su2_test {

inline su2_rdm::ChannelExpansion basis_channel(std::uint8_t particle_rank, std::uint8_t channel) {
    constexpr std::array<std::uint8_t, 5> channel_counts{0U, 1U, 2U, 5U, 14U};
    const auto count = particle_rank < channel_counts.size() ? channel_counts[particle_rank] : 0U;
    if (particle_rank == 0U || particle_rank > su2_rdm::max_particle_rank || channel >= count)
        throw std::invalid_argument("test generic SU2 RDM basis channel is out of range");
    su2_rdm::ChannelExpansion result;
    result.particle_rank = particle_rank;
    result.size = static_cast<std::uint8_t>(count);
    result.coefficient[channel] = 1.0;
    return result;
}

inline int su2_exchange_phase(int a, int b, int coupled) {
    if (!su2_rdm::triangle_allowed(a, b, coupled))
        throw std::invalid_argument("test invalid generic SU2 exchange channel");
    const std::int64_t twice_exponent = static_cast<std::int64_t>(a) + b - coupled;
    if (twice_exponent & 1)
        throw std::logic_error("test nonintegral generic SU2 exchange phase");
    return ((twice_exponent / 2) & 1) ? -1 : 1;
}

inline int graded_exchange_phase(int a, int b, int coupled, unsigned grade_a, unsigned grade_b) {
    if (grade_a > 1U || grade_b > 1U)
        throw std::invalid_argument("test generic SU2 grade must be binary");
    return (grade_a && grade_b ? -1 : 1) * su2_exchange_phase(a, b, coupled);
}

inline double elementary_f(int a, int b, int c, int total, int e, int f) {
    if (!su2_rdm::triangle_allowed(a, b, e) || !su2_rdm::triangle_allowed(e, c, total) ||
        !su2_rdm::triangle_allowed(b, c, f) || !su2_rdm::triangle_allowed(a, f, total))
        return 0.0;
    const std::int64_t twice_exponent = static_cast<std::int64_t>(a) + b + c + total;
    if (twice_exponent & 1)
        throw std::logic_error("test nonintegral generic SU2 F phase");
    const double phase = ((twice_exponent / 2) & 1) ? -1.0 : 1.0;
    const auto dimensions = (static_cast<std::int64_t>(e) + 1) * (static_cast<std::int64_t>(f) + 1);
    const double value = phase * std::sqrt(static_cast<double>(dimensions)) *
                         static_cast<double>(wigner_6j(a, b, e, c, total, f));
    if (!std::isfinite(value))
        throw std::runtime_error("test nonfinite generic SU2 F coefficient");
    return value == 0.0 ? 0.0 : value;
}

struct GeneratedLocalComponent {
    std::string_view family;
    std::int8_t two_rank = 0;
    std::int8_t two_q = 0;
    std::array<double, 16> matrix{};
};

inline std::size_t generated_local_ncomponents() noexcept {
    return std::size(generated_su2_rdm::local_components);
}

inline GeneratedLocalComponent generated_local_component(std::size_t index) {
    if (index >= generated_local_ncomponents())
        throw std::out_of_range("test generated SU2 local component index");
    const auto& row = generated_su2_rdm::local_components[index];
    return {row.family, row.two_rank, row.two_q, row.matrix};
}

struct GeneratedLocalBlock {
    std::string_view family;
    std::string_view source;
    std::string_view target;
    std::int8_t two_rank = 0;
    std::int8_t action = 0;
    std::int8_t particle_delta = 0;
    double reduced_matrix_element = 0.0;
};

inline std::size_t generated_local_nblocks() noexcept {
    return std::size(generated_su2_rdm::local_blocks);
}

inline GeneratedLocalBlock generated_local_block(std::size_t index) {
    if (index >= generated_local_nblocks())
        throw std::out_of_range("test generated SU2 local block index");
    const auto& row = generated_su2_rdm::local_blocks[index];
    return {row.family, row.source,         row.target, row.two_rank,
            row.action, row.particle_delta, row.rme};
}

inline int local_digit(ReducedCharge charge, int two_m) {
    if (charge.particle_number == 0)
        return 0;
    if (charge.particle_number == 2)
        return 3;
    return two_m == 1 ? 1 : 2;
}

// Test-only exact expansion of the retained highest-weight SU(2) state. The
// factorial Clebsch-Gordan implementation is independent of production Wigner
// and contraction kernels, and the explicit 4^L allocation is intentionally
// bounded by vibemaquis_test::fock_dimension.
inline std::vector<double> expand_highest_weight(std::span<const MpsTensor> sites,
                                                 ReducedCharge target) {
    if (sites.empty())
        throw std::invalid_argument("test SU2 expansion requires a nonempty state");
    std::vector<double> result(vibemaquis_test::fock_dimension(sites.size()), 0.0);
    std::vector<int> digits(sites.size(), 0);
    std::function<void(std::size_t, ReducedCharge, std::size_t, int, double)> visit;
    visit = [&](std::size_t site, ReducedCharge left, std::size_t left_offset, int left_m,
                double amplitude) {
        if (site == sites.size()) {
            if (left == target && left_offset == 0U && left_m == target.spin_twice)
                result[vibemaquis_test::state_index(digits)] += amplitude;
            return;
        }
        const auto& tensor = sites[site];
        for (const auto& physical : tensor.physical_index().sectors())
            for (int pm = -physical.charge.spin_twice; pm <= physical.charge.spin_twice; pm += 2) {
                digits[site] = local_digit(physical.charge, pm);
                for (const auto& right : tensor.right_index().sectors()) {
                    if (tensor.left_product_basis().find(physical.charge, left, right.charge) ==
                        nullptr)
                        continue;
                    const int rm = left_m + pm;
                    const double cg = vibemaquis_test::clebsch_gordan(
                        left.spin_twice, left_m, physical.charge.spin_twice, pm,
                        right.charge.spin_twice, rm);
                    if (cg == 0.0)
                        continue;
                    for (std::size_t p = 0; p < physical.reduced_dimension; ++p)
                        for (std::size_t r = 0; r < right.reduced_dimension; ++r) {
                            const double value = tensor.element(physical.charge, left, right.charge,
                                                                p, left_offset, r);
                            if (value != 0.0)
                                visit(site + 1U, right.charge, r, rm, amplitude * value * cg);
                        }
                }
            }
    };
    visit(0U, ReducedCharge{}, 0U, 0, 1.0);
    return result;
}

inline std::vector<double> expand_highest_weight(const WF& wavefunction) {
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    if (!snapshot || !std::holds_alternative<dmrg_detail::Su2RetainedState>(snapshot.state()))
        throw std::invalid_argument("test SU2 expansion requires a retained SU2 state");
    const auto& state = std::get<dmrg_detail::Su2RetainedState>(snapshot.state());
    return expand_highest_weight(state.sites, state.target);
}

struct ExactFockAssessment {
    double norm_squared = 0.0;
    double rayleigh_energy = 0.0;
    double residual = 0.0;
    double variance = 0.0;
};

inline ExactFockAssessment assess_exact_fock_state(const WF& wavefunction,
                                                   const FcidumpData& integrals) {
    const auto state = expand_highest_weight(wavefunction);
    const auto action = determinant_test::dense_hamiltonian_action(integrals, state);
    ExactFockAssessment result;
    result.norm_squared = std::inner_product(state.begin(), state.end(), state.begin(), 0.0);
    const double numerator = std::inner_product(state.begin(), state.end(), action.begin(), 0.0);
    if (!(result.norm_squared > 0.0) || !std::isfinite(result.norm_squared) ||
        !std::isfinite(numerator))
        throw std::runtime_error("test SU2 exact assessment is nonfinite");
    result.rayleigh_energy = numerator / result.norm_squared;
    double residual_squared = 0.0;
    for (std::size_t i = 0; i < state.size(); ++i) {
        const double centered = action[i] - result.rayleigh_energy * state[i];
        residual_squared += centered * centered;
    }
    result.variance = residual_squared / result.norm_squared;
    result.residual = std::sqrt(result.variance);
    return result;
}

} // namespace vibemaquis::su2_test

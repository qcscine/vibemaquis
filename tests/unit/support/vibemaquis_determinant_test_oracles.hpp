#pragma once
#include "dmrg/hamiltonian/integrals.hpp"
#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>
namespace vibemaquis::determinant_test {
struct AppliedFermion {
    std::size_t state;
    double sign;
};
inline std::optional<AppliedFermion> apply_fermion(std::size_t state, std::size_t mode,
                                                   bool create) {
    const std::size_t mask = std::size_t{1} << mode;
    if (((state & mask) != 0U) == create)
        return std::nullopt;
    const auto lower = mask - 1U;
    const double sign = (std::popcount(state & lower) & 1U) ? -1.0 : 1.0;
    return AppliedFermion{create ? state | mask : state & ~mask, sign};
}

struct WrittenFermion {
    std::size_t mode;
    bool create;
};
inline std::optional<AppliedFermion> apply_written(std::size_t state,
                                                   std::span<const WrittenFermion> operators) {
    double sign = 1.0;
    for (std::size_t i = operators.size(); i-- > 0U;) {
        const auto next = apply_fermion(state, operators[i].mode, operators[i].create);
        if (!next)
            return std::nullopt;
        state = next->state;
        sign *= next->sign;
    }
    return AppliedFermion{state, sign};
}

inline std::vector<double> dense_hamiltonian_action(const FcidumpData& x,
                                                    std::span<const double> input,
                                                    double two_body_scale = 0.5,
                                                    bool swap_k_and_j = false) {
    const std::size_t dimension = std::size_t{1} << (2U * x.norb);
    if (input.size() != dimension)
        throw std::invalid_argument("oracle dimension");
    std::vector<double> output(dimension, 0.0);
    const auto mode = [](std::size_t site, std::size_t spin) { return 2U * site + spin; };
    for (std::size_t source = 0; source < dimension; ++source) {
        if (input[source] == 0.0)
            continue;
        output[source] += x.core_energy * input[source];
        for (std::size_t i = 0; i < x.norb; ++i)
            for (std::size_t j = 0; j < x.norb; ++j)
                for (std::size_t spin = 0; spin < 2U; ++spin) {
                    const std::array<WrittenFermion, 2> ops{
                        {{mode(i, spin), true}, {mode(j, spin), false}}};
                    if (const auto applied = apply_written(source, ops))
                        output[applied->state] += x.one_body(i, j) * applied->sign * input[source];
                }
        for (std::size_t i = 0; i < x.norb; ++i)
            for (std::size_t j = 0; j < x.norb; ++j)
                for (std::size_t k = 0; k < x.norb; ++k)
                    for (std::size_t l = 0; l < x.norb; ++l)
                        for (std::size_t sigma = 0; sigma < 2U; ++sigma)
                            for (std::size_t tau = 0; tau < 2U; ++tau) {
                                const std::size_t second_creation = swap_k_and_j ? j : k;
                                const std::array<WrittenFermion, 4> ops{
                                    {{mode(i, sigma), true},
                                     {mode(second_creation, tau), true},
                                     {mode(l, tau), false},
                                     {mode(j, sigma), false}}};
                                if (const auto applied = apply_written(source, ops))
                                    output[applied->state] += two_body_scale *
                                                              x.two_body(i, j, k, l) *
                                                              applied->sign * input[source];
                            }
    }
    return output;
}

} // namespace vibemaquis::determinant_test

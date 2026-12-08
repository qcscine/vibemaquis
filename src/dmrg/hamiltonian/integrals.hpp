#pragma once

#include "linalg/dense_matrix.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace vibemaquis {

struct TwoBody {
    std::size_t norb = 0;
    std::vector<double> data;

    double& operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) noexcept {
        return data[((i * norb + j) * norb + k) * norb + l];
    }
    double operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const noexcept {
        return data[((i * norb + j) * norb + k) * norb + l];
    }
};

// The eight index tuples of (ij|kl) under real-orbital permutational symmetry.
[[nodiscard]] inline std::array<std::array<std::size_t, 4>, 8>
two_body_orbit(std::size_t i, std::size_t j, std::size_t k, std::size_t l) noexcept {
    return {{{i, j, k, l},
             {j, i, k, l},
             {i, j, l, k},
             {j, i, l, k},
             {k, l, i, j},
             {l, k, i, j},
             {k, l, j, i},
             {l, k, j, i}}};
}

// Sets every element of an orbit to `value`.
inline void assign_two_body_orbit(TwoBody& tensor,
                                  const std::array<std::array<std::size_t, 4>, 8>& orbit,
                                  double value) noexcept {
    for (const auto& x : orbit)
        tensor(x[0], x[1], x[2], x[3]) = value;
}

// +0.0 for either signed zero; any other value unchanged.
[[nodiscard]] inline double normalized_zero(double value) noexcept {
    return value == 0.0 ? 0.0 : value;
}

using OneBody = DenseMatrix<double>;

struct FcidumpData {
    std::size_t norb = 0;
    int nelec = 0;
    int ms2 = 0;
    std::vector<int> orbsym;
    double core_energy = 0.0;
    OneBody one_body;
    TwoBody two_body;

    FcidumpData() = default;
    FcidumpData(const FcidumpData&) = delete;
    FcidumpData& operator=(const FcidumpData&) = delete;
    FcidumpData(FcidumpData&&) noexcept = default;
    FcidumpData& operator=(FcidumpData&&) noexcept = default;
};

} // namespace vibemaquis

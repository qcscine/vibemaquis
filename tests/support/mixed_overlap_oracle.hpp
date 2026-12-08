#pragma once
// Test oracle: <reference|current> environments contracted densely on the host, and the reference
// pairs projected into the current pair (production: dmrg/run/root_projections).

#include "dense_contraction.hpp"
#include "solver/local_linear_algebra.hpp"
#include "two_site_tensor_ops.hpp"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace vibemaquis {

class Su2MixedOverlapEnvironments {
public:
    Su2MixedOverlapEnvironments(std::span<const std::span<const MpsTensor>> references,
                                std::span<const MpsTensor> current,
                                std::span<const LocalAlgebra> algebra);
    [[nodiscard]] std::vector<TwoSiteTensor>
    two_site_vectors(std::size_t first_site, const TwoSiteTensor& current_shape) const;
    [[nodiscard]] std::vector<Boundary> stage_left(std::size_t site,
                                                   const MpsTensor& current) const;
    void commit_left(std::size_t site, std::vector<Boundary> staged) noexcept;

private:
    std::vector<std::span<const MpsTensor>> references_;
    std::span<const LocalAlgebra> algebra_;
    std::vector<std::vector<Boundary>> left_;
    std::vector<std::vector<Boundary>> right_;
};

} // namespace vibemaquis

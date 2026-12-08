#pragma once
// Test oracle: <bra|ket> folded densely on the host with an identity MPO (production:
// dmrg_detail::overlap on the planned engine).

#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"

#include <span>

namespace vibemaquis {

[[nodiscard]] double dense_overlap(std::span<const MpsTensor> bra, std::span<const MpsTensor> ket,
                                   std::span<const LocalAlgebra> algebra);

} // namespace vibemaquis

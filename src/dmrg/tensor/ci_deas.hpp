#pragma once

#include "dmrg/tensor/mps.hpp"

#include <span>
#include <vector>

namespace vibemaquis::dmrg_detail {

// The minimum one-body-diagonal legal occupation, with ties in original orbital order.
[[nodiscard]] std::vector<int> ci_deas_reference(std::span<const ReducedIndex> physical,
                                                 std::span<const double> diagonal,
                                                 std::span<const std::size_t> original_order,
                                                 ReducedCharge target);

// A path contains cumulative prefix charges, including its starting cut and the total target.
using CiDeasPath = std::vector<ReducedCharge>;
struct CiDeasEnvironment {
    std::vector<MpsTensor> suffix;
    ReducedIndex index;
    std::vector<CiDeasPath> paths;
    std::size_t capacity = 0U, unrestricted_capacity = 0U;
    std::vector<std::size_t> activated;
    int excitation_level = 0;
};

[[nodiscard]] std::size_t ci_deas_capacity(const ReducedIndex& left,
                                           const ReducedIndex& first_physical,
                                           const ReducedIndex& second_physical,
                                           const ReducedIndex& environment);

// Preserve `left`; select a suffix basis for the pair starting at `first`. Counts saturate
// above every useful dimension; only the selected paths are enumerated and identical tails merge.
[[nodiscard]] CiDeasEnvironment
ci_deas_environment(std::span<const ReducedIndex> physical, ReducedCharge target,
                    const ReducedIndex& left, std::size_t first, std::span<const int> reference,
                    std::span<const std::size_t> priority, int excitation_level,
                    std::size_t bond_dimension);

// Transfer the carried centre through the old suffix site, matching identical routing tails
// against the new suffix. Return the projected norm of the normalized incoming state; zero
// installs the deterministic random centre (also used when there is no previous environment).
double install_ci_deas(std::span<MpsTensor> sites, std::size_t first,
                       CiDeasEnvironment& environment, std::uint64_t seed,
                       std::span<const CiDeasPath> previous_paths = {});

} // namespace vibemaquis::dmrg_detail

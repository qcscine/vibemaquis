#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace vibemaquis::dmrg_detail {

// Lower roots projected out of a constrained solve, on the run's engine. Per reference, the
// transition boundaries <current|reference> of the root string at every cut, both states padded to
// the union of their bonds there; per bond, each reference pair's projection into the current pair
// basis: the identity action over those boundaries applied to the reference pair.
class Su2RootProjections {
public:
    // The boundaries the first sweep reads: from the right end when it runs rightward, else from
    // the left end.
    Su2RootProjections(PlannedBackend& engine,
                       std::span<const std::span<const MpsTensor>> references,
                       std::span<const MpsTensor> current, std::span<const LocalAlgebra> algebra,
                       std::span<const PG> irreps, bool first_rightward);

    // Each reference's projection into `basis`, the pair basis of the current sites first and
    // first + 1.
    [[nodiscard]] std::vector<std::vector<double>> vectors(std::size_t first,
                                                           std::span<const MpsTensor> current,
                                                           const Su2PairCoupledBasis& basis);
    // After the split of bond first: the boundaries past the site the sweep left behind (site
    // first rightward, first + 1 leftward).
    void advanced(std::size_t first, bool rightward, std::span<const MpsTensor> current);

private:
    // Reference `r`'s boundary past `site`: the left one at cut site + 1 from cut site, the right
    // one at cut site from cut site + 1.
    void step_left(std::size_t r, std::size_t site, std::span<const MpsTensor> current);
    void step_right(std::size_t r, std::size_t site, std::span<const MpsTensor> current);

    PlannedBackend& engine_;
    std::span<const std::span<const MpsTensor>> references_;
    std::span<const LocalAlgebra> algebra_;
    std::span<const PG> irreps_;
    std::vector<std::vector<std::optional<PlannedState>>> left_, right_; // [reference][cut]
};

} // namespace vibemaquis::dmrg_detail

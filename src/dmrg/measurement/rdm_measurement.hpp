#pragma once
#include "dmrg/measurement/rdm_sweep.hpp"
#include "vibemaquis/dmrg.hpp"
#include <cstddef>
#include <span>
#include <vector>
namespace vibemaquis::measurement_detail {
// Checks a diagonal G1 and/or G2 of `wavefunction` (row-major over original orbitals; an empty
// span is not checked): finite values, zeros outside the totally symmetric point-group sector,
// and, given both, the paired contraction sum_x G2[p,q,x,x] = (N - 1) G1[p,q]. Throws
// SweepNumericalError.
void validate_rdm12(const WF& wavefunction, std::span<const double> rdm1,
                    std::span<const double> rdm2);
// The elements' values in request order (element i lands in slot i) from one host sweep that
// takes the wavefunction's lease. Throws SweepNumericalError on a nonfinite value.
[[nodiscard]] std::vector<double> measure_selected(const WF& wavefunction,
                                                   std::vector<SweepElement> elements,
                                                   const Execution& execution);
// Chain order of a symmetric row-major L x L mutual-information matrix: the orbitals sorted by
// the second eigenvector of its graph Laplacian (the Fiedler vector), as OrbQInfo::fiedler_order.
[[nodiscard]] std::vector<std::size_t> fiedler_order(std::span<const double> mutual_info,
                                                     std::size_t l);
} // namespace vibemaquis::measurement_detail

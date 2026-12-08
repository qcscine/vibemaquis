#pragma once

#include "dmrg/tensor/reduced_tensor.hpp"

#include <array>

// The SU(2) coupling conventions the generated tables are checked against: QCMaquis's
// normalizations and the frozen tree change. Production reads the tables; only tests evaluate
// these.
namespace vibemaquis {

[[nodiscard]] SpinDescriptor adjoint(SpinDescriptor descriptor) noexcept;

// Pinned authority: QCMaquis 59635575, gsl_coupling.h:169-207: set_coupling scales
// mod_coupling (reduced_tensor.hpp) by sqrt(d_i d_a / (d_g d_c)), d = 2S+1. Compared with
// unit_recoupling over the keys of the generated oracle recoupling_table.inc
// (test_recoupling.cpp).
[[nodiscard]] std::array<double, 4> set_coupling(int a, int b, int c, int d, int e, int f, int g,
                                                 int h, int i, double initial);

// Uniform ordered MPO-bond factor from QCMaquis 59635575,
// site_operator_algorithms.h:371-375: (-1)^((l+r+lo+ro)/2) sqrt(d_m d_t) 6j, equal to
// the generated tree change T(l, r, ro; t, m, lo) (test_vibemaquis_reduced_tensor.cpp).
[[nodiscard]] double ordered_mpo_coupling_factor(int left_bond_spin, int middle_bond_spin,
                                                 int right_bond_spin, int left_operator_rank,
                                                 int right_operator_rank, int target_rank);

// Frozen ((a x b)_ab x c)_total -> (a x (b x c)_bc)_total tree change, from the generated
// projection_table.inc. Inadmissible triangles are exact zero; an admissible lookup
// miss is fatal.
[[nodiscard]] double three_factor_recoupling(int a, int b, int c, int ab, int bc, int total);

} // namespace vibemaquis

#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define VM_JACOBI_HOST_DEVICE __host__ __device__
#else
#define VM_JACOBI_HOST_DEVICE
#endif

namespace vibemaquis::solver {

// The solvers' denominator floors.
inline constexpr double jacobi_absolute_floor = 1.0e-12; // numeric-literal: denominator floor
inline constexpr double jacobi_relative_floor = 1.0e-10; // numeric-literal: denominator floor

// The Davidson (Jacobi) correction's denominator theta - diagonal, held at least
// max(absolute_floor, relative_floor * max(1, |theta|, |diagonal|)) away from zero. The host and
// device preconditioners share it, so both take the same steps.
VM_JACOBI_HOST_DEVICE inline double
jacobi_denominator(double theta, double diagonal, double absolute_floor, double relative_floor) {
    const double floor =
        fmax(absolute_floor, relative_floor * fmax(1.0, fmax(fabs(theta), fabs(diagonal))));
    double denominator = theta - diagonal;
    if (fabs(denominator) < floor)
        denominator = copysign(floor, denominator == 0.0 ? 1.0 : denominator);
    return denominator;
}

} // namespace vibemaquis::solver

#undef VM_JACOBI_HOST_DEVICE

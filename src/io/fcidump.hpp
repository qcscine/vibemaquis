#pragma once

#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/support/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <istream>
#include <string>
#include <string_view>

namespace vibemaquis::dmrg_detail {

struct FcidumpIoError : ValidationError {
    using ValidationError::ValidationError;
};

struct ParsedInput {
    FcidumpData integrals;
    std::size_t one_body_nrecords = 0;
    std::size_t two_body_nrecords = 0;
};

// Two records of one integral (FCIDUMP mates, or symmetric direct-integral elements) must
// agree to this relative tolerance; the first is kept. Exports commonly write mirrored
// elements that differ in the last bit.
inline constexpr double integral_symmetry_tolerance = 1.0e-12;

[[nodiscard]] inline bool integral_mates_agree(double lhs, double rhs) noexcept {
    const double scale = std::max({1.0, std::abs(lhs), std::abs(rhs)});
    return std::abs(lhs - rhs) <= integral_symmetry_tolerance * scale;
}

// Whether `nelec` electrons in `norb` spatial orbitals can carry a spin (or spin projection) of
// `spin_twice`/2.
[[nodiscard]] inline bool feasible_spin(int nelec, long long spin_twice,
                                        std::size_t norb) noexcept {
    return spin_twice >= 0 && spin_twice <= nelec &&
           spin_twice <= 2LL * static_cast<long long>(norb) - nelec &&
           ((nelec - spin_twice) & 1) == 0;
}

ParsedInput parse_fcidump(std::istream& input);
ParsedInput parse_fcidump(std::string_view text);
ParsedInput parse_fcidump_file(const std::filesystem::path& path);

} // namespace vibemaquis::dmrg_detail

#pragma once

#include "io/fcidump.hpp"

#include <string>
#include <string_view>

namespace vibemaquis::dmrg_detail {

inline constexpr std::string_view integral_identity_abi = "vibemaquis.direct-integrals.identity.v1";

std::string integral_identity(const FcidumpData& integrals, std::string_view group_name,
                              int target_spin_twice, int target_irrep);

} // namespace vibemaquis::dmrg_detail

#pragma once

#include "dmrg/hamiltonian/model.hpp"
#include "io/checkpoint.hpp"
#include "io/fcidump.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis::dmrg_detail {

inline constexpr double forbidden_integral_zero_tolerance = 1.0e-12;

[[nodiscard]] ParsedInput load_dmrg_input(const DMRGOpts& opts, const ParsedInput* prepared_input);
FcidumpData permute_integrals(FcidumpData input, std::span<const std::size_t> order);
enum class PointGroupEncoding { c1, xor_irreps_1_to_8 };
[[nodiscard]] PointGroupEncoding point_group_encoding(const FcidumpData&);
[[nodiscard]] PG target_point_group(const Su2Sector&);
void validate_particle_sector(const Su2Sector& target, const FcidumpData& integrals);
std::vector<PG> normalize_and_validate(const DMRGOpts& opts, FcidumpData& integrals);
struct PreparedDMRGInput {
    ParsedInput input;
    double wall_seconds = 0.0;
    double input_seconds = 0.0;
    double checkpoint_seconds = 0.0;
    std::optional<RestartState> checkpoint;
    std::string checkpoint_fallback_reason;
    std::vector<PG> irreps;
    ReducedCharge target;
};

// Load and validate input once, and decide checkpoint initialization before tensor I/O.
[[nodiscard]] PreparedDMRGInput prepare_dmrg_input(DMRGOpts&, const ParsedInput*, MultiRootMethod);
[[nodiscard]] MultiRootMethod root_method(const DMRGOpts&);
void validate_common_request_controls(const DMRGOpts& opts);
void validate_fcidump_source(const FcidumpSource& source);
void validate_order(std::span<const std::size_t> order, std::size_t count);

} // namespace vibemaquis::dmrg_detail

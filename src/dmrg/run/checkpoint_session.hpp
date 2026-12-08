#pragma once

#include "dmrg/runtime/telemetry.hpp"
#include "io/checkpoint.hpp"

#include <chrono>
#include <functional>
#include <string>
#include <string_view>

namespace vibemaquis {
struct FcidumpData;
struct DMRGOpts;
} // namespace vibemaquis

namespace vibemaquis::dmrg_detail {

// The roots of the run a checkpoint session belongs to.
struct ChkpRoots {
    CheckpointMethod method = CheckpointMethod::sequential;
    std::size_t nroots = 1U;
    std::vector<double> weights; // state averaging: normalized
};

struct ChkpRuntime {

    const ChkpOpts* options = nullptr;
    std::optional<RestartIdentity> identity;
    std::optional<RestartState> restart;
    std::unique_ptr<CheckpointReader> reader;
    std::optional<ChkpReservation> output;
    // Multi-root runs: the roots written beside the MPS, kept current by the drivers.
    std::optional<MultiRootSection> roots;
    // Sweep `s` runs left to right when `(s + sweep_origin) % 2 == 0`; see RestartState.
    std::size_t sweep_origin = 0U;
    ScalarPhaseTiming owned_timing;
    ScalarPhaseTiming* timing = nullptr;
    DMRGResult record;
    std::string configuration, pending_record;
    // What a restart does that the run's options do not show (run warnings).
    std::vector<RunWarning> restart_warnings;
    std::function<void(std::string_view)> result_commit;
};

[[nodiscard]] ChkpRuntime make_chkp_runtime(const ChkpOpts*, const FcidumpSource*);
// Enables timing collection even for checkpoint-only C++ runs.
void initialize_result_session(ChkpRuntime&, ScalarPhaseTiming*,
                               const std::function<void(std::string_view)>& result_commit = {},
                               std::string_view configuration = {});
// Capture the completed roots before writing the matching checkpoint; publish afterwards.
void record_sweep(ChkpRuntime&, std::span<const RootResult>);
void commit_sweep_result(ChkpRuntime&);
// Uses an explicit prepared start, or reads and validates a continuation.
void begin_chkp_session(ChkpRuntime&, const ::vibemaquis::DMRGOpts&, const std::string&,
                        std::span<const PG> irreps, ReducedCharge target,
                        RestartState* prepared_start, const ChkpRoots& = {});
// The energies are the last sweep's and, when there was one, the sweep's before it.
void write_chkp(ChkpRuntime&, const RestartIdentity&, const WFMetadata&, std::span<const MpsTensor>,
                std::span<const PG>, ReducedCharge, std::size_t, double, std::optional<double>,
                bool, StabilityCursor = {});
[[nodiscard]] std::string chkp_integral_identity(const ::vibemaquis::DMRGOpts&, const FcidumpData&);
[[nodiscard]] RestartIdentity chkp_identity(const ::vibemaquis::DMRGOpts&, const std::string&,
                                            std::size_t nsites, const ChkpRoots& = {});

} // namespace vibemaquis::dmrg_detail

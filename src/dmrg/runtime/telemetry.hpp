#pragma once
// IWYU pragma: private, include "dmrg/api/timing.hpp"

#include "dmrg/runtime/timeline.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace YAML {
class Node;
}

namespace vibemaquis {
struct SplitTiming;
}

namespace vibemaquis::dmrg_detail {

using ScalarUpdatePhaseWallSeconds = UpdatePhaseWallSecondsProgress;

// Caller-side work before run_su2_ground_root's own setup timer starts: its parts (input, the
// integrals lowered to tagged Hamiltonian terms, the MPS-independent coefficient plan) and the
// whole, which they are part of.
struct ScalarPreparationTimingRecord {
    double ci_deas_pilot_wall_seconds = 0.0;
    double orbital_order_wall_seconds = 0.0; // the Fiedler-ordering pre-run, when there is one
    double input_wall_seconds = 0.0;
    double input_transform_validate_wall_seconds = 0.0;
    double lowering_wall_seconds = 0.0;
    double coefficient_plan_wall_seconds = 0.0;
    double total_wall_seconds = 0.0;
    SegmentSeconds lowering_segment_seconds{}, coefficient_plan_segment_seconds{};
};

// The batched route's work: planned steps, solves and applies with their FLOPs, and the stored
// states' tiers. A sequential run combines one session per root; work sums over them.
struct ScalarBatchedGpuTimingRecord {
    std::size_t sessions = 1U;
    std::size_t devices = 1U;
    std::size_t steps = 0U, solves = 0U, applies = 0U;
    double action_flops = 0.0, step_flops = 0.0;
    std::size_t spilled_bytes = 0U;      // stored values moved to the host tier
    std::size_t disk_spilled_bytes = 0U; // stored values written to files
    std::size_t disk_read_bytes = 0U;
    // Stored states' bytes, and the bytes of the layouts their readers read them in.
    std::size_t adjoint_stored_bytes = 0U, adjoint_full_equivalent_bytes = 0U;
    // The applies' device seconds by phase on the busiest device (PlannedStatistics).
    double apply_gather_seconds = 0.0, apply_graph_seconds = 0.0, apply_reduce_seconds = 0.0;
};

// Named per-device values: every rank's devices in rank order (PlannedReport).
using DeviceTable = std::vector<std::pair<std::string, std::vector<double>>>;

// One update's batched work: its solve's applies and the boundary step before it, and per device
// by phase where its stream and its thread spent their time, the applies' FLOPs, and memory.
struct ScalarGpuActionUpdateRecord {
    std::size_t applies = 0U;
    double action_flops = 0.0;
    double step_flops = 0.0;
    DeviceTable stream_seconds, host_seconds, flops, bytes;
    DeviceTable devices{}, transfer_bytes{}, transfer_counts{}, exchange_stream_seconds{};
    DeviceTable spill_seconds{}, spill_bytes{}, spill_counts{};
    DeviceTable graph_counts{}, matrix_work{};
};

struct ScalarSetupPhaseTimingRecord {
    double mps_wall_seconds = 0.0;
    // The route's construction (host: initial boundaries; batched CUDA: device and boundaries).
    double initial_boundary_wall_seconds = 0.0;
    double device_wall_seconds = 0.0;
    // Boundary-operator bond dimensions reported before the first sweep, computed beside the setup:
    // their own time and the part the setup waited for.
    double preflight_prepare_wall_seconds = 0.0;
    double preflight_wall_seconds = 0.0, preflight_wait_seconds = 0.0;
    double total_wall_seconds = 0.0;
    // The driver thread's time in the route's construction by segment, and the devices' report
    // over it (batched CUDA).
    SegmentSeconds segment_seconds{};
    std::optional<ScalarGpuActionUpdateRecord> cuda{};
    DeviceTable rank_telemetry{};
};

struct CiDeasStepRecord {
    std::size_t candidate_capacity = 0U, unrestricted_capacity = 0U, environment_size = 0U;
    std::vector<std::size_t> activated_orbitals;
    int excitation_level = 0;
    bool projected_guess = false;
    double projected_guess_norm = 0.0;
    double environment_wall_seconds = 0.0, boundary_wall_seconds = 0.0;
};

struct ScalarUpdatePhaseTimingRecord {
    // The root the update optimized; none for a state-averaged update, which serves all roots.
    std::optional<std::size_t> root;
    std::size_t sweep = 0U;
    SweepDirection direction = SweepDirection::left_to_right;
    std::size_t bond = 0U;
    ScalarUpdatePhaseWallSeconds phase_wall_seconds;
    // The main thread's time by segment, from the end of the previous update to this one's.
    SegmentSeconds segment_seconds{};
    std::optional<ScalarGpuActionUpdateRecord> gpu_action;
    std::optional<CiDeasStepRecord> ci_deas;
    DeviceTable rank_telemetry{};
    // SVDs of this update that dgesdd failed to converge and dgesvd factorized.
    std::uint64_t svd_qr_retries = 0U;
};

struct ScalarPhaseTiming {
    // Parsed once at checkpoint load; shared with the restart's scientific history readers.
    std::shared_ptr<const YAML::Node> restart_record;
    ScalarSetupPhaseTimingRecord setup;
    ScalarPreparationTimingRecord preparation;
    double sweep_finalize_wall_seconds = 0.0;
    // State averaging: the host one-site solve of the common centre after the last sweep.
    std::vector<ScalarUpdatePhaseTimingRecord> updates;
    std::optional<ScalarBatchedGpuTimingRecord> batched_gpu;
};

// The attributed phases of an update, in report order: progress key (the YAML key adds
// "_wall_seconds"), console label and field. `update` is their sum plus `unattributed`.
struct UpdatePhaseField {
    using Seconds = double ScalarUpdatePhaseWallSeconds::*;
    std::string_view key;
    std::string_view label;
    Seconds seconds;
};
inline constexpr std::array<UpdatePhaseField, 8U> update_phase_fields{{
    {"merge", "Merge", &ScalarUpdatePhaseWallSeconds::merge},
    {"descriptor", "Descriptors", &ScalarUpdatePhaseWallSeconds::descriptor},
    {"diagonal", "Diagonal", &ScalarUpdatePhaseWallSeconds::diagonal},
    {"local_solve", "Local Solve", &ScalarUpdatePhaseWallSeconds::local_solve},
    {"noise", "Noise", &ScalarUpdatePhaseWallSeconds::noise},
    {"split", "Split", &ScalarUpdatePhaseWallSeconds::split},
    {"gauge", "Gauge", &ScalarUpdatePhaseWallSeconds::gauge},
    {"boundary", "Boundary", &ScalarUpdatePhaseWallSeconds::boundary},
}};

// Closes an update of `update_seconds`: the part no phase covers becomes `unattributed`.
inline void close_update_phases(ScalarUpdatePhaseWallSeconds& phases, double update_seconds) {
    phases.update = update_seconds;
    double attributed = 0.0;
    for (const auto& field : update_phase_fields)
        attributed += phases.*field.seconds;
    phases.unattributed = std::max(0.0, update_seconds - attributed);
}

// Every update's phase wall seconds, summed.
[[nodiscard]] inline ScalarUpdatePhaseWallSeconds phase_totals(const ScalarPhaseTiming& timing) {
    ScalarUpdatePhaseWallSeconds total;
    for (const auto& update : timing.updates) {
        const auto& phase = update.phase_wall_seconds;
        total.update += phase.update;
        for (const auto& field : update_phase_fields)
            total.*field.seconds += phase.*field.seconds;
        total.unattributed += phase.unattributed;
    }
    return total;
}

// Setup of one more root's sweep (sequential roots each build their own state and boundaries).
void accumulate_setup(ScalarSetupPhaseTimingRecord& total,
                      const ScalarSetupPhaseTimingRecord& session);

// Per-rank host phases, segments, local split work and MPI calls since the previous report.
[[nodiscard]] DeviceTable collect_rank_telemetry(const ScalarUpdatePhaseWallSeconds& phases,
                                                 const SegmentSeconds& segments,
                                                 const SplitTiming& split);

// The record of a run whose earlier device sessions total `earlier`, with `session` the
// cumulative record of its current one.
[[nodiscard]] ScalarBatchedGpuTimingRecord
combine_batched_gpu(const ScalarBatchedGpuTimingRecord& earlier,
                    const ScalarBatchedGpuTimingRecord& session);

} // namespace vibemaquis::dmrg_detail

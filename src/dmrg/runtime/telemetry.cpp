#include "dmrg/runtime/telemetry.hpp"

#include "dmrg/tensor/two_site.hpp"
#include "execution/communicator.hpp"

#include <algorithm>
#include <span>
#include <string>
#include <vector>

namespace vibemaquis::dmrg_detail {

namespace {
DeviceTable gather_rank_telemetry(DeviceTable result) {
    auto* ranks = vm::execution::world();
    if (ranks != nullptr) {
        const auto mpi = ranks->take_timing();
        constexpr std::array names{"sum", "max", "gather", "broadcast", "barrier"};
        for (std::size_t i = 0U; i < names.size(); ++i) {
            const auto key = "mpi." + std::string(names[i]);
            result.emplace_back(key + "_seconds", std::vector{mpi.seconds[i]});
            result.emplace_back(key + "_calls", std::vector{double(mpi.calls[i])});
            result.emplace_back(key + "_bytes", std::vector{double(mpi.bytes[i])});
        }
        std::vector<double> mine, all(result.size() * ranks->size());
        for (const auto& row : result)
            mine.push_back(row.second.front());
        ranks->gather(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(all)));
        (void)ranks->take_timing(); // reporting's own gather is excluded
        for (std::size_t i = 0U; i < result.size(); ++i) {
            auto& values = result[i].second;
            values.clear();
            for (std::size_t rank = 0U; rank < ranks->size(); ++rank)
                values.push_back(all[rank * result.size() + i]);
        }
    }
    return result;
}
} // namespace

DeviceTable collect_rank_telemetry(const ScalarUpdatePhaseWallSeconds& phases,
                                   const SegmentSeconds& segments, const SplitTiming& split) {
    DeviceTable result;
    const auto add = [&](std::string name, double value) {
        result.emplace_back(std::move(name), std::vector{value});
    };
    add("phase.update", phases.update);
    for (const auto& field : update_phase_fields)
        add("phase." + std::string(field.key), phases.*field.seconds);
    add("phase.unattributed", phases.unattributed);
    for (std::size_t i = 0U; i < segments.size(); ++i)
        add("segment." + std::string(segment_names[i]), segments[i]);
    add("split.device_svd_seconds", split.device_svd_seconds);
    add("split.host_svd_seconds", split.host_svd_seconds);
    add("split.input_agreement_seconds", split.input_agreement_seconds);
    add("split.exchange_seconds", split.exchange_seconds);
    add("split.selection_seconds", split.selection_seconds);
    add("split.assembly_seconds", split.assembly_seconds);
    add("split.largest_block_rows", double(split.largest_block_rows));
    add("split.largest_block_cols", double(split.largest_block_cols));
    add("split.largest_block_seconds", split.largest_block_seconds);
    add("split.largest_block_device", split.largest_block_device ? 1.0 : 0.0);
    return gather_rank_telemetry(std::move(result));
}

void accumulate_setup(ScalarSetupPhaseTimingRecord& total,
                      const ScalarSetupPhaseTimingRecord& session) {
    DeviceTable rows{{"setup.mps", {session.mps_wall_seconds}},
                     {"setup.initial_boundary", {session.initial_boundary_wall_seconds}},
                     {"setup.device", {session.device_wall_seconds}},
                     {"setup.total", {session.total_wall_seconds}}};
    for (std::size_t i = 0U; i < session.segment_seconds.size(); ++i)
        rows.emplace_back("segment." + std::string(segment_names[i]),
                          std::vector{session.segment_seconds[i]});
    const auto gathered = gather_rank_telemetry(std::move(rows));
    if (total.rank_telemetry.empty())
        total.rank_telemetry = gathered;
    else
        for (std::size_t i = 0U; i < gathered.size(); ++i)
            for (std::size_t r = 0U; r < gathered[i].second.size(); ++r)
                total.rank_telemetry[i].second[r] += gathered[i].second[r];
    total.mps_wall_seconds += session.mps_wall_seconds;
    total.initial_boundary_wall_seconds += session.initial_boundary_wall_seconds;
    total.device_wall_seconds += session.device_wall_seconds;
    total.preflight_prepare_wall_seconds += session.preflight_prepare_wall_seconds;
    total.preflight_wall_seconds += session.preflight_wall_seconds;
    total.preflight_wait_seconds += session.preflight_wait_seconds;
    for (std::size_t s = 0U; s < total.segment_seconds.size(); ++s)
        total.segment_seconds[s] += session.segment_seconds[s];
    if (session.cuda) // the latest session's devices
        total.cuda = session.cuda;
    total.total_wall_seconds += session.total_wall_seconds;
}

ScalarBatchedGpuTimingRecord combine_batched_gpu(const ScalarBatchedGpuTimingRecord& earlier,
                                                 const ScalarBatchedGpuTimingRecord& session) {
    auto total = session;
    total.sessions = earlier.sessions + session.sessions;
    total.devices = std::max(earlier.devices, session.devices);
    total.steps += earlier.steps;
    total.solves += earlier.solves;
    total.applies += earlier.applies;
    total.action_flops += earlier.action_flops;
    total.step_flops += earlier.step_flops;
    total.spilled_bytes += earlier.spilled_bytes;
    total.disk_spilled_bytes += earlier.disk_spilled_bytes;
    total.disk_read_bytes += earlier.disk_read_bytes;
    total.adjoint_stored_bytes += earlier.adjoint_stored_bytes;
    total.adjoint_full_equivalent_bytes += earlier.adjoint_full_equivalent_bytes;
    total.apply_gather_seconds += earlier.apply_gather_seconds;
    total.apply_graph_seconds += earlier.apply_graph_seconds;
    total.apply_reduce_seconds += earlier.apply_reduce_seconds;
    return total;
}

} // namespace vibemaquis::dmrg_detail

#pragma once

#include "frontend/configuration.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/progress.hpp"

#include <iosfwd>
#include <map>
#include <optional>
#include <span>
#include <tuple>

namespace vibemaquis::dmrg_detail {
struct ScalarPhaseTiming;
}

namespace vm::frontend {

class HumanProgress {
public:
    struct Rate {
        long double flops = 0.0L;
        double wall_seconds = 0.0;
        bool available = false;
    };

    struct MemoryMetrics {
        std::optional<std::size_t> peak_host_rss_bytes;
    };

    HumanProgress(const ResolvedConfiguration& configuration, std::ostream& output);

    void start();
    void consume(const vibemaquis::ProgressEvent& event,
                 std::optional<vibemaquis::ProgressContext> context = std::nullopt);
    // The result, then a run summary: wall time by phase with work and rates where FLOPs are
    // counted, and per-GPU H·v and memory. Phases need `timing` (single-root runs).
    void finish(const vibemaquis::DMRGResult& result, const MemoryMetrics& memory,
                const vibemaquis::dmrg_detail::ScalarPhaseTiming* timing = nullptr);
    // SVD provenance only: compression performs no energy optimization.
    void compression(std::size_t bond_dim, std::size_t roots, double wall_seconds);
    // Each measured pair's wall time and its planned steps' FLOP rate.
    void measurements(std::span<const vm::io::MeasurementTiming> timings);

private:
    using Key = std::tuple<std::size_t, std::size_t, std::size_t>;

    [[nodiscard]] std::size_t root(std::optional<vibemaquis::ProgressContext> context) const;
    void site_header(const vibemaquis::UpdateCompleteProgress& update, std::size_t section_root);
    void sweep_header();
    void site(const vibemaquis::UpdateCompleteProgress& update, std::size_t root_index,
              std::size_t section_root, bool show_timing = true);
    void sweep(const vibemaquis::SweepCompleteProgress& sweep, std::size_t root_index);
    void stability(const vibemaquis::StabilityCheckProgress& check);
    void extrapolation(const vibemaquis::Extrapolation& value);
    void timing(const vibemaquis::UpdateCompleteProgress& update, const Rate& rate);
    void summary(const vibemaquis::DMRGResult& result, const MemoryMetrics& memory,
                 const vibemaquis::dmrg_detail::ScalarPhaseTiming* timing,
                 std::size_t total_applies);
    void check_output();

    const ResolvedConfiguration& config_;
    std::ostream& out_;
    std::map<Key, Rate> update_rates_;
    std::map<std::pair<std::size_t, std::size_t>, Rate> sweep_rates_;
    std::map<std::size_t, double> previous_update_energy_, previous_sweep_energy_;
    Rate run_rate_;
    std::size_t modeled_napplies_ = 0U;
    std::optional<std::pair<std::size_t, std::size_t>> site_section_;
    bool sweep_header_printed_ = false;
    bool timing_unavailable_printed_ = false;
    // Inside the extrapolation phase, whose sweeps `sweep` verbosity summarizes per point.
    bool extrapolating_ = false;
    bool warming_up_ = false;
    std::size_t warmup_roots_ = 0U;
};

} // namespace vm::frontend

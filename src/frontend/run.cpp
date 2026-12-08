#include "frontend/run.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/api/application.hpp"
#include "dmrg/api/timing.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "frontend/configuration.hpp"
#include "frontend/human_progress.hpp"
#include "frontend/multi_root_progress.hpp"
#include "frontend/output.hpp"
#include "frontend/resolved_json.hpp"
#include "io/checkpoint.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <utility>
#include <variant>
#include <vector>

namespace vm::frontend {
namespace {

class ExecutionStateRestore {
public:
    explicit ExecutionStateRestore(vibemaquis::DMRGOpts& opts)
        : opts_(opts), original_callback_(std::move(opts.progress_callback)) {}
    ExecutionStateRestore(const ExecutionStateRestore&) = delete;
    ExecutionStateRestore& operator=(const ExecutionStateRestore&) = delete;
    ~ExecutionStateRestore() { opts_.progress_callback = std::move(original_callback_); }

private:
    vibemaquis::DMRGOpts& opts_;
    vibemaquis::ProgressCallback original_callback_;
};

const vibemaquis::WF& retained_wf(const vibemaquis::DMRGResult& result, std::size_t index) {
    const auto& root = result.roots.at(index);
    if (!root.energy || !root.wf)
        throw std::runtime_error(
            "root " + vm::base::text(index) + " has no retained wavefunction (energy " +
            std::string(root.energy ? "present" : "missing") + ", wavefunction " +
            std::string(root.wf ? "present" : "missing") + ")");
    return *root.wf;
}

using CompressedRoots = std::map<std::size_t, vibemaquis::WF>;

// Every rank measures; only the writing rank commits the file. The engine-aware entry shares
// the public implementation, preserving rank selection, normalization and Python conventions.
// Returns each measured pair's cost.
std::vector<vm::io::MeasurementTiming>
write_measurement_output(vibemaquis::dmrg_detail::ChkpReservation* reservation,
                         const vibemaquis::DMRGResult& result, const CompressedRoots* compressed,
                         const ResolvedConfiguration& config) {
    std::vector<vm::io::MeasurementTiming> timings;
    try {
        using namespace vibemaquis::dmrg_detail;
        MeasurementOutput output;
        output.norbitals = result.input.nsites;
        output.orbital_order = result.input.orbital_order;
        output.configuration_json = resolved_configuration_to_json(config);
        output.fock_diagonal = config.fock_diagonal;
        output.bond_dim = config.measure_bond_dim;
        auto roots = config.measure_roots;
        if (roots.empty())
            for (std::size_t root = 0U; root < result.roots.size(); ++root)
                roots.push_back(root);
        const auto L = output.norbitals;
        const auto copy = [](std::span<const double> values) {
            return std::vector<double>(values.begin(), values.end());
        };
        const auto measure = [&](std::string kind, std::size_t bra_root, std::size_t ket_root,
                                 const vibemaquis::WF& bra, const vibemaquis::WF& ket,
                                 unsigned dense_ranks, bool rank3,
                                 std::span<const double> fock = {}) {
            const std::array pairs{vibemaquis::measurement_detail::SweepPair{&bra, &ket}};
            vibemaquis::measurement_detail::SweepTiming sweep;
            auto values = vibemaquis::measurement_detail::rdm_densities(
                pairs, dense_ranks, rank3, fock, config.opts.execution, false, &sweep);
            timings.push_back({std::move(kind), bra_root, ket_root, sweep.wall_seconds,
                               sweep.step_flops, std::move(sweep.report.stream_seconds),
                               std::move(sweep.report.host_seconds), std::move(sweep.report.flops),
                               std::move(sweep.report.bytes), std::move(sweep.sweep_seconds),
                               std::move(sweep.counts)});
            return std::move(values.front());
        };
        const auto row = [](const vibemaquis::DMRGResult& source, std::size_t bra,
                            std::size_t ket) {
            return MeasurementRow{
                bra, ket, *source.roots.at(bra).energy, *source.roots.at(ket).energy, {}};
        };
        const bool one = config.measure_rdm1 || config.measure_rdm12;
        const bool two = config.measure_rdm2 || config.measure_rdm12;
        MeasurementGroup g1{"rdm1", false, false, false, {"values"}, {{L, L}}, {}, {}};
        MeasurementGroup g2{"rdm2", false, false, false, {"values"}, {{L, L, L, L}}, {}, {}};
        if (one || two)
            for (const auto root : roots) {
                const auto& wf = retained_wf(result, root);
                auto measured =
                    measure(one && two ? "rdm12"
                            : one      ? "rdm1"
                                       : "rdm2",
                            root, root, wf, wf, (one ? 1U : 0U) | (two ? 2U : 0U), false);
                if (one) {
                    auto r = row(result, root, root);
                    r.tensors.push_back(std::move(measured.rdm1));
                    g1.rows.push_back(std::move(r));
                }
                if (two) {
                    auto r = row(result, root, root);
                    r.tensors.push_back(std::move(measured.rdm2));
                    g2.rows.push_back(std::move(r));
                }
            }
        if (one)
            output.groups.push_back(std::move(g1));
        if (two)
            output.groups.push_back(std::move(g2));
        if (!config.measure_trdm12.empty()) {
            MeasurementGroup group{
                "trdm12", true, false, false, {"rdm1", "rdm2"}, {{L, L}, {L, L, L, L}}, {}, {}};
            for (const auto& [bra, ket] : config.measure_trdm12) {
                auto measured = measure("trdm12", bra, ket, retained_wf(result, bra),
                                        retained_wf(result, ket), 3U, false);
                auto r = row(result, bra, ket);
                r.tensors.push_back(std::move(measured.rdm1));
                r.tensors.push_back(std::move(measured.rdm2));
                group.rows.push_back(std::move(r));
            }
            output.groups.push_back(std::move(group));
        }
        const auto high_rank = [&](bool transition) {
            using Pair = std::pair<std::size_t, std::size_t>;
            std::vector<Pair> selected, fock_pairs;
            if (transition) {
                selected = config.measure_trdm3;
                fock_pairs = config.measure_trdm3_fock;
            } else {
                for (const auto root : roots) {
                    if (config.measure_rdm3)
                        selected.emplace_back(root, root);
                    if (config.measure_rdm3_fock)
                        fock_pairs.emplace_back(root, root);
                }
            }
            for (const auto& pair : fock_pairs)
                if (std::ranges::find(selected, pair) == selected.end())
                    selected.push_back(pair);
            if (selected.empty())
                return;
            const auto P = vibemaquis::PackedRDM3::packed_size(L);
            MeasurementGroup three{transition ? "trdm3" : "rdm3",
                                   transition,
                                   true,
                                   compressed != nullptr,
                                   {"values"},
                                   {{P}},
                                   {},
                                   {}};
            MeasurementGroup fock{transition ? "trdm3_fock" : "rdm3_fock",
                                  transition,
                                  true,
                                  compressed != nullptr,
                                  {"values"},
                                  {{P}},
                                  {},
                                  {}};
            // Measure each ordered pair once. Fock selectors return G3 as well, so reuse it.
            // Keep Fock rows in that selector's order even when G3 rows have a different order.
            std::vector<std::optional<MeasurementRow>> fock_rows(fock_pairs.size());
            std::vector<std::int64_t> indices(fock_pairs.size());
            for (const auto& pair : selected) {
                const auto [bra, ket] = pair;
                const auto& a = compressed ? compressed->at(bra) : retained_wf(result, bra);
                const auto& b = compressed ? compressed->at(ket) : retained_wf(result, ket);
                const auto found = std::ranges::find(fock_pairs, pair);
                auto r = row(result, bra, ket);
                if (found != fock_pairs.end()) {
                    const auto measured = measure(transition ? "trdm3_fock" : "rdm3_fock", bra, ket,
                                                  a, b, 0U, true, config.fock_diagonal);
                    r.tensors.push_back(copy(measured.rdm3->values()));
                    auto f = row(result, bra, ket);
                    f.tensors.push_back(copy(measured.fock_contracted_rdm4->values()));
                    const auto index = static_cast<std::size_t>(found - fock_pairs.begin());
                    fock_rows[index] = std::move(f);
                    indices[index] = static_cast<std::int64_t>(three.rows.size());
                } else {
                    const auto measured =
                        measure(transition ? "trdm3" : "rdm3", bra, ket, a, b, 0U, true);
                    r.tensors.push_back(copy(measured.rdm3->values()));
                }
                three.rows.push_back(std::move(r));
            }
            output.groups.push_back(std::move(three));
            if (!fock_rows.empty()) {
                for (auto& r : fock_rows)
                    fock.rows.push_back(std::move(*r));
                fock.rdm3_rows = std::move(indices);
                output.groups.push_back(std::move(fock));
            }
        };
        high_rank(false);
        high_rank(true);
        if (config.measure_orb_q_info)
            for (const auto root : roots) {
                const auto started = std::chrono::steady_clock::now();
                output.orb_q_info.push_back(
                    {root, *result.roots[root].energy,
                     vibemaquis::orb_q_info(retained_wf(result, root), config.opts.execution)});
                timings.push_back(
                    {"orb_q_info", root, root,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                         .count()});
            }
        if (reservation != nullptr) {
            vibemaquis::dmrg_detail::OperationRegion write_region(
                vibemaquis::OperationPhase::measurement_write);
            write_measurements_file(*reservation, output);
        }
    } catch (const std::exception& error) {
        throw FrontendIoError(std::string("measurement output failed: ") + error.what());
    }
    return timings;
}

// Compress each selected high-rank root once, independently, exactly as vm.compress does.
// All ranks operate on their retained wavefunctions; no checkpoint or MPI barrier is needed.
CompressedRoots compress_for_measurements(const ResolvedConfiguration& config,
                                          const vibemaquis::DMRGResult& result,
                                          vm::io::MeasurementCompression& record) {
    std::vector<std::size_t> selected;
    if (config.measure_rdm3 || config.measure_rdm3_fock) {
        selected = config.measure_roots;
        if (selected.empty())
            for (std::size_t root = 0U; root < result.roots.size(); ++root)
                selected.push_back(root);
    }
    for (const auto& pairs : {config.measure_trdm3, config.measure_trdm3_fock})
        for (const auto& [bra, ket] : pairs) {
            selected.push_back(bra);
            selected.push_back(ket);
        }
    std::ranges::sort(selected);
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    const auto started = std::chrono::steady_clock::now();
    CompressedRoots compressed;
    for (const auto root : selected)
        compressed.emplace(root, vibemaquis::compress(retained_wf(result, root), record.bond_dim,
                                                      config.opts.execution));
    record.roots = std::move(selected);
    record.wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return compressed;
}

} // namespace

vibemaquis::DMRGResult
execute_configuration(ResolvedConfiguration& config, std::ostream& human_progress,
                      const std::function<void(std::string_view)>& json_progress_callback,
                      std::string* serialized_result) {
    using vibemaquis::OperationPhase;
    using vibemaquis::dmrg_detail::OperationRegion;
    vibemaquis::dmrg_detail::OperationScope operation(OperationPhase::cleanup);
    auto completed = [&] {
        ExecutionStateRestore restore(config.opts);
        const auto resolved = resolved_configuration_to_json(config);
        const bool serialize_result =
            config.writes && (config.result_yaml || serialized_result != nullptr);
        std::optional<detail::AtomicOutput> result_output;
        std::optional<detail::ExclusiveOutput> progress;
        std::optional<vibemaquis::dmrg_detail::ChkpReservation> measurements_output;
        if (config.writes) {
            if (config.measurements_output) {
                try {
                    measurements_output.emplace(*config.measurements_output);
                } catch (const std::exception& error) {
                    throw FrontendIoError(std::string("measurement output failed: ") +
                                          error.what());
                }
            }
            if (config.result_yaml)
                result_output.emplace(*config.result_yaml);
            if (config.progress_jsonl)
                progress.emplace(*config.progress_jsonl);
        }

        std::unique_ptr<MultiRootProgressNormalizer> normalizer;
        if (config.opts.nroots > 1U)
            normalizer = std::make_unique<MultiRootProgressNormalizer>(config.opts.excited_method);
        HumanProgress human(config, human_progress);
        {
            OperationRegion output_region(OperationPhase::progress_output);
            human.start();
        }
        std::string callback_output_failure;
        config.opts.progress_callback = [&](const vibemaquis::ProgressEvent& progress_event) {
            std::optional<vibemaquis::ProgressContext> context;
            if (normalizer)
                context = normalizer->normalize(progress_event);
            std::string event;
            if (progress || json_progress_callback)
                event = vibemaquis::progress_event_to_json(progress_event, context);
            if (progress) {
                try {
                    progress->append_line(event);
                } catch (const FrontendIoError& error) {
                    callback_output_failure = error.what();
                    throw;
                }
            }
            try {
                human.consume(progress_event, context);
            } catch (const FrontendIoError& error) {
                callback_output_failure = error.what();
                throw;
            }
            if (json_progress_callback)
                json_progress_callback(event);
        };

        vibemaquis::dmrg_detail::ScalarPhaseTiming phase_timing;
        std::function<void(std::string_view)> commit_sweep;
        if (config.writes && config.result_yaml)
            commit_sweep = [&](std::string_view yaml) {
                if (result_output) {
                    try {
                        result_output->commit(yaml);
                        result_output.reset();
                        result_output.emplace(*config.result_yaml);
                    } catch (const FrontendIoError& error) {
                        callback_output_failure = error.what();
                        throw;
                    }
                }
            };
        // A rank that does not write runs without the checkpoint output rank 0 writes.
        auto run_opts = config.opts;
        if (!config.writes)
            run_opts.chkp.output.reset();
        auto result = vibemaquis::detail::DMRGFrontendAccess::run(run_opts, &phase_timing,
                                                                  commit_sweep, resolved);
        if (!callback_output_failure.empty())
            throw FrontendIoError(callback_output_failure);
        if (progress) {
            OperationRegion output_region(OperationPhase::progress_output);
            progress->close();
            progress.reset();
        }
        // Publish the original run before compression or measurement can fail. Successful SVD
        // compression adds provenance, never a replacement result or new state energies.
        const auto publish_result = [&](const vm::io::MeasurementCompression* compression,
                                        std::span<const vm::io::MeasurementTiming> timings = {}) {
            if (!serialize_result)
                return;
            vibemaquis::dmrg_detail::record_operation(
                result, operation.snapshot("before_result_serialization"));
            OperationRegion output_region(OperationPhase::result_output);
            auto yaml = vm::io::dmrg_result_to_yaml(result, &phase_timing, resolved, compression,
                                                    false, timings);
            if (config.writes && config.result_yaml) {
                if (!result_output)
                    result_output.emplace(*config.result_yaml);
                result_output->commit(yaml);
                result_output.reset();
            }
            if (serialized_result != nullptr)
                *serialized_result = std::move(yaml);
        };
        if (config.measurements_output && vibemaquis::published(result.status))
            publish_result(nullptr);
        std::optional<CompressedRoots> compressed;
        std::optional<vm::io::MeasurementCompression> compression;
        if (config.measurements_output && config.measure_bond_dim &&
            vibemaquis::published(result.status)) {
            compression.emplace();
            compression->bond_dim = *config.measure_bond_dim;
            try {
                OperationRegion compression_region(OperationPhase::compression);
                compressed = compress_for_measurements(config, result, *compression);
            } catch (const std::exception& error) {
                throw FrontendIoError(std::string("measurement SVD compression failed: ") +
                                      error.what());
            }
            publish_result(&*compression);
        }
        {
            std::vector<vm::io::MeasurementTiming> timings;
            if (config.measurements_output && vibemaquis::published(result.status)) {
                OperationRegion measurement_region(OperationPhase::measurements);
                timings =
                    write_measurement_output(measurements_output ? &*measurements_output : nullptr,
                                             result, compressed ? &*compressed : nullptr, config);
            }
            HumanProgress::MemoryMetrics memory;
            struct rusage usage{};
            if (::getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
                constexpr bool maximum_rss_is_bytes = true;
#else
                constexpr bool maximum_rss_is_bytes = false;
#endif
                memory.peak_host_rss_bytes = detail::normalize_peak_host_rss_bytes(
                    static_cast<long long>(usage.ru_maxrss), maximum_rss_is_bytes);
            }
            vibemaquis::dmrg_detail::record_operation(result,
                                                      operation.snapshot("before_run_summary"));
            {
                OperationRegion output_region(OperationPhase::progress_output);
                human.finish(result, memory, &phase_timing);
                if (compression)
                    human.compression(compression->bond_dim, compression->roots.size(),
                                      compression->wall_seconds);
                human.measurements(timings);
            }
            compressed.reset();
            measurements_output.reset();
            normalizer.reset();
            publish_result(compression ? &*compression : nullptr, timings);
        }
        return result;
    }();
    vibemaquis::dmrg_detail::record_operation(completed, operation.snapshot());
    return completed;
}

} // namespace vm::frontend

#include "io/result_record.hpp"
#include "base/json.hpp"

#include "dmrg/api/timing.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <ios>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vm::io {
using vm::detail::json_quote;
namespace {

template <class T>
void optional(std::ostringstream& out, const std::optional<T>& value) {
    if (value)
        out << *value;
    else
        out << "null";
}

void update_json(std::ostringstream& out, const vibemaquis::RootUpdateTrace& value) {
    out << "{\"root_index\":" << value.root_index << ",\"sweep_index\":" << value.sweep_index
        << ",\"bond_index\":" << value.bond_index
        << ",\"direction\":" << json_quote(vibemaquis::to_string(value.direction))
        << ",\"requested_bond_dimension\":" << value.requested_bond_dimension
        << ",\"retained_bond_dimension\":" << value.retained_bond_dimension
        << ",\"retained_full_bond_dimension\":" << value.retained_full_bond_dimension
        << ",\"energy\":" << value.energy << ",\"objective\":" << value.objective
        << ",\"objective_kind\":" << json_quote(vibemaquis::to_string(value.objective_kind))
        << ",\"independent_residual_norm\":" << value.independent_residual_norm
        << ",\"nconstraints\":";
    optional(out, value.nconstraints);
    out << ",\"numerical_constraint_rank\":";
    optional(out, value.numerical_constraint_rank);
    out << ",\"maximum_constraint_leakage\":";
    optional(out, value.maximum_constraint_leakage);
    out << ",\"discarded_weight\":" << value.discarded_weight
        << ",\"discarded_fraction\":" << value.discarded_fraction
        << ",\"capacity_discarded_weight\":" << value.capacity_discarded_weight
        << ",\"maximum_limited\":" << value.maximum_limited << ",\"local_niterations\":";
    optional(out, value.local_niterations);
    out << ",\"physical_h_napplies\":" << value.physical_h_napplies
        << ",\"independent_residual_napplies\":" << value.independent_residual_napplies
        << ",\"nsolves\":";
    optional(out, value.nsolves);
    out << ",\"stability_gap\":";
    optional(out, value.stability_gap);
    out << ",\"wall_seconds\":" << value.wall_seconds << '}';
}

void phase_wall_json(std::ostringstream& out,
                     const vibemaquis::dmrg_detail::ScalarUpdatePhaseWallSeconds& phase) {
    out << "{\"update_wall_seconds\":" << phase.update;
    for (const auto& field : vibemaquis::dmrg_detail::update_phase_fields)
        out << ",\"" << field.key << "_wall_seconds\":" << phase.*field.seconds;
    out << ",\"unattributed_wall_seconds\":" << phase.unattributed << '}';
}

void preparation_segments_json(std::ostringstream& out,
                               const vibemaquis::dmrg_detail::SegmentSeconds& seconds,
                               vibemaquis::dmrg_detail::Segment first,
                               vibemaquis::dmrg_detail::Segment last) {
    const auto begin = static_cast<std::size_t>(first), end = static_cast<std::size_t>(last);
    out << '{';
    double remainder = 0.0;
    for (std::size_t i = 0; i < seconds.size(); ++i) {
        if (i >= begin && i <= end)
            out << (i == begin ? "\"" : ",\"") << vibemaquis::dmrg_detail::segment_names[i]
                << "\":" << seconds[i];
        else
            remainder += seconds[i];
    }
    out << ",\"unattributed\":" << remainder << '}';
}

void preparation_phase_json(
    std::ostringstream& out,
    const vibemaquis::dmrg_detail::ScalarPreparationTimingRecord& preparation) {
    out << "{\"ci_deas_pilot_wall_seconds\":" << preparation.ci_deas_pilot_wall_seconds
        << ",\"orbital_order_wall_seconds\":" << preparation.orbital_order_wall_seconds
        << ",\"input_wall_seconds\":" << preparation.input_wall_seconds
        << ",\"input_transform_validate_wall_seconds\":"
        << preparation.input_transform_validate_wall_seconds
        << ",\"lowering_wall_seconds\":" << preparation.lowering_wall_seconds
        << ",\"coefficient_plan_wall_seconds\":" << preparation.coefficient_plan_wall_seconds
        << ",\"total_wall_seconds\":" << preparation.total_wall_seconds
        << ",\"unattributed_wall_seconds\":"
        << std::max(0.0, preparation.total_wall_seconds - preparation.input_wall_seconds -
                             preparation.input_transform_validate_wall_seconds -
                             preparation.lowering_wall_seconds -
                             preparation.coefficient_plan_wall_seconds -
                             preparation.orbital_order_wall_seconds)
        << ",\"lowering_segment_seconds\":";
    preparation_segments_json(out, preparation.lowering_segment_seconds,
                              vibemaquis::dmrg_detail::Segment::integral_records,
                              vibemaquis::dmrg_detail::Segment::aggregate_terms);
    out << ",\"coefficient_plan_segment_seconds\":";
    preparation_segments_json(out, preparation.coefficient_plan_segment_seconds,
                              vibemaquis::dmrg_detail::Segment::coefficient_index,
                              vibemaquis::dmrg_detail::Segment::coefficient_finalize);
    out << '}';
}

void batched_cuda_json(std::ostringstream& out,
                       const vibemaquis::dmrg_detail::ScalarBatchedGpuTimingRecord& record) {
    out << "{\"sessions\":" << record.sessions << ",\"devices\":" << record.devices
        << ",\"steps\":" << record.steps << ",\"solves\":" << record.solves
        << ",\"applies\":" << record.applies << ",\"action_flops\":" << record.action_flops
        << ",\"step_flops\":" << record.step_flops << ",\"spilled_bytes\":" << record.spilled_bytes
        << ",\"disk_spilled_bytes\":" << record.disk_spilled_bytes
        << ",\"disk_read_bytes\":" << record.disk_read_bytes
        << ",\"adjoint_stored_bytes\":" << record.adjoint_stored_bytes
        << ",\"adjoint_full_equivalent_bytes\":" << record.adjoint_full_equivalent_bytes
        << ",\"apply_gather_seconds\":" << record.apply_gather_seconds
        << ",\"apply_graph_seconds\":" << record.apply_graph_seconds
        << ",\"apply_reduce_seconds\":" << record.apply_reduce_seconds << '}';
}

void device_table_json(std::ostringstream& out, const vibemaquis::dmrg_detail::DeviceTable& table) {
    out << '{';
    for (std::size_t i = 0; i < table.size(); ++i) {
        out << (i == 0U ? "" : ",") << '"' << table[i].first << "\":";
        vm::detail::json_array(out, table[i].second);
    }
    out << '}';
}

void gpu_action_json(
    std::ostringstream& out,
    const std::optional<vibemaquis::dmrg_detail::ScalarGpuActionUpdateRecord>& action) {
    if (!action) {
        out << "null";
        return;
    }
    out << "{\"applies\":" << action->applies << ",\"action_flops\":" << action->action_flops
        << ",\"step_flops\":" << action->step_flops;
    for (const auto& [name, table] : {std::pair{"stream_seconds", &action->stream_seconds},
                                      {"host_seconds", &action->host_seconds},
                                      {"flops", &action->flops},
                                      {"bytes", &action->bytes},
                                      {"devices", &action->devices},
                                      {"transfer_bytes", &action->transfer_bytes},
                                      {"transfer_counts", &action->transfer_counts},
                                      {"exchange_stream_seconds", &action->exchange_stream_seconds},
                                      {"spill_seconds", &action->spill_seconds},
                                      {"spill_bytes", &action->spill_bytes},
                                      {"spill_counts", &action->spill_counts},
                                      {"graph_counts", &action->graph_counts},
                                      {"matrix_work", &action->matrix_work}}) {
        out << ",\"" << name << "\":";
        device_table_json(out, *table);
    }
    out << '}';
}

void segments_json(std::ostringstream& out,
                   const vibemaquis::dmrg_detail::SegmentSeconds& seconds) {
    out << '{';
    for (std::size_t segment = 0U; segment < seconds.size(); ++segment) {
        if (segment > static_cast<std::size_t>(vibemaquis::dmrg_detail::Segment::device) &&
            segment < static_cast<std::size_t>(vibemaquis::dmrg_detail::Segment::untimed) &&
            seconds[segment] == 0.0)
            continue;
        out << (segment == 0U ? "\"" : ",\"") << vibemaquis::dmrg_detail::segment_names[segment]
            << "\":" << seconds[segment];
    }
    out << '}';
}

void setup_phase_json(std::ostringstream& out,
                      const vibemaquis::dmrg_detail::ScalarSetupPhaseTimingRecord& setup) {
    out << "{\"mps_wall_seconds\":" << setup.mps_wall_seconds
        << ",\"initial_boundary_wall_seconds\":" << setup.initial_boundary_wall_seconds
        << ",\"device_wall_seconds\":" << setup.device_wall_seconds
        << ",\"preflight_prepare_wall_seconds\":" << setup.preflight_prepare_wall_seconds
        << ",\"preflight_wall_seconds\":" << setup.preflight_wall_seconds
        << ",\"preflight_wait_seconds\":" << setup.preflight_wait_seconds
        << ",\"total_wall_seconds\":" << setup.total_wall_seconds
        << ",\"unattributed_wall_seconds\":"
        << std::max(0.0, setup.total_wall_seconds - setup.mps_wall_seconds -
                             setup.device_wall_seconds - setup.initial_boundary_wall_seconds -
                             setup.preflight_prepare_wall_seconds - setup.preflight_wait_seconds)
        << ",\"segment_seconds\":";
    segments_json(out, setup.segment_seconds);
    out << ",\"gpu_action\":";
    gpu_action_json(out, setup.cuda);
    out << ",\"rank_telemetry\":";
    device_table_json(out, setup.rank_telemetry);
    out << '}';
}

void object_or_null(std::ostringstream& out, std::string_view value) {
    if (value.ends_with('\n'))
        value.remove_suffix(1U);
    out << (value.empty() ? "null" : value);
}

void emit_yaml(YAML::Emitter& out, const YAML::Node& node) {
    if (node.IsNull()) {
        out << YAML::Null;
        return;
    }
    if (node.IsScalar()) {
        auto scalar = node.Scalar();
        if (node.Tag() == "!") {
            out << YAML::DoubleQuoted << scalar;
        } else {
            const auto exponent = scalar.find_first_of("eE");
            if (exponent != std::string::npos && exponent != 0U && scalar[exponent - 1U] >= '0' &&
                scalar[exponent - 1U] <= '9' && scalar.find('.') == std::string::npos)
                scalar.insert(exponent, ".0");
            out << YAML::Auto << scalar;
        }
        return;
    }
    if (node.IsSequence()) {
        bool scalar = true;
        for (const auto& child : node)
            scalar = scalar && child.IsScalar();
        out << (scalar ? YAML::Flow : YAML::Block) << YAML::BeginSeq;
        for (const auto& child : node)
            emit_yaml(out, child);
        out << YAML::EndSeq;
        return;
    }
    out << YAML::Block << YAML::BeginMap;
    for (const auto& child : node) {
        out << YAML::Key << child.first.Scalar() << YAML::Value;
        emit_yaml(out, child.second);
    }
    out << YAML::EndMap;
}

// Sum numeric timing maps; arrays and device-session metadata stay in each segment.
void add_seconds(YAML::Node current, const YAML::Node& previous) {
    for (const auto& field : previous) {
        const auto key = field.first.as<std::string>();
        if (key.ends_with("segment_seconds") && field.second.IsMap() && current[key].IsMap())
            add_seconds(current[key], field.second);
        else if (field.second.IsScalar() && !current[key])
            current[key] = field.second.as<double>();
        else if (field.second.IsScalar() && current[key].IsScalar())
            current[key] = current[key].as<double>() + field.second.as<double>();
    }
}

void prepend(YAML::Node current, const YAML::Node& previous, std::string_view key) {
    YAML::Node entries(YAML::NodeType::Sequence);
    for (const auto& entry : previous[std::string(key)])
        entries.push_back(entry);
    for (const auto& entry : current[std::string(key)])
        entries.push_back(entry);
    current[std::string(key)] = entries;
}

void complete_history(YAML::Node record, const vibemaquis::dmrg_detail::ScalarPhaseTiming* timing) {
    if (timing == nullptr)
        return;
    auto current = record["timing"];
    YAML::Node segment(YAML::NodeType::Map);
    for (const auto& field : current)
        if (field.first.Scalar() != "update_phases")
            segment[field.first.Scalar()] = YAML::Clone(field.second);
    segment["wall_seconds"] = record["wall_seconds"].as<double>();
    segment["operation"] = YAML::Clone(record["operation"]);
    segment["configuration"] = record["configuration"];
    YAML::Node segments(YAML::NodeType::Sequence);
    if (timing->restart_record) {
        // Inserting nodes joins yaml-cpp arenas; keep new snapshots out of the history cache.
        const auto previous = YAML::Clone(*timing->restart_record);
        for (const auto& root : previous["roots"]) {
            const auto index = root["root_index"].as<std::size_t>();
            if (index >= record["roots"].size()) {
                record["roots"].push_back(root);
                continue;
            }
            auto next = record["roots"][index];
            prepend(next, root, "sweeps");
            prepend(next, root, "updates");
            for (const auto* key : {"physical_h_napplies", "independent_residual_napplies"})
                next[key] = next[key].as<std::size_t>() + root[key].as<std::size_t>();
            if (!next["local_niterations"].IsNull() && !root["local_niterations"].IsNull())
                next["local_niterations"] = next["local_niterations"].as<std::size_t>() +
                                            root["local_niterations"].as<std::size_t>();
            for (const auto* key :
                 {"initial_requested_bond_dimension", "initial_retained_bond_dimension",
                  "initial_retained_full_bond_dimension",
                  "initial_structural_minimum_exceeded_cap"})
                next[key] = root[key];
            next["wall_seconds"] =
                next["wall_seconds"].as<double>() + root["wall_seconds"].as<double>();
        }
        const auto earlier = previous["timing"];
        prepend(current, earlier, "update_phases");
        for (const auto* key : {"setup", "preparation", "phase_totals"})
            add_seconds(current[key], earlier[key]);
        for (const auto* key : {"sweep_finalize_wall_seconds"})
            current[key] = current[key].as<double>() + earlier[key].as<double>();
        for (const auto& earlier_segment : earlier["segments"])
            segments.push_back(earlier_segment);
        add_seconds(record["operation"]["seconds"], previous["operation"]["seconds"]);
        if (previous["operation"]["detail_seconds"])
            add_seconds(record["operation"]["detail_seconds"],
                        previous["operation"]["detail_seconds"]);
        record["wall_seconds"] =
            record["wall_seconds"].as<double>() + previous["wall_seconds"].as<double>();
    }
    segments.push_back(segment);
    current["segments"] = segments;
}

std::string node_to_yaml(const YAML::Node& root) {
    YAML::Emitter out;
    out.SetNullFormat(YAML::LowerNull);
    out.SetFloatPrecision(std::numeric_limits<float>::max_digits10);
    out.SetDoublePrecision(std::numeric_limits<double>::max_digits10);
    emit_yaml(out, root);
    if (!out.good())
        throw std::runtime_error("result YAML serialization failed: " + out.GetLastError());
    return std::string(out.c_str()) + '\n';
}

void sweep_json(std::ostringstream& out, const vibemaquis::RootSweepTrace& value) {
    out << "{\"root_index\":" << value.root_index << ",\"sweep_index\":" << value.sweep_index
        << ",\"requested_bond_dimension\":" << value.requested_bond_dimension
        << ",\"energy\":" << value.energy << ",\"energy_delta\":";
    optional(out, value.energy_delta);
    out << ",\"objective\":" << value.objective << ",\"objective_delta\":";
    optional(out, value.objective_delta);
    out << ",\"objective_kind\":" << json_quote(vibemaquis::to_string(value.objective_kind))
        << ",\"maximum_independent_residual_norm\":" << value.maximum_independent_residual_norm
        << ",\"absolute_normalized_overlaps\":";
    vm::detail::json_array(out, value.absolute_normalized_overlaps);
    out << ",\"maximum_absolute_normalized_overlap\":" << value.maximum_absolute_normalized_overlap
        << ",\"maximum_discarded_weight\":";
    optional(out, value.maximum_discarded_weight);
    out << ",\"nupdates\":";
    optional(out, value.nupdates);
    out << ",\"stability_instabilities\":";
    optional(out, value.stability_instabilities);
    out << ",\"objective_converged\":" << value.objective_converged
        << ",\"residual_accepted\":" << value.residual_accepted
        << ",\"overlap_accepted\":" << value.overlap_accepted
        << ",\"order_accepted\":" << value.order_accepted << ",\"converged\":" << value.converged
        << ",\"wall_seconds\":" << value.wall_seconds
        << ",\"extrapolation\":" << value.extrapolation << '}';
}

void extrapolation_json(std::ostringstream& out,
                        const std::optional<vibemaquis::Extrapolation>& value) {
    if (!value) {
        out << "null";
        return;
    }
    out << "{\"source\":" << json_quote(value->automatic ? "auto" : "explicit")
        << ",\"skipped\":" << value->skipped << ",\"complete\":" << value->complete
        << ",\"energy\":";
    optional(out, value->energy);
    out << ",\"error\":";
    optional(out, value->error);
    out << ",\"slope\":";
    optional(out, value->slope);
    out << ",\"r_squared\":";
    optional(out, value->r_squared);
    out << ",\"points\":[";
    for (std::size_t index = 0; index < value->points.size(); ++index) {
        const auto& point = value->points[index];
        if (index != 0U)
            out << ',';
        out << "{\"bond_dim\":" << point.bond_dim
            << ",\"retained_bond_dim\":" << point.retained_bond_dim
            << ",\"energy\":" << point.energy
            << ",\"discarded_fraction\":" << point.discarded_fraction
            << ",\"sweeps\":" << point.sweeps << ",\"residual\":";
        optional(out, point.residual);
        out << '}';
    }
    out << "]}";
}

// The per-root objects of a result, as a JSON array.
void roots_json(std::ostringstream& out, const std::vector<vibemaquis::RootResult>& roots) {
    out << '[';
    for (std::size_t index = 0; index < roots.size(); ++index) {
        if (index != 0U)
            out << ',';
        const auto& root = roots[index];
        out << "{\"status\":" << json_quote(vibemaquis::to_string(root.status)) << ",\"energy\":";
        optional(out, root.energy);
        out << ",\"wf_available\":" << (root.wf && root.wf->valid())
            << ",\"root_index\":" << root.root_index
            << ",\"objective_kind\":" << json_quote(vibemaquis::to_string(root.objective_kind))
            << ",\"message\":" << json_quote(root.message) << ",\"norm\":";
        optional(out, root.norm);
        out << ",\"objective\":";
        optional(out, root.objective);
        out << ",\"maximum_independent_residual_norm\":";
        optional(out, root.maximum_independent_residual_norm);
        out << ",\"absolute_normalized_overlaps\":";
        vm::detail::json_array(out, root.absolute_normalized_overlaps);
        out << ",\"physical_h_napplies\":" << root.physical_h_napplies
            << ",\"independent_residual_napplies\":" << root.independent_residual_napplies
            << ",\"local_niterations\":";
        optional(out, root.local_niterations);
        out << ",\"initial_requested_bond_dimension\":";
        optional(out, root.initial_requested_bond_dimension);
        out << ",\"initial_retained_bond_dimension\":";
        optional(out, root.initial_retained_bond_dimension);
        out << ",\"initial_retained_full_bond_dimension\":";
        optional(out, root.initial_retained_full_bond_dimension);
        out << ",\"initial_structural_minimum_exceeded_cap\":";
        optional(out, root.initial_structural_minimum_exceeded_cap);
        out << ",\"instabilities\":";
        optional(out, root.instabilities);
        out << ",\"extrapolation\":";
        extrapolation_json(out, root.extrapolation);
        out << ",\"wall_seconds\":" << root.wall_seconds << ",\"sweeps\":[";
        for (std::size_t sweep = 0; sweep < root.sweeps.size(); ++sweep) {
            if (sweep != 0U)
                out << ',';
            sweep_json(out, root.sweeps[sweep]);
        }
        out << "],\"updates\":[";
        for (std::size_t update = 0; update < root.updates.size(); ++update) {
            if (update != 0U)
                out << ',';
            update_json(out, root.updates[update]);
        }
        out << "]}";
    }
    out << ']';
}

} // namespace

ResultHistory parse_result_history(std::string_view record) {
    if (record.empty())
        return {};
    auto root = YAML::Load(std::string(record));
    const auto trim = [](YAML::Node action) {
        if (!action || !action.IsMap() || !action["matrix_work"])
            return;
        YAML::Node counters(YAML::NodeType::Map);
        for (const auto& field : action["matrix_work"])
            if (field.first.Scalar().find('/') == std::string::npos)
                counters[field.first.Scalar()] = field.second;
        action["matrix_work"] = counters;
    };
    auto timing = root["timing"];
    if (timing && timing.IsMap()) {
        trim(timing["setup"]["gpu_action"]);
        for (auto update : timing["update_phases"])
            trim(update["gpu_action"]);
        for (auto segment : timing["segments"])
            trim(segment["setup"]["gpu_action"]);
    }
    // Detach retained history from yaml-cpp's arena of discarded shape nodes.
    return std::make_shared<const YAML::Node>(YAML::Clone(root));
}

bool has_operation_timing(const ResultHistory& record) {
    if (!record)
        return true;
    const YAML::Node operation = (*record)["operation"];
    if (!operation || !operation.IsMap())
        return false;
    const YAML::Node seconds = operation["seconds"];
    return seconds && seconds.IsMap();
}

std::optional<vibemaquis::WarmupResult> warmup_from_record(const ResultHistory& record) {
    if (!record)
        return {};
    const auto node = (*record)["warmup"];
    if (!node || node.IsNull())
        return {};
    vibemaquis::WarmupResult warmup;
    warmup.bond_dim = node["bond_dim"].as<std::size_t>();
    warmup.selected_root = node["selected_root"].as<std::size_t>();
    warmup.wall_seconds = node["wall_seconds"].as<double>();
    for (const auto& sweep : node["sweeps"])
        warmup.sweeps.push_back({sweep["sweep_index"].as<std::size_t>(),
                                 sweep["energies"].as<std::vector<double>>(),
                                 sweep["wall_seconds"].as<double>()});
    return warmup;
}

std::string compact_result_history(const ResultHistory& record) {
    if (!record)
        return {};
    YAML::Node summary(YAML::NodeType::Map);
    if (has_operation_timing(record))
        summary["operation"]["seconds"] = YAML::Node(YAML::NodeType::Map);
    if ((*record)["warmup"])
        summary["warmup"] = (*record)["warmup"];
    summary["roots"] = YAML::Node(YAML::NodeType::Sequence);
    for (const auto& root : (*record)["roots"]) {
        YAML::Node saved(YAML::NodeType::Map);
        saved["root_index"] = root["root_index"];
        saved["sweeps"] = YAML::Node(YAML::NodeType::Sequence);
        const auto sweeps = root["sweeps"];
        const auto first = sweeps.size() > 2U ? sweeps.size() - 2U : 0U;
        for (auto i = first; i < sweeps.size(); ++i) {
            YAML::Node sweep(YAML::NodeType::Map);
            for (const auto* field : {"energy", "maximum_discarded_weight"})
                if (sweeps[i][field])
                    sweep[field] = sweeps[i][field];
            saved["sweeps"].push_back(sweep);
        }
        summary["roots"].push_back(saved);
    }
    return YAML::Dump(summary);
}

std::vector<std::optional<double>> earlier_root_energies(const ResultHistory& record) {
    if (!record)
        return {};
    const auto roots = (*record)["roots"];
    std::vector<std::optional<double>> energies(roots.size());
    for (const auto& root : roots) {
        const auto sweeps = root["sweeps"];
        if (sweeps.size() >= 2U)
            energies.at(root["root_index"].as<std::size_t>()) =
                sweeps[sweeps.size() - 2U]["energy"].as<double>();
    }
    return energies;
}

std::vector<double> previous_root_discarded_weights(const ResultHistory& record) {
    if (!record)
        return {};
    const auto roots = (*record)["roots"];
    std::vector<double> weights(roots.size(), 1.0);
    for (const auto& root : roots) {
        const auto sweeps = root["sweeps"];
        if (sweeps.size() == 0U)
            continue;
        const double weight = sweeps[sweeps.size() - 1U]["maximum_discarded_weight"].as<double>();
        if (!std::isfinite(weight) || weight < 0.0)
            throw std::runtime_error("checkpoint previous discarded weight is invalid");
        weights.at(root["root_index"].as<std::size_t>()) = weight;
    }
    return weights;
}

std::string dmrg_result_to_yaml(const vibemaquis::DMRGResult& result,
                                const vibemaquis::dmrg_detail::ScalarPhaseTiming* phase_timing,
                                std::string_view resolved_configuration,
                                const MeasurementCompression* measurement_compression, bool running,
                                std::span<const MeasurementTiming> measurement_timing) {
    std::ostringstream out;
    out << std::boolalpha << std::setprecision(17);
    out << "{\"status\":" << json_quote(running ? "running" : vibemaquis::to_string(result.status))
        << ",\"excited_method\":" << json_quote(vibemaquis::to_string(result.excited_method))
        << ",\"symmetry\":" << json_quote(vibemaquis::to_string(result.symmetry)) << ",\"restart\":"
        << (result.restart ? json_quote(vibemaquis::to_string(*result.restart)) : "null")
        << ",\"checkpoint_fallback_reason\":" << json_quote(result.checkpoint_fallback_reason)
        << ",\"message\":" << json_quote(result.message)
        << ",\"input\":{\"nsites\":" << result.input.nsites
        << ",\"header_nelec\":" << result.input.header_nelec
        << ",\"header_ms2\":" << result.input.header_ms2 << ",\"orbital_irreps\":";
    vm::detail::json_array(out, result.input.orbital_irreps);
    out << ",\"one_body_nrecords\":" << result.input.one_body_nrecords
        << ",\"two_body_nrecords\":" << result.input.two_body_nrecords << ",\"orbital_order\":";
    vm::detail::json_array(out, result.input.orbital_order);
    out << '}' << ",\"weights\":";
    vm::detail::json_array(out, result.weights);
    out << ",\"roots\":";
    roots_json(out, result.roots);
    if (result.warmup) {
        const auto& warmup = *result.warmup;
        out << ",\"warmup\":{\"bond_dim\":" << warmup.bond_dim
            << ",\"selected_root\":" << warmup.selected_root
            << ",\"wall_seconds\":" << warmup.wall_seconds << ",\"sweeps\":[";
        for (std::size_t index = 0U; index < warmup.sweeps.size(); ++index) {
            const auto& sweep = warmup.sweeps[index];
            out << (index == 0U ? "" : ",") << "{\"sweep_index\":" << sweep.sweep_index
                << ",\"energies\":";
            vm::detail::json_array(out, sweep.energies);
            out << ",\"wall_seconds\":" << sweep.wall_seconds << '}';
        }
        out << "]}";
    }
    if (phase_timing != nullptr) {
        const auto update_totals = vibemaquis::dmrg_detail::phase_totals(*phase_timing);
        out << ",\"timing\":{\"kind\":\"host_observed_no_device_synchronization\","
               "\"setup\":";
        setup_phase_json(out, phase_timing->setup);
        out << ",\"preparation\":";
        preparation_phase_json(out, phase_timing->preparation);
        out << ",\"sweep_finalize_wall_seconds\":" << phase_timing->sweep_finalize_wall_seconds;
        out << ",\"phase_totals\":";
        phase_wall_json(out, update_totals);
        if (phase_timing->batched_gpu) {
            out << ",\"batched_gpu\":";
            batched_cuda_json(out, *phase_timing->batched_gpu);
        }
        out << ",\"update_phases\":[";
        for (std::size_t index = 0U; index < phase_timing->updates.size(); ++index) {
            if (index != 0U)
                out << ',';
            const auto& update = phase_timing->updates[index];
            out << "{\"root_index\":";
            optional(out, update.root);
            out << ",\"sweep_index\":" << update.sweep << ",\"bond_index\":" << update.bond
                << ",\"direction\":" << json_quote(vibemaquis::to_string(update.direction))
                << ",\"phase_wall_seconds\":";
            phase_wall_json(out, update.phase_wall_seconds);
            out << ",\"segment_seconds\":";
            segments_json(out, update.segment_seconds);
            out << ",\"gpu_action\":";
            gpu_action_json(out, update.gpu_action);
            out << ",\"rank_telemetry\":";
            device_table_json(out, update.rank_telemetry);
            out << ",\"svd_qr_retries\":" << update.svd_qr_retries;
            if (update.ci_deas) {
                const auto& ci = *update.ci_deas;
                out << ",\"ci_deas\":{\"candidate_capacity\":" << ci.candidate_capacity
                    << ",\"unrestricted_capacity\":" << ci.unrestricted_capacity
                    << ",\"environment_size\":" << ci.environment_size
                    << ",\"excitation_level\":" << ci.excitation_level
                    << ",\"guess\":" << json_quote(ci.projected_guess ? "projected" : "random")
                    << ",\"projected_guess_norm\":" << ci.projected_guess_norm
                    << ",\"activated_orbitals\":";
                vm::detail::json_array(out, ci.activated_orbitals);
                out << ",\"environment_wall_seconds\":" << ci.environment_wall_seconds
                    << ",\"boundary_wall_seconds\":" << ci.boundary_wall_seconds << '}';
            }
            out << '}';
        }
        out << "]}";
    }
    if (measurement_compression != nullptr) {
        out << ",\"measurement_compression\":{\"method\":\"svd\",\"bond_dim\":"
            << measurement_compression->bond_dim << ",\"roots\":";
        vm::detail::json_array(out, measurement_compression->roots);
        out << ",\"wall_seconds\":" << measurement_compression->wall_seconds << '}';
    }
    if (!measurement_timing.empty()) {
        out << ",\"measurement_timing\":[";
        for (std::size_t i = 0U; i < measurement_timing.size(); ++i) {
            const auto& t = measurement_timing[i];
            out << (i == 0U ? "{" : ",{") << "\"kind\":" << json_quote(t.kind)
                << ",\"bra\":" << t.bra << ",\"ket\":" << t.ket
                << ",\"wall_seconds\":" << t.wall_seconds << ",\"step_flops\":" << t.step_flops;
            for (const auto& [name, table] : {std::pair{"stream_seconds", &t.stream_seconds},
                                              {"host_seconds", &t.host_seconds},
                                              {"flops", &t.flops},
                                              {"bytes", &t.bytes}}) {
                out << ",\"" << name << "\":";
                device_table_json(out, *table);
            }
            for (const auto& [name, map] :
                 {std::pair{"sweep_seconds", &t.sweep_seconds}, {"counts", &t.counts}}) {
                out << ",\"" << name << "\":{";
                for (std::size_t j = 0U; j < map->size(); ++j)
                    out << (j == 0U ? "" : ",") << json_quote((*map)[j].first) << ':'
                        << (*map)[j].second;
                out << '}';
            }
            out << '}';
        }
        out << ']';
    }
    out << ",\"configuration\":";
    object_or_null(out, resolved_configuration);
    out << ",\"warnings\":[";
    for (std::size_t warning = 0U; warning < result.warnings.size(); ++warning) {
        const auto& entry = result.warnings[warning];
        out << (warning == 0U ? "" : ",")
            << "{\"kind\":" << json_quote(vibemaquis::to_string(entry.kind))
            << ",\"message\":" << json_quote(entry.message) << '}';
    }
    out << "],\"wall_seconds\":" << result.wall_seconds << ",\"operation\":{\"snapshot_boundary\":"
        << json_quote(result.operation.snapshot_boundary) << ",\"seconds\":{";
    for (std::size_t i = 0; i < result.operation.seconds.size(); ++i)
        out << (i == 0U ? "" : ",") << json_quote(vibemaquis::operation_phase_names[i]) << ':'
            << result.operation.seconds[i];
    out << "},\"detail_seconds\":{";
    for (std::size_t i = 0; i < result.operation.detail_seconds.size(); ++i)
        out << (i == 0U ? "" : ",") << json_quote(vibemaquis::operation_detail_names[i]) << ':'
            << result.operation.detail_seconds[i];
    out << "}}}\n";
    auto record = YAML::Load(std::move(out).str());
    if (running) {
        record["message"] = "complete through the last committed sweep";
        for (auto root : record["roots"])
            if (const auto status = root["status"].as<std::string>();
                status != "converged" && status != "max_sweeps") { // not finished yet
                root["status"] = "running";
                root["message"] = "sweep history committed; root solve in progress";
            }
    }
    complete_history(record, phase_timing);
    return node_to_yaml(record);
}

} // namespace vm::io

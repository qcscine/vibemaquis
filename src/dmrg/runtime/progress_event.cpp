#include "dmrg/runtime/progress_event.hpp"
#include "base/text.hpp"
#include "dmrg/runtime/telemetry.hpp"
#include "vibemaquis/progress.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {

std::string_view to_string(Status status) noexcept {
    switch (status) {
    case Status::converged:
        return "converged";
    case Status::validation_failed:
        return "validation_failed";
    case Status::local_nonconvergence:
        return "local_nonconvergence";
    case Status::max_sweeps:
        return "max_sweeps";
    case Status::runtime_failed:
        return "runtime_failed";
    case Status::busy:
        return "busy";
    }
    return "unknown";
}

std::string_view to_string(SweepDirection direction) noexcept {
    return direction == SweepDirection::left_to_right ? "left_to_right" : "right_to_left";
}

namespace {

template <class... Functions>
struct Overload : Functions... {
    using Functions::operator()...;
};
template <class... Functions>
Overload(Functions...) -> Overload<Functions...>;

std::string_view stage_name(ProgressStage stage) noexcept {
    switch (stage) {
    case ProgressStage::preflight_complete:
        return "preflight_complete";
    case ProgressStage::right_boundary_step_begin:
        return "right_boundary_step_begin";
    case ProgressStage::right_boundary_step_complete:
        return "right_boundary_step_complete";
    case ProgressStage::matvec_progress:
        return "matvec_progress";
    case ProgressStage::effective_hamiltonian_flops:
        return "effective_hamiltonian_flops";
    case ProgressStage::local_nonconvergence:
        return "local_nonconvergence";
    case ProgressStage::update_complete:
        return "update_complete";
    case ProgressStage::sweep_complete:
        return "sweep_complete";
    case ProgressStage::dmrg_end:
        return "dmrg_end";
    case ProgressStage::root_begin:
        return "root_begin";
    case ProgressStage::root_accepted:
        return "root_accepted";
    case ProgressStage::projected_matvec_progress:
        return "projected_matvec_progress";
    case ProgressStage::final_gram_begin:
        return "final_gram_begin";
    case ProgressStage::final_gram_complete:
        return "final_gram_complete";
    case ProgressStage::warmup_begin:
        return "warmup_begin";
    case ProgressStage::warmup_complete:
        return "warmup_complete";
    case ProgressStage::state_avg_begin:
        return "state_avg_begin";
    case ProgressStage::state_avg_update_complete:
        return "state_avg_update_complete";
    case ProgressStage::state_avg_gram_complete:
        return "state_avg_gram_complete";
    case ProgressStage::state_avg_sweep_complete:
        return "state_avg_sweep_complete";
    case ProgressStage::extrapolation_begin:
        return "extrapolation_begin";
    case ProgressStage::extrapolation_point:
        return "extrapolation_point";
    }
    return "";
}

// A JSON number; JSON has none for a nonfinite value, which is written as null.
std::string number(double value) {
    if (!std::isfinite(value))
        return "null";
    auto concise = std::to_string(value);
    if (concise.find('.') != std::string::npos && std::stod(concise) == value)
        return concise;
    char buffer[64];
    const auto precise =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general,
                      std::numeric_limits<double>::max_digits10);
    if (precise.ec != std::errc{})
        throw std::runtime_error("progress floating-point serialization failed: value " +
                                 vm::base::text(value) + ", error code " +
                                 vm::base::text(static_cast<int>(precise.ec)));
    return {buffer, precise.ptr};
}

void append_boundary(std::string& out, const BoundaryStepProgress& fields) {
    out += ",\"site_index\":" + std::to_string(fields.site_index) +
           ",\"elapsed_seconds\":" + number(fields.elapsed_seconds) +
           ",\"step_elapsed_seconds\":" + number(fields.step_elapsed_seconds) +
           ",\"input_boundary_nblocks\":" + std::to_string(fields.input_boundary_nblocks) +
           ",\"input_boundary_nscalars\":" + std::to_string(fields.input_boundary_nscalars) +
           ",\"output_boundary_nblocks\":" + std::to_string(fields.output_boundary_nblocks) +
           ",\"output_boundary_nscalars\":" + std::to_string(fields.output_boundary_nscalars);
}

template <class T>
void append_array(std::string& out, std::string_view name, const std::vector<T>& values) {
    out += ",\"" + std::string(name) + "\":[";
    for (std::size_t index = 0U; index < values.size(); ++index) {
        if (index != 0U)
            out.push_back(',');
        if constexpr (std::is_floating_point_v<T>)
            out += number(values[index]);
        else
            out += std::to_string(values[index]);
    }
    out.push_back(']');
}

void append_phases(std::string& out, const std::optional<UpdatePhaseWallSecondsProgress>& phases) {
    if (!phases)
        return;
    const auto& phase = *phases;
    out += ",\"phase_wall_seconds\":{\"update\":" + number(phase.update);
    for (const auto& field : dmrg_detail::update_phase_fields)
        out += ",\"" + std::string(field.key) + "\":" + number(phase.*field.seconds);
    out += ",\"unattributed\":" + number(phase.unattributed) + "}";
}

bool state_avg_stage(ProgressStage stage) noexcept {
    return stage == ProgressStage::state_avg_begin ||
           stage == ProgressStage::state_avg_update_complete ||
           stage == ProgressStage::state_avg_gram_complete ||
           stage == ProgressStage::state_avg_sweep_complete;
}

} // namespace

ProgressStage progress_stage(const ProgressEvent& event) noexcept {
    return std::visit(
        Overload{
            [](const PreflightCompleteProgress&) { return ProgressStage::preflight_complete; },
            [](const RightBoundaryStepBeginProgress&) {
                return ProgressStage::right_boundary_step_begin;
            },
            [](const RightBoundaryStepCompleteProgress&) {
                return ProgressStage::right_boundary_step_complete;
            },
            [](const MatvecProgress&) { return ProgressStage::matvec_progress; },
            [](const EffectiveHamiltonianFlopsProgress&) {
                return ProgressStage::effective_hamiltonian_flops;
            },
            [](const LocalNonconvergenceProgress&) { return ProgressStage::local_nonconvergence; },
            [](const UpdateCompleteProgress&) { return ProgressStage::update_complete; },
            [](const SweepCompleteProgress&) { return ProgressStage::sweep_complete; },
            [](const DMRGEndProgress&) { return ProgressStage::dmrg_end; },
            [](const RootBeginProgress&) { return ProgressStage::root_begin; },
            [](const RootAcceptedProgress&) { return ProgressStage::root_accepted; },
            [](const ProjectedMatvecProgress&) { return ProgressStage::projected_matvec_progress; },
            [](const FinalGramBeginProgress&) { return ProgressStage::final_gram_begin; },
            [](const FinalGramCompleteProgress&) { return ProgressStage::final_gram_complete; },
            [](const WarmupBeginProgress&) { return ProgressStage::warmup_begin; },
            [](const WarmupCompleteProgress&) { return ProgressStage::warmup_complete; },
            [](const StateAvgBeginProgress&) { return ProgressStage::state_avg_begin; },
            [](const StateAvgUpdateCompleteProgress&) {
                return ProgressStage::state_avg_update_complete;
            },
            [](const StateAvgGramCompleteProgress&) {
                return ProgressStage::state_avg_gram_complete;
            },
            [](const StateAvgSweepCompleteProgress&) {
                return ProgressStage::state_avg_sweep_complete;
            },
            [](const ExtrapolationBeginProgress&) { return ProgressStage::extrapolation_begin; },
            [](const ExtrapolationPointProgress&) { return ProgressStage::extrapolation_point; }},
        event);
}

std::optional<std::size_t> progress_root_index(const ProgressEvent& event) noexcept {
    return std::visit(
        [](const auto& payload) -> std::optional<std::size_t> {
            using Payload = std::remove_cvref_t<decltype(payload)>;
            if constexpr (std::is_same_v<Payload, RootBeginProgress> ||
                          std::is_same_v<Payload, RootAcceptedProgress> ||
                          std::is_same_v<Payload, ProjectedMatvecProgress>)
                return payload.root_index;
            return std::nullopt;
        },
        event);
}

std::string progress_event_to_json(const ProgressEvent& event,
                                   std::optional<ProgressContext> context) {
    const auto stage = progress_stage(event);
    std::string out = "{";
    if (context) {
        out += "\"sequence\":" + std::to_string(context->sequence) + ",\"context_root_index\":";
        out += context->root_index ? std::to_string(*context->root_index) : "null";
        out.push_back(',');
    }
    out += "\"stage\":\"" + std::string(stage_name(stage)) + "\"";
    std::visit(
        Overload{
            [&](const PreflightCompleteProgress& value) {
                out += ",\"nsites\":" + std::to_string(value.nsites);
                append_array(out, "mpo_bond_dimensions", value.mpo_bond_dimensions);
            },
            [&](const RightBoundaryStepBeginProgress& value) { append_boundary(out, value); },
            [&](const RightBoundaryStepCompleteProgress& value) { append_boundary(out, value); },
            [&](const MatvecProgress& value) {
                out += ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                       ",\"bond_index\":" + std::to_string(value.bond_index) +
                       ",\"nmatvecs\":" + std::to_string(value.nmatvecs);
            },
            [&](const EffectiveHamiltonianFlopsProgress& value) {
                out +=
                    ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                    ",\"bond_index\":" + std::to_string(value.bond_index) +
                    ",\"convention\":\"multiply_add_is_two_flops\"" +
                    ",\"first_stage_mac_per_apply\":" +
                    std::to_string(value.first_stage_mac_per_apply) +
                    ",\"second_stage_mac_per_apply\":" +
                    std::to_string(value.second_stage_mac_per_apply) +
                    ",\"output_nbuckets\":" + std::to_string(value.output_nbuckets) +
                    ",\"active_output_nbuckets\":" + std::to_string(value.active_output_nbuckets) +
                    ",\"maximum_bucket_cost\":" + std::to_string(value.maximum_bucket_cost) +
                    ",\"total_bucket_cost\":" + std::to_string(value.total_bucket_cost) +
                    ",\"selected_nlanes\":" + std::to_string(value.selected_nlanes) +
                    ",\"predicted_maximum_lane_load\":" +
                    std::to_string(value.predicted_maximum_lane_load) +
                    ",\"total_mac_per_apply\":" + std::to_string(value.total_mac_per_apply) +
                    ",\"total_flops_per_apply\":" + std::to_string(value.total_flops_per_apply) +
                    ",\"napplies\":" + std::to_string(value.napplies) +
                    ",\"total_mac\":" + std::to_string(value.total_mac) +
                    ",\"total_flops\":" + std::to_string(value.total_flops) +
                    ",\"apply_wall_seconds\":" + number(value.apply_wall_seconds) +
                    ",\"gflops_per_second\":" + number(value.gflops_per_second);
            },
            [&](const LocalNonconvergenceProgress& value) {
                out += ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                       ",\"bond_index\":" + std::to_string(value.bond_index);
            },
            [&](const UpdateCompleteProgress& value) {
                out += ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                       ",\"direction\":\"" + std::string(to_string(value.direction)) + "\"" +
                       ",\"bond_index\":" + std::to_string(value.bond_index) +
                       ",\"requested_bond_dimension\":" +
                       std::to_string(value.requested_bond_dimension) +
                       ",\"retained_bond_dimension\":" +
                       std::to_string(value.retained_bond_dimension) +
                       ",\"physical_h_napplies\":" + std::to_string(value.physical_h_napplies) +
                       ",\"energy\":" + number(value.energy) +
                       ",\"independent_residual_norm\":" + number(value.independent_residual_norm) +
                       ",\"wall_seconds\":" + number(value.wall_seconds);
                append_phases(out, value.phase_wall_seconds);
                if (value.stability_gap)
                    out += ",\"stability_gap\":" + number(*value.stability_gap);
            },
            [&](const SweepCompleteProgress& value) {
                out += ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                       ",\"requested_bond_dimension\":" +
                       std::to_string(value.requested_bond_dimension) +
                       ",\"maximum_retained_bond_dimension\":" +
                       std::to_string(value.maximum_retained_bond_dimension) +
                       ",\"energy\":" + number(value.energy) +
                       ",\"maximum_independent_residual_norm\":" +
                       number(value.maximum_independent_residual_norm) +
                       ",\"wall_seconds\":" + number(value.wall_seconds) +
                       ",\"converged\":" + (value.converged ? "true" : "false");
                if (value.stability)
                    out += ",\"stability\":{\"bonds\":" + std::to_string(value.stability->bonds) +
                           ",\"instabilities\":" + std::to_string(value.stability->instabilities) +
                           ",\"largest_drop\":" + number(value.stability->largest_drop) +
                           ",\"largest_drop_bond\":" +
                           std::to_string(value.stability->largest_drop_bond) + "}";
            },
            [&](const DMRGEndProgress& value) {
                out += ",\"status\":\"" + std::string(to_string(value.status)) + "\"";
            },
            [&](const RootBeginProgress& value) {
                out += ",\"root_index\":" + std::to_string(value.root_index);
            },
            [&](const RootAcceptedProgress& value) {
                out += ",\"root_index\":" + std::to_string(value.root_index);
            },
            [&](const ProjectedMatvecProgress& value) {
                out += ",\"root_index\":" + std::to_string(value.root_index) +
                       ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                       ",\"bond_index\":" + std::to_string(value.bond_index) +
                       ",\"nmatvecs\":" + std::to_string(value.nmatvecs);
            },
            [&](const WarmupBeginProgress& value) {
                out += ",\"nroots\":" + std::to_string(value.nroots) +
                       ",\"sweeps\":" + std::to_string(value.sweeps) +
                       ",\"bond_dim\":" + std::to_string(value.bond_dim);
            },
            [&](const WarmupCompleteProgress& value) {
                out += ",\"selected_root\":" + std::to_string(value.selected_root) +
                       ",\"energy\":" + number(value.energy) +
                       ",\"wall_seconds\":" + number(value.wall_seconds);
            },
            [&](const StateAvgUpdateCompleteProgress& value) {
                out +=
                    ",\"sweep_index\":" + std::to_string(value.sweep_index) + ",\"direction\":\"" +
                    std::string(to_string(value.direction)) + "\"" +
                    ",\"bond_index\":" + std::to_string(value.bond_index) +
                    ",\"requested_bond_dimension\":" +
                    std::to_string(value.requested_bond_dimension) +
                    ",\"retained_bond_dimension\":" + std::to_string(value.retained_bond_dimension);
                append_array(out, "energies", value.energies);
                append_array(out, "independent_residual_norms", value.independent_residual_norms);
                append_array(out, "physical_h_napplies", value.physical_h_napplies);
                out += ",\"wall_seconds\":" + number(value.wall_seconds);
                append_phases(out, value.phase_wall_seconds);
                if (value.stability_gap)
                    out += ",\"stability_gap\":" + number(*value.stability_gap);
            },
            [&](const StateAvgSweepCompleteProgress& value) {
                out += ",\"sweep_index\":" + std::to_string(value.sweep_index) +
                       ",\"requested_bond_dimension\":" +
                       std::to_string(value.requested_bond_dimension) +
                       ",\"maximum_retained_bond_dimension\":" +
                       std::to_string(value.maximum_retained_bond_dimension);
                append_array(out, "energies", value.energies);
                append_array(out, "maximum_independent_residual_norms",
                             value.maximum_independent_residual_norms);
                out += ",\"wall_seconds\":" + number(value.wall_seconds) +
                       ",\"converged\":" + (value.converged ? "true" : "false");
                if (value.stability)
                    out += ",\"stability\":{\"bonds\":" + std::to_string(value.stability->bonds) +
                           ",\"instabilities\":" + std::to_string(value.stability->instabilities) +
                           ",\"largest_drop\":" + number(value.stability->largest_drop) +
                           ",\"largest_drop_bond\":" +
                           std::to_string(value.stability->largest_drop_bond) + "}";
            },
            [&](const ExtrapolationBeginProgress& value) {
                out += ",\"reference_bond_dimension\":" +
                       std::to_string(value.reference_bond_dimension);
                append_array(out, "bond_dimensions", value.bond_dimensions);
                out += std::string(",\"automatic\":") + (value.automatic ? "true" : "false");
            },
            [&](const ExtrapolationPointProgress& value) {
                out += ",\"bond_dimension\":" + std::to_string(value.bond_dimension) +
                       ",\"sweeps\":" + std::to_string(value.sweeps) +
                       ",\"energy\":" + number(value.energy) +
                       ",\"discarded_fraction\":" + number(value.discarded_fraction);
            },
            [&](const auto&) {}},
        event);
    if (state_avg_stage(stage))
        out += ",\"root_index\":null";
    out.push_back('}');
    return out;
}

} // namespace vibemaquis

namespace vibemaquis::dmrg_detail {

ProgressEvent progress_preflight_complete(std::size_t nsites,
                                          std::vector<std::size_t> mpo_bond_dimensions) {
    return PreflightCompleteProgress{nsites, std::move(mpo_bond_dimensions)};
}

ProgressEvent progress_boundary_step(ProgressStage stage, const BoundaryProgressFields& fields) {
    switch (stage) {
    case ProgressStage::right_boundary_step_begin: {
        RightBoundaryStepBeginProgress value;
        static_cast<BoundaryStepProgress&>(value) = fields;
        return value;
    }
    case ProgressStage::right_boundary_step_complete: {
        RightBoundaryStepCompleteProgress value;
        static_cast<BoundaryStepProgress&>(value) = fields;
        return value;
    }
    default:
        throw std::invalid_argument("invalid boundary progress stage: " +
                                    vm::base::text(static_cast<int>(stage)));
    }
}

ProgressEvent progress_matvec(ProgressStage stage, std::optional<std::size_t> root_index,
                              std::size_t sweep_index, std::size_t bond_index,
                              std::size_t nmatvecs) {
    if (stage == ProgressStage::matvec_progress && !root_index)
        return MatvecProgress{sweep_index, bond_index, nmatvecs};
    if (stage == ProgressStage::projected_matvec_progress && root_index)
        return ProjectedMatvecProgress{*root_index, sweep_index, bond_index, nmatvecs};
    throw std::invalid_argument(
        "invalid matvec progress stage or root: stage " + vm::base::text(static_cast<int>(stage)) +
        (root_index ? ", root " + vm::base::text(*root_index) : std::string(", no root")) +
        ", sweep " + vm::base::text(sweep_index) + ", bond " + vm::base::text(bond_index));
}

ProgressEvent
progress_effective_hamiltonian_flops(const EffectiveHamiltonianProgressFields& fields) {
    return fields;
}

ProgressEvent progress_local_nonconvergence(std::size_t sweep_index, std::size_t bond_index) {
    return LocalNonconvergenceProgress{sweep_index, bond_index};
}

ProgressEvent progress_update_complete(const UpdateProgressFields& fields) {
    return fields;
}

ProgressEvent progress_sweep_complete(const SweepProgressFields& fields) {
    return fields;
}

ProgressEvent progress_dmrg_end(Status status) {
    return DMRGEndProgress{status};
}

ProgressEvent progress_root_transition(ProgressStage stage, std::size_t root_index) {
    if (stage == ProgressStage::root_begin)
        return RootBeginProgress{root_index};
    if (stage == ProgressStage::root_accepted)
        return RootAcceptedProgress{root_index};
    throw std::invalid_argument(
        "invalid root progress stage: " + vm::base::text(static_cast<int>(stage)) + " for root " +
        vm::base::text(root_index));
}

ProgressEvent progress_final_gram_begin() {
    return FinalGramBeginProgress{};
}

} // namespace vibemaquis::dmrg_detail

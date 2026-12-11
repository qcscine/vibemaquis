#include "frontend/human_progress.hpp"
#include "base/host_memory.hpp"
#include "dmrg/api/application.hpp"
#include "dmrg/api/timing.hpp"
#include "frontend/configuration.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iomanip>
#include <ios>
#include <numeric>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vm::frontend {
namespace {

constexpr std::string_view dash = "—";

std::string dimensions(const std::vector<std::size_t>& values) {
    std::ostringstream out;
    out << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0U)
            out << ", ";
        out << values[index];
    }
    out << ']';
    return out.str();
}

std::string energy(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(12) << value;
    return out.str();
}

std::string scientific(double value) {
    std::ostringstream out;
    out << std::scientific << std::setprecision(3) << value;
    return out.str();
}

std::string seconds(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << value;
    return out.str();
}

std::string rate(const HumanProgress::Rate& value) {
    if (!value.available || !(value.wall_seconds > 0.0))
        return std::string(dash);
    std::ostringstream out;
    out << std::fixed << std::setprecision(3)
        << static_cast<double>(value.flops / value.wall_seconds / 1.0e9L);
    return out.str();
}

std::string fixed(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

// FLOPs in the largest unit of at most a thousand: "13.33 PFLOP".
std::string flops(double value) {
    constexpr std::array<std::pair<double, std::string_view>, 4U> units{
        {{1.0e15, "PFLOP"}, {1.0e12, "TFLOP"}, {1.0e9, "GFLOP"}, {1.0e6, "MFLOP"}}};
    for (const auto& [scale, unit] : units)
        if (value >= scale)
            return fixed(value / scale, 2) + ' ' + std::string(unit);
    return fixed(value, 0) + " FLOP";
}

// A FLOP rate: TF/s from one TF/s up, GF/s below.
std::string flop_rate(double value, double wall_seconds) {
    if (!(wall_seconds > 0.0) || !(value > 0.0))
        return std::string();
    const auto per_second = value / wall_seconds;
    if (per_second >= 1.0e12)
        return fixed(per_second / 1.0e12, 1) + " TF/s";
    return fixed(per_second / 1.0e9, per_second >= 1.0e9 ? 1 : 3) + " GF/s";
}

// Bytes in decimal GB (or MB below one GB), one decimal; `unit` false leaves the unit off.
std::string decimal_bytes(std::size_t bytes, bool unit = true) {
    const auto value = static_cast<double>(bytes);
    const bool gb = value >= 1.0e9;
    return fixed(value / (gb ? 1.0e9 : 1.0e6), gb && value >= 1.0e11 ? 0 : 1) +
           (unit ? (gb ? " GB" : " MB") : "");
}

std::string iec_memory(std::size_t bytes) {
    constexpr auto mib = std::size_t{1024U} * 1024U;
    constexpr auto gib = std::size_t{1024U} * mib;
    const bool use_gib = bytes >= gib;
    const auto unit = use_gib ? gib : mib;
    std::ostringstream out;
    out << std::fixed << std::setprecision(2)
        << static_cast<double>(bytes) / static_cast<double>(unit) << ' '
        << (use_gib ? "GiB" : "MiB");
    return out.str();
}

std::size_t display_width(std::string_view value) {
    return static_cast<std::size_t>(std::count_if(
        value.begin(), value.end(), [](unsigned char c) { return (c & 0xc0U) != 0x80U; }));
}

std::string aligned(std::string_view value, std::size_t width, bool left = false) {
    const auto padding = width > display_width(value) ? width - display_width(value) : 0U;
    return left ? std::string(value) + std::string(padding, ' ')
                : std::string(padding, ' ') + std::string(value);
}

} // namespace

HumanProgress::HumanProgress(const ResolvedConfiguration& configuration, std::ostream& output)
    : config_(configuration), out_(output) {}

void HumanProgress::check_output() {
    out_ << std::flush;
    if (!out_)
        throw FrontendIoError("failed while writing human progress output");
}

void HumanProgress::start() {
    if (config_.verbosity == Verbosity::quiet)
        return;
    const auto& opts = config_.opts;
    out_ << "VibeMaquis DMRG\n"
         << "  Input: " << config_.toml_path.string() << '\n'
         << "  System: " << config_.source_norb << " orb, " << config_.source_nelec << " elec, "
         << "SU2, 2S=" << *opts.sector.spin_twice;
    out_ << ", Irrep=" << opts.sector.irrep << '\n';
    if (opts.nroots > 1U)
        out_ << "  Method: " << toml_name(opts.excited_method) << ", Roots=" << opts.nroots << '\n';
    if (opts.execution.backend == vibemaquis::Backend::CUDA) {
        out_ << "  Compute: CUDA Devices "
             << (opts.execution.gpu_devices.empty() ? std::string("all visible")
                                                    : dimensions(opts.execution.gpu_devices));
        out_ << ", batched normal/complementary SU(2) route";
        out_ << '\n';
    } else {
        out_ << "  Compute: CPU, Threads=" << opts.execution.cpu_threads;
        out_ << '\n';
    }
    out_ << "  Memory: max_memory " << opts.execution.max_memory << " MB (current use "
         << vm::base::current_memory() / 1000000U << " MB)";
    if (!opts.execution.scratch_dir.empty())
        out_ << ", scratch_dir " << opts.execution.scratch_dir;
    out_ << '\n';
    if (opts.fiedler_order && opts.orbital_order.empty())
        out_ << "  Orbital Order: "
             << ((opts.chkp.restart || opts.init_method == vibemaquis::InitMethod::chkp)
                     ? std::string("Fiedler, kept from the checkpoint")
                     : "Fiedler, from a Bond Dim " + std::to_string(*opts.fiedler_bond_dim) +
                           " pre-run")
             << '\n';
    out_ << "  Bond Schedule: " << dimensions(opts.max_bond_dims) << " ("
         << "multiplets"
         << ")\n";
    if (opts.min_bond_dims.size() != 1U || opts.min_bond_dims.front() != 1U)
        out_ << "  Bond Floor: " << dimensions(opts.min_bond_dims) << " (multiplets)\n";
    out_ << "  Discarded-Weight Cutoff: " << scientific(opts.discarded_weight_cutoff) << '\n'
         << "  Energy Tolerance: " << scientific(opts.energy_tol) << '\n'
         << "  Davidson Residual Tolerance: " << scientific(opts.davidson_tol) << '\n'
         << "  Max Sweeps: " << opts.max_sweeps << "\n";
    check_output();
}

std::size_t HumanProgress::root(std::optional<vibemaquis::ProgressContext> context) const {
    return context && context->root_index ? *context->root_index : 0U;
}

void HumanProgress::site_header(const vibemaquis::UpdateCompleteProgress& update,
                                std::size_t section_root) {
    const auto section = std::pair{section_root, update.sweep_index};
    if (site_section_ == section)
        return;
    site_section_ = section;
    sweep_header_printed_ = false;
    out_ << '\n';
    if (warming_up_ || config_.opts.nroots > 1U) {
        const auto nroots = warming_up_ ? warmup_roots_ : config_.opts.nroots;
        if (section_root < nroots)
            out_ << "Root " << section_root << " · ";
        else
            out_ << "Roots 0–" << nroots - 1U << " · ";
    }
    out_ << (warming_up_ ? "Warm-up sweep " : "Sweep ") << update.sweep_index << " · 0 "
         << (update.direction == vibemaquis::SweepDirection::left_to_right ? "→ " : "← ")
         << config_.source_norb - 1U << " · Max Bond Dim " << update.requested_bond_dimension
         << (update.stability_gap ? " · stability check" : "") << "\n  ";
    if (warming_up_ || (config_.opts.excited_method == vibemaquis::MultiRootMethod::state_avg &&
                        config_.opts.nroots > 1U))
        out_ << aligned("Rt", 2) << "  ";
    out_ << aligned("Bond", 7) << "  " << aligned("Bond Dim", 10) << "  " << aligned("Energy", 17)
         << "  " << aligned("|ΔE|", 10) << "  " << aligned("Residual", 10) << "  "
         << aligned("H·v", 4) << "  " << aligned("H·v GFLOP/s", 12) << "  "
         << aligned("Wall (s)", 9) << "\n  ";
    if (warming_up_ || (config_.opts.excited_method == vibemaquis::MultiRootMethod::state_avg &&
                        config_.opts.nroots > 1U))
        out_ << "--  ";
    out_ << "-------  ----------  -----------------  ----------  ----------  ----  ------------  "
            "---------\n";
}

void HumanProgress::sweep_header() {
    if (sweep_header_printed_)
        return;
    sweep_header_printed_ = true;
    site_section_.reset();
    out_ << (warming_up_ ? "\nWarm-up sweeps\n  " : "\nSweeps\n  ");
    if (warming_up_ || config_.opts.nroots > 1U)
        out_ << aligned("Root", 4) << "  ";
    out_ << aligned("Sweep", 5) << "  " << aligned("Max Bond Dim", 12) << "  "
         << aligned("Energy", 17) << "  " << aligned("|ΔE|", 10) << "  " << aligned("Residual", 10)
         << "  " << aligned("H·v GFLOP/s", 12) << "  " << aligned("Wall (s)", 9) << "\n  ";
    if (warming_up_ || config_.opts.nroots > 1U)
        out_ << "----  ";
    out_ << "-----  ------------  -----------------  ----------  ----------  ------------  "
            "---------\n";
}

void HumanProgress::consume(const vibemaquis::ProgressEvent& event,
                            std::optional<vibemaquis::ProgressContext> context) {
    if (const auto* begin = std::get_if<vibemaquis::WarmupBeginProgress>(&event)) {
        warming_up_ = true;
        warmup_roots_ = begin->nroots;
        if (config_.verbosity != Verbosity::quiet)
            out_ << "\nState-averaged warm-up: " << begin->nroots << " roots, " << begin->sweeps
                 << " sweeps, Bond Dim " << begin->bond_dim << '\n';
    }
    if (const auto* completed = std::get_if<vibemaquis::WarmupCompleteProgress>(&event)) {
        warming_up_ = false;
        sweep_header_printed_ = false;
        site_section_.reset();
        previous_update_energy_.clear();
        previous_sweep_energy_.clear();
        update_rates_.clear();
        sweep_rates_.clear();
        run_rate_ = {};
        modeled_napplies_ = 0U;
        if (config_.verbosity != Verbosity::quiet)
            out_ << "Warm-up selected root " << completed->selected_root
                 << ", E = " << energy(completed->energy) << '\n';
    }
    if (const auto* preflight = std::get_if<vibemaquis::PreflightCompleteProgress>(&event)) {
        if (config_.verbosity != Verbosity::quiet)
            out_ << '\n';
        out_ << "MPO Bond Dim: " << dimensions(preflight->mpo_bond_dimensions) << '\n';
        check_output();
        return;
    }
    if (const auto* effective =
            std::get_if<vibemaquis::EffectiveHamiltonianFlopsProgress>(&event)) {
        auto& value = update_rates_[{root(context), effective->sweep_index, effective->bond_index}];
        value.flops = static_cast<long double>(effective->total_flops);
        value.wall_seconds = effective->apply_wall_seconds;
        value.available = effective->apply_wall_seconds > 0.0;
        return;
    }
    if (const auto* update = std::get_if<vibemaquis::UpdateCompleteProgress>(&event)) {
        const auto root_index = root(context);
        const auto found =
            update_rates_.find({root_index, update->sweep_index, update->bond_index});
        const Rate update_rate = found == update_rates_.end() ? Rate{} : found->second;
        if (update_rate.available) {
            auto& sweep_rate = sweep_rates_[{root_index, update->sweep_index}];
            sweep_rate.flops += update_rate.flops;
            sweep_rate.wall_seconds += update_rate.wall_seconds;
            sweep_rate.available = true;
            run_rate_.flops += update_rate.flops;
            run_rate_.wall_seconds += update_rate.wall_seconds;
            run_rate_.available = true;
            modeled_napplies_ += update->physical_h_napplies;
        }
        if (config_.verbosity >= Verbosity::site)
            site(*update, root_index, root_index);
        else if (found != update_rates_.end())
            update_rates_.erase(found);
    }
    if (const auto* averaged = std::get_if<vibemaquis::StateAvgUpdateCompleteProgress>(&event)) {
        for (std::size_t index = 0U; index < averaged->energies.size(); ++index) {
            vibemaquis::UpdateCompleteProgress completed;
            completed.sweep_index = averaged->sweep_index;
            completed.direction = averaged->direction;
            completed.bond_index = averaged->bond_index;
            completed.requested_bond_dimension = averaged->requested_bond_dimension;
            completed.retained_bond_dimension = averaged->retained_bond_dimension;
            completed.physical_h_napplies = averaged->physical_h_napplies.at(index);
            completed.energy = averaged->energies[index];
            completed.independent_residual_norm = averaged->independent_residual_norms.at(index);
            completed.wall_seconds = averaged->wall_seconds;
            // The roots share one probe: the first root's row tags the section and marks it.
            if (index == 0U)
                completed.stability_gap = averaged->stability_gap;
            // The roots share one update: its phases follow the last root's row.
            const bool last = index + 1U == averaged->energies.size();
            if (last)
                completed.phase_wall_seconds = averaged->phase_wall_seconds;
            if (config_.verbosity >= Verbosity::site)
                site(completed, index, averaged->energies.size(), last);
        }
    }
    if (config_.verbosity >= Verbosity::site) {
        if (const auto* completed = std::get_if<vibemaquis::SweepCompleteProgress>(&event);
            completed != nullptr && completed->stability)
            stability(*completed->stability);
        if (const auto* averaged = std::get_if<vibemaquis::StateAvgSweepCompleteProgress>(&event);
            averaged != nullptr && averaged->stability)
            stability(*averaged->stability);
    }
    if (const auto* begin = std::get_if<vibemaquis::ExtrapolationBeginProgress>(&event)) {
        extrapolating_ = true;
        if (config_.verbosity != Verbosity::quiet) {
            out_ << "\nExtrapolation: Bond Dim ";
            for (std::size_t index = 0U; index < begin->bond_dimensions.size(); ++index)
                out_ << (index == 0U ? "" : ", ") << begin->bond_dimensions[index];
            out_ << "  (" << (begin->automatic ? "auto, " : "") << "from Bond Dim "
                 << begin->reference_bond_dimension << ")\n";
            check_output();
        }
    }
    if (const auto* point = std::get_if<vibemaquis::ExtrapolationPointProgress>(&event);
        point != nullptr && config_.verbosity != Verbosity::quiet) {
        out_ << "  Bond Dim " << std::setw(5) << point->bond_dimension << "  " << std::setw(3)
             << point->sweeps << " sweeps   E = " << energy(point->energy) << "   max discarded "
             << scientific(point->discarded_fraction) << '\n';
        check_output();
    }
    if (config_.verbosity == Verbosity::sweep) {
        if (const auto* completed = std::get_if<vibemaquis::SweepCompleteProgress>(&event);
            completed != nullptr && !extrapolating_)
            sweep(*completed, root(context));
        if (const auto* averaged = std::get_if<vibemaquis::StateAvgSweepCompleteProgress>(&event)) {
            for (std::size_t index = 0U; index < averaged->energies.size(); ++index)
                sweep({.sweep_index = averaged->sweep_index,
                       .requested_bond_dimension = averaged->requested_bond_dimension,
                       .maximum_retained_bond_dimension = averaged->maximum_retained_bond_dimension,
                       .energy = averaged->energies[index],
                       .maximum_independent_residual_norm =
                           averaged->maximum_independent_residual_norms.at(index),
                       .wall_seconds = averaged->wall_seconds,
                       .converged = averaged->converged,
                       .stability = index + 1U == averaged->energies.size() ? averaged->stability
                                                                            : std::nullopt},
                      index);
        }
    }
}

void HumanProgress::site(const vibemaquis::UpdateCompleteProgress& update, std::size_t root_index,
                         std::size_t section_root, bool show_timing) {
    site_header(update, section_root);
    const Key key{root_index, update.sweep_index, update.bond_index};
    const auto found = update_rates_.find(key);
    const Rate update_rate = found == update_rates_.end() ? Rate{} : found->second;
    if (found != update_rates_.end())
        update_rates_.erase(found);
    const auto previous = previous_update_energy_.find(root_index);
    const std::string delta = previous == previous_update_energy_.end()
                                  ? std::string(dash)
                                  : scientific(std::abs(update.energy - previous->second));
    previous_update_energy_[root_index] = update.energy;
    const std::string bond =
        std::to_string(update.bond_index) + "–" + std::to_string(update.bond_index + 1U);
    const std::string bond_dimension = std::to_string(update.retained_bond_dimension) + "/" +
                                       std::to_string(update.requested_bond_dimension);
    out_ << "  ";
    if (warming_up_ || (config_.opts.excited_method == vibemaquis::MultiRootMethod::state_avg &&
                        config_.opts.nroots > 1U))
        out_ << std::setw(2) << root_index << "  ";
    out_ << aligned(bond, 7) << "  " << aligned(bond_dimension, 10) << "  "
         << aligned(energy(update.energy), 17) << "  " << aligned(delta, 10) << "  "
         << aligned(scientific(update.independent_residual_norm), 10) << "  " << std::setw(4)
         << update.physical_h_napplies << "  " << aligned(rate(update_rate), 12) << "  "
         << aligned(seconds(update.wall_seconds), 9);
    if (update.stability_gap)
        out_ << (*update.stability_gap < -config_.opts.energy_tol
                     ? "  ↓ lower state, " + scientific(*update.stability_gap) + " Eh"
                     : std::string("  stable"));
    out_ << '\n';
    if (config_.verbosity == Verbosity::timing && show_timing)
        timing(update, update_rate);
    check_output();
}

void HumanProgress::timing(const vibemaquis::UpdateCompleteProgress& update, const Rate& value) {
    if (!update.phase_wall_seconds) {
        if (!timing_unavailable_printed_) {
            out_ << "    Timing Breakdown Unavailable For This Method/Backend.\n";
            timing_unavailable_printed_ = true;
        }
        return;
    }
    const auto& phase = *update.phase_wall_seconds;
    out_ << "    " << aligned("Phase", 20, true) << aligned("Time (s)", 9) << "  "
         << aligned("Share", 7) << '\n';
    const auto row = [&](std::string_view label, double wall) {
        out_ << "    " << aligned(label, 20, true) << aligned(seconds(wall), 9) << "  "
             << std::setw(6) << std::fixed << std::setprecision(1)
             << (phase.update > 0.0 ? 100.0 * wall / phase.update : 0.0) << "%\n";
    };
    for (const auto& field : vibemaquis::dmrg_detail::update_phase_fields) {
        row(field.label, phase.*field.seconds);
        if (field.seconds != &vibemaquis::dmrg_detail::ScalarUpdatePhaseWallSeconds::local_solve)
            continue;
        if (value.available)
            row("  H·v Apply", value.wall_seconds);
        else
            out_ << "    " << aligned("  H·v Apply", 20, true) << aligned(dash, 9) << "  "
                 << aligned(dash, 7) << '\n';
    }
    row("Other/Unattributed", phase.unattributed);
}

void HumanProgress::sweep(const vibemaquis::SweepCompleteProgress& completed,
                          std::size_t root_index) {
    sweep_header();
    const auto rate_found = sweep_rates_.find({root_index, completed.sweep_index});
    const Rate value = rate_found == sweep_rates_.end() ? Rate{} : rate_found->second;
    const auto previous = previous_sweep_energy_.find(root_index);
    const std::string delta = previous == previous_sweep_energy_.end()
                                  ? std::string(dash)
                                  : scientific(std::abs(completed.energy - previous->second));
    previous_sweep_energy_[root_index] = completed.energy;
    const std::string bond_dimension = std::to_string(completed.maximum_retained_bond_dimension) +
                                       "/" + std::to_string(completed.requested_bond_dimension);
    out_ << "  ";
    if (warming_up_ || config_.opts.nroots > 1U)
        out_ << std::setw(4) << root_index << "  ";
    out_ << std::setw(5) << completed.sweep_index << "  " << aligned(bond_dimension, 12) << "  "
         << aligned(energy(completed.energy), 17) << "  " << aligned(delta, 10) << "  "
         << aligned(scientific(completed.maximum_independent_residual_norm), 10) << "  "
         << aligned(rate(value), 12) << "  " << aligned(seconds(completed.wall_seconds), 9) << '\n';
    if (completed.stability)
        stability(*completed.stability);
    check_output();
}

void HumanProgress::stability(const vibemaquis::StabilityCheckProgress& check) {
    out_ << "  ↳ Stability check: ";
    if (check.instabilities == 0U) {
        out_ << "stable at all " << check.bonds << " bonds\n";
        return;
    }
    out_ << "lower state at " << check.instabilities << " of " << check.bonds << " bonds (bond "
         << check.largest_drop_bond << "–" << check.largest_drop_bond + 1U << ", "
         << scientific(check.largest_drop) << " Eh); continuing\n";
}

void HumanProgress::finish(const vibemaquis::DMRGResult& result, const MemoryMetrics& memory,
                           const vibemaquis::dmrg_detail::ScalarPhaseTiming* timing) {
    if (config_.verbosity != Verbosity::quiet)
        out_ << '\n';
    out_ << "Result: " << vibemaquis::to_string(result.status) << " ("
         << (vibemaquis::succeeded(result.status) ? "✓" : "✗") << ")\n";
    if (config_.orbital_order_source == "fiedler" && !result.input.orbital_order.empty())
        out_ << "  " << aligned("Orbital Order:", 20, true)
             << dimensions(result.input.orbital_order) << '\n';
    if (result.restart)
        out_ << "  " << aligned("Restart:", 20, true)
             << (*result.restart == vibemaquis::RestartKind::continued
                     ? "continued checkpoint"
                     : "new run from checkpoint MPS")
             << '\n';
    const auto row = [&](std::string_view indent, std::string_view label, std::string_view value) {
        out_ << indent << aligned(label, 20, true) << aligned(value, 17) << '\n';
    };
    std::size_t total_applies = 0U;
    for (const auto& root_result : result.roots) {
        total_applies += root_result.physical_h_napplies;
        const std::string_view indent = result.roots.size() > 1U ? "    " : "  ";
        if (result.roots.size() > 1U)
            out_ << "  Root " << root_result.root_index << ":\n";
        std::string energy_value = std::string(dash);
        if (root_result.energy)
            energy_value = energy(*root_result.energy) +
                           (vibemaquis::succeeded(root_result.status) ? "" : " (unconverged)");
        row(indent, "Energy:", energy_value);
        const auto extrapolation_sweeps = static_cast<std::size_t>(
            std::count_if(root_result.sweeps.begin(), root_result.sweeps.end(),
                          [](const auto& sweep) { return sweep.extrapolation; }));
        // A continued restart's sweeps follow the checkpoint's: the last one's index counts both.
        const auto own = root_result.sweeps.size() - extrapolation_sweeps;
        const bool continued = result.restart == vibemaquis::RestartKind::continued;
        std::string total;
        if (continued && own > 0U)
            total =
                ", " + std::to_string(root_result.sweeps[own - 1U].sweep_index + 1U) + " in total";
        row(indent, "Sweeps:",
            std::to_string(own) + (continued ? " new" + total : std::string()) +
                (extrapolation_sweeps > 0U
                     ? " + " + std::to_string(extrapolation_sweeps) + " extrapolation"
                     : std::string()));
        if (root_result.sweeps.size() > extrapolation_sweeps) {
            // The run's own final sweep, before any extrapolation sweeps.
            const auto& final_sweep =
                *std::find_if(root_result.sweeps.rbegin(), root_result.sweeps.rend(),
                              [](const auto& sweep) { return !sweep.extrapolation; });
            std::size_t retained = 0U;
            for (const auto& update : root_result.updates)
                if (update.sweep_index == final_sweep.sweep_index)
                    retained = std::max(retained, update.retained_bond_dimension);
            row(indent, "Bond Dim:",
                std::to_string(retained) + '/' +
                    std::to_string(final_sweep.requested_bond_dimension));
            row(indent, "Residual:", scientific(final_sweep.maximum_independent_residual_norm));
        }
        if (const auto found = root_result.instabilities) {
            std::string checked = "stable";
            if (*found > 0U)
                checked =
                    std::to_string(*found) +
                    (vibemaquis::succeeded(root_result.status) ? " found, then stable" : " found");
            row(indent, "Stability:", checked);
        }
    }
    out_ << "  " << aligned("Result YAML:", 20, true)
         << (config_.result_yaml ? config_.result_yaml->string() : std::string(dash)) << '\n';
    if (config_.opts.chkp.output)
        out_ << "  " << aligned("Checkpoint:", 20, true) << config_.opts.chkp.output->string()
             << '\n';
    if (config_.measurements_output)
        out_ << "  " << aligned("Measurements:", 20, true) << config_.measurements_output->string()
             << '\n';
    for (const auto& root_result : result.roots)
        if (root_result.extrapolation)
            extrapolation(*root_result.extrapolation);
    if (modeled_napplies_ != total_applies)
        run_rate_.available = false;
    if (result.warmup) {
        const auto& warmup = *result.warmup;
        out_ << "\nWarm-up: " << warmup.sweeps.size() << " sweeps, "
             << warmup.sweeps.back().energies.size() << " roots, Bond Dim " << warmup.bond_dim
             << ", selected root " << warmup.selected_root << ", " << seconds(warmup.wall_seconds)
             << " s\n";
    }
    summary(result, memory, timing, total_applies);
    if (!result.warnings.empty())
        out_ << '\n';
    for (const auto& warning : result.warnings)
        out_ << "! Warn: " << warning.message << '\n';
    check_output();
}

void HumanProgress::extrapolation(const vibemaquis::Extrapolation& value) {
    const auto& reference = value.points.front();
    if (value.skipped) {
        out_ << "\nExtrapolation: skipped, Bond Dim " << reference.bond_dim
             << " discarded nothing above the cutoff; E0 = " << energy(reference.energy)
             << " ± 0\n";
        return;
    }
    out_ << "\nExtrapolation   E = E0 + slope × discarded\n"
         << "  " << aligned("Bond Dim", 8) << "  " << aligned("Max Discarded", 13) << "  "
         << aligned("Energy", 17) << "  " << aligned("Fit Resid", 12) << '\n';
    for (const auto& point : value.points) {
        std::string residual = std::string(dash);
        if (point.residual) {
            std::ostringstream text;
            text << std::showpos << std::fixed << std::setprecision(1) << *point.residual * 1.0e6
                 << " µEh";
            residual = text.str();
        }
        out_ << "  " << aligned(std::to_string(point.bond_dim), 8) << "  "
             << aligned(scientific(point.discarded_fraction), 13) << "  "
             << aligned(energy(point.energy), 17) << "  " << aligned(residual, 12) << '\n';
    }
    if (!value.energy) {
        out_ << "  E0: no reliable fit; see extrapolation warning\n";
        return;
    }
    std::ostringstream fit;
    fit << "  E0 = " << energy(*value.energy) << " ± " << scientific(*value.error) << "   slope "
        << std::setprecision(4) << *value.slope << "   R² " << std::fixed << std::setprecision(5)
        << *value.r_squared;
    out_ << fit.str() << '\n';
}

void HumanProgress::compression(std::size_t bond_dim, std::size_t roots, double wall_seconds) {
    out_ << "\nMeasurement SVD compression: Bond Dim " << bond_dim << ", " << roots
         << (roots == 1U ? " root, " : " roots, ") << std::fixed << std::setprecision(3)
         << wall_seconds << " s\n";
    check_output();
}

void HumanProgress::measurements(std::span<const vm::io::MeasurementTiming> timings) {
    if (timings.empty())
        return;
    out_ << "\nMeasurements:\n" << std::fixed;
    for (const auto& t : timings) {
        out_ << "  " << t.kind << " (" << t.bra << ", " << t.ket << "): " << std::setprecision(3)
             << t.wall_seconds << " s";
        if (t.step_flops > 0.0 && t.wall_seconds > 0.0)
            out_ << ", " << std::setprecision(1) << t.step_flops / t.wall_seconds * 1e-12
                 << " TFLOP/s";
        out_ << '\n';
    }
    check_output();
}

void HumanProgress::summary(const vibemaquis::DMRGResult& result, const MemoryMetrics& memory,
                            const vibemaquis::dmrg_detail::ScalarPhaseTiming* timing,
                            std::size_t total_applies) {
    const auto& opts = config_.opts;
    const auto* cuda = opts.execution.backend == vibemaquis::Backend::CUDA && timing != nullptr &&
                               timing->batched_gpu
                           ? &*timing->batched_gpu
                           : nullptr;
    std::size_t sweeps = 0U;
    for (const auto& root_result : result.roots)
        sweeps = std::max(sweeps, root_result.sweeps.size());
    out_ << "\nRun summary · CAS(" << config_.source_nelec << ',' << config_.source_norb << ')';
    if (!opts.max_bond_dims.empty())
        out_ << " · D " << *std::max_element(opts.max_bond_dims.begin(), opts.max_bond_dims.end());
    out_ << " · " << sweeps << (sweeps == 1U ? " sweep" : " sweeps") << " · ";
    if (opts.execution.backend == vibemaquis::Backend::CPU) {
        out_ << "CPU, " << opts.execution.cpu_threads
             << (opts.execution.cpu_threads == 1U ? " thread" : " threads");
    } else {
        const auto gpus = cuda != nullptr ? cuda->devices : opts.execution.gpu_devices.size();
        out_ << "CUDA";
        if (gpus != 0U)
            out_ << ", " << gpus << (gpus == 1U ? " GPU" : " GPUs");
    }
    out_ << '\n';

    // One phase per row: indented label, wall seconds and their share of the run, and the
    // FLOPs and rate of GEMM work. Rows under 0.05 s are left out, except the total.
    constexpr std::size_t label_width = 38U;
    const std::string heavy(85U, '='), light(85U, '-');
    const auto line = [&](std::size_t depth, std::string_view label, std::optional<double> wall,
                          bool share, std::string_view work, std::string_view rate_text) {
        auto text = "  " +
                    aligned(std::string(2U * depth, ' ') + std::string(label), label_width, true) +
                    aligned(wall ? fixed(*wall, 1) : std::string(), 8) + "  " +
                    aligned(wall && share && result.wall_seconds > 0.0
                                ? fixed(100.0 * *wall / result.wall_seconds, 1)
                                : std::string(),
                            7) +
                    "  " + aligned(work, 14) + "  " + aligned(rate_text, 10);
        text.erase(text.find_last_not_of(' ') + 1U);
        out_ << text << '\n';
    };
    const auto phase = [&](std::size_t depth, std::string_view label, double wall,
                           std::string_view work = {}, std::string_view rate_text = {}) {
        if (std::abs(wall) >= 0.05)
            line(depth, label, wall, true, work, rate_text);
    };
    // H·v: the modeled CPU rate; the batched route's action FLOPs go on the local solve.
    std::optional<std::pair<double, double>> apply; // seconds, FLOPs
    if (cuda == nullptr && run_rate_.available)
        apply.emplace(run_rate_.wall_seconds, static_cast<double>(run_rate_.flops));
    out_ << heavy << '\n';
    out_ << "  " << aligned("phase", label_width, true) << aligned("time (s)", 8) << "  "
         << aligned("% wall", 7) << "  " << aligned("work", 14) << "  " << aligned("rate", 10)
         << '\n';
    out_ << light << '\n';
    line(0U, "total", result.wall_seconds, true, {}, {});
    // Phases that never ran record exactly zero. Without MPI, the CLI still times the no-op
    // world setup and teardown.
    for (std::size_t i = 0; i < result.operation.seconds.size(); ++i) {
#ifndef VM_ENABLE_MPI
        const auto id = static_cast<vibemaquis::OperationPhase>(i);
        if (id == vibemaquis::OperationPhase::mpi_initialize ||
            id == vibemaquis::OperationPhase::mpi_finalize)
            continue;
#endif
        if (result.operation.seconds[i] > 0.0)
            line(0U, vibemaquis::operation_phase_names[i], result.operation.seconds[i], true, {},
                 {});
    }
    for (std::size_t i = 0; i < result.operation.detail_seconds.size(); ++i)
        phase(1U, vibemaquis::operation_detail_names[i], result.operation.detail_seconds[i]);
    if (timing != nullptr) {
        out_ << "\n  Nested solver detail (overlapping parents and device clocks)\n";
        const auto& setup = timing->setup;
        const auto& preparation = timing->preparation;
        const auto totals = vibemaquis::dmrg_detail::phase_totals(*timing);
        vibemaquis::dmrg_detail::SegmentSeconds segments{};
        for (const auto& update : timing->updates)
            for (std::size_t segment = 0U; segment < segments.size(); ++segment)
                segments[segment] += update.segment_seconds[segment];
        // A phase row with the batched route's FLOPs in it.
        const auto worked = [&](std::string_view label, double wall, double work) {
            if (work > 0.0)
                line(1U, label, wall, true, flops(work), flop_rate(work, wall));
            else
                phase(1U, label, wall);
        };
        phase(1U, "preparation", preparation.total_wall_seconds);
        phase(2U, "orbital order (Fiedler pre-run)", preparation.orbital_order_wall_seconds);
        phase(2U, "input", preparation.input_wall_seconds);
        phase(2U, "input transform/validate", preparation.input_transform_validate_wall_seconds);
        phase(2U, "lowering", preparation.lowering_wall_seconds);
        for (std::size_t s = 0; s < preparation.lowering_segment_seconds.size(); ++s)
            phase(3U, vibemaquis::dmrg_detail::segment_names[s],
                  preparation.lowering_segment_seconds[s]);
        phase(2U, "coefficient plan", preparation.coefficient_plan_wall_seconds);
        for (std::size_t s = 0; s < preparation.coefficient_plan_segment_seconds.size(); ++s)
            phase(3U, vibemaquis::dmrg_detail::segment_names[s],
                  preparation.coefficient_plan_segment_seconds[s]);
        phase(2U, "unattributed",
              std::max(0.0, preparation.total_wall_seconds - preparation.input_wall_seconds -
                                preparation.input_transform_validate_wall_seconds -
                                preparation.lowering_wall_seconds -
                                preparation.coefficient_plan_wall_seconds -
                                preparation.orbital_order_wall_seconds));
        phase(1U, "setup", setup.total_wall_seconds);
        phase(2U, "MPS", setup.mps_wall_seconds);
        phase(2U, "preflight prepare", setup.preflight_prepare_wall_seconds);
        phase(2U, "preflight wait", setup.preflight_wait_seconds);
        phase(2U, "device engine", setup.device_wall_seconds);
        phase(2U, "initial boundaries", setup.initial_boundary_wall_seconds);
        phase(2U, "unattributed",
              std::max(0.0, setup.total_wall_seconds - setup.mps_wall_seconds -
                                setup.device_wall_seconds - setup.initial_boundary_wall_seconds -
                                setup.preflight_prepare_wall_seconds -
                                setup.preflight_wait_seconds));
        // The construction by driver-thread segment (the preflight ran beside it).
        for (std::size_t segment = 0U; segment < setup.segment_seconds.size(); ++segment)
            if (setup.segment_seconds[segment] > 0.0)
                phase(3U, vibemaquis::dmrg_detail::segment_names[segment],
                      setup.segment_seconds[segment]);
        phase(1U, "sweep", totals.update);
        phase(2U, "descriptors", totals.descriptor);
        worked("local solve", totals.local_solve, cuda != nullptr ? cuda->action_flops : 0.0);
        if (apply)
            line(3U, "H·v", apply->first, true, flops(apply->second),
                 flop_rate(apply->second, apply->first));
        if (cuda != nullptr && cuda->apply_graph_seconds > 0.0) {
            // The applies' device time on the busiest GPU, by phase.
            line(3U, "H·v graphs, GPU", cuda->apply_graph_seconds, true, flops(cuda->action_flops),
                 flop_rate(cuda->action_flops, cuda->apply_graph_seconds));
            phase(3U, "H·v gather, GPU", cuda->apply_gather_seconds);
            phase(3U, "H·v reduce, GPU", cuda->apply_reduce_seconds);
        }
        worked("White", totals.white, 0.0);
        worked("boundary", totals.boundary, cuda != nullptr ? cuda->step_flops : 0.0);
        phase(2U, "SVD split", totals.split);
        phase(2U, "other", totals.merge + totals.diagonal + totals.gauge + totals.unattributed);
        phase(1U, "finalize", timing->sweep_finalize_wall_seconds);
        // The main thread's time in the updates and between them, by exclusive segment.
        const auto sweep_main = std::accumulate(segments.begin(), segments.end(), 0.0);
        if (sweep_main > 0.0) {
            out_ << '\n';
            line(0U, "main thread in the sweep", sweep_main, true, {}, {});
            std::vector<std::size_t> order(segments.size());
            std::iota(order.begin(), order.end(), 0U);
            std::ranges::stable_sort(order, std::greater{},
                                     [&](std::size_t segment) { return segments[segment]; });
            for (const auto segment : order)
                phase(1U, vibemaquis::dmrg_detail::segment_names[segment], segments[segment]);
        }
    } else if (apply) {
        line(0U, "H·v", apply->first, true, flops(apply->second),
             flop_rate(apply->second, apply->first));
    }
    out_ << heavy << '\n';
    out_ << "  H·v: " << total_applies << " applies";
    if (apply && total_applies != 0U)
        out_ << ", " << fixed(apply->first / static_cast<double>(total_applies), 3) << " s/apply";
    if (cuda != nullptr && cuda->steps != 0U)
        out_ << " · boundary steps: " << cuda->steps;
    out_ << '\n';

    std::vector<std::string> footer;
    if (cuda != nullptr && cuda->spilled_bytes != 0U)
        footer.push_back("stored to host " + decimal_bytes(cuda->spilled_bytes));
    if (cuda != nullptr && cuda->disk_spilled_bytes != 0U)
        footer.push_back("disk write / read " + decimal_bytes(cuda->disk_spilled_bytes, false) +
                         " / " + decimal_bytes(cuda->disk_read_bytes));
    footer.push_back("peak host " + (memory.peak_host_rss_bytes
                                         ? iec_memory(*memory.peak_host_rss_bytes)
                                         : std::string("unavailable")));
    out_ << ' ';
    for (std::size_t index = 0U; index < footer.size(); ++index)
        out_ << (index == 0U ? " " : " · ") << footer[index];
    out_ << '\n';
}

} // namespace vm::frontend

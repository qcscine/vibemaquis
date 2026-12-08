#include "frontend/configuration.hpp"
#include "base/text.hpp"
#include "io/fcidump.hpp"

#include "dmrg/api/application.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"
#include "execution/task_executor.hpp"
#include "frontend/frontend_schema.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace vm::frontend {
namespace {

[[noreturn]] void rethrow_with_source(const ConfigurationValues& values,
                                      const ConfigurationError& error) {
    const std::string message = error.what();
    const SourceLocation* best = nullptr;
    std::size_t best_length = 0U;
    for (const auto& [key, source] : values.source_locations) {
        if (message.starts_with(source.path + ":"))
            throw error;
        if (key.size() > best_length && message.find(key) != std::string::npos) {
            best = &source;
            best_length = key.size();
        }
    }
    if (best != nullptr)
        throw ConfigurationError(best->path + ":" + std::to_string(best->line) + ":" +
                                 std::to_string(best->column) + ": " + message);
    throw error;
}

void validate_path_input(std::string_view value, std::string_view field) {
    if (value.empty())
        throw ConfigurationError(std::string(field) + " path must not be empty");
    if (value.find('\0') != std::string_view::npos)
        throw ConfigurationError(std::string(field) + " path contains a null byte");
}

std::filesystem::path absolute_normal(const std::filesystem::path& path) {
    const auto path_text = path.string();
    validate_path_input(path_text, "filesystem");
    std::error_code error;
    auto result = std::filesystem::absolute(path, error);
    if (error)
        throw FrontendIoError("cannot resolve path " + path.string() + ": " + error.message());
    return result.lexically_normal();
}

std::filesystem::path relative_to(const std::filesystem::path& base, const std::string& value,
                                  std::string_view field) {
    validate_path_input(value, field);
    const std::filesystem::path path(value);
    return absolute_normal(path.is_absolute() ? path : base / path);
}

std::size_t as_size(std::int64_t value, std::string_view key, bool positive = true) {
    if (value < 0 || (positive && value == 0))
        throw ConfigurationError(std::string(key) +
                                 (positive ? " must be positive" : " must be non-negative") +
                                 ": got " + vm::base::text(value));
    if (static_cast<std::uint64_t>(value) >
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        throw ConfigurationError(std::string(key) + " is too large: got " + vm::base::text(value));
    return static_cast<std::size_t>(value);
}

Verbosity parse_verbosity(std::string_view value) {
    if (value == "quiet")
        return Verbosity::quiet;
    if (value == "sweep")
        return Verbosity::sweep;
    if (value == "site")
        return Verbosity::site;
    if (value == "timing")
        return Verbosity::timing;
    throw ConfigurationError("output.verbosity must be quiet, sweep, site, or timing: got \"" +
                             std::string(value) + "\"");
}

void validate_sector(int nelec, int spin_twice, int ms2, std::size_t norb) {
    const long long projection_twice = ms2 < 0 ? -static_cast<long long>(ms2) : ms2;
    if (spin_twice < projection_twice || ((spin_twice - projection_twice) & 1) != 0)
        throw ConfigurationError(
            "system.spin_twice is incompatible with FCIDUMP MS2: spin_twice = " +
            vm::base::text(spin_twice) + ", MS2 = " + vm::base::text(ms2));
    if (!vibemaquis::dmrg_detail::feasible_spin(nelec, spin_twice, norb))
        throw ConfigurationError(
            "resolved particle/spin sector is impossible: nelec = " + vm::base::text(nelec) +
            ", spin_twice = " + vm::base::text(spin_twice) + ", norb = " + vm::base::text(norb));
}

std::optional<std::filesystem::path> output_path(const std::filesystem::path& base,
                                                 const std::optional<std::string>& toml,
                                                 const std::optional<std::string>& cli,
                                                 std::string_view field) {
    const auto& selected = cli ? cli : toml;
    if (!selected)
        return std::nullopt;
    return relative_to(base, *selected, field);
}

bool filesystem_alias(const std::filesystem::path& left, const std::filesystem::path& right) {
    if (left == right)
        return true;

    std::error_code left_error, right_error;
    const auto left_status = std::filesystem::status(left, left_error);
    const auto right_status = std::filesystem::status(right, right_error);
    if (!left_error && !right_error && std::filesystem::exists(left_status) &&
        std::filesystem::exists(right_status)) {
        std::error_code equivalent_error;
        if (std::filesystem::equivalent(left, right, equivalent_error) && !equivalent_error)
            return true;
    }

    std::error_code left_canonical_error, right_canonical_error;
    const auto left_canonical = std::filesystem::weakly_canonical(left, left_canonical_error);
    const auto right_canonical = std::filesystem::weakly_canonical(right, right_canonical_error);
    return !left_canonical_error && !right_canonical_error && left_canonical == right_canonical;
}

void validate_output_paths(const ResolvedConfiguration& config) {
    std::vector<std::pair<std::string_view, std::filesystem::path>> paths{
        {"TOML input", config.toml_path}, {"FCIDUMP input", config.fcidump_path}};
    const auto add = [&](std::string_view name, const std::optional<std::filesystem::path>& value) {
        if (value)
            paths.emplace_back(name, *value);
    };
    add("restart", config.opts.chkp.restart);
    if (!config.opts.init_chkp.empty())
        paths.emplace_back("dmrg.init.chkp", config.opts.init_chkp);
    add("chkp", config.opts.chkp.output);
    add("measurements", config.measurements_output);
    add("result_yaml", config.result_yaml);
    add("progress_jsonl", config.progress_jsonl);
    for (std::size_t i = 0; i < paths.size(); ++i)
        for (std::size_t j = i + 1U; j < paths.size(); ++j)
            if (!((paths[i].first == "restart" || paths[i].first == "dmrg.init.chkp") &&
                  paths[j].first == "chkp") &&
                filesystem_alias(paths[i].second, paths[j].second))
                throw ConfigurationError(
                    std::string(paths[i].first) + " aliases " + std::string(paths[j].first) + ": " +
                    paths[i].second.string() + " and " + paths[j].second.string());
}

std::filesystem::file_status inspected_status(const std::filesystem::path& path,
                                              std::string_view label) {
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (error && error != std::errc::no_such_file_or_directory)
        throw FrontendIoError("cannot inspect " + std::string(label) + " " + path.string() + ": " +
                              error.message());
    return error ? std::filesystem::file_status{std::filesystem::file_type::not_found} : status;
}

void validate_filesystem_paths(const ResolvedConfiguration& config) {
    if (config.opts.chkp.restart || !config.opts.init_chkp.empty()) {
        const auto checkpoint = config.opts.chkp.restart.value_or(config.opts.init_chkp);
        const auto label = config.opts.chkp.restart ? "restart input" : "dmrg.init.chkp input";
        const auto status = inspected_status(checkpoint, label);
        if (status.type() == std::filesystem::file_type::not_found)
            throw FrontendIoError(std::string(label) + " does not exist: " + checkpoint.string());
        if (!std::filesystem::is_regular_file(status))
            throw FrontendIoError(std::string(label) +
                                  " is not a regular file: " + checkpoint.string());
        std::ifstream input(checkpoint, std::ios::binary);
        if (!input)
            throw FrontendIoError("cannot read " + std::string(label) + " " + checkpoint.string());
    }

    const auto output = [&](std::string_view label,
                            const std::optional<std::filesystem::path>& path, bool exclusive) {
        if (!path)
            return;
        std::error_code parent_error;
        const auto parent_status = std::filesystem::status(path->parent_path(), parent_error);
        if (parent_error)
            throw FrontendIoError("cannot inspect parent of " + std::string(label) + " " +
                                  path->string() + ": " + parent_error.message());
        if (!std::filesystem::is_directory(parent_status))
            throw FrontendIoError("parent of " + std::string(label) +
                                  " is not a directory: " + path->parent_path().string());
        const auto status = inspected_status(*path, label);
        if (exclusive && status.type() != std::filesystem::file_type::not_found)
            throw FrontendIoError(std::string(label) + " already exists: " + path->string());
        if (!exclusive && status.type() != std::filesystem::file_type::not_found &&
            !std::filesystem::is_regular_file(status))
            throw FrontendIoError(std::string(label) + " is not a regular file: " + path->string());
    };
    output("checkpoint output", config.opts.chkp.output, false);
    output("measurement output", config.measurements_output, false);
    output("result YAML output", config.result_yaml, false);
    output("progress JSONL output", config.progress_jsonl, true);
}

} // namespace

void apply_configuration_value(ConfigurationValues& values, std::string_view key,
                               ConfigurationOverride value, std::string_view source) {
    const auto label = std::string(source) + " " + std::string(key);
    // Says what the key expects, with a valid spelling, and what it got.
    const auto type_error = [&](std::string_view expected) {
        return ConfigurationError(
            label + " has the wrong value type: expected " + std::string(expected) + ", got " +
            std::string(std::array<const char*, 7>{"an integer", "a float", "a boolean", "a string",
                                                   "an integer array", "a float array",
                                                   "an array of [bra, ket] pairs"}[value.index()]));
    };
    const auto integer = [&]() -> std::int64_t {
        if (const auto* item = std::get_if<std::int64_t>(&value))
            return *item;
        throw type_error("an integer, e.g. 10");
    };
    const auto real = [&]() -> double {
        if (const auto* item = std::get_if<double>(&value)) {
            if (!std::isfinite(*item))
                throw ConfigurationError(label + " must be finite: got " + vm::base::text(*item));
            return *item;
        }
        throw type_error("a float written with a decimal point, e.g. 1.0e-8");
    };
    const auto boolean = [&]() -> bool {
        if (const auto* item = std::get_if<bool>(&value))
            return *item;
        throw type_error("true or false");
    };
    const auto string = [&]() -> std::string {
        if (const auto* item = std::get_if<std::string>(&value))
            return *item;
        throw type_error("a quoted string");
    };
    const auto pairs = [&]() -> IntegerPairs {
        if (const auto* item = std::get_if<IntegerPairs>(&value))
            return *item;
        throw type_error("an array of [bra, ket] pairs, e.g. [[0, 1]]");
    };
    const auto integers = [&]() -> std::vector<std::int64_t> {
        if (const auto* item = std::get_if<std::vector<std::int64_t>>(&value))
            return *item;
        throw type_error("an integer array, e.g. [128, 256]");
    };
    const auto reals = [&]() -> std::vector<double> {
        if (const auto* item = std::get_if<std::vector<double>>(&value)) {
            if (std::any_of(item->begin(), item->end(),
                            [](double value) { return !std::isfinite(value); }))
                throw ConfigurationError(label + " must contain only finite values");
            return *item;
        }
        if (const auto* item = std::get_if<std::vector<std::int64_t>>(&value))
            return std::vector<double>(item->begin(), item->end());
        throw type_error("a numeric array, e.g. [1.0e-3, 1.0e-4]");
    };
    const auto* descriptor = schema::find_descriptor(key);
    if (descriptor == nullptr)
        throw ConfigurationError("unknown configuration " + label);

    using schema::FieldId;
    switch (descriptor->id) {
    case FieldId::input:
    case FieldId::system:
    case FieldId::dmrg:
    case FieldId::measure:
    case FieldId::output:
    case FieldId::dmrg_bond_dims:
    case FieldId::dmrg_sweeps:
    case FieldId::dmrg_davidson:
    case FieldId::dmrg_init:
    case FieldId::dmrg_init_warmup:
    case FieldId::dmrg_roots:
    case FieldId::dmrg_execution:
    case FieldId::dmrg_extrapolation:
        throw ConfigurationError(label + " is a table and cannot be assigned as a scalar");
    case FieldId::input_fcidump:
        values.fcidump = string();
        break;
    case FieldId::input_restart:
        values.restart = string();
        break;
    case FieldId::system_spin_twice:
        values.spin_twice = integer();
        break;
    case FieldId::system_irrep:
        values.irrep = integer();
        break;
    case FieldId::system_orbital_order:
        if (const auto* item = std::get_if<std::string>(&value)) {
            if (*item != "fiedler")
                throw ConfigurationError(
                    "system.orbital_order must be a 0-based permutation or \"fiedler\": got \"" +
                    *item + "\"");
            values.orbital_order.reset();
            values.fiedler_order = true;
        } else {
            values.orbital_order = integers();
            values.fiedler_order = false;
        }
        break;
    case FieldId::system_fiedler_bond_dim:
        values.fiedler_bond_dim = integer();
        break;
    case FieldId::dmrg_init_method:
        values.init_method = string();
        break;
    case FieldId::dmrg_init_chkp:
        values.init_chkp = string();
        break;
    case FieldId::dmrg_init_chkp_root:
        values.init_chkp_root = integer();
        break;
    case FieldId::dmrg_init_ci_deas_excitation_level:
        values.init_ci_deas_excitation_level = integer();
        break;
    case FieldId::dmrg_init_occ:
        values.init_occ = reals();
        break;
    case FieldId::dmrg_max_bond_dims:
        values.max_bond_dims = integers();
        break;
    case FieldId::dmrg_min_bond_dims:
        values.min_bond_dims = integers();
        break;
    case FieldId::dmrg_init_warmup_roots:
        values.warmup_roots = integer();
        break;
    case FieldId::dmrg_init_warmup_sweeps:
        values.warmup_sweeps = integer();
        break;
    case FieldId::dmrg_init_warmup_bond_dim:
        values.warmup_bond_dim = integer();
        break;
    case FieldId::dmrg_max_sweeps:
        values.max_sweeps = integer();
        break;
    case FieldId::dmrg_energy_tol:
        values.energy_tol = real();
        break;
    case FieldId::dmrg_discarded_weight_cutoff:
        values.discarded_weight_cutoff = real();
        break;
    case FieldId::dmrg_davidson_max_iterations:
        values.davidson_max_iterations = integer();
        break;
    case FieldId::dmrg_davidson_tol:
        values.davidson_tol = real();
        break;
    case FieldId::dmrg_noise:
        values.noise = reals();
        break;
    case FieldId::dmrg_stability_check:
        values.stability_check = boolean();
        break;
    case FieldId::dmrg_cpu_threads:
        values.cpu_threads = integer();
        break;
    case FieldId::dmrg_backend:
        values.backend = string();
        break;
    case FieldId::dmrg_gpu_devices:
        values.gpu_devices = integers();
        break;
    case FieldId::dmrg_max_memory:
        if (const auto* item = std::get_if<std::string>(&value)) {
            values.max_memory = memory_megabytes(*item);
            if (!values.max_memory)
                throw ConfigurationError(label + " must be MB or a size such as \"32GB\": got \"" +
                                         *item + "\"");
        } else {
            values.max_memory = integer();
        }
        break;
    case FieldId::dmrg_nroots:
        values.nroots = integer();
        break;
    case FieldId::dmrg_excited_method:
        values.excited_method = string();
        break;
    case FieldId::dmrg_extrapolate:
        if (const auto* item = std::get_if<std::string>(&value)) {
            if (*item != "auto")
                throw ConfigurationError(
                    "dmrg.extrapolation.bond_dims must be \"auto\" or bond dims: got string \"" +
                    *item + "\"");
            values.extrapolate_bond_dims.reset();
            values.extrapolate_auto = true;
        } else {
            values.extrapolate_bond_dims = integers();
            values.extrapolate_auto = false;
        }
        break;
    case FieldId::dmrg_weights:
        values.weights = reals();
        break;
    case FieldId::measure_rdm1:
        values.measure_rdm1 = boolean();
        break;
    case FieldId::measure_rdm2:
        values.measure_rdm2 = boolean();
        break;
    case FieldId::measure_rdm12:
        values.measure_rdm12 = boolean();
        break;
    case FieldId::measure_rdm3:
        values.measure_rdm3 = boolean();
        break;
    case FieldId::measure_rdm3_fock:
        values.measure_rdm3_fock = boolean();
        break;
    case FieldId::measure_orb_q_info:
        values.measure_orb_q_info = boolean();
        break;
    case FieldId::measure_roots:
        values.measure_roots = integers();
        break;
    case FieldId::measure_fock_diagonal:
        values.fock_diagonal = reals();
        break;
    case FieldId::measure_trdm12:
        values.measure_trdm12 = pairs();
        break;
    case FieldId::measure_trdm3:
        values.measure_trdm3 = pairs();
        break;
    case FieldId::measure_trdm3_fock:
        values.measure_trdm3_fock = pairs();
        break;
    case FieldId::measure_bond_dim:
        values.measure_bond_dim = integer();
        break;
    case FieldId::output_verbosity:
        values.verbosity = string();
        break;
    case FieldId::dmrg_scratch_dir:
        values.scratch_dir = string();
        break;
    case FieldId::output_chkp:
        values.chkp = string();
        break;
    case FieldId::output_measurements:
        values.measurements = string();
        break;
    case FieldId::output_result_yaml:
        values.result_yaml = string();
        break;
    case FieldId::output_progress_jsonl:
        values.progress_jsonl = string();
        break;
    case FieldId::count:
        throw ConfigurationError("generated configuration field id is out of range: " + label);
    }
    if (const auto source = values.source_locations.find(key);
        source != values.source_locations.end())
        values.source_locations.erase(source);
}

std::optional<std::int64_t> memory_megabytes(std::string_view text) noexcept {
    std::int64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || value < 0 || end == text.data() || *text.data() == '-')
        return std::nullopt;
    auto unit = text.substr(std::size_t(end - text.data()));
    if (unit.empty())
        return value; // PySCF's MB
    if (unit.back() == 'B' || unit.back() == 'b')
        unit.remove_suffix(1U);
    if (unit.size() != 1U)
        return std::nullopt;
    // Slurm's units are powers of 1024 bytes; MB are 10^6 bytes, rounded down.
    constexpr std::string_view units = "KMGT";
    const auto power = units.find(static_cast<char>(std::toupper(unit.front())));
    if (power == std::string_view::npos)
        return std::nullopt;
    const auto megabytes =
        std::floor(static_cast<long double>(value) * std::pow(1024.0L, power + 1U) / 1.0e6L);
    if (megabytes > static_cast<long double>(std::numeric_limits<std::int64_t>::max()))
        return std::nullopt;
    return static_cast<std::int64_t>(megabytes);
}

std::string_view to_string(Verbosity value) noexcept {
    switch (value) {
    case Verbosity::quiet:
        return "quiet";
    case Verbosity::sweep:
        return "sweep";
    case Verbosity::site:
        return "site";
    case Verbosity::timing:
        return "timing";
    }
    return "unknown";
}

std::string_view toml_name(vibemaquis::MultiRootMethod value) noexcept {
    switch (value) {
    case vibemaquis::MultiRootMethod::sequential:
        return "sequential";
    case vibemaquis::MultiRootMethod::state_avg:
        return "state_avg";
    }
    return "unknown";
}

namespace {
ResolvedConfiguration resolve_configuration_impl(const std::filesystem::path& toml_path,
                                                 const ConfigurationValues& values,
                                                 const OutputOverrides& overrides) {
    try {
        using schema::FieldId;
        const auto resolved_toml_path = absolute_normal(toml_path);
        const auto base = resolved_toml_path.parent_path();
        const auto resolved_fcidump_path = relative_to(base, values.fcidump, "input.fcidump");
        vibemaquis::dmrg_detail::ParsedInput parsed;
        try {
            parsed = vibemaquis::dmrg_detail::parse_fcidump_file(resolved_fcidump_path);
        } catch (const vibemaquis::dmrg_detail::FcidumpIoError& error) {
            throw FrontendIoError(error.what());
        } catch (const std::exception& error) {
            throw ConfigurationError("invalid FCIDUMP: " + std::string(error.what()));
        }
        const auto& source = parsed.integrals;
        const long long projection_twice =
            source.ms2 < 0 ? -static_cast<long long>(source.ms2) : source.ms2;
        if (projection_twice > std::numeric_limits<int>::max())
            throw ConfigurationError("FCIDUMP MS2 is out of range: " + vm::base::text(source.ms2));
        int target_spin_twice = static_cast<int>(projection_twice);
        if (values.spin_twice) {
            const auto configured_spin = *values.spin_twice;
            if (configured_spin > std::numeric_limits<int>::max() || configured_spin < 0)
                throw ConfigurationError("system.spin_twice is out of range: got " +
                                         vm::base::text(configured_spin));
            target_spin_twice = static_cast<int>(configured_spin);
        }
        const auto irrep =
            values.irrep.value_or(schema::static_default<std::int64_t>(FieldId::system_irrep));
        if (irrep < 1 || irrep > 8)
            throw ConfigurationError("system.irrep must be in [1,8]: got " + vm::base::text(irrep));
        const vibemaquis::Su2Sector sector{target_spin_twice, static_cast<int>(irrep)};
        validate_sector(source.nelec, target_spin_twice, source.ms2, source.norb);
        ResolvedConfiguration out{
            vibemaquis::DMRGOpts{vibemaquis::FcidumpPath{resolved_fcidump_path}, sector}};
        out.spin_explicit = values.spin_twice.has_value();
        out.toml_path = resolved_toml_path;
        out.fcidump_path = resolved_fcidump_path;
        out.source_norb = source.norb;
        out.source_nelec = source.nelec;
        out.source_ms2 = source.ms2;
        out.source_orbsym = source.orbsym;

        auto& request = out.opts;

        if (values.orbital_order) {
            if (values.orbital_order->size() != source.norb)
                throw ConfigurationError(
                    "system.orbital_order length must equal FCIDUMP NORB: length " +
                    vm::base::text(values.orbital_order->size()) +
                    ", NORB = " + vm::base::text(source.norb));
            std::vector<bool> seen(source.norb, false);
            for (const auto orbital : *values.orbital_order) {
                if (orbital < 0 || static_cast<std::uint64_t>(orbital) >= source.norb ||
                    seen[static_cast<std::size_t>(orbital)])
                    throw ConfigurationError(
                        "system.orbital_order must be a 0-based permutation: entry " +
                        vm::base::text(orbital) +
                        " is out of range or repeated for NORB = " + vm::base::text(source.norb));
                seen[static_cast<std::size_t>(orbital)] = true;
                request.orbital_order.push_back(static_cast<std::size_t>(orbital));
            }
            out.orbital_order_source = "explicit";
        }
        const auto init_method = values.init_method.value_or(
            std::string(schema::static_default<std::string_view>(FieldId::dmrg_init_method)));
        if (init_method == "random")
            request.init_method = vibemaquis::InitMethod::random;
        else if (init_method == "occ")
            request.init_method = vibemaquis::InitMethod::occ;
        else if (init_method == "ci_deas")
            request.init_method = vibemaquis::InitMethod::ci_deas;
        else if (init_method == "chkp")
            request.init_method = vibemaquis::InitMethod::chkp;
        else
            throw ConfigurationError(
                "dmrg.init.method must be random, occ, ci_deas or chkp: got \"" + init_method +
                "\"");
        if ((values.init_chkp || values.init_chkp_root) && init_method != "chkp")
            throw ConfigurationError(
                "dmrg.init.chkp and dmrg.init.chkp_root require dmrg.init.method = chkp: "
                "method is \"" +
                init_method + "\"");
        if (auto path = output_path(base, values.init_chkp, std::nullopt, "dmrg.init.chkp"))
            request.init_chkp = path->string();
        if (values.init_chkp_root)
            request.init_chkp_root = as_size(*values.init_chkp_root, "dmrg.init.chkp_root", false);
        if (values.init_ci_deas_excitation_level &&
            request.init_method != vibemaquis::InitMethod::ci_deas)
            throw ConfigurationError(
                "dmrg.init.ci_deas_excitation_level requires dmrg.init.method = ci_deas: "
                "method is \"" +
                init_method + "\"");
        const auto ci_level = values.init_ci_deas_excitation_level.value_or(
            schema::static_default<std::int64_t>(FieldId::dmrg_init_ci_deas_excitation_level));
        if (ci_level < 0 || ci_level > std::numeric_limits<int>::max())
            throw ConfigurationError(
                "dmrg.init.ci_deas_excitation_level must be a nonnegative int: got " +
                vm::base::text(ci_level));
        request.init_ci_deas_excitation_level = static_cast<int>(ci_level);
        if (values.fiedler_order ||
            (request.init_method == vibemaquis::InitMethod::ci_deas && values.fiedler_bond_dim)) {
            const auto bond_dim = values.fiedler_bond_dim.value_or(
                schema::static_default<std::int64_t>(FieldId::system_fiedler_bond_dim));
            if (bond_dim < 1)
                throw ConfigurationError("system.fiedler_bond_dim must be positive: got " +
                                         vm::base::text(bond_dim));
            request.fiedler_bond_dim = static_cast<std::size_t>(bond_dim);
            request.fiedler_order = values.fiedler_order;
            if (!values.fiedler_order && request.orbital_order.empty()) {
                request.orbital_order.resize(source.norb);
                std::iota(request.orbital_order.begin(), request.orbital_order.end(), 0U);
            }
            if (values.fiedler_order)
                out.orbital_order_source = "fiedler";
        } else if (values.fiedler_bond_dim) {
            throw ConfigurationError(
                "system.fiedler_bond_dim requires Fiedler ordering or CI-DEAS");
        }

        const bool nontrivial = std::any_of(source.orbsym.begin(), source.orbsym.end(),
                                            [](int value) { return value != 1; });
        if (!nontrivial && irrep != 1)
            throw ConfigurationError(
                "system.irrep must be 1 without a nontrivial FCIDUMP ORBSYM: got " +
                vm::base::text(irrep));

        const auto schedule = [&](const std::optional<std::vector<std::int64_t>>& given,
                                  FieldId field, const char* label) {
            std::vector<std::size_t> out_schedule;
            if (given)
                for (const auto value : *given)
                    out_schedule.push_back(as_size(value, label));
            else
                for (const auto value :
                     schema::static_default<std::span<const std::int64_t>>(field))
                    out_schedule.push_back(as_size(value, label));
            return out_schedule;
        };
        if (values.init_occ && request.init_method != vibemaquis::InitMethod::occ)
            throw ConfigurationError("dmrg.init.occ requires dmrg.init.method = occ: method is \"" +
                                     init_method + "\"");
        request.init_occ = values.init_occ.value_or(std::vector<double>{});
        request.chkp.restart = output_path(base, values.restart, std::nullopt, "input.restart");
        request.max_bond_dims =
            schedule(values.max_bond_dims, FieldId::dmrg_max_bond_dims, "dmrg.bond_dims.max");
        request.min_bond_dims =
            schedule(values.min_bond_dims, FieldId::dmrg_min_bond_dims, "dmrg.bond_dims.min");
        request.warmup_roots =
            as_size(values.warmup_roots.value_or(
                        schema::static_default<std::int64_t>(FieldId::dmrg_init_warmup_roots)),
                    "dmrg.init.warmup.roots");
        request.warmup_sweeps =
            as_size(values.warmup_sweeps.value_or(
                        schema::static_default<std::int64_t>(FieldId::dmrg_init_warmup_sweeps)),
                    "dmrg.init.warmup.sweeps");
        if (values.warmup_bond_dim)
            request.warmup_bond_dim = as_size(*values.warmup_bond_dim, "dmrg.init.warmup.bond_dim");
        else if (!request.max_bond_dims.empty())
            request.warmup_bond_dim = request.max_bond_dims.front();
        request.max_sweeps =
            as_size(values.max_sweeps.value_or(
                        schema::static_default<std::int64_t>(FieldId::dmrg_max_sweeps)),
                    "dmrg.sweeps.max");
        request.energy_tol =
            values.energy_tol.value_or(schema::static_default<double>(FieldId::dmrg_energy_tol));
        request.discarded_weight_cutoff = values.discarded_weight_cutoff.value_or(
            schema::static_default<double>(FieldId::dmrg_discarded_weight_cutoff));
        request.davidson_max_iterations =
            as_size(values.davidson_max_iterations.value_or(schema::static_default<std::int64_t>(
                        FieldId::dmrg_davidson_max_iterations)),
                    "dmrg.davidson.max_iterations");
        if (request.davidson_max_iterations >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw ConfigurationError("dmrg.davidson.max_iterations exceeds the int range: got " +
                                     vm::base::text(request.davidson_max_iterations));
        request.davidson_tol = values.davidson_tol.value_or(
            schema::static_default<double>(FieldId::dmrg_davidson_tol));
        const auto default_noise =
            schema::static_default<std::span<const double>>(FieldId::dmrg_noise);
        request.noise =
            values.noise.value_or(std::vector<double>{default_noise.begin(), default_noise.end()});
        request.stability_check = values.stability_check.value_or(
            schema::static_default<bool>(FieldId::dmrg_stability_check));
        request.execution.cpu_threads = vm::execution::resolve_cpu_threads(
            as_size(values.cpu_threads.value_or(
                        schema::static_default<std::int64_t>(FieldId::dmrg_cpu_threads)),
                    "dmrg.execution.cpu_threads", false));
        const auto backend = values.backend.value_or(
            std::string(schema::static_default<std::string_view>(FieldId::dmrg_backend)));
        if (backend == "cpu")
            request.execution.backend = vibemaquis::Backend::CPU;
        else if (backend == "cuda")
            request.execution.backend = vibemaquis::Backend::CUDA;
        else
            throw ConfigurationError("dmrg.execution.backend must be cpu or cuda: got \"" +
                                     backend + "\"");
        request.execution.gpu_devices.clear();
        for (const auto value : values.gpu_devices.value_or(std::vector<std::int64_t>{})) {
            const auto device = as_size(value, "dmrg.execution.gpu_devices", false);
            if (std::find(request.execution.gpu_devices.begin(),
                          request.execution.gpu_devices.end(),
                          device) != request.execution.gpu_devices.end())
                throw ConfigurationError(
                    "dmrg.execution.gpu_devices must not repeat a device: device " +
                    vm::base::text(device) + " is listed twice");
            request.execution.gpu_devices.push_back(device);
        }
        request.execution.max_memory =
            as_size(values.max_memory.value_or(
                        schema::static_default<std::int64_t>(FieldId::dmrg_max_memory)),
                    "dmrg.execution.max_memory", false);
        if (values.scratch_dir)
            request.execution.scratch_dir =
                relative_to(base, *values.scratch_dir, "dmrg.execution.scratch_dir").string();

        request.nroots = as_size(
            values.nroots.value_or(schema::static_default<std::int64_t>(FieldId::dmrg_nroots)),
            "dmrg.roots.count");
        if (request.warmup_roots >= 2U && request.nroots > 1U)
            throw ConfigurationError(
                "dmrg.init.warmup.roots >= 2 requires dmrg.roots.count = 1: warmup roots = " +
                vm::base::text(request.warmup_roots) +
                ", roots count = " + vm::base::text(request.nroots));
        const auto method = values.excited_method.value_or(
            std::string(schema::static_default<std::string_view>(FieldId::dmrg_excited_method)));
        if (method == "sequential")
            request.excited_method = vibemaquis::MultiRootMethod::sequential;
        else if (method == "state_avg")
            request.excited_method = vibemaquis::MultiRootMethod::state_avg;
        else
            throw ConfigurationError("dmrg.roots.method must be sequential or state_avg: got \"" +
                                     method + "\"");
        const auto default_weights =
            schema::static_default<std::span<const double>>(FieldId::dmrg_weights);
        request.weights = values.weights.value_or(
            std::vector<double>{default_weights.begin(), default_weights.end()});
        if (request.nroots == 1U) {
            if (!request.weights.empty())
                throw ConfigurationError(
                    "dmrg.roots.weights is invalid when dmrg.roots.count is one: " +
                    vm::base::text(request.weights.size()) + " weights given");
            request.excited_method = vibemaquis::MultiRootMethod::sequential;
        } else if (request.excited_method == vibemaquis::MultiRootMethod::sequential) {
            if (!request.weights.empty())
                throw ConfigurationError("dmrg.roots.weights is valid only for state_avg: " +
                                         vm::base::text(request.weights.size()) +
                                         " weights given with method \"" + method + "\"");
        } else if (!request.weights.empty()) {
            if (request.weights.size() != request.nroots)
                throw ConfigurationError(
                    "dmrg.roots.weights length must equal dmrg.roots.count: length " +
                    vm::base::text(request.weights.size()) +
                    ", roots count = " + vm::base::text(request.nroots));
            for (double weight : request.weights)
                if (!std::isfinite(weight) || !(weight > 0.0))
                    throw ConfigurationError(
                        "dmrg.roots.weights must be finite and positive: got " +
                        vm::base::text(weight));
        }
        request.extrapolate.automatic = values.extrapolate_auto;
        if (values.extrapolate_bond_dims && values.extrapolate_bond_dims->empty())
            throw ConfigurationError(
                "dmrg.extrapolation.bond_dims must be \"auto\" or bond dims: got an empty list");
        if (values.extrapolate_bond_dims)
            for (const auto bond_dim : *values.extrapolate_bond_dims)
                request.extrapolate.bond_dims.push_back(
                    as_size(bond_dim, "dmrg.extrapolation.bond_dims"));
        if (request.extrapolate.enabled() && request.nroots > 1U)
            throw ConfigurationError(
                "dmrg.extrapolation.bond_dims is valid only for one root: dmrg.roots.count = " +
                vm::base::text(request.nroots));
        try {
            vibemaquis::detail::DMRGFrontendAccess::validate_common_controls(request);
            if (request.init_method == vibemaquis::InitMethod::occ) {
                vibemaquis::dmrg_detail::validate_init_occ(request.init_occ, source.norb,
                                                           source.nelec);
                std::vector<vibemaquis::ReducedIndex> physical;
                for (std::size_t i = 0; i < source.norb; ++i) {
                    const auto orbital_irrep = source.orbsym.empty() ? 1 : source.orbsym[i];
                    physical.push_back(vibemaquis::LocalAlgebra{
                        vibemaquis::PG{static_cast<unsigned>(orbital_irrep - 1)}}
                                           .physical_index());
                }
                (void)vibemaquis::make_charge_legal_bonds(
                    physical,
                    {*sector.spin_twice, source.nelec,
                     vibemaquis::PG{static_cast<unsigned>(sector.irrep - 1)}},
                    1U, request.init_occ);
            }
        } catch (const std::exception& error) {
            std::string message = error.what();
            for (const auto& [member, field] : std::array{
                     std::pair{std::string_view{"max_bond_dims"}, FieldId::dmrg_max_bond_dims},
                     std::pair{std::string_view{"min_bond_dims"}, FieldId::dmrg_min_bond_dims},
                     std::pair{std::string_view{"discarded_weight_cutoff"},
                               FieldId::dmrg_discarded_weight_cutoff},
                     std::pair{std::string_view{"max_sweeps"}, FieldId::dmrg_max_sweeps},
                     std::pair{std::string_view{"energy_tol"}, FieldId::dmrg_energy_tol},
                     std::pair{std::string_view{"noise"}, FieldId::dmrg_noise},
                     std::pair{std::string_view{"stability_check"}, FieldId::dmrg_stability_check},
                     std::pair{std::string_view{"davidson_max_iterations"},
                               FieldId::dmrg_davidson_max_iterations},
                     std::pair{std::string_view{"davidson_tol"}, FieldId::dmrg_davidson_tol},
                     std::pair{std::string_view{"warmup_roots"}, FieldId::dmrg_init_warmup_roots},
                     std::pair{std::string_view{"warmup_sweeps"}, FieldId::dmrg_init_warmup_sweeps},
                     std::pair{std::string_view{"warmup_bond_dim"},
                               FieldId::dmrg_init_warmup_bond_dim},
                     std::pair{std::string_view{"nroots"}, FieldId::dmrg_nroots},
                     std::pair{std::string_view{"excited_method"}, FieldId::dmrg_excited_method},
                     std::pair{std::string_view{"weights"}, FieldId::dmrg_weights},
                     std::pair{std::string_view{"backend"}, FieldId::dmrg_backend},
                     std::pair{std::string_view{"cpu_threads"}, FieldId::dmrg_cpu_threads},
                     std::pair{std::string_view{"gpu_devices"}, FieldId::dmrg_gpu_devices},
                     std::pair{std::string_view{"max_memory"}, FieldId::dmrg_max_memory},
                     std::pair{std::string_view{"scratch_dir"}, FieldId::dmrg_scratch_dir},
                     std::pair{std::string_view{"extrapolate"}, FieldId::dmrg_extrapolate}}) {
                const auto label = "dmrg." + std::string(member);
                const auto key = schema::descriptor(field).key;
                std::size_t offset = 0U;
                while ((offset = message.find(label, offset)) != std::string::npos) {
                    message.replace(offset, label.size(), key);
                    offset += key.size();
                }
            }
            throw ConfigurationError(message);
        }

        if (values.verbosity)
            (void)parse_verbosity(*values.verbosity); // checked even when a flag overrides it
        const auto selected_verbosity =
            overrides.verbosity ? overrides.verbosity : values.verbosity;
        out.verbosity = parse_verbosity(selected_verbosity.value_or(
            std::string(schema::static_default<std::string_view>(FieldId::output_verbosity))));
        request.chkp.output = output_path(base, values.chkp, std::nullopt, "output.chkp");
        out.measurements_output =
            output_path(base, values.measurements, std::nullopt, "output.measure");
        out.measure_rdm1 =
            values.measure_rdm1.value_or(schema::static_default<bool>(FieldId::measure_rdm1));
        out.measure_rdm2 =
            values.measure_rdm2.value_or(schema::static_default<bool>(FieldId::measure_rdm2));
        out.measure_rdm12 =
            values.measure_rdm12.value_or(schema::static_default<bool>(FieldId::measure_rdm12));
        out.measure_rdm3 =
            values.measure_rdm3.value_or(schema::static_default<bool>(FieldId::measure_rdm3));
        out.measure_rdm3_fock = values.measure_rdm3_fock.value_or(
            schema::static_default<bool>(FieldId::measure_rdm3_fock));
        out.measure_orb_q_info = values.measure_orb_q_info.value_or(
            schema::static_default<bool>(FieldId::measure_orb_q_info));
        if (!out.measurements_output &&
            (values.measure_rdm1 || values.measure_rdm2 || values.measure_rdm12 ||
             values.measure_rdm3 || values.measure_rdm3_fock || values.measure_orb_q_info ||
             values.measure_roots || values.fock_diagonal || values.measure_trdm12 ||
             values.measure_trdm3 || values.measure_trdm3_fock || values.measure_bond_dim))
            throw ConfigurationError("measurement options require output.measure");
        const bool fock = out.measure_rdm3_fock || values.measure_trdm3_fock.has_value();
        if (fock) {
            if (!values.fock_diagonal || values.fock_diagonal->size() != source.norb)
                throw ConfigurationError(
                    "Fock selectors require measure.fock_diagonal with one "
                    "finite value per orbital: " +
                    std::string(values.fock_diagonal ? vm::base::text(values.fock_diagonal->size())
                                                     : "no") +
                    " values given, NORB = " + vm::base::text(source.norb));
            if (!std::ranges::all_of(*values.fock_diagonal,
                                     [](double x) { return std::isfinite(x); }))
                throw ConfigurationError("measure.fock_diagonal values must be finite");
            out.fock_diagonal = *values.fock_diagonal;
        } else if (values.fock_diagonal) {
            throw ConfigurationError(
                "measure.fock_diagonal requires measure.rdm3_fock or measure.trdm3_fock");
        }
        if (out.measurements_output) {
            if (values.measure_roots) {
                for (const auto root : *values.measure_roots) {
                    if (root < 0 || static_cast<std::uint64_t>(root) >= request.nroots)
                        throw ConfigurationError(
                            "measure.roots must be 0-based roots below dmrg.roots.count: got " +
                            vm::base::text(root) +
                            ", roots count = " + vm::base::text(request.nroots));
                    const auto index = static_cast<std::size_t>(root);
                    if (std::ranges::find(out.measure_roots, index) != out.measure_roots.end())
                        throw ConfigurationError("measure.roots must not repeat a root: root " +
                                                 vm::base::text(index));
                    out.measure_roots.push_back(index);
                }
                if (out.measure_roots.empty())
                    throw ConfigurationError("measure.roots must not be empty");
            } else {
                for (std::size_t root = 0; root < request.nroots; ++root)
                    out.measure_roots.push_back(root);
            }
        }
        const auto resolve_pairs = [&](const auto& supplied, auto& selected,
                                       std::string_view name) {
            if (!supplied)
                return;
            const std::string key(name);
            if (supplied->empty())
                throw ConfigurationError(key + " must not be empty");
            for (const auto& [bra, ket] : *supplied) {
                for (const auto root : {bra, ket}) {
                    if (root < 0)
                        throw ConfigurationError(key + " must hold 0-based roots: got " +
                                                 vm::base::text(root));
                    if (static_cast<std::uint64_t>(root) >= request.nroots)
                        throw ConfigurationError(
                            key + " root " + std::to_string(root) +
                            " is not below dmrg.roots.count = " + std::to_string(request.nroots));
                }
                if (bra == ket)
                    throw ConfigurationError(key + " pairs need two distinct roots: got [" +
                                             vm::base::text(bra) + ", " + vm::base::text(ket) +
                                             "]");
                const std::pair pair{static_cast<std::size_t>(bra), static_cast<std::size_t>(ket)};
                const std::pair reversed{pair.second, pair.first};
                if (std::ranges::find(selected, pair) != selected.end() ||
                    std::ranges::find(selected, reversed) != selected.end())
                    throw ConfigurationError(key + " must not repeat a pair: [" +
                                             vm::base::text(bra) + ", " + vm::base::text(ket) +
                                             "]");
                selected.push_back(pair);
            }
        };
        resolve_pairs(values.measure_trdm12, out.measure_trdm12, "measure.trdm12");
        resolve_pairs(values.measure_trdm3, out.measure_trdm3, "measure.trdm3");
        resolve_pairs(values.measure_trdm3_fock, out.measure_trdm3_fock, "measure.trdm3_fock");
        const bool high_rank = out.measure_rdm3 || out.measure_rdm3_fock ||
                               !out.measure_trdm3.empty() || !out.measure_trdm3_fock.empty();
        if (out.measurements_output && !out.measure_rdm1 && !out.measure_rdm2 &&
            !out.measure_rdm12 && !out.measure_orb_q_info && !high_rank &&
            out.measure_trdm12.empty())
            throw ConfigurationError("output.measure requires at least one enabled measurement");
        if (values.measure_bond_dim) {
            if (!high_rank)
                throw ConfigurationError("measure.bond_dim requires a high-rank selector");
            if (*values.measure_bond_dim < 1 ||
                static_cast<std::uint64_t>(*values.measure_bond_dim) >=
                    request.max_bond_dims.back())
                throw ConfigurationError("measure.bond_dim must be positive and below the final "
                                         "dmrg.bond_dims.max entry: got " +
                                         vm::base::text(*values.measure_bond_dim) +
                                         ", final entry " +
                                         vm::base::text(request.max_bond_dims.back()));
            out.measure_bond_dim = static_cast<std::size_t>(*values.measure_bond_dim);
        }
        out.result_yaml =
            output_path(base, values.result_yaml, overrides.result_yaml, "output.result_yaml");
        out.progress_jsonl = output_path(base, values.progress_jsonl, overrides.progress_jsonl,
                                         "output.progress_jsonl");
        validate_output_paths(out);
        validate_filesystem_paths(out);
        vibemaquis::detail::DMRGFrontendAccess::attach_fcidump_input(out.opts, std::move(parsed));
        return out;
    } catch (const ConfigurationError& error) {
        rethrow_with_source(values, error);
    }
}
} // namespace

ResolvedConfiguration resolve_configuration(const std::filesystem::path& toml_path,
                                            const ConfigurationValues& values,
                                            const OutputOverrides& overrides) {
    return resolve_configuration_impl(toml_path, values, overrides);
}

} // namespace vm::frontend

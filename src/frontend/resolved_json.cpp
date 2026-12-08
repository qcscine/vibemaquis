#include "frontend/resolved_json.hpp"

#include "base/json.hpp"
#include "frontend/configuration.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <ios>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace vm::frontend {
namespace {

void path_or_null(std::ostringstream& out, const std::optional<std::filesystem::path>& path) {
    if (path)
        out << json_quote(path->string());
    else
        out << "null";
}

void paths(std::ostringstream& out, const ResolvedConfiguration& config) {
    out << "\"paths\":{\"toml\":" << json_quote(config.toml_path.string())
        << ",\"fcidump\":" << json_quote(config.fcidump_path.string()) << ",\"restart\":";
    path_or_null(out, config.opts.chkp.restart);
    out << '}';
}

void source_header(std::ostringstream& out, const ResolvedConfiguration& config) {
    out << ",\"source_header\":{\"norb\":" << config.source_norb
        << ",\"nelec\":" << config.source_nelec << ",\"ms2\":" << config.source_ms2
        << ",\"orbsym\":";
    vm::detail::json_array(out, config.source_orbsym);
    out << '}';
}

void system_tail(std::ostringstream& out, const ResolvedConfiguration& config) {
    const auto& request = config.opts;
    const bool nontrivial = std::any_of(config.source_orbsym.begin(), config.source_orbsym.end(),
                                        [](int irrep) { return irrep != 1; });
    out << ",\"point_group_encoding\":" << json_quote(nontrivial ? "xor_irreps_1_to_8" : "c1")
        << ",\"irrep\":" << request.sector.irrep << ",\"orbital_order\":";
    if (config.orbital_order_source ==
        "fiedler") { // chosen by the run: the result's input.orbital_order
        out << "\"fiedler\"";
    } else if (request.orbital_order.empty()) {
        std::vector<std::size_t> identity(config.source_norb);
        for (std::size_t i = 0; i < identity.size(); ++i)
            identity[i] = i;
        vm::detail::json_array(out, identity);
    } else {
        vm::detail::json_array(out, request.orbital_order);
    }
    out << ",\"orbital_order_source\":" << json_quote(config.orbital_order_source)
        << ",\"fiedler_bond_dim\":";
    if (request.fiedler_bond_dim)
        out << *request.fiedler_bond_dim;
    else
        out << "null";
    out << '}';
}

void dmrg(std::ostringstream& out, const ResolvedConfiguration& config) {
    const auto& request = config.opts;
    const auto backend = request.execution.backend == vibemaquis::Backend::CUDA ? "cuda" : "cpu";
    out << ",\"dmrg\":{\"max_bond_dims\":";
    vm::detail::json_array(out, request.max_bond_dims);
    out << ",\"init\":{\"method\":\""
        << (request.init_method == vibemaquis::InitMethod::chkp      ? "chkp"
            : request.init_method == vibemaquis::InitMethod::ci_deas ? "ci_deas"
            : request.init_method == vibemaquis::InitMethod::occ     ? "occ"
                                                                     : "random")
        << "\",\"occ\":";
    if (request.init_method == vibemaquis::InitMethod::occ)
        vm::detail::json_array(out, request.init_occ);
    else
        out << "null";
    out << ",\"chkp\":";
    if (request.init_chkp.empty())
        out << "null";
    else
        out << json_quote(request.init_chkp);
    out << ",\"chkp_root\":";
    if (request.init_chkp_root)
        out << *request.init_chkp_root;
    else
        out << "null";
    out << ",\"ci_deas_excitation_level\":" << request.init_ci_deas_excitation_level;
    out << ",\"warmup\":{\"roots\":" << request.warmup_roots
        << ",\"sweeps\":" << request.warmup_sweeps
        << ",\"bond_dim\":" << request.warmup_bond_dim.value_or(request.max_bond_dims.front())
        << "}}";
    out << ",\"min_bond_dims\":";
    vm::detail::json_array(out, request.min_bond_dims);
    out << ",\"max_sweeps\":" << request.max_sweeps << ",\"energy_tol\":" << request.energy_tol
        << ",\"discarded_weight_cutoff\":" << request.discarded_weight_cutoff
        << ",\"davidson_max_iterations\":" << request.davidson_max_iterations
        << ",\"davidson_tol\":" << request.davidson_tol << ",\"noise\":";
    vm::detail::json_array(out, request.noise);
    out << ",\"stability_check\":" << (request.stability_check ? "true" : "false")
        << ",\"cpu_threads\":" << request.execution.cpu_threads
        << ",\"backend\":" << json_quote(backend) << ",\"gpu_devices\":";
    vm::detail::json_array(out, request.execution.gpu_devices);
    out << ",\"max_memory\":" << request.execution.max_memory << ",\"scratch_dir\":";
    if (request.execution.scratch_dir.empty())
        out << "null";
    else
        out << json_quote(request.execution.scratch_dir);
    out << ",\"nroots\":" << request.nroots
        << ",\"excited_method\":" << json_quote(toml_name(request.excited_method))
        << ",\"weights\":";
    vm::detail::json_array(out, request.weights);
    out << ",\"extrapolate\":";
    if (request.extrapolate.automatic)
        out << json_quote("auto");
    else if (!request.extrapolate.bond_dims.empty())
        vm::detail::json_array(out, request.extrapolate.bond_dims);
    else
        out << "null";
    out << '}';
}

void output(std::ostringstream& out, const ResolvedConfiguration& config) {
    out << ",\"output\":{\"verbosity\":" << json_quote(to_string(config.verbosity)) << ",\"chkp\":";
    path_or_null(out, config.opts.chkp.output);
    out << ",\"measure\":";
    path_or_null(out, config.measurements_output);
    out << ",\"result_yaml\":";
    path_or_null(out, config.result_yaml);
    out << ",\"progress_jsonl\":";
    path_or_null(out, config.progress_jsonl);
    out << "}}\n";
}

} // namespace

std::string json_quote(std::string_view value) {
    return vm::detail::json_quote(value);
}

std::string resolved_configuration_to_json(const ResolvedConfiguration& config) {
    const auto& request = config.opts;
    std::ostringstream out;
    out << std::boolalpha << std::setprecision(17);
    out << '{';
    paths(out, config);
    source_header(out, config);

    out << ",\"system\":{\"electrons\":" << config.source_nelec;
    out << ",\"spin_twice\":" << *request.sector.spin_twice
        << ",\"spin_twice_source\":" << json_quote(config.spin_explicit ? "explicit" : "inferred");
    system_tail(out, config);

    dmrg(out, config);
    std::vector<std::size_t> roots;
    roots.reserve(config.measure_roots.size());
    for (const auto root : config.measure_roots)
        roots.push_back(root);
    out << ",\"measure\":{\"rdm1\":" << (config.measure_rdm1 ? "true" : "false");
    out << ",\"rdm2\":" << (config.measure_rdm2 ? "true" : "false");
    out << ",\"rdm12\":" << (config.measure_rdm12 ? "true" : "false");
    out << ",\"rdm3\":" << (config.measure_rdm3 ? "true" : "false");
    out << ",\"rdm3_fock\":" << (config.measure_rdm3_fock ? "true" : "false");
    out << ",\"orb_q_info\":" << (config.measure_orb_q_info ? "true" : "false");
    out << ",\"roots\":";
    vm::detail::json_array(out, roots);
    out << ",\"fock_diagonal\":";
    vm::detail::json_array(out, config.fock_diagonal);
    const auto pairs = [&](std::string_view name, const auto& selected) {
        out << ',' << json_quote(name) << ":[";
        for (std::size_t i = 0; i < selected.size(); ++i)
            out << (i == 0U ? "" : ",") << '[' << selected[i].first << ',' << selected[i].second
                << ']';
        out << ']';
    };
    pairs("trdm12", config.measure_trdm12);
    pairs("trdm3", config.measure_trdm3);
    pairs("trdm3_fock", config.measure_trdm3_fock);
    out << ",\"bond_dim\":";
    if (config.measure_bond_dim)
        out << *config.measure_bond_dim;
    else
        out << "null";
    out << '}';
    output(out, config);
    return out.str();
}

} // namespace vm::frontend

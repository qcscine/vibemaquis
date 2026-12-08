#pragma once

#include "vibemaquis/dmrg.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace vm::frontend {

struct ConfigurationError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct FrontendIoError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class Verbosity { quiet, sweep, site, timing };

struct SourceLocation {
    std::string path;
    std::size_t line = 1U;
    std::size_t column = 1U;
};

struct ConfigurationValues {
    std::string fcidump;
    std::map<std::string, SourceLocation, std::less<>> source_locations;
    std::optional<std::string> restart;
    std::optional<std::int64_t> spin_twice;
    std::optional<std::int64_t> irrep;
    std::optional<std::vector<std::int64_t>> orbital_order;
    // system.orbital_order = "fiedler" (an explicit permutation clears it).
    bool fiedler_order = false;
    std::optional<std::int64_t> fiedler_bond_dim;

    std::optional<std::int64_t> init_ci_deas_excitation_level;
    std::optional<std::vector<std::int64_t>> max_bond_dims, min_bond_dims;
    std::optional<std::int64_t> warmup_roots, warmup_sweeps, warmup_bond_dim;
    std::optional<std::int64_t> max_sweeps;
    std::optional<double> energy_tol, discarded_weight_cutoff;
    std::optional<std::int64_t> davidson_max_iterations;
    std::optional<double> davidson_tol;
    std::optional<std::string> init_method;
    std::optional<std::string> init_chkp;
    std::optional<std::int64_t> init_chkp_root;
    std::optional<std::vector<double>> noise, init_occ;
    std::optional<bool> stability_check;
    std::optional<std::int64_t> cpu_threads;
    std::optional<std::string> backend;
    std::optional<std::vector<std::int64_t>> gpu_devices;
    std::optional<std::int64_t> max_memory;
    std::optional<std::string> scratch_dir;
    std::optional<std::int64_t> nroots;
    std::optional<std::string> excited_method;
    std::optional<std::vector<double>> weights;
    // dmrg.extrapolation.bond_dims: "auto" or explicit bond dims.
    bool extrapolate_auto = false;
    std::optional<std::vector<std::int64_t>> extrapolate_bond_dims;

    std::optional<bool> measure_rdm1, measure_rdm2, measure_rdm12, measure_rdm3, measure_rdm3_fock,
        measure_orb_q_info;
    std::optional<std::vector<std::int64_t>> measure_roots;
    std::optional<std::vector<double>> fock_diagonal;
    std::optional<std::vector<std::array<std::int64_t, 2>>> measure_trdm12, measure_trdm3,
        measure_trdm3_fock;
    std::optional<std::int64_t> measure_bond_dim;

    std::optional<std::string> verbosity;
    std::optional<std::string> chkp, measurements, result_yaml, progress_jsonl;
};

// A root pair list: `[[bra, ket], ...]`.
using IntegerPairs = std::vector<std::array<std::int64_t, 2>>;
using ConfigurationOverride =
    std::variant<std::int64_t, double, bool, std::string, std::vector<std::int64_t>,
                 std::vector<double>, IntegerPairs>;

void apply_configuration_value(ConfigurationValues& values, std::string_view dotted_key,
                               ConfigurationOverride value, std::string_view source = "override");

struct OutputOverrides {
    std::optional<std::string> verbosity;
    std::optional<std::string> result_yaml, progress_jsonl;
};

struct ResolvedConfiguration {
    explicit ResolvedConfiguration(vibemaquis::DMRGOpts value) : opts(std::move(value)) {}
    std::filesystem::path toml_path, fcidump_path;
    std::optional<std::filesystem::path> measurements_output, result_yaml, progress_jsonl;
    // Whether this process writes the run's files (checkpoint, results, densities): rank 0 of a
    // distributed run, or a run alone. Every rank runs the same work, measurements included.
    bool writes = true;
    bool measure_rdm1 = false, measure_rdm2 = false, measure_rdm12 = false, measure_rdm3 = false,
         measure_rdm3_fock = false, measure_orb_q_info = false;
    // Zero-based roots selected for every enabled measurement group.
    std::vector<std::size_t> measure_roots;
    std::vector<double> fock_diagonal;
    // Independent zero-based (bra, ket) selections, in request order.
    std::vector<std::pair<std::size_t, std::size_t>> measure_trdm12, measure_trdm3,
        measure_trdm3_fock;
    // SVD cap for independent high-rank measurement copies; low ranks keep the run state.
    std::optional<std::size_t> measure_bond_dim;
    Verbosity verbosity = Verbosity::sweep;
    vibemaquis::DMRGOpts opts;

    std::size_t source_norb = 0;
    int source_nelec = 0, source_ms2 = 0;
    std::vector<int> source_orbsym;
    // How the orbital order is chosen: "inferred" (input order), "explicit", or "fiedler" (by
    // the run: opts.fiedler_bond_dim; the order used is in the result's input.orbital_order).
    std::string orbital_order_source = "inferred";
    bool spin_explicit = false;
};

[[nodiscard]] ResolvedConfiguration resolve_configuration(const std::filesystem::path& toml_path,
                                                          const ConfigurationValues& values,
                                                          const OutputOverrides& overrides = {});
[[nodiscard]] std::string_view to_string(Verbosity value) noexcept;
// MB (10^6 bytes, as PySCF's) in a size written as Slurm's --mem: digits, then K, M, G or T
// (powers of 1024 bytes; none: MB), then an optional B, e.g. "32GB" or "512M"; none when it is
// not one.
[[nodiscard]] std::optional<std::int64_t> memory_megabytes(std::string_view text) noexcept;
[[nodiscard]] std::string_view toml_name(vibemaquis::MultiRootMethod value) noexcept;

} // namespace vm::frontend

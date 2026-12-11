#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <variant>

namespace vm::frontend::schema {

enum class ValueCategory {
    table,
    integer,
    floating,
    boolean,
    string,
    integer_array,
    float_array,
    integer_pairs
};

enum class FieldId {
    input,
    system,
    dmrg,
    measure,
    output,
    dmrg_bond_dims,
    dmrg_sweeps,
    dmrg_davidson,
    dmrg_init,
    dmrg_init_warmup,
    dmrg_roots,
    dmrg_execution,
    dmrg_extrapolation,
    input_fcidump,
    input_restart,
    system_spin_twice,
    system_irrep,
    system_orbital_order,
    system_fiedler_bond_dim,
    dmrg_init_method,
    dmrg_init_chkp,
    dmrg_init_chkp_root,
    dmrg_init_occ,
    dmrg_init_ci_deas_excitation_level,
    dmrg_max_bond_dims,
    dmrg_min_bond_dims,
    dmrg_init_warmup_roots,
    dmrg_init_warmup_sweeps,
    dmrg_init_warmup_bond_dim,
    dmrg_max_sweeps,
    dmrg_energy_tol,
    dmrg_discarded_weight_cutoff,
    dmrg_davidson_max_iterations,
    dmrg_davidson_tol,
    dmrg_noise,
    dmrg_stability_check,
    dmrg_cpu_threads,
    dmrg_backend,
    dmrg_gpu_devices,
    dmrg_max_memory,
    dmrg_scratch_dir,
    dmrg_nroots,
    dmrg_excited_method,
    dmrg_weights,
    dmrg_extrapolate,
    measure_rdm1,
    measure_rdm2,
    measure_rdm12,
    measure_rdm3,
    measure_rdm3_fock,
    measure_orb_q_info,
    measure_roots,
    measure_fock_diagonal,
    measure_trdm12,
    measure_trdm3,
    measure_trdm3_fock,
    measure_bond_dim,
    output_verbosity,
    output_chkp,
    output_measurements,
    output_result_yaml,
    output_progress_jsonl,
    count,
};

inline constexpr std::size_t nfields = static_cast<std::size_t>(FieldId::count);

enum class NoDefault { table, required, absent, derived };
using IntegerArrayDefault = std::span<const std::int64_t>;
using FloatArrayDefault = std::span<const double>;
using DefaultValue = std::variant<NoDefault, std::int64_t, double, bool, std::string_view,
                                  IntegerArrayDefault, FloatArrayDefault>;

struct Descriptor {
    FieldId id;
    std::string_view key;
    std::string_view section;
    std::string_view name;
    ValueCategory category;
    DefaultValue default_value;
    std::string_view description;
    std::string_view constraint;
};

inline constexpr std::array<std::int64_t, 4> default_max_bond_dims{64, 128, 256, 512};
inline constexpr std::array<std::int64_t, 1> default_min_bond_dims{1};
inline constexpr std::array<Descriptor, nfields> descriptors{
    Descriptor{FieldId::input, "input", "", "input", ValueCategory::table, NoDefault::table,
               "Input paths.", ""},
    Descriptor{FieldId::system, "system", "", "system", ValueCategory::table, NoDefault::table,
               "Total-spin and orbital-order controls.", ""},
    Descriptor{FieldId::dmrg, "dmrg", "", "dmrg", ValueCategory::table, NoDefault::table,
               "DMRG solver controls.", ""},
    Descriptor{FieldId::measure, "measure", "", "measure", ValueCategory::table, NoDefault::table,
               "Measurements written by `output.measure`.", ""},
    Descriptor{FieldId::output, "output", "", "output", ValueCategory::table, NoDefault::table,
               "Output destinations and verbosity.", ""},
    Descriptor{FieldId::dmrg_bond_dims, "dmrg.bond_dims", "dmrg", "bond_dims", ValueCategory::table,
               NoDefault::table, "Bond-dimension schedules and truncation.", ""},
    Descriptor{FieldId::dmrg_sweeps, "dmrg.sweeps", "dmrg", "sweeps", ValueCategory::table,
               NoDefault::table, "Sweep convergence, noise and stability.", ""},
    Descriptor{FieldId::dmrg_davidson, "dmrg.davidson", "dmrg", "davidson", ValueCategory::table,
               NoDefault::table, "Local Davidson solver controls.", ""},
    Descriptor{FieldId::dmrg_init, "dmrg.init", "dmrg", "init", ValueCategory::table,
               NoDefault::table, "Fresh-run initialization controls.", ""},
    Descriptor{FieldId::dmrg_init_warmup, "dmrg.init.warmup", "dmrg.init", "warmup",
               ValueCategory::table, NoDefault::table, "State-averaged warm-up controls.", ""},
    Descriptor{FieldId::dmrg_roots, "dmrg.roots", "dmrg", "roots", ValueCategory::table,
               NoDefault::table, "Root count and optimization method.", ""},
    Descriptor{FieldId::dmrg_execution, "dmrg.execution", "dmrg", "execution", ValueCategory::table,
               NoDefault::table, "Execution backend and resource controls.", ""},
    Descriptor{FieldId::dmrg_extrapolation, "dmrg.extrapolation", "dmrg", "extrapolation",
               ValueCategory::table, NoDefault::table, "Ground-state energy extrapolation.", ""},
    Descriptor{FieldId::input_fcidump, "input.fcidump", "input", "fcidump", ValueCategory::string,
               NoDefault::required, "FCIDUMP integral input.",
               "Nonempty NUL-free path relative to the TOML directory."},
    Descriptor{FieldId::input_restart, "input.restart", "input", "restart", ValueCategory::string,
               NoDefault::absent, "Checkpoint used to restart a run.",
               "Same orbitals, irreps, electron count, spin, orbital order, root count, and "
               "method, integrals, core energy and weights. Continues sweeps under the new "
               "controls (changes other than dmrg.sweeps.max clear convergence and warn). "
               "For a new run from its MPS use dmrg.init.method = chkp."},
    Descriptor{FieldId::system_spin_twice, "system.spin_twice", "system", "spin_twice",
               ValueCategory::integer, NoDefault::derived, "Target total spin as 2S.",
               "Nonnegative spin compatible with FCIDUMP; default |MS2|."},
    Descriptor{FieldId::system_irrep, "system.irrep", "system", "irrep", ValueCategory::integer,
               std::int64_t{1}, "Target irrep.",
               "1-8 in the FCIDUMP `ORBSYM` numbering; 1 without `ORBSYM`. The FCIDUMP `ISYM` "
               "is ignored."},
    Descriptor{FieldId::system_orbital_order, "system.orbital_order", "system", "orbital_order",
               ValueCategory::integer_array, NoDefault::derived, "Spatial-orbital permutation.",
               "A 0-based permutation of all orbitals (default: input order), or `\"fiedler\"`: a "
               "resume or checkpoint initialization keeps its "
               "checkpoint's order; otherwise a short pre-run of the same target at "
               "`system.fiedler_bond_dim` in input order (the first two `dmrg.sweeps.noise` "
               "weights, no stability check, until its first legal round-trip check, at most 8 "
               "sweeps) measures each "
               "root's mutual information, and the Fiedler vector of their weighted average "
               "orders the chain. The resolved order is reported."},
    Descriptor{FieldId::system_fiedler_bond_dim, "system.fiedler_bond_dim", "system",
               "fiedler_bond_dim", ValueCategory::integer, std::int64_t{512},
               "Bond dimension of the entropy pre-run.",
               "Positive `size_t`; with Fiedler ordering or CI-DEAS. Capped at the "
               "largest `dmrg.bond_dims.max` entry."},
    Descriptor{FieldId::dmrg_init_method, "dmrg.init.method", "dmrg.init", "method",
               ValueCategory::string, std::string_view{"random"}, "Initial bond-sector allocation.",
               "random, occ, ci_deas or chkp; chkp requires dmrg.init.chkp; occ requires "
               "dmrg.init.occ. CI-DEAS requires a fresh "
               "single-root ground state without state-averaged warm-up. Restarts "
               "require random and no occupations."},
    Descriptor{FieldId::dmrg_init_chkp, "dmrg.init.chkp", "dmrg.init", "chkp",
               ValueCategory::string, NoDefault::absent, "Checkpoint MPS for a new run.",
               "Required only with dmrg.init.method = chkp; schedules start at zero."},
    Descriptor{FieldId::dmrg_init_chkp_root, "dmrg.init.chkp_root", "dmrg.init", "chkp_root",
               ValueCategory::integer, NoDefault::absent,
               "Checkpoint root for a single-root start.",
               "Zero-based; only with dmrg.init.method = chkp and dmrg.roots.count = 1."},
    Descriptor{FieldId::dmrg_init_occ, "dmrg.init.occ", "dmrg.init", "occ",
               ValueCategory::float_array, NoDefault::absent,
               "Spin-summed occupations in FCIDUMP orbital order for initial sector allocation.",
               "Length NORB; finite values in [0,2], sum N within 1e-8 * max(1,N), and positive "
               "target weight. Follow orbital reordering. Required only with "
               "dmrg.init.method = occ; rejected otherwise and on restart."},
    Descriptor{
        FieldId::dmrg_init_ci_deas_excitation_level, "dmrg.init.ci_deas_excitation_level",
        "dmrg.init", "ci_deas_excitation_level", ValueCategory::integer, std::int64_t{2},
        "Environment CI excitation level.",
        "Nonnegative integer; only with dmrg.init.method = ci_deas. Raised when rank needs it."},
    Descriptor{FieldId::dmrg_max_bond_dims, "dmrg.bond_dims.max", "dmrg.bond_dims", "max",
               ValueCategory::integer_array, IntegerArrayDefault{default_max_bond_dims},
               "Bond-dimension cap schedule (multiplets).",
               "Nonempty positive `size_t` values; entry s caps directional sweep s and the "
               "tail repeats."},
    Descriptor{FieldId::dmrg_min_bond_dims, "dmrg.bond_dims.min", "dmrg.bond_dims", "min",
               ValueCategory::integer_array, IntegerArrayDefault{default_min_bond_dims},
               "Bond-dimension floor schedule (multiplets).",
               "Nonempty positive `size_t` values scheduled like `dmrg.bond_dims.max`, never above "
               "its entry for the same sweep. Each split keeps the fewest multiplets meeting "
               "`dmrg.bond_dims.discarded_weight_cutoff`, but at least this many, filling with "
               "zero-weight "
               "ones past the nonzero weights when the bond has them (dynamic block state "
               "selection, whose minimum keeps a loose cutoff from truncating a cold start into "
               "a poor state)."},
    Descriptor{
        FieldId::dmrg_init_warmup_roots, "dmrg.init.warmup.roots", "dmrg.init.warmup", "roots",
        ValueCategory::integer, std::int64_t{1}, "State-averaged warm-up root count.",
        "Positive; one disables. Two or more requires dmrg.roots.count = 1. Fresh runs optimize "
        "equal-weight roots before the normal single-root schedule; restarts and the "
        "Fiedler-ordering pre-run skip it."},
    Descriptor{FieldId::dmrg_init_warmup_sweeps, "dmrg.init.warmup.sweeps", "dmrg.init.warmup",
               "sweeps", ValueCategory::integer, std::int64_t{4}, "Directional warm-up sweeps.",
               "Positive; exactly this many, independent of dmrg.sweeps.max and convergence. "
               "Uses the leading dmrg.sweeps.noise entries as a StateAvg run would."},
    Descriptor{FieldId::dmrg_init_warmup_bond_dim, "dmrg.init.warmup.bond_dim", "dmrg.init.warmup",
               "bond_dim", ValueCategory::integer, NoDefault::derived,
               "Fixed warm-up bond dimension.",
               "Positive; defaults to the first dmrg.bond_dims.max entry. Both cap and floor "
               "during warm-up. The lowest-energy endpoint root continues without another "
               "truncation; result YAML records all warm-up energies, selection and timing."},
    Descriptor{
        FieldId::dmrg_max_sweeps, "dmrg.sweeps.max", "dmrg.sweeps", "max", ValueCategory::integer,
        std::int64_t{1000}, "Maximum number of complete sweeps.",
        "Positive `size_t`; a guard, since runs normally stop at `dmrg.sweeps.energy_tol`. Counts "
        "sweeps across restarts: a restart continues the checkpoint's count, and the "
        "`dmrg.sweeps.noise` and `dmrg.bond_dims.max` entries are indexed by it."},
    Descriptor{FieldId::dmrg_energy_tol, "dmrg.sweeps.energy_tol", "dmrg.sweeps", "energy_tol",
               ValueCategory::floating, 1.0e-8, "Sweep-energy convergence tolerance.",
               "Finite and strictly positive; bounds the energy change between consecutive "
               "sweeps in the same direction (a round trip)."},
    Descriptor{FieldId::dmrg_discarded_weight_cutoff, "dmrg.bond_dims.discarded_weight_cutoff",
               "dmrg.bond_dims", "discarded_weight_cutoff", ValueCategory::floating, 1.0e-10,
               "Maximum cumulative discarded Schmidt-weight fraction.",
               "Finite and in `[0,1]`; the bond cap remains authoritative."},
    Descriptor{FieldId::dmrg_davidson_max_iterations, "dmrg.davidson.max_iterations",
               "dmrg.davidson", "max_iterations", ValueCategory::integer, std::int64_t{1000},
               "Maximum cumulative Davidson iterations per local solve.",
               "Positive and representable as `int`; restarts do not reset the count."},
    Descriptor{FieldId::dmrg_davidson_tol, "dmrg.davidson.tol", "dmrg.davidson", "tol",
               ValueCategory::floating, 1.0e-5, "Absolute normalized Davidson residual tolerance.",
               "Finite and strictly positive."},
    Descriptor{
        FieldId::dmrg_noise, "dmrg.sweeps.noise", "dmrg.sweeps", "noise",
        ValueCategory::float_array, FloatArrayDefault{},
        "Relative random-wavefunction noise prefactor, one entry per leading directional sweep.",
        "Finite and nonnegative; empty disables. Before SVD, the added random vector has norm "
        "relative to the root of half the prefactor times its previous maximum discarded "
        "weight (one before the first sweep), then the root is normalized. The last bond is left "
        "unperturbed. "
        "Convergence needs three noise-free sweeps after the last positive entry."},
    Descriptor{FieldId::dmrg_stability_check, "dmrg.sweeps.stability_check", "dmrg.sweeps",
               "stability_check", ValueCategory::boolean, false,
               "Probe every bond for a lower state after the sweeps converge.",
               "A lower state replaces the solution and the sweeps continue. Costs at least one "
               "extra sweep of probe solves. StateAvg probes for a state below its highest root, "
               "which then replaces that root."},
    Descriptor{FieldId::dmrg_cpu_threads, "dmrg.execution.cpu_threads", "dmrg.execution",
               "cpu_threads", ValueCategory::integer, std::int64_t{0}, "Total CPU worker count.",
               "Zero selects platform-detected automatic lanes; positive values are exact."},
    Descriptor{FieldId::dmrg_backend, "dmrg.execution.backend", "dmrg.execution", "backend",
               ValueCategory::string, std::string_view{"cpu"}, "Execution backend.",
               "Exactly `\"cpu\"` or `\"cuda\"`; the solver validates CUDA availability and mode "
               "without CPU fallback. CUDA needs at least two orbitals."},
    Descriptor{FieldId::dmrg_gpu_devices, "dmrg.execution.gpu_devices", "dmrg.execution",
               "gpu_devices", ValueCategory::integer_array, IntegerArrayDefault{},
               "GPU device indices.",
               "Nonnegative and distinct; retained for CPU. Empty selects every visible CUDA "
               "device."},
    Descriptor{
        FieldId::dmrg_max_memory, "dmrg.execution.max_memory", "dmrg.execution", "max_memory",
        ValueCategory::integer, std::int64_t{4000},
        "MB of host memory one process may use, as PySCF's max_memory; the CUDA driver's own "
        "memory is not counted.",
        "Nonnegative integer MB (1000000 bytes), or a unit-suffixed string (\"32GB\", "
        "\"512M\"; binary K, M, G, T use successive powers of 1024 bytes). Stored boundaries "
        "stay in memory up to it less what the process holds when the run starts; beyond it they "
        "go to `scratch_dir`, or the run stops when that is unset."},
    Descriptor{FieldId::dmrg_scratch_dir, "dmrg.execution.scratch_dir", "dmrg.execution",
               "scratch_dir", ValueCategory::string, NoDefault::absent,
               "Directory for stored boundaries beyond max_memory.",
               "An existing directory, relative to the TOML file; choose a disk with free space. "
               "Unset: nothing is written to disk, and a run that needs more than max_memory "
               "stops with an error."},
    Descriptor{FieldId::dmrg_nroots, "dmrg.roots.count", "dmrg.roots", "count",
               ValueCategory::integer, std::int64_t{1}, "Number of requested roots.",
               "Positive; multiple roots require SU(2)."},
    Descriptor{FieldId::dmrg_excited_method, "dmrg.roots.method", "dmrg.roots", "method",
               ValueCategory::string, std::string_view{"state_avg"},
               "Multi-root optimization method.",
               "Exactly `\"state_avg\"` or `\"sequential\"` (projected roots, each with the "
               "full bond dimension); one root resolves to sequential. `\"sequential\"` with "
               "several roots is experimental and warns: roots can come out of order or converge "
               "to states that are not eigenstates."},
    Descriptor{FieldId::dmrg_weights, "dmrg.roots.weights", "dmrg.roots", "weights",
               ValueCategory::float_array, FloatArrayDefault{}, "StateAvg root weights.",
               "StateAvg multi-root only; empty means equal, otherwise one finite positive value "
               "per root."},
    Descriptor{FieldId::dmrg_extrapolate, "dmrg.extrapolation.bond_dims", "dmrg.extrapolation",
               "bond_dims", ValueCategory::integer_array, NoDefault::absent,
               "Energy extrapolation in the discarded fraction after the ground state converges.",
               "One root only. `\"auto\"` (points at the converged retained bond dimension times "
               "0.8, 0.64, 0.512 and 0.4096) or at least two strictly decreasing positive bond "
               "dimensions below the final `dmrg.bond_dims.max` entry. After convergence the run "
               "sweeps on at each point without noise or the stability check until its energy "
               "converges, then fits E = E0 + slope * discarded; the state, energy, densities and "
               "checkpoint stay those of the converged run."},
    Descriptor{FieldId::measure_rdm1, "measure.rdm1", "measure", "rdm1", ValueCategory::boolean,
               false, "Write dense spin-summed 1-RDM.",
               "Requires output.measure when explicitly set. Uses measure.roots."},
    Descriptor{FieldId::measure_rdm2, "measure.rdm2", "measure", "rdm2", ValueCategory::boolean,
               false, "Write dense spin-summed 2-RDM.",
               "Requires output.measure when explicitly set. Uses measure.roots."},
    Descriptor{FieldId::measure_rdm12, "measure.rdm12", "measure", "rdm12", ValueCategory::boolean,
               false, "Write dense spin-summed 1- and 2-RDMs.",
               "Requires output.measure when explicitly set. Uses measure.roots."},
    Descriptor{FieldId::measure_rdm3, "measure.rdm3", "measure", "rdm3", ValueCategory::boolean,
               false, "Write packed spin-summed 3-RDM.",
               "Requires output.measure when explicitly set. Uses measure.roots."},
    Descriptor{FieldId::measure_rdm3_fock, "measure.rdm3_fock", "measure", "rdm3_fock",
               ValueCategory::boolean, false, "Write packed 3-RDM and Fock-contracted 4-RDM.",
               "Requires output.measure when explicitly set. Uses measure.roots."},
    Descriptor{FieldId::measure_orb_q_info, "measure.orb_q_info", "measure", "orb_q_info",
               ValueCategory::boolean, false,
               "Write orbital entropies, mutual information and Fiedler ordering.",
               "Requires output.measure when explicitly set. Uses measure.roots."},
    Descriptor{FieldId::measure_roots, "measure.roots", "measure", "roots",
               ValueCategory::integer_array, NoDefault::derived,
               "Roots selected for diagonal measurements.",
               "Distinct nonempty 0-based roots; every root by default. Requires output.measure."},
    Descriptor{FieldId::measure_fock_diagonal, "measure.fock_diagonal", "measure", "fock_diagonal",
               ValueCategory::float_array, FloatArrayDefault{},
               "Orbital energies for Fock-contracted 4-RDMs only.",
               "One finite value per orbital in original FCIDUMP order. Required only by "
               "rdm3_fock or trdm3_fock; the Fock operator must be diagonal in these orbitals."},
    Descriptor{FieldId::measure_trdm12, "measure.trdm12", "measure", "trdm12",
               ValueCategory::integer_pairs, NoDefault::absent,
               "Independent [bra, ket] pairs for trdm12.",
               "Nonempty distinct 0-based root pairs; each unordered pair once per selector. "
               "Requires output.measure. Pairs need not belong to measure.roots."},
    Descriptor{FieldId::measure_trdm3, "measure.trdm3", "measure", "trdm3",
               ValueCategory::integer_pairs, NoDefault::absent,
               "Independent [bra, ket] pairs for trdm3.",
               "Nonempty distinct 0-based root pairs; each unordered pair once per selector. "
               "Requires output.measure. Pairs need not belong to measure.roots."},
    Descriptor{FieldId::measure_trdm3_fock, "measure.trdm3_fock", "measure", "trdm3_fock",
               ValueCategory::integer_pairs, NoDefault::absent,
               "Independent [bra, ket] pairs for trdm3_fock.",
               "Nonempty distinct 0-based root pairs; each unordered pair once per selector. "
               "Requires output.measure. Pairs need not belong to measure.roots."},
    Descriptor{FieldId::measure_bond_dim, "measure.bond_dim", "measure", "bond_dim",
               ValueCategory::integer, NoDefault::absent,
               "SVD compression cap for selected high-rank measurements.",
               "Positive and below final dmrg.bond_dims.max; requires at least one rdm3, "
               "rdm3_fock, trdm3 or trdm3_fock selection. Applies the shared public compress "
               "routine to independent in-memory copies of the selected roots using "
               "dmrg.execution.cpu_threads. No checkpoint or further DMRG sweeps are needed. "
               "Low-rank and orbital-information measurements and the checkpoint keep the "
               "run state; compressed groups record source energies, not new energies."},
    Descriptor{FieldId::output_verbosity, "output.verbosity", "output", "verbosity",
               ValueCategory::string, std::string_view{"sweep"}, "Progress reporting level.",
               "Exactly `\"quiet\"`, `\"sweep\"`, `\"site\"`, or `\"timing\"`."},
    Descriptor{FieldId::output_chkp, "output.chkp", "output", "chkp", ValueCategory::string,
               NoDefault::absent, "Checkpoint output destination.", "HDF5 checkpoint output path."},
    Descriptor{
        FieldId::output_measurements, "output.measure", "output", "measure", ValueCategory::string,
        NoDefault::absent, "Unified HDF5 measurement output destination.",
        "Written atomically after a run that converged or stopped at dmrg.sweeps.max. Contains "
        "selected measurement groups, each with 0-based root indices and state provenance. "
        "Orbital axes use original FCIDUMP order. Checkpoints remain in output.chkp."},
    Descriptor{FieldId::output_result_yaml, "output.result_yaml", "output", "result_yaml",
               ValueCategory::string, NoDefault::absent, "Canonical result YAML destination.",
               "Commits after each complete sweep and at run end. Embeds resolved configuration; "
               "CLI override wins."},
    Descriptor{FieldId::output_progress_jsonl, "output.progress_jsonl", "output", "progress_jsonl",
               ValueCategory::string, NoDefault::absent, "Progress JSONL destination.",
               "Exclusive progress JSONL output path; CLI override wins."},
};

[[nodiscard]] constexpr const Descriptor* find_descriptor(std::string_view key) noexcept {
    for (const auto& descriptor : descriptors)
        if (descriptor.key == key)
            return &descriptor;
    return nullptr;
}
[[nodiscard]] constexpr const Descriptor& descriptor(FieldId id) noexcept {
    return descriptors[static_cast<std::size_t>(id)];
}
template <class T>
[[nodiscard]] constexpr T static_default(FieldId id) {
    return std::get<T>(descriptor(id).default_value);
}

} // namespace vm::frontend::schema

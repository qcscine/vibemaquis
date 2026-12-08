#include "dmrg/run/input_policy.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/support/defaults.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "io/checkpoint.hpp"
#include "io/fcidump.hpp"
#include "linalg/dense_matrix.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis::dmrg_detail {

ParsedInput load_dmrg_input(const DMRGOpts& opts, const ParsedInput* prepared_input) {
    OperationRegion input_region(OperationPhase::input);
    if (prepared_input != nullptr) {
        ParsedInput copy;
        const auto& source = prepared_input->integrals;
        copy.integrals.norb = source.norb;
        copy.integrals.nelec = source.nelec;
        copy.integrals.ms2 = source.ms2;
        copy.integrals.orbsym = source.orbsym;
        copy.integrals.core_energy = source.core_energy;
        copy.integrals.one_body = OneBody(source.one_body.rows(), source.one_body.cols());
        std::copy_n(source.one_body.data(), source.one_body.size(), copy.integrals.one_body.data());
        copy.integrals.two_body = source.two_body;
        copy.one_body_nrecords = prepared_input->one_body_nrecords;
        copy.two_body_nrecords = prepared_input->two_body_nrecords;
        return copy;
    }
    validate_fcidump_source(opts.source);
    return std::visit(
        [](const auto& source) -> ParsedInput {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, FcidumpPath>)
                return parse_fcidump_file(source.value);
            else
                return parse_fcidump(std::string_view{source.value});
        },
        opts.source);
}

FcidumpData permute_integrals(FcidumpData input, std::span<const std::size_t> order) {
    if (order.empty() || std::ranges::equal(order, std::views::iota(std::size_t{0}, input.norb)))
        return input;
    FcidumpData output;
    output.norb = input.norb;
    output.nelec = input.nelec;
    output.ms2 = input.ms2;
    output.core_energy = input.core_energy;
    output.orbsym.reserve(input.norb);
    for (const auto old : order)
        output.orbsym.push_back(input.orbsym.empty() ? 1 : input.orbsym[old]);
    output.one_body = DenseMatrix<double>(input.norb, input.norb);
    for (std::size_t i = 0; i < input.norb; ++i)
        for (std::size_t j = 0; j < input.norb; ++j)
            output.one_body(i, j) = input.one_body(order[i], order[j]);
    output.two_body.norb = input.norb;
    output.two_body.data.assign(input.two_body.data.size(), 0.0);
    for (std::size_t i = 0; i < input.norb; ++i)
        for (std::size_t j = 0; j < input.norb; ++j)
            for (std::size_t k = 0; k < input.norb; ++k)
                for (std::size_t l = 0; l < input.norb; ++l)
                    output.two_body(i, j, k, l) =
                        input.two_body(order[i], order[j], order[k], order[l]);
    return output;
}

PointGroupEncoding point_group_encoding(const FcidumpData& integrals) {
    const bool nontrivial = std::any_of(integrals.orbsym.begin(), integrals.orbsym.end(),
                                        [](int irrep) { return irrep != 1; });
    return nontrivial ? PointGroupEncoding::xor_irreps_1_to_8 : PointGroupEncoding::c1;
}

namespace {
PG point_group_from_input_irrep(int input_irrep) {
    return PG{static_cast<unsigned>(input_irrep - 1)};
}
} // namespace

PG target_point_group(const Su2Sector& target) {
    return point_group_from_input_irrep(target.irrep);
}

void validate_particle_sector(const Su2Sector& target, const FcidumpData& integrals) {
    const auto signed_projection = static_cast<long long>(integrals.ms2);
    const auto projection_magnitude =
        signed_projection < 0 ? -signed_projection : signed_projection;
    if (projection_magnitude > std::numeric_limits<int>::max())
        throw ValidationError("FCIDUMP MS2 projection is out of range: |MS2| = " +
                              vm::base::text(projection_magnitude) + ", maximum " +
                              vm::base::text(std::numeric_limits<int>::max()));
    const int projection_twice = static_cast<int>(projection_magnitude);

    if (!feasible_spin(integrals.nelec, projection_twice, integrals.norb))
        throw ValidationError("FCIDUMP MS2 projection is impossible for NELEC/NORB: MS2 " +
                              vm::base::text(projection_twice) + ", NELEC " +
                              vm::base::text(integrals.nelec) + ", NORB " +
                              vm::base::text(integrals.norb));
    const int spin_twice = target.spin_twice.value(); // the run resolved it
    if (spin_twice < projection_twice || ((spin_twice - projection_twice) & 1) != 0)
        throw ValidationError(
            "requested total spin is incompatible with the FCIDUMP MS2 projection: requested 2S " +
            vm::base::text(spin_twice) + ", |MS2| " + vm::base::text(projection_twice) +
            " (2S must be at least |MS2| with the same parity)");
    if (!feasible_spin(integrals.nelec, spin_twice, integrals.norb))
        throw ValidationError("requested particle/spin sector is impossible: 2S " +
                              vm::base::text(spin_twice) + ", NELEC " +
                              vm::base::text(integrals.nelec) + ", NORB " +
                              vm::base::text(integrals.norb));
}

std::vector<PG> normalize_and_validate(const DMRGOpts& opts, FcidumpData& integrals) {
    if (integrals.norb == 0U)
        throw ValidationError("DMRG runs require at least one orbital");
    validate_particle_sector(opts.sector, integrals);
    if (opts.sector.irrep < 1 || opts.sector.irrep > 8)
        throw ValidationError("irrep must be in [1,8]: got " + vm::base::text(opts.sector.irrep));

    std::vector<PG> irreps(integrals.norb, PG{0});
    if (point_group_encoding(integrals) == PointGroupEncoding::c1) {
        if (opts.sector.irrep != 1)
            throw ValidationError("irrep must be 1 without a nontrivial FCIDUMP ORBSYM: got " +
                                  vm::base::text(opts.sector.irrep));
        integrals.orbsym.assign(integrals.norb, 1);
    } else {
        if (integrals.orbsym.empty())
            throw ValidationError(
                "nontrivial point-group DMRG runs require ORBSYM: the FCIDUMP has none for " +
                vm::base::text(integrals.norb) + " orbitals");
        for (std::size_t i = 0; i < integrals.norb; ++i)
            irreps[i] = point_group_from_input_irrep(integrals.orbsym[i]);
    }

    constexpr double tolerance = forbidden_integral_zero_tolerance;
    // Reported as input-order orbitals.
    const auto orbital = [&](std::size_t i) { return std::to_string(i); };
    for (std::size_t i = 0; i < integrals.norb; ++i)
        for (std::size_t j = 0; j < integrals.norb; ++j)
            if (irreps[i] + irreps[j] != PG{0}) {
                if (std::abs(integrals.one_body(i, j)) > tolerance)
                    throw ValidationError(
                        "point-group-forbidden one-body integral at orbitals (" + orbital(i) + "," +
                        orbital(j) + "): value=" + vm::base::text(integrals.one_body(i, j)) +
                        ", orbital irreps=(" + std::to_string(integrals.orbsym[i]) + "," +
                        std::to_string(integrals.orbsym[j]) +
                        "), expected abs(value) <= " + vm::base::text(tolerance));
                integrals.one_body(i, j) = 0.0;
            }
    for (std::size_t i = 0; i < integrals.norb; ++i)
        for (std::size_t j = 0; j < integrals.norb; ++j)
            for (std::size_t k = 0; k < integrals.norb; ++k)
                for (std::size_t l = 0; l < integrals.norb; ++l)
                    if (irreps[i] + irreps[j] + irreps[k] + irreps[l] != PG{0}) {
                        if (std::abs(integrals.two_body(i, j, k, l)) > tolerance)
                            throw ValidationError(
                                "point-group-forbidden two-body integral at orbitals (" +
                                orbital(i) + "," + orbital(j) + "," + orbital(k) + "," +
                                orbital(l) +
                                "): value=" + vm::base::text(integrals.two_body(i, j, k, l)) +
                                ", orbital irreps=(" + std::to_string(integrals.orbsym[i]) + "," +
                                std::to_string(integrals.orbsym[j]) + "," +
                                std::to_string(integrals.orbsym[k]) + "," +
                                std::to_string(integrals.orbsym[l]) +
                                "), expected abs(value) <= " + vm::base::text(tolerance));
                        integrals.two_body(i, j, k, l) = 0.0;
                    }
    return irreps;
}

MultiRootMethod root_method(const DMRGOpts& opts) {
    if (opts.nroots == 0U)
        throw ValidationError("nroots must be positive: got 0");
    if (opts.excited_method != MultiRootMethod::sequential &&
        opts.excited_method != MultiRootMethod::state_avg)
        throw ValidationError(
            "method is invalid: " + vm::base::text(static_cast<int>(opts.excited_method)) +
            ", expected sequential or state_avg");
    return opts.nroots == 1U ? MultiRootMethod::sequential : opts.excited_method;
}

PreparedDMRGInput prepare_dmrg_input(DMRGOpts& opts, const ParsedInput* prepared_input,
                                     MultiRootMethod method) {
    OperationRegion preparation(OperationPhase::preparation);
    const auto started = std::chrono::steady_clock::now();
    PreparedDMRGInput out;
    out.input = load_dmrg_input(opts, prepared_input);
    out.input_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    auto& integrals = out.input.integrals;
    if (!opts.sector.spin_twice)
        opts.sector.spin_twice = std::abs(integrals.ms2);
    validate_order(opts.orbital_order, integrals.norb);
    if (opts.orbital_order.empty() && !opts.fiedler_order && opts.init_method != InitMethod::chkp) {
        opts.orbital_order.resize(integrals.norb);
        std::iota(opts.orbital_order.begin(), opts.orbital_order.end(), 0U);
    }
    out.irreps = normalize_and_validate(opts, integrals);
    out.target = {*opts.sector.spin_twice, integrals.nelec, target_point_group(opts.sector)};
    if (opts.init_method == InitMethod::occ) {
        try {
            validate_init_occ(opts.init_occ, integrals.norb, integrals.nelec);
        } catch (const std::invalid_argument& error) {
            throw ValidationError(error.what());
        }
    }
    const bool optional = opts.checkpoint_start.has_value();
    if (optional || opts.init_method == InitMethod::chkp) {
        const auto checkpoint_started = std::chrono::steady_clock::now();
        {
            OperationRegion phase(OperationPhase::checkpoint_load_validate);
            const auto& path = optional ? opts.checkpoint_start->path : opts.init_chkp;
            out.checkpoint_fallback_reason = optional ? opts.checkpoint_start->fallback_reason : "";
            if (optional && opts.nroots > 1U && method == MultiRootMethod::sequential) {
                if (!out.checkpoint_fallback_reason.empty())
                    out.checkpoint_fallback_reason += "; ";
                out.checkpoint_fallback_reason +=
                    "checkpoint initialization does not support sequential multi-root runs";
            }
            if (out.checkpoint_fallback_reason.empty()) {
                auto order = opts.orbital_order;
                try {
                    CheckpointReader reader(path, {.nsites = integrals.norb});
                    if (order.empty())
                        order.assign(reader.metadata().identity.orbital_order.begin(),
                                     reader.metadata().identity.orbital_order.end());
                    {
                        OperationRegion detail(OperationDetail::checkpoint_validation);
                        RestartIdentity expected;
                        expected.method = method == MultiRootMethod::state_avg
                                              ? CheckpointMethod::state_avg
                                              : CheckpointMethod::sequential;
                        expected.nroots = opts.nroots;
                        expected.orbital_order.assign(order.begin(), order.end());
                        validate_checkpoint_identity(reader.metadata(), expected, path,
                                                     opts.init_chkp_root);
                        std::vector<PG> irreps;
                        if (order.size() != out.irreps.size())
                            throw ValidationError(
                                "checkpoint identity is incompatible (orbital count): " + path);
                        irreps.reserve(order.size());
                        for (const auto orbital : order)
                            irreps.push_back(out.irreps[orbital]);
                        validate_checkpoint_sector(reader.metadata().irreps,
                                                   reader.metadata().target, irreps, out.target,
                                                   path);
                    }
                    out.checkpoint =
                        reader.read(nullptr, true, opts.init_chkp_root, vm::execution::world());

                } catch (const std::exception& error) {
                    if (!optional)
                        throw;
                    out.checkpoint_fallback_reason += error.what();
                } catch (...) {
                    if (!optional)
                        throw;
                    out.checkpoint_fallback_reason += "unknown checkpoint read failure";
                }
                if (out.checkpoint) {
                    opts.orbital_order = std::move(order);
                    opts.init_chkp = path;
                    opts.init_method = InitMethod::chkp;
                    opts.init_occ.clear();
                    opts.init_ci_deas_excitation_level = DMRGOpts{}.init_ci_deas_excitation_level;
                    opts.warmup_roots = 1U;
                    if (optional && opts.checkpoint_start->max_sweeps) {
                        opts.max_bond_dims = {
                            opts.max_bond_dims[std::min(opts.max_sweeps,
                                                        opts.max_bond_dims.size()) -
                                               1U]};
                        opts.min_bond_dims = {
                            opts.min_bond_dims[std::min(opts.max_sweeps,
                                                        opts.min_bond_dims.size()) -
                                               1U]};
                        opts.max_sweeps =
                            std::min(opts.max_sweeps, *opts.checkpoint_start->max_sweeps);
                        if (opts.checkpoint_start->energy_tol)
                            opts.energy_tol = *opts.checkpoint_start->energy_tol;
                        opts.noise.clear();
                        opts.stability_check = false;
                        opts.extrapolate = {};
                    }
                }
            }
        }
        out.checkpoint_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - checkpoint_started)
                .count();
    }
    opts.checkpoint_start.reset();
    out.wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return out;
}

void validate_common_request_controls(const DMRGOpts& opts) {
    if (opts.checkpoint_start) {
        const auto& start = *opts.checkpoint_start;
        if (start.path.empty() || start.path.find('\0') != std::string::npos)
            throw ValidationError(
                "checkpoint_start.path must be a nonempty path without NUL bytes");
        if (opts.init_method == InitMethod::chkp || opts.chkp.restart)
            throw ValidationError(
                "checkpoint_start requires a fresh initialization method and no restart");
        if (start.max_sweeps && *start.max_sweeps == 0U)
            throw ValidationError("checkpoint_start.max_sweeps must be positive");
        if (start.energy_tol && (!std::isfinite(*start.energy_tol) || *start.energy_tol <= 0.0))
            throw ValidationError("checkpoint_start.energy_tol must be positive and finite");
        if (start.energy_tol && !start.max_sweeps)
            throw ValidationError("checkpoint_start.energy_tol requires max_sweeps");
    }

    if (opts.init_method != InitMethod::random && opts.init_method != InitMethod::occ &&
        opts.init_method != InitMethod::ci_deas && opts.init_method != InitMethod::chkp)
        throw ValidationError("dmrg.init.method must be random, occ, ci_deas or chkp: got " +
                              vm::base::text(static_cast<int>(opts.init_method)));
    if (opts.init_method == InitMethod::chkp) {
        if (opts.init_chkp.empty())
            throw ValidationError(
                "dmrg.init.chkp is required with dmrg.init.method = chkp: it is empty");
        if (opts.init_chkp.find('\0') != std::string::npos)
            throw ValidationError("dmrg.init.chkp path is malformed: NUL byte at offset " +
                                  vm::base::text(opts.init_chkp.find('\0')));
        if (opts.chkp.restart)
            throw ValidationError("input.restart requires default dmrg.init; use either resume or "
                                  "chkp initialization: restart " +
                                  opts.chkp.restart->string() + " and dmrg.init.chkp " +
                                  opts.init_chkp + " are both set");
        if (opts.warmup_roots > 1U)
            throw ValidationError(
                "dmrg.init.method = chkp rejects dmrg.init.warmup.roots > 1: got " +
                vm::base::text(opts.warmup_roots));
        if (opts.init_chkp_root && opts.nroots != 1U)
            throw ValidationError("dmrg.init.chkp_root requires a single-root run: chkp_root " +
                                  vm::base::text(*opts.init_chkp_root) + " with dmrg.roots.count " +
                                  vm::base::text(opts.nroots));
        if (opts.nroots > 1U && opts.excited_method == MultiRootMethod::sequential)
            throw ValidationError("dmrg.init.method = chkp does not support sequential multi-root "
                                  "runs: dmrg.roots.count " +
                                  vm::base::text(opts.nroots) + " with the sequential method");
    } else if (!opts.init_chkp.empty() || opts.init_chkp_root) {
        throw ValidationError(
            "dmrg.init.chkp and dmrg.init.chkp_root require dmrg.init.method = chkp: "
            "dmrg.init.chkp is " +
            (opts.init_chkp.empty() ? std::string("empty") : "\"" + opts.init_chkp + "\"") +
            ", chkp_root " +
            (opts.init_chkp_root ? vm::base::text(*opts.init_chkp_root) : std::string("unset")) +
            ", dmrg.init.method " + vm::base::text(static_cast<int>(opts.init_method)));
    }
    if (opts.init_ci_deas_excitation_level < 0)
        throw ValidationError("dmrg.init.ci_deas_excitation_level must be nonnegative: got " +
                              vm::base::text(opts.init_ci_deas_excitation_level));
    if (opts.init_method != InitMethod::ci_deas &&
        opts.init_ci_deas_excitation_level != DMRGOpts{}.init_ci_deas_excitation_level)
        throw ValidationError(
            "dmrg.init.ci_deas_excitation_level requires dmrg.init.method = ci_deas: level " +
            vm::base::text(opts.init_ci_deas_excitation_level) + " with dmrg.init.method " +
            vm::base::text(static_cast<int>(opts.init_method)));
    if (opts.init_method == InitMethod::ci_deas && (opts.nroots != 1U || opts.warmup_roots != 1U ||
                                                    !opts.weights.empty() || opts.chkp.restart))
        throw ValidationError(
            "dmrg.init.method = ci_deas requires a fresh single-root ground-state "
            "run without state averaging, dmrg.init.warmup.roots > 1 or restart: "
            "dmrg.roots.count " +
            vm::base::text(opts.nroots) + ", warmup roots " + vm::base::text(opts.warmup_roots) +
            ", " + vm::base::text(opts.weights.size()) + " weights, restart " +
            (opts.chkp.restart ? "set" : "unset"));
    if (opts.fiedler_bond_dim && *opts.fiedler_bond_dim == 0U)
        throw ValidationError("system.fiedler_bond_dim must be positive: got 0");
    if (opts.fiedler_bond_dim && !opts.fiedler_order && opts.init_method != InitMethod::ci_deas)
        throw ValidationError("system.fiedler_bond_dim requires Fiedler ordering or CI-DEAS");
    if (opts.chkp.restart && (opts.init_method != InitMethod::random || !opts.init_occ.empty()))
        throw ValidationError("input.restart requires dmrg.init.method = random and no "
                              "dmrg.init.occ: dmrg.init.method " +
                              vm::base::text(static_cast<int>(opts.init_method)) +
                              ", dmrg.init.occ has " + vm::base::text(opts.init_occ.size()) +
                              " entries");
    if (opts.init_method == InitMethod::occ && opts.init_occ.empty())
        throw ValidationError("dmrg.init.occ is required with dmrg.init.method = occ: it is empty");
    if (opts.init_method != InitMethod::occ && !opts.init_occ.empty())
        throw ValidationError("dmrg.init.occ requires dmrg.init.method = occ: dmrg.init.occ has " +
                              vm::base::text(opts.init_occ.size()) +
                              " entries with dmrg.init.method " +
                              vm::base::text(static_cast<int>(opts.init_method)));
    if (opts.warmup_roots == 0U)
        throw ValidationError("dmrg.init.warmup.roots must be positive: got 0");
    if (opts.warmup_sweeps == 0U)
        throw ValidationError("dmrg.init.warmup.sweeps must be positive: got 0");
    if (opts.warmup_bond_dim && *opts.warmup_bond_dim == 0U)
        throw ValidationError("dmrg.init.warmup.bond_dim must be positive: got 0");
    const auto& maximum = opts.max_bond_dims;
    const auto& minimum = opts.min_bond_dims;
    const auto positive = [](const std::vector<std::size_t>& schedule) {
        return !schedule.empty() && std::none_of(schedule.begin(), schedule.end(),
                                                 [](std::size_t value) { return value == 0U; });
    };
    if (!positive(maximum))
        throw ValidationError("dmrg.bond_dims.max must contain positive entries: got " +
                              vm::base::list(maximum));
    if (!positive(minimum))
        throw ValidationError("dmrg.bond_dims.min must contain positive entries: got " +
                              vm::base::list(minimum));
    // Both schedules repeat their last entry, so comparing up to the longer covers every sweep.
    for (std::size_t sweep = 0U; sweep < std::max(maximum.size(), minimum.size()); ++sweep)
        if (minimum[std::min(sweep, minimum.size() - 1U)] >
            maximum[std::min(sweep, maximum.size() - 1U)])
            throw ValidationError(
                "dmrg.bond_dims.min must not exceed dmrg.bond_dims.max in any sweep: sweep " +
                vm::base::text(sweep) + " has min " +
                vm::base::text(minimum[std::min(sweep, minimum.size() - 1U)]) + " above max " +
                vm::base::text(maximum[std::min(sweep, maximum.size() - 1U)]));
    if (opts.max_sweeps == 0U)
        throw ValidationError("dmrg.sweeps.max must be positive: got 0");
    if (!std::isfinite(opts.energy_tol) || opts.energy_tol <= 0.0)
        throw ValidationError("dmrg.sweeps.energy_tol must be finite and positive: got " +
                              vm::base::text(opts.energy_tol));
    if (!std::isfinite(opts.discarded_weight_cutoff) || opts.discarded_weight_cutoff < 0.0 ||
        opts.discarded_weight_cutoff > 1.0)
        throw ValidationError(
            "dmrg.bond_dims.discarded_weight_cutoff must be finite and in [0,1]: got " +
            vm::base::text(opts.discarded_weight_cutoff));
    if (opts.davidson_max_iterations == 0U ||
        opts.davidson_max_iterations > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw ValidationError("dmrg.davidson.max_iterations is outside the supported range: got " +
                              vm::base::text(opts.davidson_max_iterations) + ", expected 1 to " +
                              vm::base::text(std::numeric_limits<int>::max()));
    if (!std::isfinite(opts.davidson_tol) || opts.davidson_tol <= 0.0)
        throw ValidationError("dmrg.davidson.tol must be finite and positive: got " +
                              vm::base::text(opts.davidson_tol));
    for (std::size_t sweep = 0U; sweep < opts.noise.size(); ++sweep)
        if (!std::isfinite(opts.noise[sweep]) || opts.noise[sweep] < 0.0)
            throw ValidationError(
                "dmrg.sweeps.noise prefactors must be finite and nonnegative: entry " +
                vm::base::text(sweep) + " is " + vm::base::text(opts.noise[sweep]));
    if (const auto& points = opts.extrapolate.bond_dims; !points.empty()) {
        if (opts.extrapolate.automatic)
            throw ValidationError("dmrg.extrapolation.bond_dims is either \"auto\" or a list of "
                                  "bond dims: both are given (" +
                                  vm::base::text(points.size()) + " listed bond dims)");
        if (points.size() < 2U)
            throw ValidationError(
                "dmrg.extrapolation.bond_dims needs at least two bond dims: got " +
                vm::base::text(points.size()));
        for (std::size_t point = 0U; point < points.size(); ++point)
            if (points[point] == 0U || (point > 0U && points[point] >= points[point - 1U]))
                throw ValidationError(
                    "dmrg.extrapolation.bond_dims entries must be positive and "
                    "strictly decreasing: entry " +
                    vm::base::text(point) + " is " + vm::base::text(points[point]) +
                    (point > 0U ? " after " + vm::base::text(points[point - 1U]) : std::string()));
        if (points.front() >= maximum.back())
            throw ValidationError("dmrg.extrapolation.bond_dims entries must lie below the final "
                                  "dmrg.bond_dims.max entry: largest entry " +
                                  vm::base::text(points.front()) + ", final maximum " +
                                  vm::base::text(maximum.back()));
    }
}

void validate_fcidump_source(const FcidumpSource& source) {
    std::visit(
        [](const auto& value) {
            if (value.value.empty())
                throw ValidationError(std::string("FCIDUMP source is empty: ") +
                                      (std::is_same_v<std::decay_t<decltype(value)>, FcidumpPath>
                                           ? "the path"
                                           : "the text"));
            if constexpr (std::is_same_v<std::decay_t<decltype(value)>, FcidumpPath>) {
                if (value.value.native().find('\0') != std::filesystem::path::string_type::npos)
                    throw ValidationError("FCIDUMP path contains an embedded NUL: at offset " +
                                          vm::base::text(value.value.native().find('\0')));
            } else if (value.value.find('\0') != std::string::npos) {
                throw ValidationError("FCIDUMP text contains an embedded NUL: at offset " +
                                      vm::base::text(value.value.find('\0')));
            }
        },
        source);
}

void validate_order(std::span<const std::size_t> order, std::size_t count) {
    if (order.empty())
        return;
    if (order.size() != count)
        throw ValidationError(
            "orbital order length must equal NORB: " + vm::base::text(order.size()) +
            " entries, NORB " + vm::base::text(count));
    std::vector<bool> seen(count, false);
    for (const auto index : order) {
        if (index >= count || seen[index])
            throw ValidationError(
                "orbital order must be a permutation: index " + vm::base::text(index) +
                (index >= count ? " is out of range for NORB " + vm::base::text(count)
                                : " appears more than once"));
        seen[index] = true;
    }
}

} // namespace vibemaquis::dmrg_detail

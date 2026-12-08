// dryrun: a recorded sweep's bonds (a ledger: each bond's MPS sector dimensions at every cut)
// replayed through PlannedSweep on a backend that only plans. The same planners as the GPU
// backend size every step's and action's share on `devices` GPUs; per bond it prints each GPU's
// needs beside the states it holds, against a GPU's memory less explicit cuBLAS workspaces.
//
// With --dump DIR it also writes the census: per bond a line of census.jsonl (sizes, FLOPs per
// phase and device, live memory and pre-sum traffic) and the bound planner words
// (a<bond>.bin and s<bond>.bin).
//
// A case never run has no ledger: --bond-dim D replays one rightward sweep whose every bond has
// the default initial MPS's sector dimensions at cap D (the solver's make_charge_legal_bonds), for
// the FCIDUMP's electrons and point group, --spin-twice (default: its MS2) and --irrep (default 1).
//
// Measurement: dryrun --fcidump F --restart CHECKPOINT --measure rdm12|rdm3|rdm3_fock
//              [--fock-diagonal e1,e2,...] [--devices N] [--gpu-gb X]
//
// Usage: dryrun --fcidump F (--ledger L | --bond-dim D [--spin-twice S] [--irrep I]) [--devices 4]
//        [--gpu-gb 102.0] [--threads 32] [--dump DIR] [--census-bonds 30,36]
#include "dmrg/backend/planning_backend.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <yaml-cpp/yaml.h>

using namespace vibemaquis;
using namespace vibemaquis::planning;
namespace plan = vibemaquis::plan;

namespace {
struct Line {
    std::size_t first = 0U;
    bool rightward = true;
    std::vector<ReducedIndex> cuts;
};

ReducedIndex parse_cut(const YAML::Node& node) {
    ReducedIndex index;
    for (const auto& sector : node)
        index.insert(
            ReducedCharge{sector[0].as<int>(), sector[1].as<int>(), PG{sector[2].as<unsigned>()}},
            sector[3].as<std::size_t>());
    return index;
}

std::string option(int argc, char** argv, const std::string& name, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i)
        if (argv[i] == name)
            return argv[i + 1];
    return fallback;
}

} // namespace

int replay(int argc, char** argv) try {
    const auto fcidump = option(argc, argv, "--fcidump", "");
    const auto ledger = option(argc, argv, "--ledger", "");
    const auto restart = option(argc, argv, "--restart", "");
    const auto measure = option(argc, argv, "--measure", "");
    const auto bond_dim = std::stoull(option(argc, argv, "--bond-dim", "0"));
    const Word devices = std::stoull(option(argc, argv, "--devices", "4"));
    const double gpu = std::stod(option(argc, argv, "--gpu-gb", "102.005")) / gb;
    const auto threads = std::stoull(option(argc, argv, "--threads", "32"));
    const double host = std::stod(option(argc, argv, "--host-gb", "340")) / gb;
    const auto dump = option(argc, argv, "--dump", "");
    // --census-bonds a,b,...: dump only these bonds (all are replayed).
    std::set<std::size_t> census_bonds;
    {
        const auto text = option(argc, argv, "--census-bonds", "");
        for (std::size_t at = 0U; at < text.size();) {
            const auto end = text.find(',', at);
            census_bonds.insert(std::stoull(text.substr(at, end - at)));
            if (end == std::string::npos)
                break;
            at = end + 1U;
        }
    }
    if (devices == 0U || !std::isfinite(gpu) || gpu <= 0.0 ||
        gpu >= double(std::numeric_limits<Word>::max()))
        throw std::invalid_argument("devices and GPU capacity must be positive and representable");
    const auto gpu_bytes = static_cast<Word>(std::round(gpu));
    if (!restart.empty() || !measure.empty()) {
        if (fcidump.empty() || restart.empty() || !ledger.empty() || bond_dim != 0U ||
            (measure != "rdm12" && measure != "rdm3" && measure != "rdm3_fock"))
            throw std::invalid_argument("usage: dryrun --fcidump F --restart CHECKPOINT "
                                        "--measure (rdm12|rdm3|rdm3_fock) [--fock-diagonal "
                                        "e1,e2,...] [--devices N] [--gpu-gb X]");
        const auto wf = load_wf(restart, 0U);
        const auto snapshot = detail::WFAccess::snapshot(wf);
        const auto& state = std::get<dmrg_detail::Su2RetainedState>(snapshot.state());
        auto parsed = dmrg_detail::parse_fcidump_file(fcidump);
        auto integrals = dmrg_detail::permute_integrals(std::move(parsed.integrals),
                                                        snapshot.metadata().internal_to_original);
        DMRGOpts opts{FcidumpText{""},
                      Su2Sector{state.target.spin_twice, int(state.target.point_group.irrep) + 1}};
        const auto irreps = dmrg_detail::normalize_and_validate(opts, integrals);
        if (irreps != state.irreps || integrals.nelec != state.target.particle_number)
            throw std::invalid_argument("FCIDUMP and checkpoint orbitals/electrons do not match");
        std::vector<double> energies;
        const auto diagonal = option(argc, argv, "--fock-diagonal", "");
        if (measure == "rdm3_fock") {
            std::istringstream input(diagonal);
            for (std::string value; std::getline(input, value, ',');) {
                std::size_t end = 0;
                const auto e = std::stod(value, &end);
                if (end != value.size() || !std::isfinite(e))
                    throw std::invalid_argument("Fock diagonal must contain finite numbers");
                energies.push_back(e);
            }
            if (energies.size() != wf.norbitals())
                throw std::invalid_argument(
                    "rdm3_fock requires one Fock diagonal entry per orbital");
        } else if (!diagonal.empty())
            throw std::invalid_argument("--fock-diagonal requires --measure rdm3_fock");
        PlanningBackend backend(devices, gpu_bytes / sizeof(double) / 16U,
                                std::size_t(host / double(devices)));
        backend.replay = true;
        backend.verbose = true;
        backend.capacity = gpu_bytes > PlanningBackend::lane_residents
                               ? gpu_bytes - PlanningBackend::lane_residents
                               : 0U;
        std::cerr << "capacity excludes 33 x 32 MiB cuBLAS workspaces; other library residents "
                     "(NCCL, cuSOLVER, cuBLAS handles) "
                     "are uncalibrated: reported capacity is an upper bound\n";
        const std::array<measurement_detail::SweepPair, 1> pairs{{{&wf, &wf}}};
        (void)measurement_detail::rdm_densities(pairs, measure == "rdm12" ? 3U : 0U,
                                                measure != "rdm12", energies,
                                                {.cpu_threads = threads}, false, nullptr, &backend);
        return backend.report() ? 0 : 1;
    }
    if (fcidump.empty() || ledger.empty() == (bond_dim == 0U))
        throw std::invalid_argument("usage: dryrun --fcidump F (--ledger L | --bond-dim D "
                                    "[--spin-twice S] [--irrep I]) [--devices 4] [--gpu-gb 102.0] "
                                    "[--threads 32]");
    // The ledger's first route: its target and the first sweep's bonds.
    std::ifstream in(ledger);
    ReducedCharge target{};
    std::vector<std::size_t> order;
    std::vector<Line> lines;
    for (std::string text; !ledger.empty() && std::getline(in, text);) {
        if (text.empty())
            continue;
        const auto node = YAML::Load(text);
        const auto kind = node["kind"].as<std::string>();
        if (kind == "header") {
            if (!lines.empty())
                break;
            const auto t = node["target"];
            target = {t[0].as<int>(), t[1].as<int>(), PG{t[2].as<unsigned>()}};
            if (!node["orbital_order"].IsNull())
                order = node["orbital_order"].as<std::vector<std::size_t>>();
        } else if (kind == "bond" && node["sweep"].as<std::size_t>() == 0U) {
            Line line;
            line.first = node["first"].as<std::size_t>();
            line.rightward = node["rightward"].as<bool>();
            for (const auto& cut : node["cuts"])
                line.cuts.push_back(parse_cut(cut));
            lines.push_back(std::move(line));
        }
    }
    if (!ledger.empty() && lines.empty())
        throw std::runtime_error("ledger has no bonds");
    // The problem as the solver builds it.
    auto parsed = dmrg_detail::parse_fcidump_file(fcidump);
    auto integrals = dmrg_detail::permute_integrals(std::move(parsed.integrals), order);
    if (ledger.empty())
        target.spin_twice =
            std::stoi(option(argc, argv, "--spin-twice", std::to_string(integrals.ms2)));
    DMRGOpts opts{FcidumpText{""},
                  Su2Sector{target.spin_twice, std::stoi(option(argc, argv, "--irrep", "1"))}};
    const auto irreps = dmrg_detail::normalize_and_validate(opts, integrals);
    if (ledger.empty()) // as the solver: after normalization
        target = {target.spin_twice, integrals.nelec, dmrg_detail::target_point_group(opts.sector)};
    auto executor = std::make_shared<vm::execution::TaskExecutor>(threads);
    const auto terms = lower_integrals(integrals, irreps, executor.get());
    auto coefficients = std::make_shared<BoundaryCoefficientPlan>(irreps, terms, executor);
    std::vector<ReducedIndex> physical;
    for (const auto irrep : irreps)
        physical.push_back(LocalAlgebra(irrep).physical_index());
    // shortcut: every bond keeps the initial sector dimensions, but a real sweep concentrates D
    // in fewer, larger sectors (coronene D6000: 38 sectors up to 832 where this has 91 up to 435),
    // so GPU needs come out low (its tightest bond 38 GB where the run's ledger gives 47 GB);
    // replay a ledger once the case has run.
    if (ledger.empty()) {
        const auto cuts = make_charge_legal_bonds(physical, target, bond_dim);
        for (std::size_t first = 0U; first + 1U < physical.size(); ++first)
            lines.push_back({.first = first, .rightward = true, .cuts = cuts});
    }
    const auto site_of = [&](const Line& line, std::size_t s) {
        return MpsTensor::from_exact_bonds(physical[s], line.cuts[s], line.cuts[s + 1U]);
    };
    std::vector<MpsTensor> sites;
    for (std::size_t s = 0U; s < physical.size(); ++s)
        sites.push_back(site_of(lines.front(), s));
    std::cerr << "dryrun: " << lines.size() << " bonds, " << terms.size() << " terms\n";
    // A chunk's scratch is a sixteenth of a GPU (the GPU backend's rule).
    const auto chunk = gpu_bytes / sizeof(double) / 16U;
    // One physical node: all simulated GPU stores share --host-gb.
    auto owned =
        std::make_unique<PlanningBackend>(devices, chunk, std::size_t(host / double(devices)));
    auto& backend = *owned;
    backend.replay = true;
    backend.capacity = gpu_bytes > PlanningBackend::lane_residents
                           ? gpu_bytes - PlanningBackend::lane_residents
                           : 0;
    backend.dump = dump;
    std::ofstream census;
    if (!dump.empty()) {
        census.open(dump + "/census.jsonl");
        if (!census)
            throw std::runtime_error("cannot open census output directory: " + dump);
    }
    PlannedSweep sweep(coefficients, irreps, terms, sites, *owned, lines.front().rightward,
                       executor);
    sweep.start_sweep(sites, lines.front().rightward);
    // A GPU less its explicitly allocated cuBLAS lane workspaces (33 x 32 MiB).
    const double room = double(gpu_bytes) - double(PlanningBackend::lane_residents);
    std::printf("bond | action + solve need per GPU (GB) + states | step live per GPU | "
                "worst fit (GB spare) | unused pack fields, owned mixes, planner transient on the "
                "worst GPU | live stored, in host memory, in files (GB)\n");
    double tightest = room, host_most = 0.0, disk_most = 0.0;
    for (std::size_t i = 0U; i < lines.size(); ++i) {
        const auto& line = lines[i];
        const auto first = line.first;
        sites[first] = site_of(line, first);
        sites[first + 1U] = site_of(line, first + 1U);
        const Su2PairCoupledBasis basis(TwoSiteTensor(sites[first], sites[first + 1U]));
        backend.bond = i;
        const bool selected = census_bonds.empty() || census_bonds.count(i) != 0U;
        backend.dump = selected ? dump : std::string();
        backend.skip = !selected;
        backend.fields.str("");
        backend.stored_now = backend.expanded_from = backend.expanded_to = 0U;
        sweep.prepare(first, line.rightward, basis);
        const double states =
            double(*std::max_element(backend.action_states.begin(), backend.action_states.end()));
        std::size_t worst = 0U;
        for (Word d = 1; d < devices; ++d)
            if (backend.action_peak[d] > backend.action_peak[worst])
                worst = d;
        const double action_spare =
            room - double(backend.action_states[worst]) - double(backend.action_need[worst]);
        // The step after the split: its isometry's shape is the next bond's.
        const auto& next = i + 1U < lines.size() ? lines[i + 1U] : line;
        sites[first] = site_of(next, first);
        sites[first + 1U] = site_of(next, first + 1U);
        sweep.advance(sites, first, line.rightward);
        if (!selected) // replayed only: its zero needs would pass any fit
            continue;
        const auto step_most =
            *std::max_element(backend.step_peak.begin(), backend.step_peak.end());
        const double step_spare = room - double(step_most);
        tightest = std::min({tightest, action_spare, step_spare});
        // Stored states: each GPU's in memory while its share of the budget allowed, else in files.
        const auto held = backend.stored_bytes();
        const double live = double(held.live);
        if (census.is_open() && !backend.dump.empty()) {
            std::size_t dimension = 0U;
            for (const auto& sector : line.cuts[first + 1U].sectors())
                dimension += sector.reduced_dimension;
            census << "{\"bond\":" << i << ",\"first\":" << first
                   << ",\"rightward\":" << (line.rightward ? "true" : "false")
                   << ",\"middle_dimension\":" << dimension
                   << ",\"stored_written\":" << backend.stored_now
                   << ",\"stored_read\":" << backend.expanded_from
                   << ",\"expanded\":" << backend.expanded_to << ",\"live_stored\":" << live
                   << ",\"stored_in_memory\":" << held.memory
                   << ",\"stored_in_files\":" << held.files << backend.fields.str()
                   << ",\"step_pool_peak_per_device\":[";
            for (Word d = 0; d < devices; ++d)
                census << (d ? "," : "") << backend.step_peak[d];
            census << "]}\n";
            census.flush();
        }
        const double on_host = double(held.memory), on_disk = double(held.files);
        host_most = std::max(host_most, on_host);
        disk_most = std::max(disk_most, on_disk);
        std::printf("%3zu |", first);
        for (const auto n : backend.action_need)
            std::printf(" %5.1f", n * gb);
        std::printf(" + %5.1f |", states * gb);
        for (const auto n : backend.step_peak)
            std::printf(" %5.1f", n * gb);
        std::printf(" | %6.1f | %5.1f %5.1f %5.1f %5.1f | %6.1f %6.1f %6.1f\n",
                    std::min(action_spare, step_spare) * gb, backend.packed_left[worst] * gb,
                    backend.packed_right[worst] * gb, backend.mix[worst] * gb,
                    backend.scratch[worst] * gb, live * gb, on_host * gb, on_disk * gb);
        std::fflush(stdout);
    }
    std::printf("tightest bond spare %.1f GB (negative: does not fit)%s; stored states %.1f GB in "
                "all; at most %.1f GB in host memory (of %.0f GB) and %.1f GB in files\n",
                tightest * gb, census_bonds.empty() ? "" : " over the --census-bonds bonds only",
                backend.stored * gb, host_most * gb, host * gb, disk_most * gb);
    std::cout << "{\"pool_peak_bytes_per_gpu\":" << json_list(backend.peak);
    {
        std::cout << ",\"peak_snapshots\":[";
        for (Word d = 0; d < devices; ++d) {
            const auto& snapshot = backend.peak_snapshots.at(d);
            std::cout << (d ? "," : "") << "{\"bond\":" << snapshot.bond
                      << ",\"phase\":" << std::quoted(snapshot.phase) << ",\"components\":{";
            bool first = true;
            for (const auto& [name, values] : snapshot.components) {
                std::cout << (first ? "" : ",") << std::quoted(name) << ':' << json_list(values);
                first = false;
            }
            std::cout << "}}";
        }
        std::cout << ']';
    }
    std::cout << "}\n";
    return tightest < 0.0 ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << "dryrun: " << e.what() << "\n";
    return 2;
}

int main(int argc, char** argv) {
    return replay(argc, argv);
}

#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr double expected_energy = -75.55289529246119;
constexpr std::size_t requested_bond_dimension = 500U;
constexpr std::size_t exact_bond_dimension = 126U;
constexpr std::size_t sweeps = 4U;
const std::vector<std::size_t> expected_capacities{3U, 10U, 35U, 126U, 35U, 10U, 3U};
const std::vector<unsigned> expected_orbital_irreps(8U, 1U);

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: vibemaquis_cas88_result_check FCIDUMP RESULT_YAML PROGRESS_JSONL\n";
        return 2;
    }

    std::ofstream progress(argv[3], std::ios::app);
    if (!progress) {
        std::cerr << "cannot open progress output: " << argv[3] << '\n';
        return 2;
    }

    vibemaquis::DMRGOpts opts{vibemaquis::FcidumpPath{argv[1]}, vibemaquis::Su2Sector{0}};
    opts.max_bond_dims = {requested_bond_dimension};
    // Two exact round trips of one fixed trajectory (convergence compares sweeps a round trip
    // apart): no noise sweeps and no stability sweep.
    opts.max_sweeps = sweeps;
    opts.noise = {};
    opts.stability_check = false;
    opts.energy_tol = 1.0e-10;
    opts.discarded_weight_cutoff = 0.0;
    opts.davidson_max_iterations = 96;
    opts.davidson_tol = 1.0e-12;
    opts.progress_callback = [&](const auto& event) {
        progress << vibemaquis::progress_event_to_json(event) << '\n';
        progress.flush();
        if (!progress)
            throw std::runtime_error("failed to write CAS(8,8) gate progress");
    };

    const auto result = vibemaquis::run(opts);
    if (result.roots.size() != 1U) {
        std::cerr << "CAS(8,8) solve did not return one root\n";
        return 1;
    }
    const auto& root = result.roots.front();
    const auto result_yaml = vm::io::dmrg_result_to_yaml(result);
    std::cout << result_yaml;
    std::ofstream artifact(argv[2], std::ios::trunc);
    if (!artifact) {
        std::cerr << "cannot open result artifact: " << argv[2] << '\n';
        return 2;
    }
    artifact << result_yaml;
    artifact.close();
    if (!artifact) {
        std::cerr << "failed to write result artifact: " << argv[2] << '\n';
        return 2;
    }

    std::vector<std::size_t> capacities(expected_capacities.size(), 0U);
    bool update_contract = root.updates.size() == sweeps * 7U;
    for (std::size_t index = 0; index < root.updates.size(); ++index) {
        const auto& update = root.updates[index];
        if (update.bond_index >= capacities.size()) {
            update_contract = false;
            continue;
        }
        const auto sweep_index = index / 7U;
        const auto position = index % 7U;
        const bool left_to_right = sweep_index % 2U == 0U;
        const auto expected_direction = left_to_right ? vibemaquis::SweepDirection::left_to_right
                                                      : vibemaquis::SweepDirection::right_to_left;
        const auto expected_bond = left_to_right ? position : 6U - position;
        capacities[update.bond_index] =
            std::max(capacities[update.bond_index], update.retained_bond_dimension);
        update_contract = update_contract && update.sweep_index == sweep_index &&
                          update.direction == expected_direction &&
                          update.bond_index == expected_bond &&
                          update.requested_bond_dimension == requested_bond_dimension &&
                          update.nsolves == 1U && update.physical_h_napplies >= 2U &&
                          update.discarded_weight == 0.0 && update.discarded_fraction == 0.0;
    }
    bool sweep_contract = root.sweeps.size() == sweeps;
    for (std::size_t index = 0; index < root.sweeps.size(); ++index) {
        const auto& sweep = root.sweeps[index];
        sweep_contract = sweep_contract && sweep.sweep_index == index &&
                         sweep.requested_bond_dimension == requested_bond_dimension &&
                         sweep.nupdates == 7U && sweep.maximum_discarded_weight == 0.0;
    }

    const auto effective_bond =
        capacities.empty() ? 0U : *std::max_element(capacities.begin(), capacities.end());
    const bool input_gate =
        result.input.nsites == 8U && result.input.header_nelec == 8 &&
        result.input.header_ms2 == 0 && result.input.orbital_irreps == expected_orbital_irreps &&
        result.input.orbital_order == std::vector<std::size_t>{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
    const bool physical_gate = vibemaquis::succeeded(result.status) && root.energy && root.norm &&
                               std::abs(*root.energy - expected_energy) <= 1.0e-6 &&
                               std::abs(*root.norm - 1.0) <= 1.0e-9;
    const bool capacity_gate =
        capacities == expected_capacities && effective_bond == exact_bond_dimension;
    if (!input_gate || !physical_gate || !update_contract || !sweep_contract || !capacity_gate) {
        std::cerr << "CAS(8,8) result check failed: requested_D=" << requested_bond_dimension
                  << " effective_D=" << effective_bond << " exact_D=" << exact_bond_dimension
                  << " capacities=";
        for (const auto capacity : capacities)
            std::cerr << capacity << ',';
        std::cerr << " updates=" << root.updates.size() << '\n';
        return 1;
    }
    return 0;
}

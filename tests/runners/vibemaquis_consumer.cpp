#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

// Exact fixed-D gate through the public API: two round trips of one trajectory at a bond
// dimension that holds the whole active space, checked against the FCI energy and the exact
// bond capacities.
int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: vibemaquis_consumer FCIDUMP EXPECTED_ENERGY BOND_DIMENSION "
                     "CAPACITY[,CAPACITY...] [reordered]\n";
        return 2;
    }
    vibemaquis::DMRGOpts opts{vibemaquis::FcidumpPath{argv[1]}, vibemaquis::Su2Sector{0}};
    if (opts.execution.backend != vibemaquis::Backend::CPU || !opts.execution.gpu_devices.empty())
        return 2;
    const double expected_energy = std::strtod(argv[2], nullptr);
    opts.max_bond_dims = {static_cast<std::size_t>(std::strtoull(argv[3], nullptr, 10))};
    std::vector<std::size_t> expected_capacities;
    std::istringstream list(argv[4]);
    for (std::string item; std::getline(list, item, ',');)
        expected_capacities.push_back(static_cast<std::size_t>(std::stoull(item)));
    if (argc == 6) {
        if (std::string_view(argv[5]) != "reordered")
            return 2;
        opts.orbital_order = {0U, 2U, 1U, 3U};
    }
    // Convergence compares sweeps a round trip apart: no noise sweeps and no stability sweep.
    opts.max_sweeps = 4U;
    opts.noise = {};
    opts.stability_check = false;
    opts.energy_tol = 1.0e-10;
    opts.discarded_weight_cutoff = 0.0;
    opts.davidson_max_iterations = 96U;
    opts.davidson_tol = 1.0e-12;

    const auto result = vibemaquis::run(opts);
    if (result.roots.size() != 1U)
        return 1;
    const auto& root = result.roots.front();
    if (root.energy)
        std::cout << "{\"energy\":" << *root.energy << "}\n";
    std::vector<std::size_t> capacities(expected_capacities.size(), 0U);
    bool updates_valid = root.updates.size() == opts.max_sweeps * capacities.size();
    for (const auto& update : root.updates) {
        if (update.bond_index >= capacities.size())
            return 1;
        capacities[update.bond_index] =
            std::max(capacities[update.bond_index], update.retained_bond_dimension);
        updates_valid = updates_valid && update.nsolves == 1U && update.physical_h_napplies >= 2U &&
                        update.discarded_weight == 0.0 && update.discarded_fraction == 0.0;
    }
    return vibemaquis::succeeded(result.status) && root.energy && root.norm &&
                   std::abs(*root.energy - expected_energy) <= 1.0e-10 &&
                   std::abs(*root.norm - 1.0) <= 1.0e-10 && updates_valid &&
                   capacities == expected_capacities
               ? 0
               : 1;
}

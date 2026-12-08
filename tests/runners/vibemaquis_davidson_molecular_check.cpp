#include "dmrg/run/scalar_solver.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

struct GateCase {
    int electrons = 0;
    std::size_t nsites = 0U;
    std::size_t capacity = 0U;
    double expected_energy = 0.0;
    double tolerance = 0.0;
    std::vector<std::size_t> retained_capacities;
    std::vector<std::size_t> orbital_order;
    std::size_t max_sweeps = 0U;
};

bool select_case(std::string_view name, GateCase& gate) {
    if (name == "cas44" || name == "cas44-reordered") {
        gate = {4, 4U, 10U, -75.4361018847224, 1.0e-10, {3U, 10U, 3U}, {}, 4U};
        if (name == "cas44-reordered")
            gate.orbital_order = {0U, 2U, 1U, 3U};
        return true;
    }
    if (name == "cas66") {
        gate = {6, 6U, 35U, -75.53747862315619, 1.0e-9, {3U, 10U, 35U, 10U, 3U}, {}, 4U};
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: vibemaquis_davidson_molecular_check "
                     "{cas44|cas44-reordered|cas66} FCIDUMP\n";
        return 2;
    }
    GateCase gate;
    if (!select_case(argv[1], gate)) {
        std::cerr << "unknown Davidson molecular gate case\n";
        return 2;
    }

    const vibemaquis::FcidumpSource source = vibemaquis::FcidumpPath{argv[2]};
    vibemaquis::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    request.orbital_order = gate.orbital_order;
    request.max_bond_dims = {gate.capacity};
    request.max_sweeps = gate.max_sweeps;

    request.energy_tol = 1.0e-10;
    request.discarded_weight_cutoff = 0.0;
    request.davidson_max_iterations = 96U;
    request.davidson_tol = 1.0e-12;

    request.source = source;
    const auto result = vibemaquis::run(request);
    const auto& root = result.roots.front();
    if (root.energy)
        std::cout << "energy=" << *root.energy << '\n';

    const std::size_t updates_per_sweep = gate.nsites - 1U;
    bool sweep_contract = !root.sweeps.empty();
    for (const auto& sweep : root.sweeps)
        sweep_contract = sweep_contract && sweep.nupdates == updates_per_sweep &&
                         sweep.requested_bond_dimension == gate.capacity &&
                         sweep.maximum_discarded_weight == 0.0;
    sweep_contract =
        sweep_contract && root.updates.size() == updates_per_sweep * root.sweeps.size();

    std::vector<std::size_t> observed_capacities(gate.nsites - 1U, 0U);
    std::size_t apply_sum = 0U;
    bool update_contract = !root.updates.empty();
    for (std::size_t i = 0; i < root.updates.size(); ++i) {
        const auto& update = root.updates[i];
        if (update.bond_index >= observed_capacities.size()) {
            update_contract = false;
            continue;
        }
        observed_capacities[update.bond_index] =
            std::max(observed_capacities[update.bond_index], update.retained_bond_dimension);
        apply_sum += update.physical_h_napplies;
        update_contract =
            update_contract && update.nsolves == 1U &&
            update.requested_bond_dimension == gate.capacity &&
            update.retained_bond_dimension == gate.retained_capacities[update.bond_index] &&
            update.local_niterations.has_value() && update.physical_h_napplies > 0U &&
            update.discarded_weight == 0.0 && update.discarded_fraction == 0.0 &&
            std::isfinite(update.independent_residual_norm) &&
            update.independent_residual_norm <= request.davidson_tol;
    }
    update_contract = update_contract && observed_capacities == gate.retained_capacities &&
                      root.physical_h_napplies == apply_sum;

    const bool physical_contract =
        vibemaquis::succeeded(result.status) && root.energy && root.norm &&
        std::abs(*root.energy - gate.expected_energy) <= gate.tolerance &&
        std::abs(*root.norm - 1.0) <= gate.tolerance;

    if (!physical_contract || !sweep_contract || !update_contract) {
        std::cerr << "Davidson molecular gate failed: case=" << argv[1]
                  << " sweeps=" << root.sweeps.size() << " updates=" << root.updates.size()
                  << " Davidson=" << root.local_niterations.value_or(0U)
                  << " applies=" << root.physical_h_napplies << " capacities=";
        for (const auto value : observed_capacities)
            std::cerr << value << ',';
        std::cerr << '\n';
        return 1;
    }
    return 0;
}

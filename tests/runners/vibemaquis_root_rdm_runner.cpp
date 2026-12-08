#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace api = vibemaquis;

int main(int argc, char** argv) try {
    if (argc != 5)
        throw std::invalid_argument(
            "usage: vibemaquis_root_rdm_runner FCIDUMP NROOTS sequential|state_avg SPIN_TWICE");

    api::DMRGOpts opts{api::FcidumpPath{argv[1]}, api::Su2Sector{std::atoi(argv[4])}};
    opts.nroots = std::strtoull(argv[2], nullptr, 10);
    opts.excited_method = std::string_view(argv[3]) == "state_avg"
                              ? api::MultiRootMethod::state_avg
                              : api::MultiRootMethod::sequential;
    opts.max_bond_dims = {16U};
    opts.max_sweeps = 12U;
    opts.energy_tol = 1.0e-10;
    opts.davidson_max_iterations = 96U;
    opts.davidson_tol = 1.0e-11;

    const auto result = api::run(opts);
    if (!api::succeeded(result.status))
        throw std::runtime_error(result.message);

    std::cout << std::setprecision(17) << "{\"roots\":[";
    for (std::size_t i = 0U; i < result.roots.size(); ++i) {
        if (i != 0U)
            std::cout << ',';
        const auto& root = result.roots[i];
        const auto measured = api::rdm12(*root.wf);
        std::cout << "{\"energy\":" << *root.energy << ",\"one\":[";
        for (std::size_t value = 0U; value < measured.rdm1.values().size(); ++value) {
            if (value != 0U)
                std::cout << ',';
            std::cout << measured.rdm1.values()[value];
        }
        std::cout << "],\"two\":[";
        for (std::size_t value = 0U; value < measured.rdm2.values().size(); ++value) {
            if (value != 0U)
                std::cout << ',';
            std::cout << measured.rdm2.values()[value];
        }
        std::cout << "]}";
    }
    const auto print_tensor = [](const api::DenseRDMTensor& tensor) {
        std::cout << '[';
        for (std::size_t value = 0U; value < tensor.values().size(); ++value) {
            if (value != 0U)
                std::cout << ',';
            std::cout << tensor.values()[value];
        }
        std::cout << ']';
    };
    const auto equal = api::rdm12(result);
    std::vector<double> unequal_weights(result.roots.size());
    for (std::size_t root = 0U; root < unequal_weights.size(); ++root)
        unequal_weights[root] = static_cast<double>(root + 1U);
    const auto unequal = api::rdm12(result, unequal_weights);
    std::vector<double> probe_weights(result.roots.size(), 0.0);
    probe_weights[0U] = probe_weights[1U] = 1.0;
    const auto probe = api::rdm12(result, probe_weights);
    std::cout << "],\"equal\":{\"one\":";
    print_tensor(equal.rdm1);
    std::cout << ",\"two\":";
    print_tensor(equal.rdm2);
    std::cout << "},\"unequal\":{\"weights\":[";
    for (std::size_t root = 0U; root < unequal_weights.size(); ++root) {
        if (root != 0U)
            std::cout << ',';
        std::cout << unequal_weights[root];
    }
    std::cout << "],\"one\":";
    print_tensor(unequal.rdm1);
    std::cout << ",\"two\":";
    print_tensor(unequal.rdm2);
    std::cout << "},\"incoherent_probe\":{\"one\":";
    print_tensor(probe.rdm1);
    std::cout << ",\"two\":";
    print_tensor(probe.rdm2);
    std::cout << "}}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

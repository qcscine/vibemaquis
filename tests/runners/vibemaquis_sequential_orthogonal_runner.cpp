#include "dmrg/run/multi_root_engine.hpp"
#include "vibemaquis/dmrg.hpp"

#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <system_error>

namespace {

std::size_t parse_size(std::string_view text) {
    std::size_t value = 0U;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("invalid integer argument");
    return value;
}

// ru_maxrss is KiB on Linux and bytes on macOS.
long peak_rss_kib(const rusage& usage) {
#if defined(__APPLE__)
    return usage.ru_maxrss / 1024;
#else
    return usage.ru_maxrss;
#endif
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 4)
        throw std::invalid_argument(
            "usage: vibemaquis_sequential_orthogonal_runner FCIDUMP su2 NROOTS");
    const vibemaquis::FcidumpSource source = vibemaquis::FcidumpPath{argv[1]};
    vibemaquis::DMRGOpts request{vibemaquis::FcidumpText{""}, vibemaquis::Su2Sector{0}};
    request.max_bond_dims = {16U};

    request.max_sweeps = 8U;
    request.energy_tol = 1.0e-10;
    request.discarded_weight_cutoff = 0.0;
    request.davidson_max_iterations = 96U;
    request.davidson_tol = 1.0e-11;

    request.execution.cpu_threads = 1U;

    request.source = source;
    request.nroots = parse_size(argv[3]);
    request.excited_method = vibemaquis::MultiRootMethod::sequential;
    const auto result = vibemaquis::run(request);
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0)
        throw std::runtime_error("getrusage failed");

    std::cout << std::setprecision(17) << "{\"backend\":\"" << argv[2]
              << "\",\"method\":\"sequential_orthogonal\",\"requested_nroots\":" << request.nroots
              << ",\"status\":\"" << vibemaquis::to_string(result.status)
              << "\",\"wall_seconds\":" << result.wall_seconds
              << ",\"peak_rss_kib\":" << peak_rss_kib(usage) << ",\"roots\":[";
    for (std::size_t root_index = 0U; root_index < result.roots.size(); ++root_index) {
        if (root_index != 0U)
            std::cout << ',';
        const auto& diagnostic = result.roots[root_index];
        std::cout << "{\"root_index\":" << root_index << ",\"status\":\""
                  << vibemaquis::to_string(diagnostic.status)
                  << "\",\"wall_seconds\":" << diagnostic.wall_seconds << ",\"root_energy\":";
        if (diagnostic.energy)
            std::cout << *diagnostic.energy;
        else
            std::cout << "null";
        std::cout << ",\"objective\":";
        if (diagnostic.objective)
            std::cout << *diagnostic.objective;
        else
            std::cout << "null";
        std::cout << ",\"physical_h_napplies\":" << diagnostic.physical_h_napplies
                  << ",\"independent_residual_napplies\":"
                  << diagnostic.independent_residual_napplies
                  << ",\"local_niterations\":" << diagnostic.local_niterations.value_or(0U)
                  << ",\"nupdates\":" << diagnostic.updates.size()
                  << ",\"maximum_constraint_rank\":";
        std::size_t maximum_constraint_rank = 0U;
        double maximum_constraint_leakage = 0.0;
        for (const auto& update : diagnostic.updates) {
            maximum_constraint_rank =
                std::max(maximum_constraint_rank, update.numerical_constraint_rank.value_or(0U));
            maximum_constraint_leakage = std::max(maximum_constraint_leakage,
                                                  update.maximum_constraint_leakage.value_or(0.0));
        }
        std::cout << maximum_constraint_rank
                  << ",\"maximum_constraint_leakage\":" << maximum_constraint_leakage
                  << ",\"nsweeps\":" << diagnostic.sweeps.size() << ",\"overlaps\":[";
        for (std::size_t i = 0U; i < diagnostic.absolute_normalized_overlaps.size(); ++i) {
            if (i != 0U)
                std::cout << ',';
            std::cout << diagnostic.absolute_normalized_overlaps[i];
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
    return vibemaquis::succeeded(result.status) ? EXIT_SUCCESS : EXIT_FAILURE;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}

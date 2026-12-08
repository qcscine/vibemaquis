#include "dmrg/api/operation_timing.hpp"
#include "execution/communicator.hpp"
#include "frontend/cli.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    using vibemaquis::OperationPhase;
    using vibemaquis::dmrg_detail::OperationRegion;
    vibemaquis::dmrg_detail::OperationScope operation(OperationPhase::cleanup);
    try {
        {
            OperationRegion mpi_region(OperationPhase::mpi_initialize);
            vm::execution::initialize_world(argc, argv);
        }
        const auto* world = vm::execution::world();
        const auto rank = world == nullptr ? 0U : world->rank();
        const int status = vm::frontend::cli_main(argc, argv);
        if (status != 0)
            vm::execution::abort_world(status);
        {
            OperationRegion mpi_region(OperationPhase::mpi_finalize);
            vm::execution::finalize_world();
        }
        if (argc > 1 && std::string_view(argv[1]) != "--help" &&
            std::string_view(argv[1]) != "-h" && std::string_view(argv[1]) != "--params" &&
            std::string_view(argv[1]) != "--version") {
            const auto timing = operation.snapshot();
            std::cerr << "Operation timing (before trailing report), rank " << rank
                      << ": wall_seconds=" << std::setprecision(9) << timing.wall_seconds();
            for (std::size_t i = 0; i < timing.seconds.size(); ++i)
                std::cerr << ", " << vibemaquis::operation_phase_names[i] << '='
                          << timing.seconds[i];
            for (std::size_t i = 0; i < timing.detail_seconds.size(); ++i)
                std::cerr << ", " << vibemaquis::operation_detail_names[i] << '='
                          << timing.detail_seconds[i];
            std::cerr << '\n';
        }
        return status;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        vm::execution::abort_world(3);
        return 3;
    }
}

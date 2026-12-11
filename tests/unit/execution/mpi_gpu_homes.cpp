// Compare one GPU and one MPI process per GPU from the same frozen N2 checkpoint.
#include "dmrg/backend/cuda/device.hpp"
#include "execution/communicator.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cuda_runtime_api.h>
#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {
std::vector<double> energies(const vibemaquis::DMRGResult& result) {
    // Fixed sweep budgets compare published trajectories without requiring convergence.
    if (!vibemaquis::published(result.status) || result.roots.size() != 1U)
        throw std::runtime_error("GPU homes run failed: " + result.message);
    std::vector<double> values;
    for (const auto& update : result.roots.front().updates) {
        if (!std::isfinite(update.energy))
            throw std::runtime_error("GPU homes returned a non-finite bond energy");
        values.push_back(update.energy);
    }
    if (values.empty())
        throw std::runtime_error("GPU homes run returned no bond energies");
    return values;
}
} // namespace

int main(int argc, char** argv) {
    namespace api = vibemaquis;
    auto* ranks = vm::execution::initialize_world(argc, argv);
    if (ranks == nullptr) {
        std::fprintf(stderr, "at least two MPI ranks are required\n");
        vm::execution::finalize_world();
        return 77;
    }
    try {
        const auto rank = ranks->rank(), count = ranks->size();
        int devices = 0;
        if (!ranks->all(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0)) {
            vm::execution::finalize_world();
            return 77;
        }
        const auto visible = api::resolve_cuda_devices({});
        const auto device = visible.empty() ? 0U : visible[ranks->node_rank() % visible.size()];
        cudaDeviceProp properties{};
        const bool available =
            !visible.empty() && cudaGetDeviceProperties(&properties, int(device)) == cudaSuccess;
        if (!ranks->all(available)) {
            vm::execution::finalize_world();
            return 77;
        }
        const auto mine = std::as_bytes(std::span(&properties.uuid, 1));
        std::vector<std::byte> uuids(mine.size() * count);
        ranks->gather(mine, uuids);
        for (std::size_t i = 0; i < count; ++i)
            for (std::size_t j = i + 1; j < count; ++j)
                if (std::memcmp(uuids.data() + i * mine.size(), uuids.data() + j * mine.size(),
                                mine.size()) == 0) {
                    if (!rank)
                        std::fprintf(stderr, "skip: every MPI rank needs a distinct GPU\n");
                    vm::execution::finalize_world();
                    return 77;
                }
        std::string directory;
        if (!rank)
            directory =
                (std::filesystem::current_path() /
                 ("mpi-gpu-homes-" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                    .string();
        int length = int(directory.size());
        MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
        directory.resize(std::size_t(length));
        MPI_Bcast(directory.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
        const auto checkpoint = std::filesystem::path(directory) / "seed.h5";
        api::DMRGOpts request{api::FcidumpPath{VM_TEST_FCIDUMP}, api::Su2Sector{0}};
        request.max_bond_dims = request.min_bond_dims = {256U};
        request.discarded_weight_cutoff = 0.;
        request.energy_tol = 1e-14;
        request.execution.backend = api::Backend::CUDA;
        request.execution.gpu_devices = {device};
        request.execution.cpu_threads = 4U;
        // Detach collectively; other ranks wait while rank zero prepares and runs the reference.
        api::set_communicator(std::nullopt);
        std::vector<double> reference;
        if (!rank) {
            std::filesystem::create_directory(directory);
            auto seed = request;
            seed.max_sweeps = 4U;
            seed.chkp.output = checkpoint;
            (void)energies(api::run(seed));
            auto serial = request;
            serial.init_method = api::InitMethod::chkp;
            serial.init_chkp = checkpoint.string();
            serial.max_sweeps = 1U;
            reference = energies(api::run(serial));
        }
        int updates = int(reference.size());
        MPI_Bcast(&updates, 1, MPI_INT, 0, MPI_COMM_WORLD);
        reference.resize(std::size_t(updates));
        MPI_Bcast(reference.data(), updates, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        api::set_communicator(MPI_Comm_c2f(MPI_COMM_WORLD));
        ranks = vm::execution::world();
        request.init_method = api::InitMethod::chkp;
        request.init_chkp = checkpoint.string();
        request.max_sweeps = 1U;
        const auto result = api::run(request);
        bool passed = api::published(result.status);
        if (!rank) {
            const auto actual = energies(result);
            passed &= actual.size() == reference.size();
            double maximum = 0.;
            for (std::size_t i = 0; i < std::min(actual.size(), reference.size()); ++i)
                maximum = std::max(maximum, std::abs(actual[i] - reference[i]));
            std::printf("%zu GPU ranks, %zu updates: bond0 dE=%.17g Eh, max |dE|=%.17g Eh\n", count,
                        actual.size(), actual.front() - reference.front(), maximum);
            passed &= maximum <= 1e-10;
        }
        passed = ranks->all(passed);
        ranks->barrier();
        if (!rank)
            std::filesystem::remove_all(directory);
        vm::execution::finalize_world();
        return passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MPI GPU homes regression: %s\n", e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}

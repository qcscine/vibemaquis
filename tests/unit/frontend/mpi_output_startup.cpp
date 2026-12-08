// Two ranks exercise CLI preflight without GPUs: the CPU backend rejects the run after opening
// outputs. Hold rank 1 until rank 0 reaches the preflight barrier (or returns without one).
#include "execution/communicator.hpp"
#include "frontend/cli.hpp"

#include <mpi.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace {
int failures = 0;
int rank = 0;
bool gate_enabled = false;
bool gate_open = false;
std::filesystem::path directory;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "rank %d failed: %s\n", rank, what);
        ++failures;
    }
}

std::string read(const std::filesystem::path& path) {
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
} // namespace

// MPI's profiling interface lets the test observe the actual CLI barrier without a production
// hook. On the unfixed CLI, rank 0 creates progress.jsonl before rank 1 even starts preparation.
extern "C" int MPI_Barrier(MPI_Comm comm) {
    if (gate_enabled && rank == 0 && !gate_open) {
        expect(!std::filesystem::exists(directory / "progress.jsonl"),
               "progress must not be created before every rank finishes preflight");
        expect(!std::filesystem::exists(directory / "result.yaml"),
               "result must not be created before every rank finishes preflight");
        expect(!std::filesystem::exists(directory / "state.h5"),
               "checkpoint must not be created before every rank finishes preflight");
        gate_open = true;
        const int ready = 1;
        MPI_Send(&ready, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);
    }
    return PMPI_Barrier(comm);
}

int main(int argc, char** argv) {
    vm::execution::initialize_world(argc, argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        std::string path;
        if (rank == 0) {
            directory =
                std::filesystem::temp_directory_path() /
                ("vibemaquis-mpi-output-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            std::filesystem::create_directory(directory);
            path = directory.string();
            std::ofstream(directory / "input.toml")
                << "[input]\nfcidump=\"" << VM_TEST_FCIDUMP << "\"\n"
                << "[output]\nverbosity=\"quiet\"\nchkp=\"state.h5\"\n"
                << "result_yaml=\"result.yaml\"\nprogress_jsonl=\"progress.jsonl\"\n";
        }
        int length = static_cast<int>(path.size());
        MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
        path.resize(static_cast<std::size_t>(length));
        MPI_Bcast(path.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
        directory = path;
        auto config = (directory / "input.toml").string();
        char* arguments[]{argv[0], config.data()};
        gate_enabled = true;
        if (rank == 1) {
            int ready = 0;
            MPI_Recv(&ready, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        const auto status = vm::frontend::cli_main(2, arguments);
        if (rank == 0 && !gate_open) {
            const int ready = 0;
            MPI_Send(&ready, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);
        }
        gate_enabled = false;
        expect(status == 2, "both ranks must reach the CPU-backend rejection, not an I/O error");
        PMPI_Barrier(MPI_COMM_WORLD);

        if (rank == 0) {
            expect(std::filesystem::is_regular_file(directory / "progress.jsonl"),
                   "the writer exclusively created the progress file");
            std::filesystem::remove(directory / "result.yaml");
            std::ofstream(directory / "progress.jsonl") << "preserve progress";
        }
        PMPI_Barrier(MPI_COMM_WORLD);
        expect(vm::frontend::cli_main(2, arguments) == 3, "every rank rejects existing progress");
        expect(read(directory / "progress.jsonl") == "preserve progress",
               "existing progress is preserved");
        expect(!std::filesystem::exists(directory / "result.yaml"),
               "failed preflight creates no result");
        PMPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) {
            std::filesystem::remove(directory / "progress.jsonl");
            std::ofstream(directory / "state.h5") << "preserve checkpoint";
        }
        PMPI_Barrier(MPI_COMM_WORLD);
        expect(vm::frontend::cli_main(2, arguments) == 2, "every rank rejects existing checkpoint");
        expect(read(directory / "state.h5") == "preserve checkpoint",
               "existing checkpoint is preserved");
        expect(!std::filesystem::exists(directory / "progress.jsonl"),
               "checkpoint rejection creates no progress");
        int any = 0;
        MPI_Allreduce(&failures, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (rank == 0)
            std::filesystem::remove_all(directory);
        vm::execution::finalize_world();
        return any == 0 ? 0 : 1;
    } catch (...) {
        vm::execution::abort_world(3);
        return 3;
    }
}

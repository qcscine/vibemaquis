// Run under mpiexec with two ranks: runs attach to the caller's communicator (a duplicate of it),
// detach for single-rank communicators and on request.
#include "dmrg/runtime/telemetry.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "execution/communicator.hpp"
#include "io/checkpoint.hpp"
#include "vibemaquis/dmrg.hpp"

#include <mpi.h>

#include <cstdio>
#include <optional>
#include <unistd.h>

namespace {
int failures = 0;
void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "failed: %s\n", what);
        ++failures;
    }
}
} // namespace

int main(int argc, char** argv) {
    int provided = 0, rank = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    expect(vm::execution::world() == nullptr, "no communicator before one is set");

    char checkpoint[128]{};
    if (rank == 0) {
        std::snprintf(checkpoint, sizeof(checkpoint), "/tmp/vibemaquis-mpi-history-%ld.h5",
                      static_cast<long>(::getpid()));
        vibemaquis::DMRGOpts opts{
            vibemaquis::FcidumpText{
                "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n-1.0 2 1 0 0\n"},
            vibemaquis::Su2Sector{0}};
        opts.max_bond_dims = {4U};
        opts.max_sweeps = 3U;
        opts.execution.cpu_threads = 1U;
        opts.chkp.output = checkpoint;
        const auto result = vibemaquis::run(opts);
        expect(result.status == vibemaquis::Status::converged ||
                   result.status == vibemaquis::Status::max_sweeps,
               "writer created a checkpoint before attaching the run communicator");
    }
    MPI_Bcast(checkpoint, sizeof(checkpoint), MPI_CHAR, 0, MPI_COMM_WORLD);

    vibemaquis::set_communicator(MPI_Comm_c2f(MPI_COMM_WORLD));
    auto* ranks = vm::execution::world();
    expect(ranks != nullptr && ranks->size() == 2U && ranks->rank() == std::size_t(rank),
           "both ranks joined in the caller's order");
    {
        const auto restart =
            vibemaquis::dmrg_detail::read_checkpoint(checkpoint, nullptr, false, {}, ranks);
        expect(bool(restart.result_record) == (rank == 0),
               "full history exists only on the writer");
        expect(restart.summary.operation_timing, "all ranks get history validation status");
        expect(restart.summary.previous_discarded_weights.size() == 1U,
               "all ranks get the previous root discarded weight");
        expect(restart.summary.earlier_root_energies.size() == 1U,
               "all ranks get the earlier root energy slot");
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
        std::remove(checkpoint);
    (void)ranks->take_timing();
    double value = 1.0;
    if (ranks != nullptr)
        ranks->sum({&value, 1U});
    expect(value == 2.0, "a sum over the ranks");
    expect(ranks->node_root() == 0U, "local MPI ranks share a physical node");
    vibemaquis::dmrg_detail::ScalarUpdatePhaseWallSeconds phases;
    phases.descriptor = 3.0 + rank;
    vibemaquis::SplitTiming split;
    split.host_svd_seconds = 1.0 + rank;
    const auto table = vibemaquis::dmrg_detail::collect_rank_telemetry(phases, {}, split);
    for (const auto& [name, values] : table) {
        expect(values.size() == 2U, "rank tables include every rank");
        if (name == "phase.descriptor")
            expect(values[0] == 3.0 && values[1] == 4.0, "host phases in global rank order");
        if (name == "mpi.sum_calls")
            expect(values[0] == 1.0 && values[1] == 1.0, "MPI invocation counts");
        if (name == "mpi.sum_bytes")
            expect(values[0] == 8.0 && values[1] == 8.0, "MPI input payload bytes");
        if (name == "split.host_svd_seconds")
            expect(values[0] == 1.0 && values[1] == 2.0, "split times from both ranks");
    }
    const auto clean = ranks->take_timing();
    expect(clean.calls[vm::execution::Communicator::gather_call] == 0U,
           "reporting gather is excluded from the next update");

    MPI_Comm alone = MPI_COMM_NULL; // one rank each: every process runs alone
    MPI_Comm_split(MPI_COMM_WORLD, rank, 0, &alone);
    vibemaquis::set_communicator(MPI_Comm_c2f(alone));
    expect(vm::execution::world() == nullptr, "a single-rank communicator detaches");
    MPI_Comm_free(&alone);

    vibemaquis::set_communicator(MPI_Comm_c2f(MPI_COMM_WORLD));
    vibemaquis::set_communicator(std::nullopt);
    expect(vm::execution::world() == nullptr, "none detaches");

    int any = 0;
    MPI_Allreduce(&failures, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return any == 0 ? 0 : 1;
}

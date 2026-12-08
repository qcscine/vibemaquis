#include "dmrg/backend/engine.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "base/host_memory.hpp"
#include "dmrg/backend/host_planned_backend.hpp"
#include "dmrg/support/errors.hpp"
#ifdef VM_ENABLE_CUDA
#include "dmrg/backend/cuda/device.hpp"
#include "dmrg/backend/cuda/gpu_planned_backend.hpp"
#include "execution/communicator.hpp"
#endif

#include <algorithm>
#include <filesystem>
#include <limits>
#include <string>

namespace vibemaquis {

RunEngine::~RunEngine() {
    dmrg_detail::OperationRegion cleanup_region(OperationPhase::cleanup);
    dmrg_detail::OperationRegion detail(OperationDetail::cleanup_engine);
    engine_.reset();
}

std::unique_ptr<PlannedBackend> make_engine(const Execution& spec) {
    constexpr std::size_t mb = 1000000U;
    const auto limit = std::min(spec.max_memory, std::numeric_limits<std::size_t>::max() / mb) * mb;
    const auto held = vm::base::current_memory();
    const auto host = limit > held ? limit - held : 0U;
    const std::filesystem::path scratch(spec.scratch_dir);
    if (!scratch.empty() && !std::filesystem::is_directory(scratch))
        throw dmrg_detail::ValidationError("dmrg.execution.scratch_dir must be an existing "
                                           "directory: " +
                                           spec.scratch_dir);
    if (spec.backend == Backend::CPU)
        return std::make_unique<HostPlannedBackend>(HostPlannedOptions{
            .host_budget = host, .scratch_dir = scratch, .lanes = spec.cpu_threads});
#ifdef VM_ENABLE_CUDA
    return std::make_unique<GpuPlannedBackend>(resolve_cuda_devices(spec.gpu_devices),
                                               vm::execution::world(), host, 0U, false, scratch);
#else
    throw dmrg_detail::ValidationError(
        "SU2 CUDA execution is not available in this build: requested backend is not CPU and "
        "the library was built without VM_ENABLE_CUDA");
#endif
}

} // namespace vibemaquis

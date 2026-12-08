#pragma once

#include "dmrg/backend/cuda/device_vectors.hpp"
#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "execution/communicator.hpp"
#include "solver/davidson.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vibemaquis::cuda_detail {

// The engine owns the resident row segments, their local operations, and the action.
struct DavidsonResources {

    std::span<double* const> storage; // initial vectors, then individually addressed pool slots
    std::size_t vector_size = 0U;
    std::size_t slots = 0U;                     // the pool's vectors
    std::optional<std::size_t> workspace_bytes; // the stability probe's, within the pool
    std::span<const LocalVectorOps> local;
    vm::execution::Communicator* across = nullptr; // distributed: the ranks holding other rows
    const BatchedPairVector* vector = nullptr;     // pair-basis gather and scatter
    std::function<void(const DeviceVector&, DeviceVector&)> apply;
};

// The local Davidson solves on the device: one root, one root kept orthogonal to
// constraints, or simultaneous roots. Their vectors lease storage from the solve arena: the inputs
// (the initial vectors, then any constraints), then the pool. The preconditioner reads the
// action's diagonal in place.
class DeviceDavidson {
public:
    using AccountApply = std::function<void(const std::function<void()>&)>;

    explicit DeviceDavidson(DavidsonResources resources) : resources_(std::move(resources)) {}

    [[nodiscard]] BatchedSolve
    solve(std::span<const std::vector<double>> initial,
          std::span<const std::vector<double>> constraints,
          const solver::EigensolverConfiguration& configuration,
          const std::function<void(const std::function<void()>&)>& account_apply);

private:
    struct Vectors;
    void begin(Vectors& vectors, std::span<const std::span<const double>> inputs);
    [[nodiscard]] solver::EigensolverResult<std::vector<double>>
    download(solver::EigensolverResult<DeviceVector>&& solved) const;
    [[nodiscard]] std::vector<double> download(const DeviceVector& vector) const;

    DavidsonResources resources_;
};

} // namespace vibemaquis::cuda_detail

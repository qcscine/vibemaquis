#include "base/text.hpp"
#include "dmrg/backend/cuda/device_davidson.hpp"

#include "base/cuda_check.hpp"
#include "dmrg/backend/planned_solve.hpp"
#include "dmrg/runtime/timeline.hpp"
#include "solver/davidson.hpp"
#include "solver/local_eigensolver.hpp"
#include "solver/local_linear_algebra.hpp"
#include "solver/vector_projection.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis::cuda_detail {

struct DeviceDavidson::Vectors {
    std::vector<DeviceVector> inputs; // initial vectors, then any constraints
    std::optional<VectorPool> pool;
    std::optional<DeviceOps> ops;
};

BatchedSolve DeviceDavidson::solve(std::span<const std::vector<double>> initial,
                                   std::span<const std::vector<double>> constraints,
                                   const solver::EigensolverConfiguration& configuration,
                                   const AccountApply& account_apply) {
    Vectors vectors;
    std::vector<std::span<const double>> inputs(initial.begin(), initial.end());
    inputs.insert(inputs.end(), constraints.begin(), constraints.end());
    begin(vectors, inputs);
    // The preconditioner reads the prepared diagonal in place; the view owns no slot.
    DeviceVector diagonal;
    diagonal.size = resources_.vector_size;
    for (const auto& part : resources_.local)
        diagonal.parts.push_back(part.diagonal);
    const std::span<const DeviceVector> all(vectors.inputs);
    return solve_batched<DeviceVector>(
        all.first(initial.size()), all.subspan(initial.size()), std::move(diagonal), *vectors.ops,
        [this](const DeviceVector& input, DeviceVector& output) {
            resources_.apply(input, output);
        },
        [this, &account_apply](const DeviceVector& input, DeviceVector& output) {
            account_apply([&] { resources_.apply(input, output); });
        },
        configuration, resources_.workspace_bytes,
        [this](solver::EigensolverResult<DeviceVector>&& solved) {
            return download(std::move(solved));
        });
}

void DeviceDavidson::begin(Vectors& vectors, std::span<const std::span<const double>> inputs) {
    const auto& r = resources_;
    {
        for (std::size_t index = 0U; index < inputs.size(); ++index) {
            if (inputs[index].size() != r.vector_size)
                throw std::invalid_argument(
                    "batched solve input size differs: device Davidson input " +
                    vm::base::text(index) + " has " + vm::base::text(inputs[index].size()) +
                    " elements, expected " + vm::base::text(r.vector_size));

            std::vector<double> gathered(r.vector_size);
            r.vector->gather(inputs[index], gathered);
            for (std::size_t d = 0U; d < r.local.size(); ++d) {
                const auto& part = r.local[d];
                cuda_detail::check(cudaSetDevice(part.device), "select sharded input device");
                cuda_detail::check(cudaMemcpyAsync(r.storage[index * r.local.size() + d],
                                                   gathered.data() + part.offset,
                                                   part.size * sizeof(double),
                                                   cudaMemcpyHostToDevice, part.stream),
                                   "upload sharded input");
            }
            for (const auto& part : r.local) {
                cuda_detail::check(cudaSetDevice(part.device), "select sharded input completion");
                cuda_detail::check(cudaStreamSynchronize(part.stream), "complete sharded input");
            }
        }
        const auto shards = r.local.size();
        vectors.pool.emplace(r.storage.subspan(inputs.size() * shards, r.slots * shards),
                             r.vector_size, shards);
        vectors.ops.emplace(*vectors.pool, r.local, r.across);
        vectors.inputs.reserve(inputs.size());
        for (std::size_t index = 0U; index < inputs.size(); ++index) {
            vectors.inputs.emplace_back(r.storage.subspan(index * shards, shards), r.vector_size);
        }
    }
}

solver::EigensolverResult<std::vector<double>>
DeviceDavidson::download(solver::EigensolverResult<DeviceVector>&& solved) const {
    solver::EigensolverResult<std::vector<double>> host;
    host.eigenvalues = std::move(solved.eigenvalues);
    host.residuals = std::move(solved.residuals);
    host.niterations = solved.niterations;
    host.nrestarts = solved.nrestarts;
    host.max_nbasis_vectors = solved.max_nbasis_vectors;
    host.max_nwork_vectors = solved.max_nwork_vectors;
    host.status = solved.status;
    host.eigenvectors.reserve(solved.eigenvectors.size());
    for (const auto& vector : solved.eigenvectors)
        host.eigenvectors.push_back(download(vector));
    return host;
}

std::vector<double> DeviceDavidson::download(const DeviceVector& vector) const {
    const auto& r = resources_;
    std::vector<double> result(r.vector_size);
    {
        std::vector<double> gathered(r.vector_size);
        for (std::size_t d = 0U; d < r.local.size(); ++d) {
            const auto& part = r.local[d];
            cuda_detail::check(cudaSetDevice(part.device), "select sharded download device");
            cuda_detail::check(cudaMemcpyAsync(gathered.data() + part.offset, vector.parts[d],
                                               part.size * sizeof(double), cudaMemcpyDeviceToHost,
                                               part.stream),
                               "download sharded eigenvector");
        }
        for (const auto& part : r.local) {
            cuda_detail::check(cudaSetDevice(part.device), "select sharded download completion");
            cuda_detail::check(cudaStreamSynchronize(part.stream), "complete sharded eigenvector");
        }
        if (r.across != nullptr) {
            const dmrg_detail::Timeline::Scope timed(dmrg_detail::Segment::solve_sum);
            r.across->sum(gathered); // rows are disjoint: the sum gathers them
        }
        r.vector->scatter(gathered, result);
    }
    return result;
}

} // namespace vibemaquis::cuda_detail

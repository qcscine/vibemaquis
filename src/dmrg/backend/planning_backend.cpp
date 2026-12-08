#include "dmrg/backend/planning_backend.hpp"
#include "base/text.hpp"

#include <string>
#include <type_traits>

#ifdef VM_ENABLE_CUDA
#include <cusolverDn.h>
#endif

namespace vibemaquis::planning {
std::size_t qr_workspace(std::size_t rows, std::size_t cols) {
    const auto rank = std::min(rows, cols);
#ifdef VM_ENABLE_CUDA
    static std::mutex m;
    const std::lock_guard<std::mutex> hold(m);
    static std::map<std::pair<std::size_t, std::size_t>, std::size_t> cache;
    const auto shape = std::pair{rows, cols};
    if (const auto found = cache.find(shape); found != cache.end())
        return found->second;
    cusolverDnHandle_t raw = nullptr;
    if (const auto created = cusolverDnCreate(&raw); created != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("planning: cannot create a cuSOLVER handle: status " +
                                 vm::base::text(static_cast<int>(created)));
    const auto destroy = [](cusolverDnHandle_t h) { (void)cusolverDnDestroy(h); };
    const std::unique_ptr<std::remove_pointer_t<cusolverDnHandle_t>, decltype(destroy)> handle(
        raw, destroy);
    const auto r = int(rows), c = int(cols), k = int(rank);
    int work_qr = 0, work_q = 0;
    if (cusolverDnDgeqrf_bufferSize(handle.get(), r, c, nullptr, r, &work_qr) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverDnDorgqr_bufferSize(handle.get(), r, k, k, nullptr, r, nullptr, &work_q) !=
            CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("dry run: cuSOLVER workspace query failed: QR of a " +
                                 vm::base::text(rows) + "x" + vm::base::text(cols) +
                                 " block, rank " + vm::base::text(rank));
    const auto workspace = std::size_t(std::max({work_qr, work_q, 1}));
    cache.emplace(shape, workspace);
    return workspace;
#else
    throw std::runtime_error("dry run: the GPU QR of a " + std::to_string(rows) + "x" +
                             std::to_string(cols) + " block (rank " + std::to_string(rank) +
                             ") needs cuSOLVER's workspace query: use the CUDA build's dryrun");
#endif
}

std::size_t eigen_workspace(std::size_t n) {
#ifdef VM_ENABLE_CUDA
    cusolverDnHandle_t raw = nullptr;
    if (const auto created = cusolverDnCreate(&raw); created != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("dry run: cannot create a cuSOLVER handle: status " +
                                 vm::base::text(static_cast<int>(created)));
    const auto destroy = [](cusolverDnHandle_t h) { (void)cusolverDnDestroy(h); };
    const std::unique_ptr<std::remove_pointer_t<cusolverDnHandle_t>, decltype(destroy)> handle(
        raw, destroy);
    int lwork = 0;
    if (cusolverDnDsyevd_bufferSize(handle.get(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                                    int(n), nullptr, int(n), nullptr,
                                    &lwork) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("dry run: cuSOLVER symmetric eigen workspace query failed: size " +
                                 vm::base::text(n));
    return std::size_t(std::max(lwork, 1));
#else
    throw std::runtime_error("dry run: density eigensolve of size " + std::to_string(n) +
                             " needs cuSOLVER's workspace query: use the CUDA build's dryrun");
#endif
}

void normalize_shapes(MpsTensor& site, MpsTensor& adjacent, bool left,
                      vm::execution::TaskExecutor* executor,
                      std::span<const DenseFactorizationProvider* const> providers) {
    const auto shapes = site.qr_shapes(left);
    std::vector<std::size_t> items(shapes.size());
    std::iota(items.begin(), items.end(), std::size_t{0});
    (void)factorize_shared(
        items, providers, executor, [&](std::size_t item) { return shapes[item]; },
        [&](std::size_t item, const DenseFactorizationProvider* on) {
            if (on != nullptr)
                static_cast<const PlanningFactorization*>(on)->record(shapes[item].first,
                                                                      shapes[item].second);
        });
    ReducedIndex bond;
    if (left) {
        for (const auto& block : std::as_const(site).data().blocks())
            bond.insert(block.source, std::min(block.values.rows(), block.values.cols()));
        site = MpsTensor::from_exact_bonds(site.physical_index(), site.left_index(), bond);
        adjacent =
            MpsTensor::from_exact_bonds(adjacent.physical_index(), bond, adjacent.right_index());
    } else {
        const ProductBasis product(site.physical_index(), site.right_index(),
                                   ProductFusion::adjoint_left);
        for (const auto& sector : site.left_index().sectors())
            if (const auto columns = product.size(sector.charge); columns != 0U)
                bond.insert(sector.charge, std::min(columns, sector.reduced_dimension));
        site = MpsTensor::from_exact_bonds(site.physical_index(), bond, site.right_index());
        adjacent =
            MpsTensor::from_exact_bonds(adjacent.physical_index(), adjacent.left_index(), bond);
    }
}

} // namespace vibemaquis::planning

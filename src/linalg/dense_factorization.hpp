#pragma once

#include "linalg/dense_matrix.hpp"
#include "linalg/view.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vibemaquis {

struct DenseQr {
    DenseMatrix<double> q;
    DenseMatrix<double> r;
};

struct DenseEigen {
    DenseMatrix<double> vectors; // orthonormal columns, eigenvalues ascending
    std::vector<double> values;
};
[[nodiscard]] DenseEigen dense_eigen(DenseMatrix<double> input);

struct DenseSvd {
    DenseMatrix<double> u;
    std::vector<double> singular;
    DenseMatrix<double> vt;
};

[[nodiscard]] DenseQr dense_qr(DenseMatrix<double> input);
// Orthonormal columns spanning an orthonormal n x k cluster: DGEQP3/DORGQR in coefficient
// space, then orient_positive. Pivot ties follow LAPACK's order, which may vary by provider.
// Throws on rank loss with caller/cluster context; accepts column-major or transposed views.
[[nodiscard]] DenseMatrix<double>
canonical_eigenspace(vm::linalg::MatrixView<const double> vectors, std::string_view caller,
                     std::size_t offset, std::optional<std::size_t> block = std::nullopt);

// Device factorizations (cuSOLVER streams) an engine makes per GPU.
inline constexpr std::size_t device_factorizations_per_gpu = 8U;

// The blocks a device factorization takes: smaller ones are cheaper on the host lanes than a
// device round trip, and cuSOLVER takes int extents.
[[nodiscard]] inline bool device_factorization_accepts(std::size_t rows, std::size_t cols) {
    constexpr std::size_t minimum_rank = 256U;
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    return std::min(rows, cols) >= minimum_rank && rows <= limit && cols <= limit &&
           rows <= limit / cols;
}
[[nodiscard]] DenseMatrix<double> dense_transpose_copy(const DenseMatrix<double>& input);
[[nodiscard]] DenseSvd dense_svd(const DenseMatrix<double>& input);
// The sign convention every SVD provider shares: each left singular vector's
// largest-magnitude entry (first on ties) is positive; the matching vt row follows.
void normalize_svd_signs(DenseSvd& svd);

// Factorizes selected blocks off the host (a device solver). Results meet the host
// contracts: svd as dense_svd (thin factors, descending values, normalized signs), qr as
// dense_qr (thin Householder Q and R). Called from one host thread.
class DenseFactorizationProvider {
public:
    virtual ~DenseFactorizationProvider() = default;
    // Blocks it declines are factorized on the host.
    [[nodiscard]] virtual bool accepts(std::size_t rows, std::size_t cols) const = 0;
    [[nodiscard]] virtual DenseSvd svd(const DenseMatrix<double>& input) const = 0;
    [[nodiscard]] virtual DenseQr qr(DenseMatrix<double> input) const = 0;
    [[nodiscard]] virtual DenseEigen eigen(DenseMatrix<double> input) const;
};

// Select one local device's streams from the engine's interleaved provider list.
[[nodiscard]] inline std::vector<const DenseFactorizationProvider*>
factorizations_on_device(std::span<const DenseFactorizationProvider* const> providers,
                         std::size_t device) {
    const auto devices = providers.size() / device_factorizations_per_gpu;
    if (providers.size() % device_factorizations_per_gpu != 0U || device >= devices)
        throw std::invalid_argument("factorization device " + std::to_string(device) +
                                    " is invalid for " + std::to_string(providers.size()) +
                                    " providers");
    std::vector<const DenseFactorizationProvider*> result;
    result.reserve(device_factorizations_per_gpu);
    for (std::size_t lane = 0U; lane < device_factorizations_per_gpu; ++lane)
        result.push_back(providers[lane * devices + device]);
    return result;
}

} // namespace vibemaquis

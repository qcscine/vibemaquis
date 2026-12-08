#pragma once

#include "linalg/dense_factorization.hpp"

#include <cstddef>
#include <limits>
#include <memory>

namespace vibemaquis {

// The split's SVD and the gauge's QR on a GPU (cuSOLVER Jacobi SVD, Householder QR), on its own
// stream with stream-ordered workspace; small blocks stay on the host.
class GpuFactorization final : public DenseFactorizationProvider {
public:
    explicit GpuFactorization(int device);
    ~GpuFactorization() override;
    GpuFactorization(const GpuFactorization&) = delete;
    GpuFactorization& operator=(const GpuFactorization&) = delete;

    [[nodiscard]] bool accepts(std::size_t rows, std::size_t cols) const override {
        return device_factorization_accepts(rows, cols);
    }
    [[nodiscard]] DenseSvd svd(const DenseMatrix<double>& input) const override;
    [[nodiscard]] DenseQr qr(DenseMatrix<double> input) const override;
    [[nodiscard]] DenseEigen eigen(DenseMatrix<double> input) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vibemaquis

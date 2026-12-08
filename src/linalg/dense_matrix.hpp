#pragma once

#include "base/invariant.hpp"
#include "base/text.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {

// Minimal private column-major matrix storage used by the solver.
template <typename Scalar>
class DenseMatrix {
public:
    using value_type = Scalar;

    DenseMatrix() = default;
    DenseMatrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), data_(checked_size(rows, cols)) {}

    DenseMatrix(const DenseMatrix&) = delete;
    DenseMatrix& operator=(const DenseMatrix&) = delete;
    DenseMatrix(DenseMatrix&& other) noexcept
        : rows_(std::exchange(other.rows_, 0U)), cols_(std::exchange(other.cols_, 0U)),
          data_(std::move(other.data_)) {}
    DenseMatrix& operator=(DenseMatrix&& other) noexcept {
        if (this != &other) {
            rows_ = std::exchange(other.rows_, 0U);
            cols_ = std::exchange(other.cols_, 0U);
            data_ = std::move(other.data_);
        }
        return *this;
    }
    ~DenseMatrix() = default;

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t ld() const noexcept { return rows_; }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return data_.capacity(); }
    [[nodiscard]] bool shape_only() const noexcept { return false; }

    Scalar* data() noexcept { return data_.data(); }
    const Scalar* data() const noexcept { return data_.data(); }

    Scalar& operator()(std::size_t row, std::size_t column) {
        VM_INVARIANT(row < rows_ && column < cols_, "DenseMatrix index out of range");
        return data_[row + column * rows_];
    }
    const Scalar& operator()(std::size_t row, std::size_t column) const {
        VM_INVARIANT(row < rows_ && column < cols_, "DenseMatrix index out of range");
        return data_[row + column * rows_];
    }

    void fill(Scalar value) { std::fill(data_.begin(), data_.end(), value); }

private:
    static std::size_t checked_size(std::size_t rows, std::size_t cols) {
        if (cols != 0U && rows > std::numeric_limits<std::size_t>::max() / cols)
            throw std::length_error("DenseMatrix dimensions overflow: " + vm::base::text(rows) +
                                    "x" + vm::base::text(cols));
        const auto count = rows * cols;
        if (count > std::vector<Scalar>{}.max_size())
            throw std::length_error(
                "DenseMatrix exceeds container capacity: " + vm::base::text(rows) + "x" +
                vm::base::text(cols) + " = " + vm::base::text(count) + " elements, limit " +
                vm::base::text(std::vector<Scalar>{}.max_size()));
        return count;
    }

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<Scalar> data_;
};

} // namespace vibemaquis

#pragma once

#include "base/text.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace vm::linalg {

namespace detail {

template <class Matrix>
concept MatrixLike = requires(Matrix& matrix) {
    requires std::is_pointer_v<decltype(matrix.data())>;
    { matrix.rows() } -> std::convertible_to<std::size_t>;
    { matrix.cols() } -> std::convertible_to<std::size_t>;
    { matrix.ld() } -> std::convertible_to<std::size_t>;
};

} // namespace detail

template <class T>
class VectorView {
public:
    using value_type = T;

    constexpr VectorView() noexcept = default;
    constexpr VectorView(T* data, std::size_t size, std::size_t stride = 1U) noexcept
        : data_(data), size_(size), stride_(stride) {}

    template <class U>
        requires(std::is_const_v<T> && !std::is_const_v<U> &&
                 std::same_as<std::remove_const_t<T>, U>)
    constexpr VectorView(VectorView<U> other) noexcept
        : data_(other.data()), size_(other.size()), stride_(other.stride()) {}

    [[nodiscard]] constexpr T* data() const noexcept { return data_; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr std::size_t stride() const noexcept { return stride_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0U; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0U;
    std::size_t stride_ = 1U;
};

template <class T>
class MatrixView {
public:
    using value_type = T;

    constexpr MatrixView() noexcept = default;
    constexpr MatrixView(T* data, std::size_t rows, std::size_t cols, std::size_t row_stride,
                         std::size_t col_stride) noexcept
        : data_(data), rows_(rows), cols_(cols), row_stride_(row_stride), col_stride_(col_stride) {}

    template <class U>
        requires(std::is_const_v<T> && !std::is_const_v<U> &&
                 std::same_as<std::remove_const_t<T>, U>)
    constexpr MatrixView(MatrixView<U> other) noexcept
        : data_(other.data()), rows_(other.rows()), cols_(other.cols()),
          row_stride_(other.row_stride()), col_stride_(other.col_stride()) {}

    [[nodiscard]] constexpr T* data() const noexcept { return data_; }
    [[nodiscard]] constexpr std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] constexpr std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] constexpr std::size_t row_stride() const noexcept { return row_stride_; }
    [[nodiscard]] constexpr std::size_t col_stride() const noexcept { return col_stride_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return rows_ == 0U || cols_ == 0U; }

private:
    T* data_ = nullptr;
    std::size_t rows_ = 0U;
    std::size_t cols_ = 0U;
    std::size_t row_stride_ = 1U;
    std::size_t col_stride_ = 0U;
};

template <class T>
[[nodiscard]] constexpr VectorView<T> view(std::span<T> values) noexcept {
    return {values.data(), values.size(), 1U};
}

template <class T, class Allocator>
[[nodiscard]] constexpr VectorView<T> view(std::vector<T, Allocator>& values) noexcept {
    return {values.data(), values.size(), 1U};
}

template <class T, class Allocator>
[[nodiscard]] constexpr VectorView<const T> view(const std::vector<T, Allocator>& values) noexcept {
    return {values.data(), values.size(), 1U};
}

template <detail::MatrixLike Matrix>
[[nodiscard]] constexpr auto view(Matrix& matrix) noexcept {
    using Element = std::remove_pointer_t<decltype(matrix.data())>;
    return MatrixView<Element>{matrix.data(), static_cast<std::size_t>(matrix.rows()),
                               static_cast<std::size_t>(matrix.cols()), 1U,
                               static_cast<std::size_t>(matrix.ld())};
}

template <class T>
[[nodiscard]] constexpr MatrixView<T> column_major_view(T* data, std::size_t rows,
                                                        std::size_t cols) noexcept {
    return {data, rows, cols, 1U, rows};
}

template <class T>
[[nodiscard]] constexpr MatrixView<T> column_major_view(std::span<T> values, std::size_t rows,
                                                        std::size_t cols) {
    if ((rows != 0U && cols > values.size() / rows) || rows * cols > values.size())
        throw std::invalid_argument("linalg matrix view exceeds storage: " + vm::base::text(rows) +
                                    "x" + vm::base::text(cols) + " view over " +
                                    vm::base::text(values.size()) + " elements");
    return {values.data(), rows, cols, 1U, rows};
}

template <class T>
[[nodiscard]] constexpr MatrixView<T> transpose(MatrixView<T> matrix) noexcept {
    return {matrix.data(), matrix.cols(), matrix.rows(), matrix.col_stride(), matrix.row_stride()};
}

namespace detail {

// Hot-path helper for callers that already proved nonempty storage, bounds, and
// offset arithmetic. The checked public submatrix() remains the general API.
template <class T>
[[nodiscard]] constexpr MatrixView<T> submatrix_prevalidated(MatrixView<T> matrix, std::size_t row,
                                                             std::size_t column, std::size_t rows,
                                                             std::size_t cols) noexcept {
    return {matrix.data() + row * matrix.row_stride() + column * matrix.col_stride(), rows, cols,
            matrix.row_stride(), matrix.col_stride()};
}

} // namespace detail

template <class T>
[[nodiscard]] MatrixView<T> submatrix(MatrixView<T> matrix, std::size_t row, std::size_t column,
                                      std::size_t rows, std::size_t cols) {
    if (row > matrix.rows() || rows > matrix.rows() - row || column > matrix.cols() ||
        cols > matrix.cols() - column)
        throw std::invalid_argument(
            "linalg submatrix is out of bounds: block " + vm::base::text(rows) + "x" +
            vm::base::text(cols) + " at (" + vm::base::text(row) + ", " + vm::base::text(column) +
            ") in " + vm::base::text(matrix.rows()) + "x" + vm::base::text(matrix.cols()));
    if (rows == 0U || cols == 0U)
        return {matrix.data(), rows, cols, matrix.row_stride(), matrix.col_stride()};
    if (matrix.data() == nullptr) {
        if (!matrix.empty())
            throw std::invalid_argument(
                "linalg nonempty view has null storage: " + vm::base::text(matrix.rows()) + "x" +
                vm::base::text(matrix.cols()));
        return {nullptr, rows, cols, matrix.row_stride(), matrix.col_stride()};
    }
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    if ((row != 0U && matrix.row_stride() > maximum / row) ||
        (column != 0U && matrix.col_stride() > maximum / column))
        throw std::invalid_argument("linalg view offset overflow: row " + vm::base::text(row) +
                                    " x row stride " + vm::base::text(matrix.row_stride()) +
                                    ", column " + vm::base::text(column) + " x column stride " +
                                    vm::base::text(matrix.col_stride()));
    const auto row_offset = row * matrix.row_stride();
    const auto column_offset = column * matrix.col_stride();
    if (column_offset > maximum - row_offset)
        throw std::invalid_argument("linalg view offset overflow: row offset " +
                                    vm::base::text(row_offset) + " + column offset " +
                                    vm::base::text(column_offset));
    const std::size_t offset = row_offset + column_offset;
    using Element = std::remove_cv_t<T>;
    if (offset > std::numeric_limits<std::size_t>::max() / sizeof(Element))
        throw std::invalid_argument("linalg view byte offset overflow: element offset " +
                                    vm::base::text(offset) + " x " +
                                    vm::base::text(sizeof(Element)) + " bytes");
    const std::size_t byte_offset = offset * sizeof(Element);
    const auto address = reinterpret_cast<std::uintptr_t>(matrix.data());
    if (static_cast<std::uintmax_t>(byte_offset) >
        static_cast<std::uintmax_t>(std::numeric_limits<std::uintptr_t>::max() - address))
        throw std::invalid_argument("linalg view address overflow: byte offset " +
                                    vm::base::text(byte_offset) + " past address " +
                                    vm::base::text(address));
    return {matrix.data() + offset, rows, cols, matrix.row_stride(), matrix.col_stride()};
}

} // namespace vm::linalg

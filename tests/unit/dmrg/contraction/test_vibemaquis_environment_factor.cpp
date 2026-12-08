#include "block_contraction.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "environment_factor_oracle.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_matrix.hpp"
#include "vibemaquis_allocation_counter.hpp"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <stdlib.h>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
thread_local bool count_allocations = false;
thread_local std::size_t nallocations = 0U;

#ifndef VM_TEST_TSAN
void* allocate(std::size_t size, std::size_t alignment = alignof(std::max_align_t)) {
    void* value = nullptr;
    if (alignment <= alignof(std::max_align_t))
        value = std::malloc(size == 0U ? 1U : size);
    else if (posix_memalign(&value, alignment, size == 0U ? alignment : size) != 0)
        value = nullptr;
    if (value == nullptr)
        throw std::bad_alloc();
    if (count_allocations)
        ++nallocations;
    return value;
}
#endif

struct Block {
    vibemaquis::DenseMatrix<double> values;
    Block(std::size_t rows, std::size_t cols) : values(rows, cols) {}
    Block(const Block& other) : values(other.values.rows(), other.values.cols()) {
        std::copy_n(other.values.data(), other.values.size(), values.data());
    }
    Block(Block&&) noexcept = default;
    Block& operator=(Block&&) noexcept = default;
};

vibemaquis::EnvironmentFactor asymmetric_factor(vibemaquis::detail::BlockContractionOrder order) {
    using namespace vibemaquis;
    EnvironmentFactor factor;
    factor.input_block = 0U;
    factor.output_block = 1U;
    factor.order = order;
    factor.left = DenseMatrix<double>(2U, 3U);
    factor.right = DenseMatrix<double>(4U, 2U);
    for (std::size_t c = 0; c < factor.left.cols(); ++c)
        for (std::size_t r = 0; r < factor.left.rows(); ++r)
            factor.left(r, c) = 0.2 + static_cast<double>(3U * r + c);
    for (std::size_t c = 0; c < factor.right.cols(); ++c)
        for (std::size_t r = 0; r < factor.right.rows(); ++r)
            factor.right(r, c) = -0.4 + static_cast<double>(r + 5U * c);
    return factor;
}
} // namespace

#ifndef VM_TEST_TSAN
void* operator new(std::size_t size) {
    return allocate(size);
}
void* operator new[](std::size_t size) {
    return allocate(size);
}
void* operator new(std::size_t size, std::align_val_t alignment) {
    return allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return allocate(size);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return allocate(size);
    } catch (...) {
        return nullptr;
    }
}
void* operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept {
    try {
        return allocate(size, static_cast<std::size_t>(alignment));
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept {
    try {
        return allocate(size, static_cast<std::size_t>(alignment));
    } catch (...) {
        return nullptr;
    }
}
void operator delete(void* value) noexcept {
    std::free(value);
}
void operator delete[](void* value) noexcept {
    std::free(value);
}
void operator delete(void* value, std::size_t) noexcept {
    std::free(value);
}
void operator delete[](void* value, std::size_t) noexcept {
    std::free(value);
}
void operator delete(void* value, std::align_val_t) noexcept {
    std::free(value);
}
void operator delete[](void* value, std::align_val_t) noexcept {
    std::free(value);
}
void operator delete(void* value, std::size_t, std::align_val_t) noexcept {
    std::free(value);
}
void operator delete[](void* value, std::size_t, std::align_val_t) noexcept {
    std::free(value);
}
void operator delete(void* value, const std::nothrow_t&) noexcept {
    std::free(value);
}
void operator delete[](void* value, const std::nothrow_t&) noexcept {
    std::free(value);
}
void operator delete(void* value, std::align_val_t, const std::nothrow_t&) noexcept {
    std::free(value);
}
void operator delete[](void* value, std::align_val_t, const std::nothrow_t&) noexcept {
    std::free(value);
}
#endif

namespace vibemaquis::test_allocations {
void begin() noexcept {
    nallocations = 0U;
    count_allocations = true;
}
std::size_t end() noexcept {
    count_allocations = false;
    return nallocations;
}
} // namespace vibemaquis::test_allocations

TEST_CASE("vibemaquis environment operands move with explicit storage ownership",
          "[vibemaquis][environment-factor][ownership]") {
    using vibemaquis::DenseMatrix;
    using vibemaquis::EnvironmentOperand;
    static_assert(!std::is_copy_constructible_v<EnvironmentOperand>);
    static_assert(!std::is_copy_assignable_v<EnvironmentOperand>);
    static_assert(std::is_nothrow_move_constructible_v<EnvironmentOperand>);
    static_assert(std::is_nothrow_move_assignable_v<EnvironmentOperand>);

    // The moved-from state is an explicit EnvironmentOperand contract under
    // test, not an accidental reuse.
    // NOLINTBEGIN(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    DenseMatrix<double> matrix(2U, 2U);
    matrix.fill(3.0);
    EnvironmentOperand owned(std::move(matrix));
    EnvironmentOperand moved(std::move(owned));
    REQUIRE_FALSE(moved.is_borrowed());
    REQUIRE(moved(1U, 1U) == 3.0);
    const auto* moved_identity = std::as_const(moved).data();
    auto& self = moved;
    moved = std::move(self);
    REQUIRE(std::as_const(moved).data() == moved_identity);
    REQUIRE(moved.rows() == 2U);
    REQUIRE(moved.cols() == 2U);
    REQUIRE(moved.ld() == 2U);
    REQUIRE(moved(1U, 1U) == 3.0);
    REQUIRE(owned.data() == nullptr);
    REQUIRE(owned.rows() == 0U);

    double storage[4]{1.0, 2.0, 3.0, 4.0};
    auto borrowed = EnvironmentOperand::borrow(storage, 2U, 2U, 2U);
    EnvironmentOperand moved_borrowed(std::move(borrowed));
    REQUIRE(std::as_const(moved_borrowed).data() == storage);
    REQUIRE(moved_borrowed.is_borrowed());
    REQUIRE_THROWS_AS(moved_borrowed.fill(0.0), std::logic_error);
    REQUIRE(borrowed.data() == nullptr);
    REQUIRE_FALSE(borrowed.is_borrowed());
    // NOLINTEND(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
}

TEST_CASE("vibemaquis environment contraction pins both orders across dense-plan move",
          "[vibemaquis][environment-factor][allocation][lifetime]") {
    using namespace vibemaquis;
    using Catch::Matchers::WithinAbs;
    std::vector<Block> input{{2U, 4U}, {3U, 2U}};
    std::vector<Block> left_output{{2U, 4U}, {3U, 2U}};
    std::vector<Block> right_output{{2U, 4U}, {3U, 2U}};
    for (std::size_t c = 0; c < 4U; ++c)
        for (std::size_t r = 0; r < 2U; ++r)
            input[0].values(r, c) = -1.3 + static_cast<double>(2U * c + 3U * r);

    std::vector<EnvironmentFactor> left_factors;
    left_factors.push_back(asymmetric_factor(detail::BlockContractionOrder::left_first));
    std::vector<EnvironmentFactor> right_factors;
    right_factors.push_back(asymmetric_factor(detail::BlockContractionOrder::right_first));
    EnvironmentContractionPlan left_plan(std::move(left_factors), {{2U, 4U}, {3U, 2U}});
    EnvironmentContractionPlan right_plan(std::move(right_factors), {{2U, 4U}, {3U, 2U}});
    for (auto& block : left_output)
        block.values.fill(19.0);
    REQUIRE(left_plan.factors().front().order == detail::BlockContractionOrder::left_first);
    REQUIRE(right_plan.factors().front().order == detail::BlockContractionOrder::right_first);
    REQUIRE(left_plan.statistics().first_stage_mac == 24U);
    REQUIRE(left_plan.statistics().second_stage_mac == 24U);
    REQUIRE(right_plan.statistics().first_stage_mac == 16U);
    REQUIRE(right_plan.statistics().second_stage_mac == 12U);

    left_plan.apply(&input, &left_output, std::span<const Block>(input),
                    std::span<Block>(left_output));
    REQUIRE(std::all_of(left_output[0].values.data(),
                        left_output[0].values.data() + left_output[0].values.size(),
                        [](double value) { return value == 0.0; }));
    right_plan.apply(&input, &right_output, std::span<const Block>(input),
                     std::span<Block>(right_output));
    std::vector<EnvironmentFactor> fallback_factors;
    fallback_factors.push_back(asymmetric_factor(detail::BlockContractionOrder::left_first));
    auto fallback_executor = std::make_shared<vm::execution::TaskExecutor>(3U);
    EnvironmentContractionPlan fallback_plan(std::move(fallback_factors), {{2U, 4U}, {3U, 2U}},
                                             fallback_executor);
    std::vector<Block> fallback_output{{2U, 4U}, {3U, 2U}};
    for (auto& block : fallback_output)
        block.values.fill(19.0);
    fallback_plan.apply(&input, &fallback_output, std::span<const Block>(input),
                        std::span<Block>(fallback_output));
    REQUIRE(std::all_of(fallback_output[0].values.data(),
                        fallback_output[0].values.data() + fallback_output[0].values.size(),
                        [](double value) { return value == 0.0; }));
    REQUIRE(fallback_plan.statistics().selected_nlanes == 3U);
    REQUIRE(fallback_plan.statistics().active_output_nbuckets == 1U);
    for (std::size_t block = 0U; block < fallback_output.size(); ++block)
        for (std::size_t element = 0U; element < fallback_output[block].values.size(); ++element)
            REQUIRE(fallback_output[block].values.data()[element] ==
                    left_output[block].values.data()[element]);
    for (std::size_t c = 0; c < 2U; ++c)
        for (std::size_t r = 0; r < 3U; ++r) {
            double expected = 0.0;
            for (std::size_t ji = 0; ji < 4U; ++ji)
                for (std::size_t ii = 0; ii < 2U; ++ii)
                    expected += left_plan.factors()[0].left(ii, r) * input[0].values(ii, ji) *
                                left_plan.factors()[0].right(ji, c);
            REQUIRE_THAT(left_output[1].values(r, c), WithinAbs(expected, 1.0e-12));
            REQUIRE_THAT(right_output[1].values(r, c), WithinAbs(expected, 1.0e-12));
        }

    // The dense contraction cache points into its all-owned factor vector. Moving
    // the plan must preserve those pointers and the resulting action.
    EnvironmentContractionPlan moved_left_plan(std::move(left_plan));
    std::vector<Block> moved_output{{2U, 4U}, {3U, 2U}};
    moved_left_plan.apply(&input, &moved_output, std::span<const Block>(input),
                          std::span<Block>(moved_output));
    for (std::size_t element = 0U; element < moved_output[1].values.size(); ++element)
        REQUIRE_THAT(moved_output[1].values.data()[element],
                     WithinAbs(right_output[1].values.data()[element], 1.0e-12));

    // Warm any backend state, then count the entire production apply call.
    moved_left_plan.apply(&input, &left_output, std::span<const Block>(input),
                          std::span<Block>(left_output));
    test_allocations::begin();
    for (int repetition = 0; repetition < 8; ++repetition)
        moved_left_plan.apply(&input, &left_output, std::span<const Block>(input),
                              std::span<Block>(left_output));
    REQUIRE(test_allocations::end() == 0U);
}

TEST_CASE(
    "vibemaquis compact environment tiles honor offsets padded LD and coefficient cancellation",
    "[vibemaquis][environment-factor][compact][allocation]") {
    using namespace vibemaquis;
    using Catch::Matchers::WithinAbs;

    // Logical left is 2x2 with LD 3; logical right is 2x3 with LD 4.
    const double left_storage[]{1.5, -0.5, 91.0, -2.0, 0.75, 92.0};
    const double right_storage[]{0.5,  -1.0, 81.0,  82.0, 2.0,  0.25,
                                 83.0, 84.0, -0.75, 1.25, 85.0, 86.0};
    EnvironmentFactor tile;
    tile.input_row = 1U;
    tile.input_column = 2U;
    tile.output_row = 2U;
    tile.output_column = 1U;
    tile.left = EnvironmentOperand::borrow(left_storage, 2U, 2U, 3U);
    tile.right = EnvironmentOperand::borrow(right_storage, 2U, 3U, 4U);
    std::vector<EnvironmentFactor> tiles;
    tiles.push_back(std::move(tile));
    EnvironmentContractionPlan plan(std::move(tiles), {{4U, 5U}});

    std::vector<Block> input{{4U, 5U}};
    std::vector<Block> output{{4U, 5U}};
    for (std::size_t column = 0U; column < 5U; ++column)
        for (std::size_t row = 0U; row < 4U; ++row) {
            input[0].values(row, column) = -1.25 + static_cast<double>(row + 3U * column);
            output[0].values(row, column) = 17.0;
        }
    plan.apply(&input, &output, std::span<const Block>(input), std::span<Block>(output));
    for (std::size_t output_column = 0U; output_column < 5U; ++output_column)
        for (std::size_t output_row = 0U; output_row < 4U; ++output_row) {
            double expected = 0.0;
            if (output_row >= 2U && output_row < 4U && output_column >= 1U && output_column < 4U)
                for (std::size_t input_column = 0U; input_column < 2U; ++input_column)
                    for (std::size_t input_row = 0U; input_row < 2U; ++input_row)
                        expected += left_storage[input_row + (output_row - 2U) * 3U] *
                                    input[0].values(1U + input_row, 2U + input_column) *
                                    right_storage[input_column + (output_column - 1U) * 4U];
            REQUIRE_THAT(output[0].values(output_row, output_column), WithinAbs(expected, 1.0e-12));
        }

    std::vector<Block> diagonal{{4U, 5U}};
    diagonal[0].values.fill(9.0);
    plan.diagonal(std::span<Block>(diagonal));
    for (std::size_t column = 0U; column < 5U; ++column)
        for (std::size_t row = 0U; row < 4U; ++row) {
            double expected = 0.0;
            if (row == 2U && (column == 2U || column == 3U))
                expected = left_storage[1U] * right_storage[(column - 2U) + (column - 1U) * 4U];
            REQUIRE_THAT(diagonal[0].values(row, column), WithinAbs(expected, 1.0e-12));
        }

    plan.apply(&input, &output, std::span<const Block>(input), std::span<Block>(output));
    test_allocations::begin();
    for (int repetition = 0; repetition < 8; ++repetition)
        plan.apply(&input, &output, std::span<const Block>(input), std::span<Block>(output));
    REQUIRE(test_allocations::end() == 0U);
    REQUIRE_THROWS_AS(
        plan.apply(&input, &input, std::span<const Block>(input), std::span<Block>(input)),
        std::invalid_argument);

    EnvironmentFactor positive;
    positive.left = EnvironmentOperand::borrow(left_storage, 2U, 2U, 3U);
    positive.right = EnvironmentOperand::borrow(right_storage, 2U, 3U, 4U);
    positive.input_row = positive.output_row = 1U;
    positive.input_column = positive.output_column = 1U;
    EnvironmentFactor negative;
    negative.input_row = negative.output_row = 1U;
    negative.input_column = negative.output_column = 1U;
    negative.coefficient = -1.0;
    negative.left = EnvironmentOperand::borrow(left_storage, 2U, 2U, 3U);
    negative.right = EnvironmentOperand::borrow(right_storage, 2U, 3U, 4U);
    std::vector<EnvironmentFactor> cancelling;
    cancelling.push_back(std::move(positive));
    cancelling.push_back(std::move(negative));
    EnvironmentContractionPlan cancellation(std::move(cancelling), {{4U, 5U}});
    std::vector<Block> cancellation_apply{{4U, 5U}};
    std::vector<Block> cancellation_diagonal{{4U, 5U}};
    cancellation.apply(&input, &cancellation_apply, std::span<const Block>(input),
                       std::span<Block>(cancellation_apply));
    cancellation.diagonal(std::span<Block>(cancellation_diagonal));
    for (std::size_t element = 0U; element < cancellation_apply[0].values.size(); ++element) {
        REQUIRE_THAT(cancellation_apply[0].values.data()[element], WithinAbs(0.0, 1.0e-12));
        REQUIRE_THAT(cancellation_diagonal[0].values.data()[element], WithinAbs(0.0, 1.0e-12));
    }
}

TEST_CASE("vibemaquis lazy assembled operands preserve dense contraction without allocations",
          "[vibemaquis][environment-factor][lazy][allocation][lifetime][threads]") {
    using namespace vibemaquis;
    using Catch::Matchers::WithinAbs;

    // Two padded source rows assemble the left 2x2 operand with independent
    // destination offsets. The right source is also padded.
    const double top[]{1.5, 91.0, -2.0, 92.0};
    const double bottom[]{-0.5, 81.0, 0.75, 82.0};
    const double right_source[]{0.5,  -1.0, 71.0,  72.0, 2.0,  0.25,
                                73.0, 74.0, -0.75, 1.25, 75.0, 76.0};
    auto left_assembly = std::make_shared<EnvironmentOperandAssembly>();
    left_assembly->rows = 2U;
    left_assembly->cols = 2U;
    left_assembly->pieces = {{top, 1U, 2U, 2U, 0U, 0U, 1.0}, {bottom, 1U, 2U, 2U, 1U, 0U, 1.0}};
    auto right_assembly = std::make_shared<EnvironmentOperandAssembly>();
    right_assembly->rows = 2U;
    right_assembly->cols = 3U;
    right_assembly->pieces = {{right_source, 2U, 3U, 4U, 0U, 0U, 1.0}};

    EnvironmentFactor lazy;
    lazy.input_row = 1U;
    lazy.input_column = 2U;
    lazy.output_row = 2U;
    lazy.output_column = 1U;
    lazy.assemblies = std::make_unique<EnvironmentFactorAssemblies>(
        EnvironmentFactorAssemblies{left_assembly, right_assembly});
    std::vector<EnvironmentFactor> lazy_factors;
    lazy_factors.push_back(std::move(lazy));
    EnvironmentContractionPlan lazy_plan(std::move(lazy_factors), {{4U, 5U}});

    EnvironmentFactor dense;
    dense.input_row = 1U;
    dense.input_column = 2U;
    dense.output_row = 2U;
    dense.output_column = 1U;
    dense.left = DenseMatrix<double>(2U, 2U);
    dense.right = DenseMatrix<double>(2U, 3U);
    dense.left(0U, 0U) = top[0U];
    dense.left(0U, 1U) = top[2U];
    dense.left(1U, 0U) = bottom[0U];
    dense.left(1U, 1U) = bottom[2U];
    for (std::size_t column = 0U; column < 3U; ++column)
        for (std::size_t row = 0U; row < 2U; ++row)
            dense.right(row, column) = right_source[row + column * 4U];
    std::vector<EnvironmentFactor> dense_factors;
    dense_factors.push_back(std::move(dense));
    EnvironmentContractionPlan dense_plan(std::move(dense_factors), {{4U, 5U}});

    EnvironmentContractionPlan moved_plan(std::move(lazy_plan));
    std::vector<Block> input{{4U, 5U}};
    std::vector<Block> lazy_output{{4U, 5U}};
    std::vector<Block> dense_output{{4U, 5U}};
    for (std::size_t column = 0U; column < 5U; ++column)
        for (std::size_t row = 0U; row < 4U; ++row)
            input[0].values(row, column) = -1.25 + static_cast<double>(row + 3U * column);
    moved_plan.apply(&input, &lazy_output, std::span<const Block>(input),
                     std::span<Block>(lazy_output));
    dense_plan.apply(&input, &dense_output, std::span<const Block>(input),
                     std::span<Block>(dense_output));
    for (std::size_t element = 0U; element < lazy_output[0].values.size(); ++element) {
        REQUIRE_THAT(lazy_output[0].values.data()[element],
                     WithinAbs(dense_output[0].values.data()[element], 1.0e-12));
    }
    std::vector<Block> lazy_diagonal{{4U, 5U}};
    std::vector<Block> dense_diagonal{{4U, 5U}};
    moved_plan.diagonal(std::span<Block>(lazy_diagonal));
    dense_plan.diagonal(std::span<Block>(dense_diagonal));
    for (std::size_t element = 0U; element < lazy_diagonal[0].values.size(); ++element)
        REQUIRE_THAT(lazy_diagonal[0].values.data()[element],
                     WithinAbs(dense_diagonal[0].values.data()[element], 1.0e-12));

    test_allocations::begin();
    for (int repetition = 0; repetition < 8; ++repetition) {
        moved_plan.apply(&input, &lazy_output, std::span<const Block>(input),
                         std::span<Block>(lazy_output));
        moved_plan.diagonal(std::span<Block>(lazy_diagonal));
    }
    REQUIRE(test_allocations::end() == 0U);

    const auto make_lazy = [&](std::size_t output_block) {
        EnvironmentFactor factor;
        factor.input_block = 0U;
        factor.output_block = output_block;
        factor.input_row = 1U;
        factor.input_column = 2U;
        factor.output_row = 2U;
        factor.output_column = 1U;
        factor.assemblies = std::make_unique<EnvironmentFactorAssemblies>(
            EnvironmentFactorAssemblies{left_assembly, right_assembly});
        return factor;
    };
    std::vector<EnvironmentFactor> parallel_factors;
    parallel_factors.push_back(make_lazy(0U));
    parallel_factors.push_back(make_lazy(1U));
    auto executor = std::make_shared<vm::execution::TaskExecutor>(2U);
    EnvironmentContractionPlan parallel_plan(std::move(parallel_factors), {{4U, 5U}, {4U, 5U}},
                                             executor);
    std::vector<Block> parallel_input{input.front(), input.front()};
    std::vector<Block> parallel_output{{4U, 5U}, {4U, 5U}};
    for (int repetition = 0; repetition < 8; ++repetition)
        parallel_plan.apply(&parallel_input, &parallel_output,
                            std::span<const Block>(parallel_input),
                            std::span<Block>(parallel_output));
    test_allocations::begin();
    for (int repetition = 0; repetition < 8; ++repetition)
        parallel_plan.apply(&parallel_input, &parallel_output,
                            std::span<const Block>(parallel_input),
                            std::span<Block>(parallel_output));
    REQUIRE(test_allocations::end() == 0U);
    for (const auto& block : parallel_output)
        for (std::size_t element = 0U; element < block.values.size(); ++element)
            REQUIRE_THAT(block.values.data()[element],
                         WithinAbs(lazy_output[0].values.data()[element], 1.0e-12));

    auto cancelling = std::make_shared<EnvironmentOperandAssembly>();
    cancelling->rows = 2U;
    cancelling->cols = 2U;
    cancelling->pieces = {{top, 1U, 2U, 2U, 0U, 0U, 1.0},
                          {top, 1U, 2U, 2U, 0U, 0U, -1.0},
                          {bottom, 1U, 2U, 2U, 1U, 0U, 1.0},
                          {bottom, 1U, 2U, 2U, 1U, 0U, -1.0}};
    EnvironmentFactor zero;
    zero.assemblies = std::make_unique<EnvironmentFactorAssemblies>(
        EnvironmentFactorAssemblies{std::move(cancelling), {}});
    zero.right = DenseMatrix<double>(2U, 2U);
    zero.right.fill(1.0);
    std::vector<EnvironmentFactor> zero_factors;
    zero_factors.push_back(std::move(zero));
    EnvironmentContractionPlan zero_plan(std::move(zero_factors), {{2U, 2U}});
    std::vector<Block> zero_input{{2U, 2U}};
    std::vector<Block> zero_apply{{2U, 2U}};
    std::vector<Block> zero_diagonal{{2U, 2U}};
    zero_input[0].values.fill(1.0);
    zero_plan.apply(&zero_input, &zero_apply, std::span<const Block>(zero_input),
                    std::span<Block>(zero_apply));
    zero_plan.diagonal(std::span<Block>(zero_diagonal));
    for (std::size_t element = 0U; element < zero_apply[0].values.size(); ++element) {
        REQUIRE(zero_apply[0].values.data()[element] == 0.0);
        REQUIRE(zero_diagonal[0].values.data()[element] == 0.0);
    }
}

TEST_CASE("vibemaquis environment contraction borrows immutable operands across a move",
          "[vibemaquis][environment-factor][lifetime][statistics]") {
    using namespace vibemaquis;
    using Catch::Matchers::WithinAbs;

    DenseMatrix<double> boundary(2U, 2U);
    boundary(0U, 0U) = 0.5;
    boundary(1U, 0U) = -0.25;
    boundary(0U, 1U) = 0.75;
    boundary(1U, 1U) = 1.25;
    const std::vector<double> original(boundary.data(), boundary.data() + boundary.size());

    std::vector<EnvironmentFactor> factors;
    for (int duplicate = 0; duplicate < 2; ++duplicate) {
        EnvironmentFactor factor;
        factor.left = DenseMatrix<double>(2U, 2U);
        factor.left.fill(0.0);
        factor.left(0U, 0U) = factor.left(1U, 1U) = 1.0;
        factor.right = EnvironmentOperand::borrow(boundary);
        factors.push_back(std::move(factor));
    }
    EnvironmentContractionPlan original_plan(std::move(factors), {{2U, 2U}});
    REQUIRE(original_plan.statistics().scratch_bytes == 32U);
    REQUIRE(original_plan.factors()[0].right.is_borrowed());
    REQUIRE(original_plan.factors()[1].right.data() == original_plan.factors()[0].right.data());

    EnvironmentContractionPlan moved_plan(std::move(original_plan));
    std::vector<Block> input{{2U, 2U}};
    std::vector<Block> output{{2U, 2U}};
    input[0].values(0U, 0U) = 1.0;
    input[0].values(1U, 0U) = 2.0;
    input[0].values(0U, 1U) = 3.0;
    input[0].values(1U, 1U) = 4.0;
    moved_plan.apply(&input, &output, std::span<const Block>(input), std::span<Block>(output));
    for (std::size_t column = 0U; column < 2U; ++column)
        for (std::size_t row = 0U; row < 2U; ++row) {
            double expected = 0.0;
            for (std::size_t inner = 0U; inner < 2U; ++inner)
                expected += 2.0 * input[0].values(row, inner) * boundary(inner, column);
            REQUIRE_THAT(output[0].values(row, column), WithinAbs(expected, 1.0e-12));
        }
    REQUIRE(std::equal(original.begin(), original.end(), boundary.data()));
}

TEST_CASE("vibemaquis environment contraction rejects every malformed descriptor layout",
          "[vibemaquis][environment-factor][validation]") {
    using namespace vibemaquis;
    const auto factors_with = [](EnvironmentFactor factor) {
        std::vector<EnvironmentFactor> factors;
        factors.push_back(std::move(factor));
        return factors;
    };
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(
            factors_with(asymmetric_factor(detail::BlockContractionOrder::left_first)), {{2U, 4U}}),
        std::invalid_argument); // output ordinal
    auto bad_input = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_input.input_block = 2U;
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(bad_input)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    auto bad_left = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_left.left = DenseMatrix<double>(3U, 3U);
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(bad_left)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    auto bad_right = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_right.right = DenseMatrix<double>(4U, 3U);
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(bad_right)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    auto bad_coefficient = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_coefficient.coefficient = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(bad_coefficient)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    auto bad_row_offset = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_row_offset.input_row = 1U;
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(bad_row_offset)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    auto bad_column_offset = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_column_offset.output_column = 1U;
    REQUIRE_THROWS_AS(EnvironmentContractionPlan(factors_with(std::move(bad_column_offset)),
                                                 {{2U, 4U}, {3U, 2U}}),
                      std::invalid_argument);
    double invalid_storage[4]{};
    auto bad_ld = asymmetric_factor(detail::BlockContractionOrder::left_first);
    bad_ld.left = EnvironmentOperand::borrow(invalid_storage, 2U, 3U, 1U);
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(bad_ld)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    auto null_storage = asymmetric_factor(detail::BlockContractionOrder::left_first);
    null_storage.left = EnvironmentOperand::borrow(nullptr, 2U, 3U, 2U);
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(null_storage)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);

    const double assembly_source[4]{};
    const auto bad_assembly = [&](EnvironmentOperandPiece piece) {
        auto assembly = std::make_shared<EnvironmentOperandAssembly>();
        assembly->rows = 2U;
        assembly->cols = 3U;
        assembly->pieces.push_back(piece);
        auto factor = asymmetric_factor(detail::BlockContractionOrder::left_first);
        factor.left = EnvironmentOperand{};
        factor.assemblies = std::make_unique<EnvironmentFactorAssemblies>(
            EnvironmentFactorAssemblies{std::move(assembly), {}});
        return factor;
    };
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(bad_assembly({nullptr, 2U, 3U, 2U, 0U, 0U, 1.0})),
                                   {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);
    REQUIRE_THROWS_AS(EnvironmentContractionPlan(
                          factors_with(bad_assembly({assembly_source, 2U, 3U, 1U, 0U, 0U, 1.0})),
                          {{2U, 4U}, {3U, 2U}}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(EnvironmentContractionPlan(
                          factors_with(bad_assembly({assembly_source, 2U, 3U, 2U, 1U, 0U, 1.0})),
                          {{2U, 4U}, {3U, 2U}}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(EnvironmentContractionPlan(
                          factors_with(bad_assembly({assembly_source, 2U, 3U, 2U, 0U, 0U,
                                                     std::numeric_limits<double>::infinity()})),
                          {{2U, 4U}, {3U, 2U}}),
                      std::invalid_argument);
    auto ambiguous = bad_assembly({assembly_source, 2U, 3U, 2U, 0U, 0U, 1.0});
    ambiguous.left = DenseMatrix<double>(2U, 3U);
    REQUIRE_THROWS_AS(
        EnvironmentContractionPlan(factors_with(std::move(ambiguous)), {{2U, 4U}, {3U, 2U}}),
        std::invalid_argument);

    EnvironmentContractionPlan plan(
        factors_with(asymmetric_factor(detail::BlockContractionOrder::left_first)),
        {{2U, 4U}, {3U, 2U}});
    std::vector<Block> input{{2U, 4U}, {3U, 2U}};
    std::vector<Block> malformed_output{{2U, 4U}, {2U, 3U}};
    REQUIRE_THROWS_AS(plan.apply(&input, &malformed_output, std::span<const Block>(input),
                                 std::span<Block>(malformed_output)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(plan.diagonal(std::span<Block>(malformed_output)), std::invalid_argument);
    std::vector<Block> missing{{2U, 4U}};
    REQUIRE_THROWS_AS(plan.diagonal(std::span<Block>(missing)), std::invalid_argument);
}

TEST_CASE("vibemaquis environment contraction owns output buckets across executor lanes",
          "[vibemaquis][environment-factor][threads]") {
    using namespace vibemaquis;
    const auto make_factors = [] {
        std::vector<EnvironmentFactor> factors;
        for (std::size_t ordinal = 0U; ordinal < 4U; ++ordinal) {
            EnvironmentFactor factor;
            factor.input_block = ordinal % 3U;
            factor.output_block = ordinal < 2U ? 0U : ordinal - 1U;
            factor.coefficient = ordinal == 1U ? -0.25 : 1.0 + 0.1 * static_cast<double>(ordinal);
            DenseMatrix<double> left(2U, 2U), right(2U, 2U);
            for (std::size_t column = 0U; column < 2U; ++column)
                for (std::size_t row = 0U; row < 2U; ++row) {
                    left(row, column) = 0.2 + static_cast<double>(ordinal + row + 2U * column);
                    right(row, column) = -0.3 + static_cast<double>(ordinal + 3U * row + column);
                }
            factor.left = std::move(left);
            factor.right = std::move(right);
            factors.push_back(std::move(factor));
        }
        return factors;
    };

    std::vector<Block> input{{2U, 2U}, {2U, 2U}, {2U, 2U}, {2U, 2U}};
    std::vector<Block> serial_output{{2U, 2U}, {2U, 2U}, {2U, 2U}, {2U, 2U}};
    std::vector<Block> parallel_output{{2U, 2U}, {2U, 2U}, {2U, 2U}, {2U, 2U}};
    for (std::size_t block = 0U; block < input.size(); ++block)
        for (std::size_t element = 0U; element < input[block].values.size(); ++element)
            input[block].values.data()[element] =
                0.5 + static_cast<double>(block) + 0.125 * static_cast<double>(element);
    for (auto& block : parallel_output)
        block.values.fill(99.0);

    const std::vector<EnvironmentBlockExtent> extents(4U, {2U, 2U});
    auto serial_executor = std::make_shared<vm::execution::TaskExecutor>(1U);
    EnvironmentContractionPlan serial(make_factors(), extents, serial_executor);
    auto executor = std::make_shared<vm::execution::TaskExecutor>(3U);
    EnvironmentContractionPlan parallel(make_factors(), extents, executor);
    REQUIRE(parallel.statistics().output_nbuckets == 4U);
    REQUIRE(parallel.statistics().active_output_nbuckets == 3U);
    REQUIRE(parallel.statistics().selected_nlanes == 3U);
    REQUIRE(parallel.statistics().contraction_task_count == 3U);

    serial.apply(&input, &serial_output, std::span<const Block>(input),
                 std::span<Block>(serial_output));
    for (int repetition = 0; repetition < 16; ++repetition)
        parallel.apply(&input, &parallel_output, std::span<const Block>(input),
                       std::span<Block>(parallel_output));
    for (std::size_t block = 0U; block < serial_output.size(); ++block)
        for (std::size_t element = 0U; element < serial_output[block].values.size(); ++element)
            REQUIRE(parallel_output[block].values.data()[element] ==
                    serial_output[block].values.data()[element]);
    for (std::size_t element = 0U; element < parallel_output[3].values.size(); ++element)
        REQUIRE(parallel_output[3].values.data()[element] == 0.0);
}

TEST_CASE("block contraction checked sum rejects overflow",
          "[vibemaquis][environment-factor][contraction][validation]") {
    REQUIRE_THROWS_AS(
        vibemaquis::detail::checked_contraction_sum(std::numeric_limits<std::size_t>::max(), 1U),
        std::overflow_error);
}

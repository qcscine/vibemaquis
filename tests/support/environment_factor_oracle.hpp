#pragma once

#include "dmrg/tensor/reduced_tensor.hpp"
#include "environment_block_contraction_oracle.hpp"
#include "execution/task_executor.hpp"
#include "mpo.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vibemaquis {

// A contraction operand is either an owned compiler-generated matrix or an immutable
// view of update-local storage (normally a boundary block). Borrowing is
// intentionally lvalue-only: the owner must outlive the contraction plan and must
// not be refreshed or mutated until the plan is destroyed.
class EnvironmentOperand {
public:
    EnvironmentOperand() = default;
    EnvironmentOperand(const EnvironmentOperand&) = delete;
    EnvironmentOperand& operator=(const EnvironmentOperand&) = delete;
    EnvironmentOperand(EnvironmentOperand&& other) noexcept { *this = std::move(other); }
    EnvironmentOperand& operator=(EnvironmentOperand&& other) noexcept {
        if (this == &other)
            return *this;
        owned_ = std::move(other.owned_);
        rows_ = std::exchange(other.rows_, 0U);
        cols_ = std::exchange(other.cols_, 0U);
        ld_ = std::exchange(other.ld_, 0U);
        borrowed_ = std::exchange(other.borrowed_, false);
        data_ = borrowed_ ? std::exchange(other.data_, nullptr) : owned_.data();
        other.data_ = nullptr;
        return *this;
    }
    EnvironmentOperand(DenseMatrix<double> matrix) noexcept
        : owned_(std::move(matrix)), data_(owned_.data()), rows_(owned_.rows()),
          cols_(owned_.cols()), ld_(owned_.ld()) {}
    EnvironmentOperand& operator=(DenseMatrix<double> matrix) noexcept {
        owned_ = std::move(matrix);
        data_ = owned_.data();
        rows_ = owned_.rows();
        cols_ = owned_.cols();
        ld_ = owned_.ld();
        borrowed_ = false;
        return *this;
    }

    [[nodiscard]] static EnvironmentOperand borrow(const DenseMatrix<double>& matrix) noexcept {
        return borrow(matrix.data(), matrix.rows(), matrix.cols(), matrix.ld());
    }
    [[nodiscard]] static EnvironmentOperand borrow(const double* data, std::size_t rows,
                                                   std::size_t cols,
                                                   std::size_t leading_dimension) noexcept {
        EnvironmentOperand result;
        result.data_ = data;
        result.rows_ = rows;
        result.cols_ = cols;
        result.ld_ = leading_dimension;
        result.borrowed_ = true;
        return result;
    }
    static EnvironmentOperand borrow(DenseMatrix<double>&&) = delete;

    [[nodiscard]] bool is_borrowed() const noexcept { return borrowed_; }
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t ld() const noexcept { return ld_; }
    [[nodiscard]] const double* data() const noexcept { return data_; }
    [[nodiscard]] double* data() {
        if (is_borrowed())
            throw std::logic_error("borrowed environment operand is immutable");
        return owned_.data();
    }
    [[nodiscard]] const double& operator()(std::size_t row, std::size_t column) const {
        if (row >= rows() || column >= cols())
            throw std::out_of_range("environment operand index out of range");
        return data()[row + column * ld()];
    }
    [[nodiscard]] double& operator()(std::size_t row, std::size_t column) {
        if (is_borrowed())
            throw std::logic_error("borrowed environment operand is immutable");
        return owned_(row, column);
    }
    void fill(double value) {
        if (is_borrowed())
            throw std::logic_error("borrowed environment operand is immutable");
        owned_.fill(value);
    }

private:
    DenseMatrix<double> owned_;
    const double* data_ = nullptr;
    std::size_t rows_ = 0U;
    std::size_t cols_ = 0U;
    std::size_t ld_ = 0U;
    bool borrowed_ = false;
};

// A piece copied into a lazy assembled operand: an immutable host block borrowed for the
// contraction plan's lifetime, scaled and placed at its destination offset.
struct EnvironmentOperandPiece {
    const double* data = nullptr;
    std::size_t rows = 0U;
    std::size_t cols = 0U;
    std::size_t ld = 0U;
    std::size_t destination_row = 0U;
    std::size_t destination_column = 0U;
    double coefficient = 0.0;
};

using EnvironmentOperandPieces = std::vector<EnvironmentOperandPiece>;

struct EnvironmentOperandAssembly {
    std::size_t rows = 0U;
    std::size_t cols = 0U;
    EnvironmentOperandPieces pieces;
};

struct EnvironmentFactorAssemblies {
    std::shared_ptr<const EnvironmentOperandAssembly> left;
    std::shared_ptr<const EnvironmentOperandAssembly> right;
};

struct EnvironmentFactor {
    std::size_t input_block = 0U;
    std::size_t output_block = 0U;
    // Operand coordinates are explicit in both tensor dimensions. The left
    // tile spans input/output rows and the right tile spans input/output
    // columns.
    std::size_t input_row = 0U;
    std::size_t input_column = 0U;
    std::size_t output_row = 0U;
    std::size_t output_column = 0U;
    double coefficient = 1.0;
    detail::BlockContractionOrder order = detail::BlockContractionOrder::left_first;
    EnvironmentOperand left;
    EnvironmentOperand right;
    // Optional immutable route descriptors. One nullable holder keeps the
    // dense factor record compact while supporting either or both lazy sides.
    std::unique_ptr<const EnvironmentFactorAssemblies> assemblies;
    [[nodiscard]] const EnvironmentOperandAssembly* left_assembly() const noexcept {
        return assemblies && assemblies->left ? assemblies->left.get() : nullptr;
    }
    [[nodiscard]] const EnvironmentOperandAssembly* right_assembly() const noexcept {
        return assemblies && assemblies->right ? assemblies->right.get() : nullptr;
    }
};

struct EnvironmentBlockExtent {
    std::size_t rows = 0U;
    std::size_t cols = 0U;
    friend constexpr bool operator==(EnvironmentBlockExtent, EnvironmentBlockExtent) = default;
};

// The plan's size and work for progress reports: multiply-adds per stage, output blocks and
// their costs, and the largest lane's predicted load.
struct EnvironmentContractionStatistics {
    std::size_t nfactors = 0U;
    std::size_t first_stage_mac = 0U;
    std::size_t second_stage_mac = 0U;
    std::size_t mac = 0U;
    std::size_t scratch_bytes = 0U;
    std::size_t output_nbuckets = 0U;
    std::size_t active_output_nbuckets = 0U;
    std::size_t maximum_bucket_cost = 0U;
    std::size_t total_bucket_cost = 0U;
    std::size_t selected_nlanes = 1U;
    std::size_t predicted_maximum_lane_load = 0U;
    std::size_t contraction_task_count = 0U;
};

// Setup control shared by symmetry-specific compilers.
struct EnvironmentCompilationControl {
    std::shared_ptr<vm::execution::TaskExecutor> executor;
};

// Charge-free numerical contraction. Symmetry compilers resolve every ordinal and
// operand before construction. Owned generated operands, immutable borrowed boundary
// operands and lazy assemblies share one contraction path. Each output block is one
// task; executor lanes take the tasks largest first, so every lane owns its outputs.
class EnvironmentContractionPlan {
public:
    EnvironmentContractionPlan() = default;
    EnvironmentContractionPlan(std::vector<EnvironmentFactor> factors,
                               std::vector<EnvironmentBlockExtent> extents,
                               std::shared_ptr<vm::execution::TaskExecutor> executor = {});

    [[nodiscard]] const std::vector<EnvironmentFactor>& factors() const noexcept {
        return factors_;
    }
    [[nodiscard]] const std::vector<EnvironmentBlockExtent>& extents() const noexcept {
        return extents_;
    }
    [[nodiscard]] const EnvironmentContractionStatistics& statistics() const noexcept {
        return statistics_;
    }
    [[nodiscard]] std::size_t scratch_capacity() const noexcept {
        return workspaces_.empty() ? 0U : workspaces_.front().scratch.capacity();
    }
    template <class InputBlock, class OutputBlock>
    void apply(const void* input_owner, const void* output_owner, std::span<const InputBlock> input,
               std::span<OutputBlock> output) const {
        require_layout(input_owner, output_owner, input, output);
        apply_resolved(input, output, true);
    }

    template <class InputBlock, class OutputBlock>
    void apply_add(const void* input_owner, const void* output_owner,
                   std::span<const InputBlock> input, std::span<OutputBlock> output) const {
        require_layout(input_owner, output_owner, input, output);
        apply_resolved(input, output, false);
    }

    // Symmetry descriptors that have already performed their stronger full
    // charge/layout validation may skip the duplicate extent traversal.
    template <class InputBlock, class OutputBlock>
    void apply_validated(const void* input_owner, const void* output_owner,
                         std::span<const InputBlock> input, std::span<OutputBlock> output) const {
        require_distinct_owners(input_owner, output_owner);
        apply_resolved(input, output, true);
    }

    template <class OutputBlock>
    void diagonal(std::span<OutputBlock> output) const {
        require_output_layout(output);
        for (auto& block : output)
            block.values.fill(0.0);
        auto& workspace = workspaces_.front();
        const EnvironmentOperandAssembly* prepared_left_id = nullptr;
        const EnvironmentOperandAssembly* prepared_right_id = nullptr;
        for (const auto& factor : factors_) {
            if (factor.input_block != factor.output_block)
                continue;
            auto& block = output[factor.output_block].values;
            const auto prepared_left =
                prepare_operand(factor.left_assembly(), workspace.left_operand, prepared_left_id);
            const auto prepared_right = prepare_operand(factor.right_assembly(),
                                                        workspace.right_operand, prepared_right_id);
            const auto& left = factor.left_assembly() ? prepared_left : factor.left;
            const auto& right = factor.right_assembly() ? prepared_right : factor.right;
            const std::size_t row_begin = std::max(factor.input_row, factor.output_row);
            const std::size_t row_end =
                std::min(factor.input_row + left.rows(), factor.output_row + left.cols());
            const std::size_t column_begin = std::max(factor.input_column, factor.output_column);
            const std::size_t column_end =
                std::min(factor.input_column + right.rows(), factor.output_column + right.cols());
            for (std::size_t column = column_begin; column < column_end; ++column)
                for (std::size_t row = row_begin; row < row_end; ++row)
                    block(row, column) +=
                        factor.coefficient * left(row - factor.input_row, row - factor.output_row) *
                        right(column - factor.input_column, column - factor.output_column);
        }
    }

private:
    struct ContractionWorkspace {
        std::vector<double> scratch;
        std::vector<double> left_operand;
        std::vector<double> right_operand;
    };

    // One factor's contribution; lazy operands are assembled into the workspace unless the
    // previous factor of this lane used the same assembly.
    template <class InputBlock, class OutputBlock>
    void apply_factor(const EnvironmentFactor& factor, std::span<const InputBlock> input,
                      std::span<OutputBlock> output, ContractionWorkspace& workspace,
                      const EnvironmentOperandAssembly*& prepared_left_id,
                      const EnvironmentOperandAssembly*& prepared_right_id) const {
        const auto prepared_left =
            prepare_operand(factor.left_assembly(), workspace.left_operand, prepared_left_id);
        const auto prepared_right =
            prepare_operand(factor.right_assembly(), workspace.right_operand, prepared_right_id);
        const auto& left = factor.left_assembly() ? prepared_left : factor.left;
        const auto& right = factor.right_assembly() ? prepared_right : factor.right;
        detail::contract_blocks(left, input[factor.input_block].values, factor.input_row,
                                factor.input_column, right, output[factor.output_block].values,
                                factor.output_row, factor.output_column, factor.coefficient,
                                factor.order, workspace.scratch);
    }

    template <class InputBlock, class OutputBlock>
    void apply_serial_resolved(std::span<const InputBlock> input,
                               std::span<OutputBlock> output) const {
        auto& workspace = workspaces_.front();
        const EnvironmentOperandAssembly* prepared_left_id = nullptr;
        const EnvironmentOperandAssembly* prepared_right_id = nullptr;
        for (std::size_t index = 0U; index < factors_.size(); ++index) {
            apply_factor(factors_[index], input, output, workspace, prepared_left_id,
                         prepared_right_id);
        }
    }

    template <class InputBlock, class OutputBlock>
    void apply_parallel_resolved(std::span<const InputBlock> input,
                                 std::span<OutputBlock> output) const {
        executor_->execute([&](std::size_t lane) {
            auto& workspace = workspaces_[lane];
            const EnvironmentOperandAssembly* prepared_left_id = nullptr;
            const EnvironmentOperandAssembly* prepared_right_id = nullptr;
            for (const auto bucket_index : lane_buckets_[lane])
                for (const auto factor_index : buckets_[bucket_index].factor_indices) {
                    apply_factor(factors_[factor_index], input, output, workspace, prepared_left_id,
                                 prepared_right_id);
                }
        });
    }

    template <class InputBlock, class OutputBlock>
    void apply_resolved(std::span<const InputBlock> input, std::span<OutputBlock> output,
                        bool clear_output) const {
        if (clear_output)
            for (auto& block : output)
                block.values.fill(0.0);
        if (!executor_ || executor_->nlanes() == 1U || statistics_.contraction_task_count <= 1U)
            apply_serial_resolved(input, output);
        else
            apply_parallel_resolved(input, output);
    }

    [[nodiscard]] static EnvironmentOperand
    prepare_operand(const EnvironmentOperandAssembly* assembly, std::vector<double>& workspace,
                    const EnvironmentOperandAssembly*& prepared_id) {
        if (!assembly)
            return {};
        if (prepared_id != assembly) {
            const auto elements = assembly->rows * assembly->cols;
            std::fill_n(workspace.data(), elements, 0.0);
            for (const auto& piece : assembly->pieces)
                for (std::size_t column = 0U; column < piece.cols; ++column)
                    for (std::size_t row = 0U; row < piece.rows; ++row)
                        workspace[piece.destination_row + row +
                                  (piece.destination_column + column) * assembly->rows] +=
                            piece.coefficient * piece.data[row + column * piece.ld];
            prepared_id = assembly;
        }
        return EnvironmentOperand::borrow(workspace.data(), assembly->rows, assembly->cols,
                                          assembly->rows);
    }

    static void require_distinct_owners(const void* input_owner, const void* output_owner) {
        if (input_owner == output_owner)
            throw std::invalid_argument("environment contraction rejects aliased input/output");
    }

    template <class Block>
    void require_block_layout(std::span<const Block> blocks) const {
        if (blocks.size() != extents_.size())
            throw std::invalid_argument(
                "environment contraction block count differs from descriptor");
        for (std::size_t block = 0U; block < blocks.size(); ++block)
            if (blocks[block].values.rows() != extents_[block].rows ||
                blocks[block].values.cols() != extents_[block].cols)
                throw std::invalid_argument(
                    "environment contraction block extent differs from descriptor");
    }

    template <class Block>
    void require_output_layout(std::span<Block> blocks) const {
        require_block_layout(std::span<const Block>(blocks.data(), blocks.size()));
    }

    template <class InputBlock, class OutputBlock>
    void require_layout(const void* input_owner, const void* output_owner,
                        std::span<const InputBlock> input, std::span<OutputBlock> output) const {
        require_distinct_owners(input_owner, output_owner);
        require_block_layout(input);
        require_output_layout(output);
    }

    struct ContractionBucket {
        std::size_t output_block = 0U;
        std::vector<std::size_t> factor_indices;
        std::size_t cost = 0U;
    };

    std::vector<EnvironmentFactor> factors_;
    std::vector<EnvironmentBlockExtent> extents_;
    std::vector<ContractionBucket> buckets_;
    // Each lane's buckets, in the order it contracts them.
    std::vector<std::vector<std::size_t>> lane_buckets_;
    EnvironmentContractionStatistics statistics_;
    std::shared_ptr<vm::execution::TaskExecutor> executor_;
    mutable std::vector<ContractionWorkspace> workspaces_;
};

} // namespace vibemaquis

#include "environment_factor_oracle.hpp"
#include "environment_block_contraction_oracle.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vibemaquis {

EnvironmentContractionPlan::EnvironmentContractionPlan(
    std::vector<EnvironmentFactor> factors, std::vector<EnvironmentBlockExtent> extents,
    std::shared_ptr<vm::execution::TaskExecutor> executor)
    : factors_(std::move(factors)), extents_(std::move(extents)), executor_(std::move(executor)) {
    std::size_t peak_scratch = 0U;
    std::size_t peak_left_operand_scratch = 0U;
    std::size_t peak_right_operand_scratch = 0U;
    statistics_.nfactors = factors_.size();
    statistics_.selected_nlanes = executor_ ? executor_->nlanes() : 1U;
    buckets_.reserve(extents_.size());
    for (std::size_t output_block = 0U; output_block < extents_.size(); ++output_block) {
        const auto extent = extents_[output_block];
        buckets_.push_back(
            {output_block, {}, detail::checked_contraction_product(extent.rows, extent.cols)});
    }
    statistics_.output_nbuckets = buckets_.size();

    const auto require_storage = [](const double* data, std::size_t rows, std::size_t cols,
                                    std::size_t ld) {
        if (data == nullptr || rows == 0U || cols == 0U || ld < rows)
            throw std::invalid_argument("environment factor operand storage is invalid");
    };
    const auto require_assembly = [&](const EnvironmentOperandAssembly& assembly) {
        if (assembly.rows == 0U || assembly.cols == 0U || assembly.pieces.empty())
            throw std::invalid_argument("environment factor assembly is invalid");
        for (const auto& piece : assembly.pieces) {
            if (!std::isfinite(piece.coefficient) ||
                !detail::contraction_slice_fits(piece.destination_row, piece.rows, assembly.rows) ||
                !detail::contraction_slice_fits(piece.destination_column, piece.cols,
                                                assembly.cols))
                throw std::invalid_argument("environment factor assembly piece is invalid");
            require_storage(piece.data, piece.rows, piece.cols, piece.ld);
        }
    };

    for (std::size_t factor_index = 0U; factor_index < factors_.size(); ++factor_index) {
        const auto& factor = factors_[factor_index];
        if (!std::isfinite(factor.coefficient))
            throw std::invalid_argument("environment factor coefficient is invalid");
        if (factor.input_block >= extents_.size() || factor.output_block >= extents_.size())
            throw std::invalid_argument("environment factor block ordinal is out of range");
        if ((factor.left_assembly() && factor.left.data() != nullptr) ||
            (factor.right_assembly() && factor.right.data() != nullptr))
            throw std::invalid_argument("environment factor has ambiguous operand storage");

        const auto input = extents_[factor.input_block];
        const auto output = extents_[factor.output_block];
        const std::size_t left_rows =
            factor.left_assembly() ? factor.left_assembly()->rows : factor.left.rows();
        const std::size_t left_cols =
            factor.left_assembly() ? factor.left_assembly()->cols : factor.left.cols();
        const std::size_t right_rows =
            factor.right_assembly() ? factor.right_assembly()->rows : factor.right.rows();
        const std::size_t right_cols =
            factor.right_assembly() ? factor.right_assembly()->cols : factor.right.cols();
        if (left_rows == 0U || left_cols == 0U || right_rows == 0U || right_cols == 0U ||
            !detail::contraction_slice_fits(factor.input_row, left_rows, input.rows) ||
            !detail::contraction_slice_fits(factor.output_row, left_cols, output.rows) ||
            !detail::contraction_slice_fits(factor.input_column, right_rows, input.cols) ||
            !detail::contraction_slice_fits(factor.output_column, right_cols, output.cols))
            throw std::invalid_argument("environment factor tile extent is invalid");

        if (const auto* assembly = factor.left_assembly()) {
            require_assembly(*assembly);
            peak_left_operand_scratch =
                std::max(peak_left_operand_scratch,
                         detail::checked_contraction_product(left_rows, left_cols));
        } else {
            require_storage(factor.left.data(), factor.left.rows(), factor.left.cols(),
                            factor.left.ld());
        }
        if (const auto* assembly = factor.right_assembly()) {
            require_assembly(*assembly);
            peak_right_operand_scratch =
                std::max(peak_right_operand_scratch,
                         detail::checked_contraction_product(right_rows, right_cols));
        } else {
            require_storage(factor.right.data(), factor.right.rows(), factor.right.cols(),
                            factor.right.ld());
        }

        const bool left_first = factor.order == detail::BlockContractionOrder::left_first;
        const std::size_t first =
            left_first ? detail::checked_contraction_cost(left_cols, right_rows, left_rows)
                       : detail::checked_contraction_cost(left_rows, right_cols, right_rows);
        const std::size_t second =
            left_first ? detail::checked_contraction_cost(left_cols, right_cols, right_rows)
                       : detail::checked_contraction_cost(left_cols, right_cols, left_rows);
        statistics_.first_stage_mac =
            detail::checked_contraction_sum(statistics_.first_stage_mac, first);
        statistics_.second_stage_mac =
            detail::checked_contraction_sum(statistics_.second_stage_mac, second);
        std::size_t factor_cost = detail::checked_contraction_sum(first, second);
        for (const auto* assembly : {factor.left_assembly(), factor.right_assembly()})
            if (assembly != nullptr)
                for (const auto& piece : assembly->pieces)
                    factor_cost = detail::checked_contraction_sum(
                        factor_cost, detail::checked_contraction_product(piece.rows, piece.cols));
        auto& bucket = buckets_[factor.output_block];
        bucket.factor_indices.push_back(factor_index);
        bucket.cost = detail::checked_contraction_sum(bucket.cost, factor_cost);
        peak_scratch =
            std::max(peak_scratch, detail::block_contraction_scratch_size(
                                       factor.order, left_rows, right_rows, left_cols, right_cols));
    }
    statistics_.mac =
        detail::checked_contraction_sum(statistics_.first_stage_mac, statistics_.second_stage_mac);

    // One task per active output block; lanes take them largest first (ties by block), each
    // to the least-loaded lane.
    std::vector<std::size_t> active;
    for (std::size_t bucket_index = 0U; bucket_index < buckets_.size(); ++bucket_index) {
        const auto& bucket = buckets_[bucket_index];
        statistics_.maximum_bucket_cost = std::max(statistics_.maximum_bucket_cost, bucket.cost);
        statistics_.total_bucket_cost =
            detail::checked_contraction_sum(statistics_.total_bucket_cost, bucket.cost);
        if (!bucket.factor_indices.empty())
            active.push_back(bucket_index);
    }
    statistics_.active_output_nbuckets = active.size();
    statistics_.contraction_task_count = active.size();
    std::stable_sort(active.begin(), active.end(), [&](std::size_t left, std::size_t right) {
        return buckets_[left].cost > buckets_[right].cost;
    });
    lane_buckets_.resize(statistics_.selected_nlanes);
    std::vector<std::size_t> lane_loads(statistics_.selected_nlanes, 0U);
    for (const auto bucket_index : active) {
        const auto lane = static_cast<std::size_t>(
            std::min_element(lane_loads.begin(), lane_loads.end()) - lane_loads.begin());
        lane_buckets_[lane].push_back(bucket_index);
        lane_loads[lane] =
            detail::checked_contraction_sum(lane_loads[lane], buckets_[bucket_index].cost);
    }
    if (!active.empty())
        statistics_.predicted_maximum_lane_load =
            *std::max_element(lane_loads.begin(), lane_loads.end());

    statistics_.scratch_bytes = detail::checked_contraction_product(
        detail::checked_contraction_sum(
            peak_scratch,
            detail::checked_contraction_sum(peak_left_operand_scratch, peak_right_operand_scratch)),
        sizeof(double));
    workspaces_.resize(statistics_.selected_nlanes);
    for (auto& workspace : workspaces_) {
        workspace.scratch.resize(peak_scratch);
        workspace.left_operand.resize(peak_left_operand_scratch);
        workspace.right_operand.resize(peak_right_operand_scratch);
    }
}

} // namespace vibemaquis

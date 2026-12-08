#include "generic_contraction_oracle.hpp"

#include "block_contraction.hpp"
#include "dense_contraction.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "environment_factor_oracle.hpp"
#include "execution/lane_schedule.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_matrix.hpp"
#include "mpo.hpp"
#include "solver/local_linear_algebra.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace vibemaquis {

namespace {

bool same_shape(const TwoSiteTensor& expected, const TwoSiteTensor& actual) {
    if (!detail::same_index(expected.physical_left_index(), actual.physical_left_index()) ||
        !detail::same_index(expected.physical_right_index(), actual.physical_right_index()) ||
        !detail::same_index(expected.left_index(), actual.left_index()) ||
        !detail::same_index(expected.right_index(), actual.right_index()))
        return false;
    const auto lhs = expected.data().blocks();
    const auto rhs = actual.data().blocks();
    if (lhs.size() != rhs.size())
        return false;
    for (std::size_t block = 0; block < lhs.size(); ++block)
        if (lhs[block].source != rhs[block].source || lhs[block].target != rhs[block].target ||
            lhs[block].values.rows() != rhs[block].values.rows() ||
            lhs[block].values.cols() != rhs[block].values.cols())
            return false;
    return true;
}

void require_same_shape(const TwoSiteTensor& expected, const TwoSiteTensor& actual) {
    if (!same_shape(expected, actual))
        throw std::invalid_argument("vibemaquis two-site tensor shape differs");
}

bool any_nonzero(const DenseMatrix<double>& value) {
    return std::any_of(value.data(), value.data() + value.size(),
                       [](double element) { return element != 0.0; });
}

void validate_descriptor(const MpoTensor& mpo, const LocalAlgebra& algebra) {
    if (mpo.left_dimension() == 0U || mpo.right_dimension() == 0U)
        throw std::invalid_argument("vibemaquis two-site MPO has an empty bond index");
    const auto valid_bond = [](SpinDescriptor descriptor) {
        return descriptor.two_rank >= 0 && descriptor.action == 0;
    };
    if (!std::all_of(mpo.left_spins.begin(), mpo.left_spins.end(), valid_bond) ||
        !std::all_of(mpo.right_spins.begin(), mpo.right_spins.end(), valid_bond))
        throw std::invalid_argument("vibemaquis two-site MPO bond descriptor is malformed");
    for (const auto& edge : mpo.entries) {
        if (edge.left >= mpo.left_dimension() || edge.right >= mpo.right_dimension() ||
            !std::isfinite(edge.coefficient) ||
            local_operator_index(edge.kind) >= algebra.operators().size())
            throw std::invalid_argument("vibemaquis two-site MPO edge is malformed");
        if (!(couple(mpo.left_spins[edge.left], algebra[edge.kind].spin) ==
              mpo.right_spins[edge.right]))
            throw std::invalid_argument("vibemaquis two-site MPO spin channel is inconsistent");
    }
}

void validate_boundary(const Boundary& boundary) {
    for (std::size_t state = 0U; state < boundary.mpo_dimension(); ++state)
        for (const auto& block : boundary[state].blocks())
            if (!std::all_of(block.values.data(), block.values.data() + block.values.size(),
                             [](double value) { return std::isfinite(value); }))
                throw std::invalid_argument("vibemaquis two-site boundary contains nonfinite data");
}

using FactorKey = std::tuple<std::size_t, ReducedCharge, ReducedCharge>;
using RouteKey = std::tuple<ReducedCharge, ReducedCharge>;
using RouteIndex = std::map<RouteKey, std::vector<const ProductBasisEntry*>>;
using FactorMatrices = std::map<FactorKey, DenseMatrix<double>>;

RouteIndex index_product_routes(const ProductBasis& basis,
                                const std::map<ReducedCharge, std::size_t>& block_ordinals) {
    RouteIndex result;
    for (const auto& entry : basis.entries())
        if (block_ordinals.contains(entry.result))
            result[{entry.left, entry.right}].push_back(&entry);
    return result;
}

const std::vector<const ProductBasisEntry*>& routes_for(const RouteIndex& routes,
                                                        ReducedCharge left, ReducedCharge right) {
    static const std::vector<const ProductBasisEntry*> empty;
    const auto found = routes.find({left, right});
    return found == routes.end() ? empty : found->second;
}

DenseMatrix<double>& ensure_matrix(FactorMatrices& matrices, const FactorKey& key, std::size_t rows,
                                   std::size_t columns) {
    const auto [where, inserted] = matrices.try_emplace(key, rows, columns);
    if (inserted)
        where->second.fill(0.0);
    return where->second;
}

void accumulate_factor_product(DenseMatrix<double>& output, std::size_t row_offset,
                               std::size_t column_offset, const DenseMatrix<double>& local,
                               const DenseMatrix<double>& outside, double coefficient) {
    for (std::size_t local_row = 0U; local_row < local.rows(); ++local_row)
        for (std::size_t local_column = 0U; local_column < local.cols(); ++local_column) {
            const double scale = coefficient * local(local_row, local_column);
            for (std::size_t outside_column = 0U; outside_column < outside.cols();
                 ++outside_column) {
                double* destination =
                    output.data() + row_offset + local_row * outside.rows() +
                    (column_offset + local_column * outside.cols() + outside_column) * output.ld();
                const double* source = outside.data() + outside_column * outside.ld();
                for (std::size_t outside_row = 0U; outside_row < outside.rows(); ++outside_row) {
                    destination[outside_row] += scale * source[outside_row];
                }
            }
        }
}

struct FactorContribution {
    std::size_t row_offset = 0U;
    std::size_t column_offset = 0U;
    const DenseMatrix<double>* local = nullptr;
    const DenseMatrix<double>* outside = nullptr;
    double coefficient = 0.0;
};

struct FactorMaterializationGroup {
    FactorKey key;
    DenseMatrix<double>* output = nullptr;
    std::size_t cost = 0U;
    std::vector<FactorContribution> contributions;
};

class FactorMaterializer {
public:
    FactorMaterializer(FactorMatrices& matrices, vm::execution::TaskExecutor* executor)
        : matrices_(&matrices), executor_(executor) {}

    void add(const FactorKey& key, std::size_t rows, std::size_t columns, std::size_t row_offset,
             std::size_t column_offset, const DenseMatrix<double>& local,
             const DenseMatrix<double>& outside, double coefficient) {
        auto& output = ensure_matrix(*matrices_, key, rows, columns);
        if (executor_ == nullptr) {
            accumulate_factor_product(output, row_offset, column_offset, local, outside,
                                      coefficient);
            return;
        }
        const auto [where, inserted] = group_indices_.try_emplace(key, groups_.size());
        if (inserted)
            groups_.push_back({key, nullptr, 0U, {}});
        auto& group = groups_[where->second];
        group.cost = detail::checked_contraction_sum(
            group.cost, detail::checked_contraction_product(local.size(), outside.size()));
        group.contributions.push_back({row_offset, column_offset, &local, &outside, coefficient});
    }

    void execute() {
        if (executor_ == nullptr || groups_.empty())
            return;
        for (auto& group : groups_)
            group.output = &matrices_->find(group.key)->second;
        const auto apply_group = [&](std::size_t group_index) {
            auto& group = groups_[group_index];
            for (const auto& contribution : group.contributions)
                accumulate_factor_product(*group.output, contribution.row_offset,
                                          contribution.column_offset, *contribution.local,
                                          *contribution.outside, contribution.coefficient);
        };
        std::vector<std::size_t> costs;
        costs.reserve(groups_.size());
        for (const auto& group : groups_)
            costs.push_back(group.cost);
        const auto schedule = vm::execution::lane_schedule(costs, executor_->nlanes());
        executor_->execute([&](std::size_t lane) {
            for (const auto group : schedule[lane])
                apply_group(group);
        });
    }

private:
    FactorMatrices* matrices_ = nullptr;
    vm::execution::TaskExecutor* executor_ = nullptr;
    std::map<FactorKey, std::size_t> group_indices_;
    std::vector<FactorMaterializationGroup> groups_;
};

void compile_left_factors(FactorMaterializer& materializer, const TwoSiteTensor& shape,
                          const Boundary& boundary, const MpoTensor& mpo,
                          const LocalAlgebra& algebra, const RouteIndex& routes) {
    const auto& basis = shape.left_product_basis();
    for (const auto& edge : mpo.entries) {
        if (edge.coefficient == 0.0)
            continue;
        const auto& op = algebra[edge.kind];
        const auto outside_blocks = boundary[edge.left].blocks();
        for (std::size_t outside_block = 0U; outside_block < outside_blocks.size();
             ++outside_block) {
            const auto& outside = outside_blocks[outside_block];
            for (std::size_t op_block_ordinal = 0U; op_block_ordinal < op.blocks.blocks().size();
                 ++op_block_ordinal) {
                const auto& op_block = op.blocks.blocks()[op_block_ordinal];
                const auto& input_routes = routes_for(routes, op_block.source, outside.source);
                const auto& output_routes = routes_for(routes, op_block.target, outside.target);
                for (const auto* input_slice : input_routes)
                    for (const auto* output_slice : output_routes) {
                        const double recoupling = detail::task_recoupling(
                            mpo, edge, op, outside.source, input_slice->result, outside.target,
                            output_slice->result);
                        if (recoupling == 0.0)
                            continue;
                        materializer.add({edge.right, input_slice->result, output_slice->result},
                                         basis.size(input_slice->result),
                                         basis.size(output_slice->result), input_slice->offset,
                                         output_slice->offset, op_block.values, outside.values,
                                         recoupling);
                    }
            }
        }
    }
}

void compile_right_factors(FactorMaterializer& materializer,
                           const FactorMatrices& viable_left_matrices, const TwoSiteTensor& shape,
                           const Boundary& boundary, const MpoTensor& mpo,
                           const LocalAlgebra& algebra, const RouteIndex& routes) {
    const auto& basis = shape.right_product_basis();
    for (const auto& edge : mpo.entries) {
        if (edge.coefficient == 0.0)
            continue;
        const auto& op = algebra[edge.kind];
        const auto outside_blocks = boundary[edge.right].blocks();
        for (std::size_t outside_block = 0U; outside_block < outside_blocks.size();
             ++outside_block) {
            const auto& outside = outside_blocks[outside_block];
            for (std::size_t op_block_ordinal = 0U; op_block_ordinal < op.blocks.blocks().size();
                 ++op_block_ordinal) {
                const auto& op_block = op.blocks.blocks()[op_block_ordinal];
                const auto& input_routes = routes_for(routes, op_block.source, outside.source);
                const auto& output_routes = routes_for(routes, op_block.target, outside.target);
                for (const auto* input_slice : input_routes)
                    for (const auto* output_slice : output_routes) {
                        const FactorKey key{edge.left, input_slice->result, output_slice->result};
                        if (!viable_left_matrices.contains(key))
                            continue;
                        const double recoupling = detail::task_recoupling(
                            mpo, edge, op, input_slice->result, outside.source,
                            output_slice->result, outside.target);
                        if (recoupling == 0.0)
                            continue;
                        materializer.add(key, basis.size(input_slice->result),
                                         basis.size(output_slice->result), input_slice->offset,
                                         output_slice->offset, op_block.values, outside.values,
                                         recoupling);
                    }
            }
        }
    }
}

} // namespace

Su2TwoSiteProblem::Su2TwoSiteProblem(const TwoSiteTensor& shape, const Boundary& left,
                                     const Boundary& right, const MpoTensor& mpo_left,
                                     const MpoTensor& mpo_right, const LocalAlgebra& algebra_left,
                                     const LocalAlgebra& algebra_right,
                                     EnvironmentCompilationControl control)
    : shape_(&shape) {
    if (mpo_left.right_dimension() != mpo_right.left_dimension() ||
        left.mpo_dimension() != mpo_left.left_dimension() ||
        right.mpo_dimension() != mpo_right.right_dimension())
        throw std::invalid_argument("vibemaquis two-site MPO/boundary dimensions differ");
    validate_descriptor(mpo_left, algebra_left);
    validate_descriptor(mpo_right, algebra_right);
    validate_boundary(left);
    validate_boundary(right);

    const auto blocks = shape_->data().blocks();
    std::size_t output_elements = 0U;
    for (const auto& block : blocks)
        output_elements = detail::checked_contraction_sum(output_elements, block.values.size());
    std::map<ReducedCharge, std::size_t> block_ordinals;
    for (std::size_t block = 0; block < blocks.size(); ++block)
        block_ordinals.emplace(blocks[block].source, block);

    const auto left_routes = index_product_routes(shape_->left_product_basis(), block_ordinals);
    const auto right_routes = index_product_routes(shape_->right_product_basis(), block_ordinals);
    std::vector<EnvironmentFactor> contraction_factors;
    {
        FactorMatrices left_matrices;
        FactorMatrices right_matrices;
        auto* const factor_executor =
            control.executor && control.executor->nlanes() >= 2U ? control.executor.get() : nullptr;
        {
            FactorMaterializer materializer(left_matrices, factor_executor);
            compile_left_factors(materializer, *shape_, left, mpo_left, algebra_left, left_routes);
            materializer.execute();
        }
        for (auto matrix = left_matrices.begin(); matrix != left_matrices.end();)
            if (!any_nonzero(matrix->second))
                matrix = left_matrices.erase(matrix);
            else
                ++matrix;
        {
            FactorMaterializer materializer(right_matrices, factor_executor);
            compile_right_factors(materializer, left_matrices, *shape_, right, mpo_right,
                                  algebra_right, right_routes);
            materializer.execute();
        }

        for (auto& [key, left_matrix] : left_matrices) {
            const auto right_matrix = right_matrices.find(key);
            if (right_matrix == right_matrices.end() || !any_nonzero(right_matrix->second))
                continue;
            const auto& [middle, input_intermediate, output_intermediate] = key;
            (void)middle;
            const auto input_block = block_ordinals.find(input_intermediate);
            const auto output_block = block_ordinals.find(output_intermediate);
            if (input_block == block_ordinals.end() || output_block == block_ordinals.end())
                continue;
            const auto& input = blocks[input_block->second].values;
            const auto& output = blocks[output_block->second].values;
            EnvironmentFactor factor;
            factor.input_block = input_block->second;
            factor.output_block = output_block->second;
            factor.order = detail::choose_block_contraction_order(input.rows(), input.cols(),
                                                                  output.rows(), output.cols());
            factor.left = std::move(left_matrix);
            factor.right = std::move(right_matrix->second);
            contraction_factors.push_back(std::move(factor));
        }
    }
    std::vector<EnvironmentBlockExtent> extents;
    extents.reserve(blocks.size());
    for (const auto& block : blocks)
        extents.push_back({block.values.rows(), block.values.cols()});
    plan_ = EnvironmentContractionPlan(std::move(contraction_factors), std::move(extents),
                                       std::move(control.executor));
}

Su2TwoSiteProblem::Su2TwoSiteProblem(Su2TwoSiteProblem&&) noexcept = default;
Su2TwoSiteProblem& Su2TwoSiteProblem::operator=(Su2TwoSiteProblem&&) noexcept = default;
Su2TwoSiteProblem::~Su2TwoSiteProblem() = default;

void Su2TwoSiteProblem::apply(const TwoSiteTensor& input, TwoSiteTensor& output) const {
    require_same_shape(*shape_, input);
    require_same_shape(*shape_, output);
    plan_.apply_validated(&input, &output, input.data().blocks(), output.data().blocks());
}

TwoSiteTensor Su2TwoSiteProblem::apply(const TwoSiteTensor& input) const {
    auto output = shape_->zero_like();
    apply(input, output);
    return output;
}

} // namespace vibemaquis

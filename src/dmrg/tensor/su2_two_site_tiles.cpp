#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "base/text.hpp"

#include "base/checked_arithmetic.hpp"
#include "base/invariant.hpp"
#include "dmrg/symmetry/wigner.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"
#include "solver/local_linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace vibemaquis {

namespace {

constexpr const char* tile_overflow = "vibemaquis SU2 two-site tile size overflow";

std::uint32_t checked_u32(std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error(
            "vibemaquis SU2 two-site tile exceeds 32-bit BLAS bounds: value " +
            vm::base::text(value));
    return static_cast<std::uint32_t>(value);
}

void require_partition(std::vector<std::pair<std::size_t, std::size_t>> intervals,
                       std::size_t extent) {
    std::sort(intervals.begin(), intervals.end());
    std::size_t cursor = 0U;
    for (const auto& [offset, width] : intervals) {
        VM_INVARIANT(offset == cursor && width != 0U,
                     "vibemaquis SU2 two-site routes do not partition their fused block");
        cursor = vm::base::checked_add(cursor, width, tile_overflow);
    }
    VM_INVARIANT(cursor == extent, "vibemaquis SU2 two-site routes do not cover their fused block");
}

} // namespace

double su2_pair_recoupling_coefficient(int physical_left, int left, int physical_right, int right,
                                       int middle, int pair) {
    // Normalized four-spin recoupling ((L,pL)M,(pR,R)M)0 -> ((pL,pR)J,(L,R)J)0: the 9j of the
    // order (pL,L)M times the phase (-1)^(L+pL-M) of the left site's bond-first coupling;
    // checked against explicit Clebsch--Gordan overlaps in test_vibemaquis_two_site.cpp.
    const long double factor =
        static_cast<long double>(middle + 1) * (pair + 1) *
        wigner_9j(physical_left, left, middle, physical_right, right, middle, pair, pair, 0);
    const int phase = (left + physical_left - middle) / 2;
    return static_cast<double>(phase % 2 == 0 ? factor : -factor);
}

Su2TwoSiteTileCatalog::Su2TwoSiteTileCatalog(const TwoSiteTensor& tensor) {
    static_assert(std::is_trivially_copyable_v<Su2TwoSiteTile>);
    const auto blocks = tensor.data().blocks();
    for (const auto& block : blocks)
        scalars_ = vm::base::checked_add(scalars_, block.values.size(), tile_overflow);

    std::size_t covered = 0U;
    for (std::size_t block_ordinal = 0U; block_ordinal < blocks.size(); ++block_ordinal) {
        const auto& block = blocks[block_ordinal];
        VM_INVARIANT(block.source == block.target,
                     "vibemaquis SU2 two-site fused block is not diagonal in charge");
        std::vector<const ProductBasisEntry*> left_routes;
        std::vector<const ProductBasisEntry*> right_routes;
        std::vector<std::pair<std::size_t, std::size_t>> row_intervals;
        std::vector<std::pair<std::size_t, std::size_t>> column_intervals;
        for (const auto& route : tensor.left_product_basis().entries())
            if (route.result == block.source) {
                left_routes.push_back(&route);
                row_intervals.emplace_back(route.offset, route.extent);
            }
        for (const auto& route : tensor.right_product_basis().entries())
            if (route.result == block.target) {
                right_routes.push_back(&route);
                column_intervals.emplace_back(route.offset, route.extent);
            }
        require_partition(std::move(row_intervals), block.values.rows());
        require_partition(std::move(column_intervals), block.values.cols());

        for (const auto* left_route : left_routes) {
            const auto* physical_left = tensor.physical_left_index().find(left_route->left);
            const auto* left_bond = tensor.left_index().find(left_route->right);
            VM_INVARIANT(physical_left != nullptr && left_bond != nullptr,
                         "vibemaquis SU2 two-site left route sector is absent");
            VM_INVARIANT(left_route->extent == vm::base::checked_multiply(
                                                   physical_left->reduced_dimension,
                                                   left_bond->reduced_dimension, tile_overflow),
                         "vibemaquis SU2 two-site left route extent differs");
            for (const auto* right_route : right_routes) {
                const auto* physical_right = tensor.physical_right_index().find(right_route->left);
                const auto* right_bond = tensor.right_index().find(right_route->right);
                VM_INVARIANT(physical_right != nullptr && right_bond != nullptr,
                             "vibemaquis SU2 two-site right route sector is absent");
                VM_INVARIANT(right_route->extent ==
                                 vm::base::checked_multiply(physical_right->reduced_dimension,
                                                            right_bond->reduced_dimension,
                                                            tile_overflow),
                             "vibemaquis SU2 two-site right route extent differs");
                for (std::size_t physical_left_ordinal = 0U;
                     physical_left_ordinal < physical_left->reduced_dimension;
                     ++physical_left_ordinal)
                    for (std::size_t physical_right_ordinal = 0U;
                         physical_right_ordinal < physical_right->reduced_dimension;
                         ++physical_right_ordinal) {
                        const auto row_offset = vm::base::checked_add(
                            left_route->offset,
                            vm::base::checked_multiply(physical_left_ordinal,
                                                       left_bond->reduced_dimension, tile_overflow),
                            tile_overflow);
                        const auto column_offset =
                            vm::base::checked_add(right_route->offset,
                                                  vm::base::checked_multiply(
                                                      physical_right_ordinal,
                                                      right_bond->reduced_dimension, tile_overflow),
                                                  tile_overflow);
                        VM_INVARIANT(
                            vm::base::checked_add(row_offset, left_bond->reduced_dimension,
                                                  tile_overflow) <= block.values.rows() &&
                                vm::base::checked_add(column_offset, right_bond->reduced_dimension,
                                                      tile_overflow) <= block.values.cols(),
                            "vibemaquis SU2 two-site tile exceeds its fused block");
                        tiles_.push_back({{left_route->right, left_route->left, left_route->result,
                                           right_route->left, right_route->right,
                                           checked_u32(physical_left_ordinal),
                                           checked_u32(physical_right_ordinal)},
                                          checked_u32(block_ordinal),
                                          checked_u32(row_offset),
                                          checked_u32(column_offset),
                                          checked_u32(left_bond->reduced_dimension),
                                          checked_u32(right_bond->reduced_dimension)});
                        covered =
                            vm::base::checked_add(covered,
                                                  vm::base::checked_multiply(
                                                      left_bond->reduced_dimension,
                                                      right_bond->reduced_dimension, tile_overflow),
                                                  tile_overflow);
                    }
            }
        }
    }
    VM_INVARIANT(covered == scalars_,
                 "vibemaquis SU2 two-site tiles do not cover every scalar exactly once");

    std::sort(tiles_.begin(), tiles_.end(),
              [](const auto& left, const auto& right) { return left.key < right.key; });
    VM_INVARIANT(std::adjacent_find(tiles_.begin(), tiles_.end(),
                                    [](const auto& left, const auto& right) {
                                        return left.key == right.key;
                                    }) == tiles_.end(),
                 "vibemaquis SU2 two-site tile key is not unique");
}

Su2PairCoupledBasis::Su2PairCoupledBasis(const TwoSiteTensor& shape)
    : sequential_(shape), physical_left_(shape.physical_left_index()),
      physical_right_(shape.physical_right_index()), left_bond_(shape.left_index()),
      right_bond_(shape.right_index()) {
    for (const auto& block : shape.data().blocks())
        block_shapes_.push_back({block.source, block.values.rows(), block.values.cols()});

    using GroupKey = std::tuple<ReducedCharge, ReducedCharge, ReducedCharge, ReducedCharge,
                                std::uint32_t, std::uint32_t>;
    std::map<GroupKey, std::vector<std::size_t>> sequential_groups;
    const auto sequential_tiles = sequential_.tiles();
    for (std::size_t ordinal = 0U; ordinal < sequential_tiles.size(); ++ordinal) {
        const auto& key = sequential_tiles[ordinal].key;
        sequential_groups[{key.left_bond, key.physical_left, key.physical_right, key.right_bond,
                           key.physical_left_ordinal, key.physical_right_ordinal}]
            .push_back(ordinal);
    }

    for (const auto& [key, sequential_ordinals] : sequential_groups) {
        const auto& [left, physical_left, physical_right, right, left_ordinal, right_ordinal] = key;
        const auto rows = sequential_tiles[sequential_ordinals.front()].rows;
        const auto columns = sequential_tiles[sequential_ordinals.front()].columns;
        std::vector<int> pair_spins;
        for (int spin = std::abs(physical_left.spin_twice - physical_right.spin_twice);
             spin <= physical_left.spin_twice + physical_right.spin_twice; spin += 2)
            if (triangle(left.spin_twice, right.spin_twice, spin))
                pair_spins.push_back(spin);
        if (pair_spins.size() != sequential_ordinals.size())
            throw std::logic_error("SU2 pair-coupled and sequential spin sectors differ: " +
                                   vm::base::text(pair_spins.size()) + " pair spins, " +
                                   vm::base::text(sequential_ordinals.size()) +
                                   " sequential tiles, left two-spin " +
                                   vm::base::text(left.spin_twice) + ", right two-spin " +
                                   vm::base::text(right.spin_twice));

        RecouplingGroup group;
        group.sequential_tiles = sequential_ordinals;
        group.pair_tile_begin = tiles_.size();
        group.coefficients.reserve(pair_spins.size() * sequential_ordinals.size());
        for (const int pair_spin : pair_spins) {
            tiles_.push_back({{left, physical_left, physical_right, right, left_ordinal,
                               right_ordinal, pair_spin},
                              scalar_size_,
                              rows,
                              columns,
                              checked_u32(groups_.size())});
            scalar_size_ = vm::base::checked_add(
                scalar_size_, vm::base::checked_multiply(rows, columns, tile_overflow),
                tile_overflow);
            for (const auto ordinal : sequential_ordinals) {
                const int middle = sequential_tiles[ordinal].key.sequential_middle.spin_twice;
                group.coefficients.push_back(su2_pair_recoupling_coefficient(
                    physical_left.spin_twice, left.spin_twice, physical_right.spin_twice,
                    right.spin_twice, middle, pair_spin));
            }
        }
        constexpr double orthogonality_tolerance = 1.0e-11; // numeric-literal: tolerance
        for (std::size_t first = 0U; first < pair_spins.size(); ++first)
            for (std::size_t second = 0U; second < pair_spins.size(); ++second) {
                double overlap = 0.0;
                for (std::size_t middle = 0U; middle < sequential_ordinals.size(); ++middle)
                    overlap += group.coefficients[first * sequential_ordinals.size() + middle] *
                               group.coefficients[second * sequential_ordinals.size() + middle];
                const double expected = first == second ? 1.0 : 0.0;
                if (std::abs(overlap - expected) > orthogonality_tolerance)
                    throw std::logic_error(
                        "SU2 pair-coupled recoupling is not orthogonal: overlap(" +
                        vm::base::text(first) + ", " + vm::base::text(second) + ") = " +
                        vm::base::text(overlap) + ", expected " + vm::base::text(expected));
            }
        groups_.push_back(std::move(group));
    }
    if (scalar_size_ != sequential_.scalar_size())
        throw std::logic_error("SU2 pair-coupled arena changes vector dimension: pair-coupled " +
                               vm::base::text(scalar_size_) + ", sequential " +
                               vm::base::text(sequential_.scalar_size()));
}

bool Su2PairCoupledBasis::matches_shape(const TwoSiteTensor& shape) const noexcept {
    if (!detail::same_index(shape.physical_left_index(), physical_left_) ||
        !detail::same_index(shape.physical_right_index(), physical_right_) ||
        !detail::same_index(shape.left_index(), left_bond_) ||
        !detail::same_index(shape.right_index(), right_bond_) ||
        shape.data().size() != block_shapes_.size())
        return false;
    const auto blocks = shape.data().blocks();
    for (std::size_t ordinal = 0U; ordinal < blocks.size(); ++ordinal)
        if (blocks[ordinal].source != block_shapes_[ordinal].charge ||
            blocks[ordinal].target != block_shapes_[ordinal].charge ||
            blocks[ordinal].values.rows() != block_shapes_[ordinal].rows ||
            blocks[ordinal].values.cols() != block_shapes_[ordinal].columns)
            return false;
    return true;
}

double Su2PairCoupledBasis::overlap(std::size_t pair_tile_ordinal,
                                    int sequential_middle_spin_twice) const {
    if (pair_tile_ordinal >= tiles_.size())
        throw std::out_of_range("SU2 pair-coupled tile ordinal is absent: ordinal " +
                                vm::base::text(pair_tile_ordinal) + ", tiles " +
                                vm::base::text(tiles_.size()));
    const auto& tile = tiles_[pair_tile_ordinal];
    const auto& group = groups_[tile.group_ordinal];
    const auto pair = pair_tile_ordinal - group.pair_tile_begin;
    const auto count = group.sequential_tiles.size();
    const auto sequential_tiles = sequential_.tiles();
    for (std::size_t middle = 0U; middle < count; ++middle)
        if (sequential_tiles[group.sequential_tiles[middle]].key.sequential_middle.spin_twice ==
            sequential_middle_spin_twice)
            return group.coefficients[pair * count + middle];
    return 0.0;
}

void Su2PairCoupledBasis::join(const MpsTensor& left, const MpsTensor& right,
                               std::span<double> destination) const {
    if (destination.size() != scalar_size_ ||
        !detail::same_index(left.physical_index(), physical_left_) ||
        !detail::same_index(right.physical_index(), physical_right_) ||
        !detail::same_index(left.left_index(), left_bond_) ||
        !detail::same_index(right.right_index(), right_bond_) ||
        !detail::same_index(left.right_index(), right.left_index()))
        throw std::invalid_argument("SU2 pair-coupled join shape differs: destination " +
                                    vm::base::text(destination.size()) + ", expected " +
                                    vm::base::text(scalar_size_) +
                                    " (or an index of the operands differs from the basis)");
    std::fill(destination.begin(), destination.end(), 0.0);
    const auto sequential_tiles = sequential_.tiles();
    for (const auto& group : groups_) {
        const auto count = group.sequential_tiles.size();
        for (std::size_t middle = 0U; middle < count; ++middle) {
            const auto& tile = sequential_tiles[group.sequential_tiles[middle]];
            const auto& key = tile.key;
            const auto* middle_sector = left.right_index().find(key.sequential_middle);
            if (middle_sector == nullptr)
                continue;
            const auto* left_route = left.left_product_basis().find(
                key.physical_left, key.left_bond, key.sequential_middle);
            const auto* right_route = right.left_product_basis().find(
                key.physical_right, key.sequential_middle, key.right_bond);
            const auto* left_block =
                left.data().find_block(key.sequential_middle, key.sequential_middle);
            const auto* right_block = right.data().find_block(key.right_bond, key.right_bond);
            if (left_route == nullptr || right_route == nullptr || left_block == nullptr ||
                right_block == nullptr)
                continue;
            const auto left_slice = vm::linalg::submatrix(
                vm::linalg::view(*left_block),
                left_route->offset +
                    vm::base::checked_multiply(key.physical_left_ordinal, tile.rows, tile_overflow),
                0U, tile.rows, middle_sector->reduced_dimension);
            const auto right_slice = vm::linalg::submatrix(
                vm::linalg::view(*right_block),
                right_route->offset + key.physical_right_ordinal * middle_sector->reduced_dimension,
                0U, middle_sector->reduced_dimension, tile.columns);
            for (std::size_t pair = 0U; pair < count; ++pair) {
                const double coefficient = group.coefficients[pair * count + middle];
                if (coefficient == 0.0)
                    continue;
                const auto& target = tiles_[group.pair_tile_begin + pair];
                const auto target_view = vm::linalg::column_major_view(
                    destination.data() + target.arena_offset, target.rows, target.columns);
                vm::linalg::gemm(coefficient, left_slice, right_slice, 1.0, target_view);
            }
        }
    }
}

void Su2PairCoupledBasis::fill_sequential_block(std::span<const double> source,
                                                std::size_t block_ordinal,
                                                DenseMatrix<double>& destination) const {
    if (source.size() != scalar_size_ || block_ordinal >= block_shapes_.size() ||
        destination.rows() != block_shapes_[block_ordinal].rows ||
        destination.cols() != block_shapes_[block_ordinal].columns)
        throw std::invalid_argument(
            "SU2 pair-coupled split block shape differs: source " + vm::base::text(source.size()) +
            " (expected " + vm::base::text(scalar_size_) + "), block " +
            vm::base::text(block_ordinal) + " of " + vm::base::text(block_shapes_.size()) +
            ", destination " + vm::base::text(destination.rows()) + "x" +
            vm::base::text(destination.cols()));
    destination.fill(0.0);
    const auto sequential_tiles = sequential_.tiles();
    for (const auto& group : groups_) {
        const auto count = group.sequential_tiles.size();
        for (std::size_t middle = 0U; middle < count; ++middle) {
            const auto& tile = sequential_tiles[group.sequential_tiles[middle]];
            if (tile.block_ordinal != block_ordinal)
                continue;
            for (std::size_t pair = 0U; pair < count; ++pair) {
                const double coefficient = group.coefficients[pair * count + middle];
                if (coefficient == 0.0)
                    continue;
                const auto& source_tile = tiles_[group.pair_tile_begin + pair];
                for (std::size_t column = 0U; column < tile.columns; ++column)
                    for (std::size_t row = 0U; row < tile.rows; ++row)
                        destination(tile.row_offset + row, tile.column_offset + column) +=
                            coefficient *
                            source[source_tile.arena_offset + row + column * source_tile.rows];
            }
        }
    }
}

void Su2PairCoupledBasis::from_sequential(const TwoSiteTensor& source,
                                          std::span<double> destination) const {
    if (destination.size() != scalar_size_)
        throw std::invalid_argument(
            "SU2 pair-coupled destination size differs: " + vm::base::text(destination.size()) +
            ", expected " + vm::base::text(scalar_size_));
    const auto blocks = source.data().blocks();
    if (blocks.size() != block_shapes_.size())
        throw std::invalid_argument(
            "SU2 pair-coupled sequential block count differs (from_sequential): " +
            vm::base::text(blocks.size()) + " blocks, expected " +
            vm::base::text(block_shapes_.size()));
    for (std::size_t ordinal = 0U; ordinal < blocks.size(); ++ordinal)
        if (blocks[ordinal].source != block_shapes_[ordinal].charge ||
            blocks[ordinal].target != block_shapes_[ordinal].charge ||
            blocks[ordinal].values.rows() != block_shapes_[ordinal].rows ||
            blocks[ordinal].values.cols() != block_shapes_[ordinal].columns)
            throw std::invalid_argument(
                "SU2 pair-coupled sequential layout differs (from_sequential): block " +
                vm::base::text(ordinal) + " is " + vm::base::text(blocks[ordinal].values.rows()) +
                "x" + vm::base::text(blocks[ordinal].values.cols()) + ", expected " +
                vm::base::text(block_shapes_[ordinal].rows) + "x" +
                vm::base::text(block_shapes_[ordinal].columns));
    std::fill(destination.begin(), destination.end(), 0.0);
    const auto sequential_tiles = sequential_.tiles();
    for (const auto& group : groups_) {
        const auto count = group.sequential_tiles.size();
        for (std::size_t pair = 0U; pair < count; ++pair) {
            const auto& target = tiles_[group.pair_tile_begin + pair];
            for (std::size_t middle = 0U; middle < count; ++middle) {
                const double coefficient = group.coefficients[pair * count + middle];
                const auto& tile = sequential_tiles[group.sequential_tiles[middle]];
                const auto& block = blocks[tile.block_ordinal].values;
                for (std::size_t column = 0U; column < target.columns; ++column)
                    for (std::size_t row = 0U; row < target.rows; ++row)
                        destination[target.arena_offset + row + column * target.rows] +=
                            coefficient * block(tile.row_offset + row, tile.column_offset + column);
            }
        }
    }
}

void Su2PairCoupledBasis::to_sequential(std::span<const double> source,
                                        TwoSiteTensor& destination) const {
    if (source.size() != scalar_size_)
        throw std::invalid_argument(
            "SU2 pair-coupled source size differs: " + vm::base::text(source.size()) +
            ", expected " + vm::base::text(scalar_size_));
    auto blocks = destination.data().blocks();
    if (blocks.size() != block_shapes_.size())
        throw std::invalid_argument(
            "SU2 pair-coupled sequential block count differs (to_sequential): " +
            vm::base::text(blocks.size()) + " blocks, expected " +
            vm::base::text(block_shapes_.size()));
    for (std::size_t ordinal = 0U; ordinal < blocks.size(); ++ordinal)
        if (blocks[ordinal].source != block_shapes_[ordinal].charge ||
            blocks[ordinal].target != block_shapes_[ordinal].charge ||
            blocks[ordinal].values.rows() != block_shapes_[ordinal].rows ||
            blocks[ordinal].values.cols() != block_shapes_[ordinal].columns)
            throw std::invalid_argument(
                "SU2 pair-coupled sequential layout differs (to_sequential): block " +
                vm::base::text(ordinal) + " is " + vm::base::text(blocks[ordinal].values.rows()) +
                "x" + vm::base::text(blocks[ordinal].values.cols()) + ", expected " +
                vm::base::text(block_shapes_[ordinal].rows) + "x" +
                vm::base::text(block_shapes_[ordinal].columns));
    for (auto& block : blocks)
        block.values.fill(0.0);
    const auto sequential_tiles = sequential_.tiles();
    for (const auto& group : groups_) {
        const auto count = group.sequential_tiles.size();
        for (std::size_t middle = 0U; middle < count; ++middle) {
            const auto& tile = sequential_tiles[group.sequential_tiles[middle]];
            auto& block = blocks[tile.block_ordinal].values;
            for (std::size_t pair = 0U; pair < count; ++pair) {
                const double coefficient = group.coefficients[pair * count + middle];
                const auto& source_tile = tiles_[group.pair_tile_begin + pair];
                for (std::size_t column = 0U; column < tile.columns; ++column)
                    for (std::size_t row = 0U; row < tile.rows; ++row)
                        block(tile.row_offset + row, tile.column_offset + column) +=
                            coefficient *
                            source[source_tile.arena_offset + row + column * source_tile.rows];
            }
        }
    }
}

void Su2PairVectorOps::dots(std::span<const std::vector<double>* const> vectors,
                            const std::vector<double>& x, std::span<double> out) const {
    for (std::size_t i = 0U; i < vectors.size(); ++i)
        out[i] = dot(*vectors[i], x);
}

std::vector<double> Su2PairVectorOps::clone(const std::vector<double>& value) const {
    return value;
}

std::vector<double> Su2PairVectorOps::zero_like(const std::vector<double>& value) const {
    return std::vector<double>(value.size(), 0.0);
}

double Su2PairVectorOps::dot(const std::vector<double>& lhs, const std::vector<double>& rhs) const {
    if (lhs.size() != rhs.size())
        throw std::invalid_argument(
            "SU2 pair vector sizes differ (dot): " + vm::base::text(lhs.size()) + " vs " +
            vm::base::text(rhs.size()));
    if (vm::linalg::use_level_one_blas(lhs.size())) {
        return vm::linalg::dot(vm::linalg::view(lhs), vm::linalg::view(rhs));
    }
    double result = 0.0;
    for (std::size_t element = 0U; element < lhs.size(); ++element)
        result = std::fma(lhs[element], rhs[element], result);
    return result;
}

std::size_t Su2PairVectorOps::storage_bytes(const std::vector<double>& value) const noexcept {
    return value.size() * sizeof(double);
}

std::vector<double> Su2PairVectorOps::jacobi_correction(const std::vector<double>& residual,
                                                        const std::vector<double>& diagonal,
                                                        double eigenvalue, double absolute_floor,
                                                        double relative_floor) const {
    if (residual.size() != diagonal.size())
        throw std::invalid_argument("SU2 pair vector sizes differ (jacobi_correction): residual " +
                                    vm::base::text(residual.size()) + ", diagonal " +
                                    vm::base::text(diagonal.size()));
    std::vector<double> correction(residual.size());
    for (std::size_t element = 0U; element < residual.size(); ++element)
        correction[element] = solver::jacobi_correction_value(
            residual[element], diagonal[element], eigenvalue, absolute_floor, relative_floor);
    return correction;
}

void Su2PairVectorOps::scale(double alpha, std::vector<double>& value) const {
    if (vm::linalg::use_level_one_blas(value.size()) && alpha != 0.0 && std::isfinite(alpha)) {
        vm::linalg::scale(alpha, vm::linalg::view(value));
        return;
    }
    for (auto& element : value)
        element *= alpha;
}

void Su2PairVectorOps::axpy(double alpha, const std::vector<double>& x,
                            std::vector<double>& y) const {
    if (x.size() != y.size())
        throw std::invalid_argument("SU2 pair vector sizes differ (axpy): x " +
                                    vm::base::text(x.size()) + ", y " + vm::base::text(y.size()));
    if (vm::linalg::use_level_one_blas(x.size()) && alpha != 0.0 && std::isfinite(alpha)) {
        vm::linalg::axpy(alpha, vm::linalg::view(x), vm::linalg::view(y));
        return;
    }
    for (std::size_t element = 0U; element < x.size(); ++element)
        y[element] = std::fma(alpha, x[element], y[element]);
}

} // namespace vibemaquis

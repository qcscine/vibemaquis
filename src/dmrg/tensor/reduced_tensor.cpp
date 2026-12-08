#include "dmrg/tensor/reduced_tensor.hpp"

#include "base/invariant.hpp"
#include "dmrg/symmetry/wigner.hpp"
#include "linalg/dense_matrix.hpp"
#include "linalg/host.hpp"
#include "linalg/view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <tuple>

namespace vibemaquis {

namespace {

bool same_key(const ReducedBlock& block, ReducedCharge left, ReducedCharge right) noexcept {
    return block.source == left && block.target == right;
}

auto block_key(ReducedCharge left, ReducedCharge right) {
    return std::tuple{left.spin_twice,  left.particle_number,  left.point_group.irrep,
                      right.spin_twice, right.particle_number, right.point_group.irrep};
}

} // namespace

bool triangle(int two_a, int two_b, int two_c) noexcept {
    if (two_a < 0 || two_b < 0 || two_c < 0)
        return false;
    return std::abs(two_a - two_b) <= two_c && two_c <= two_a + two_b &&
           ((two_a + two_b + two_c) % 2 == 0);
}

std::optional<ReducedCharge> fuse_charge(ReducedCharge lhs, ReducedCharge rhs,
                                         int result_two_spin) noexcept {
    if (!triangle(lhs.spin_twice, rhs.spin_twice, result_two_spin))
        return std::nullopt;
    return ReducedCharge{result_two_spin, lhs.particle_number + rhs.particle_number,
                         lhs.point_group + rhs.point_group};
}

SpinDescriptor couple(SpinDescriptor lhs, SpinDescriptor rhs) noexcept {
    lhs.two_rank += rhs.action;
    return lhs;
}

void ReducedIndex::insert(ReducedCharge charge, std::size_t reduced_dimension) {
    VM_INVARIANT(reduced_dimension > 0U, "vibemaquis::ReducedIndex: zero-sized sector");
    const auto where = std::lower_bound(
        sectors_.begin(), sectors_.end(), charge,
        [](const ReducedSector& sector, ReducedCharge key) { return sector.charge < key; });
    VM_INVARIANT(where == sectors_.end() || !(where->charge == charge),
                 "vibemaquis::ReducedIndex: duplicate charge");
    sectors_.insert(where, ReducedSector{charge, reduced_dimension});
}

const ReducedSector* ReducedIndex::find(ReducedCharge charge) const noexcept {
    const auto where = std::lower_bound(
        sectors_.begin(), sectors_.end(), charge,
        [](const ReducedSector& sector, ReducedCharge key) { return sector.charge < key; });
    return where != sectors_.end() && where->charge == charge ? &*where : nullptr;
}

DenseMatrix<double>& ReducedBlockMatrix::insert_block(ReducedCharge source, ReducedCharge target,
                                                      std::size_t rows, std::size_t cols) {
    VM_INVARIANT(rows > 0U && cols > 0U, "vibemaquis::ReducedBlockMatrix: empty block");
    const auto key = block_key(source, target);
    const auto where = std::lower_bound(blocks_.begin(), blocks_.end(), key,
                                        [](const ReducedBlock& block, const auto& rhs) {
                                            return block_key(block.source, block.target) < rhs;
                                        });
    VM_INVARIANT(where == blocks_.end() || !same_key(*where, source, target),
                 "vibemaquis::ReducedBlockMatrix: duplicate block");
    auto inserted =
        blocks_.insert(where, ReducedBlock{source, target, DenseMatrix<double>(rows, cols)});
    inserted->values.fill(0.0);
    return inserted->values;
}

DenseMatrix<double>* ReducedBlockMatrix::find_block(ReducedCharge source,
                                                    ReducedCharge target) noexcept {
    const auto key = block_key(source, target);
    const auto where = std::lower_bound(blocks_.begin(), blocks_.end(), key,
                                        [](const ReducedBlock& block, const auto& rhs) {
                                            return block_key(block.source, block.target) < rhs;
                                        });
    return where != blocks_.end() && same_key(*where, source, target) ? &where->values : nullptr;
}

const DenseMatrix<double>* ReducedBlockMatrix::find_block(ReducedCharge source,
                                                          ReducedCharge target) const noexcept {
    const auto key = block_key(source, target);
    const auto where = std::lower_bound(blocks_.begin(), blocks_.end(), key,
                                        [](const ReducedBlock& block, const auto& rhs) {
                                            return block_key(block.source, block.target) < rhs;
                                        });
    return where != blocks_.end() && same_key(*where, source, target) ? &where->values : nullptr;
}

ReducedBlockMatrix ReducedBlockMatrix::clone() const {
    ReducedBlockMatrix result;
    for (const auto& block : blocks_) {
        auto& copy = result.insert_block(block.source, block.target, block.values.rows(),
                                         block.values.cols());
        std::copy(block.values.data(), block.values.data() + block.values.size(), copy.data());
    }
    return result;
}

void ReducedBlockMatrix::scale(double alpha) {
    for (auto& block : blocks_) {
        if (vm::linalg::use_level_one_blas(block.values.size()) && alpha != 0.0 &&
            std::isfinite(alpha)) {
            vm::linalg::scale(
                alpha, vm::linalg::VectorView<double>{block.values.data(), block.values.size()});
            continue;
        }
        for (std::size_t i = 0; i < block.values.size(); ++i)
            block.values.data()[i] *= alpha;
    }
}

void ReducedBlockMatrix::axpy(double alpha, const ReducedBlockMatrix& rhs) {
    for (const auto& source : rhs.blocks_) {
        auto* destination = find_block(source.source, source.target);
        VM_INVARIANT(destination != nullptr,
                     "vibemaquis::ReducedBlockMatrix::axpy: rhs block is absent from destination");
        VM_INVARIANT(destination->rows() == source.values.rows() &&
                         destination->cols() == source.values.cols(),
                     "vibemaquis::ReducedBlockMatrix::axpy: block extents differ");
        if (vm::linalg::use_level_one_blas(source.values.size()) && alpha != 0.0 &&
            std::isfinite(alpha)) {
            vm::linalg::axpy(
                alpha,
                vm::linalg::VectorView<const double>{source.values.data(), source.values.size()},
                vm::linalg::VectorView<double>{destination->data(), destination->size()});
            continue;
        }
        for (std::size_t p = 0; p < source.values.size(); ++p)
            destination->data()[p] += alpha * source.values.data()[p];
    }
}

double frobenius_inner_product(const ReducedBlockMatrix& lhs, const ReducedBlockMatrix& rhs) {
    double result = 0.0;
    for (const auto& left_block : lhs.blocks()) {
        const auto* right_block = rhs.find_block(left_block.source, left_block.target);
        if (right_block == nullptr)
            continue;
        VM_INVARIANT(left_block.values.rows() == right_block->rows() &&
                         left_block.values.cols() == right_block->cols(),
                     "vibemaquis Frobenius product: matching charge blocks have different extents");
        if (vm::linalg::use_level_one_blas(left_block.values.size())) {
            const double block_result = vm::linalg::dot(
                vm::linalg::VectorView<const double>{left_block.values.data(),
                                                     left_block.values.size()},
                vm::linalg::VectorView<const double>{right_block->data(), right_block->size()});
            result += block_result;
            continue;
        }
        for (std::size_t i = 0; i < left_block.values.size(); ++i)
            result += left_block.values.data()[i] * right_block->data()[i];
    }
    return result;
}

double frobenius_norm(const ReducedBlockMatrix& value) {
    double result = 0.0;
    for (const auto& block : value.blocks()) {
        for (std::size_t offset = 0U; offset < block.values.size();) {
            const auto count = vm::linalg::level_one_blas_chunk_size(block.values.size() - offset);
            const double* first = block.values.data() + offset;
            bool nan = false, infinite = false;
            // Vendor kernels may ignore NaN/Inf; inspect inputs independently.
            for (std::size_t i = 0U; i < count; ++i) {
                nan |= std::isnan(first[i]);
                infinite |= std::isinf(first[i]);
            }
            if (nan)
                return std::numeric_limits<double>::quiet_NaN();
            const double norm = infinite      ? std::numeric_limits<double>::infinity()
                                : count == 1U ? std::abs(first[0])
                                              : vm::linalg::norm({first, count});
            result = std::hypot(result, norm);
            offset += count;
        }
    }
    return result;
}

double SiteOperator::element(ReducedCharge source, ReducedCharge target) const noexcept {
    const auto* block = blocks.find_block(source, target);
    if (block == nullptr)
        return 0.0;
    VM_INVARIANT(block->rows() == 1U && block->cols() == 1U,
                 "vibemaquis::SiteOperator::element requires one-dimensional local sectors");
    return (*block)(0U, 0U);
}

double mod_coupling(int a, int b, int c, int d, int e, int f, int g, int h, int i) {
    if (!triangle(a, b, c) || !triangle(d, e, f) || !triangle(g, h, i) || !triangle(a, d, g) ||
        !triangle(b, e, h) || !triangle(c, f, i))
        return 0.0;
    const long double dimensions =
        std::sqrt((static_cast<long double>(g) + 1.0L) * (static_cast<long double>(h) + 1.0L) *
                  (static_cast<long double>(c) + 1.0L) * (static_cast<long double>(f) + 1.0L));
    return static_cast<double>(dimensions * wigner_9j(a, b, c, d, e, f, g, h, i));
}

} // namespace vibemaquis

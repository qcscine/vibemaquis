#include "dmrg/tensor/mps.hpp"
#include "base/text.hpp"

#include "base/checked_arithmetic.hpp"
#include "base/fnv.hpp"
#include "base/invariant.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/host.hpp"
#include "linalg/shared_factorization.hpp"
#include "linalg/view.hpp"
#include "solver/local_linear_algebra.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {

namespace {

std::string charge_text(const ReducedCharge& charge) {
    return "(N " + vm::base::text(charge.particle_number) + ", twice spin " +
           vm::base::text(charge.spin_twice) + ", irrep " +
           vm::base::text(charge.point_group.irrep) + ")";
}

ReducedCharge adjoint_charge(ReducedCharge charge) noexcept {
    charge.particle_number = -charge.particle_number;
    return charge;
}

std::vector<ReducedCharge> fusion_results(ReducedCharge lhs, ReducedCharge rhs,
                                          ProductFusion fusion) {
    if (fusion == ProductFusion::adjoint_left)
        lhs = adjoint_charge(lhs);
    std::vector<ReducedCharge> result;
    for (int spin_twice = std::abs(lhs.spin_twice - rhs.spin_twice);
         spin_twice <= lhs.spin_twice + rhs.spin_twice; spin_twice += 2) {
        result.push_back({spin_twice, lhs.particle_number + rhs.particle_number,
                          lhs.point_group + rhs.point_group});
    }
    return result;
}

bool is_standard_qc_physical_index(const ReducedIndex& physical) {
    if (physical.size() != 3U)
        return false;
    const auto* vacuum = physical.find({0, 0, PG{0}});
    const auto* pair = physical.find({0, 2, PG{0}});
    const auto single = std::find_if(
        physical.sectors().begin(), physical.sectors().end(), [](const ReducedSector& sector) {
            return sector.charge.spin_twice == 1 && sector.charge.particle_number == 1;
        });
    return vacuum != nullptr && pair != nullptr && single != physical.sectors().end() &&
           vacuum->reduced_dimension == 1U && pair->reduced_dimension == 1U &&
           single->reduced_dimension == 1U;
}

bool same_shape(const MpsTensor& lhs, const MpsTensor& rhs) {
    if (lhs.physical_index().sectors().size() != rhs.physical_index().sectors().size() ||
        lhs.left_index().sectors().size() != rhs.left_index().sectors().size() ||
        lhs.right_index().sectors().size() != rhs.right_index().sectors().size())
        return false;
    if (!detail::same_index(lhs.physical_index(), rhs.physical_index()) ||
        !detail::same_index(lhs.left_index(), rhs.left_index()) ||
        !detail::same_index(lhs.right_index(), rhs.right_index()))
        return false;
    return true;
}

} // namespace

ProductBasis::LookupKey ProductBasis::lookup_key(ReducedCharge left, ReducedCharge right,
                                                 ReducedCharge result) noexcept {
    return {left.spin_twice,   left.particle_number,   left.point_group.irrep,
            right.spin_twice,  right.particle_number,  right.point_group.irrep,
            result.spin_twice, result.particle_number, result.point_group.irrep};
}

std::size_t ProductBasis::LookupHash::operator()(const LookupKey& key) const noexcept {
    auto hash = vm::base::fnv_legacy_offset;
    for (const int value : key)
        vm::base::fnv1a(hash, static_cast<std::uint32_t>(value));
    return static_cast<std::size_t>(hash);
}

ProductBasis::ProductBasis(const ReducedIndex& left, const ReducedIndex& right,
                           ProductFusion fusion) {
    constexpr const char* overflow = "vibemaquis product basis dimension overflow";
    std::map<ReducedCharge, std::size_t> dimensions;
    for (const auto& lhs : left.sectors()) {
        for (const auto& rhs : right.sectors()) {
            for (const auto result : fusion_results(lhs.charge, rhs.charge, fusion)) {
                const std::size_t extent = vm::base::checked_multiply(
                    lhs.reduced_dimension, rhs.reduced_dimension, overflow);
                const std::size_t offset = dimensions[result];
                entries_.push_back({lhs.charge, rhs.charge, result, offset, extent});
                dimensions[result] = vm::base::checked_add(offset, extent, overflow);
            }
        }
    }
    for (const auto& [charge, dimension] : dimensions)
        index_.insert(charge, dimension);
    lookup_.reserve(entries_.size());
    for (std::size_t index = 0U; index < entries_.size(); ++index) {
        const auto& entry = entries_[index];
        const auto [where, inserted] =
            lookup_.emplace(lookup_key(entry.left, entry.right, entry.result), index);
        VM_INVARIANT(inserted, "vibemaquis::ProductBasis: duplicate product route");
        (void)where;
    }
}

const ProductBasisEntry* ProductBasis::find(ReducedCharge left, ReducedCharge right,
                                            ReducedCharge result) const noexcept {
    const auto where = lookup_.find(lookup_key(left, right, result));
    return where == lookup_.end() ? nullptr : &entries_[where->second];
}

std::size_t ProductBasis::size(ReducedCharge result) const noexcept {
    const auto* sector = index_.find(result);
    return sector == nullptr ? 0U : sector->reduced_dimension;
}

MpsTensor::MpsTensor(ReducedIndex physical, const ReducedIndex& left, const ReducedIndex& right)
    : physical_(std::move(physical)) {
    if (!is_standard_qc_physical_index(physical_))
        throw std::invalid_argument(
            "vibemaquis MPS supports only the standard QC local basis: physical index has " +
            vm::base::text(physical_.size()) + " sectors");
    initialize(left, right);
}

MpsTensor MpsTensor::from_exact_bonds(ReducedIndex physical, ReducedIndex left,
                                      ReducedIndex right) {
    MpsTensor result;
    result.physical_ = std::move(physical);
    if (!is_standard_qc_physical_index(result.physical_))
        throw std::invalid_argument(
            "vibemaquis exact-bond MPS requires the standard QC local basis: physical index has " +
            vm::base::text(result.physical_.size()) + " sectors");
    result.initialize_exact_bonds(std::move(left), std::move(right));
    return result;
}

void MpsTensor::initialize_exact_bonds(ReducedIndex left, ReducedIndex right) {
    if (left.size() == 0U || right.size() == 0U)
        throw std::invalid_argument(
            "vibemaquis exact-bond MPS received an empty bond index: left " +
            vm::base::text(left.size()) + " sectors, right " + vm::base::text(right.size()) +
            " sectors");
    left_ = std::move(left);
    right_ = std::move(right);
    left_product_ = ProductBasis(physical_, left_);
    for (const auto& sector : right_.sectors()) {
        const std::size_t rows = left_product_.size(sector.charge);
        if (rows != 0U)
            data_.insert_block(sector.charge, sector.charge, rows, sector.reduced_dimension);
    }
    if (data_.size() == 0U)
        throw std::invalid_argument(
            "vibemaquis exact-bond MPS has no charge-legal local block: left " +
            vm::base::text(left_.size()) + " sectors, right " + vm::base::text(right_.size()) +
            " sectors");
}

void MpsTensor::initialize(const ReducedIndex& left, const ReducedIndex& right) {
    // Pinned QCMaquis MPS invariant: first intersect physical*left with right,
    // then intersect left with adjoint(physical)*right. Candidate bond indices
    // may contain unreachable sectors, but no such sector is exposed by the
    // constructed tensor.
    const ProductBasis candidate_left_product(physical_, left);
    for (const auto& sector : right.sectors())
        if (candidate_left_product.size(sector.charge) != 0U)
            right_.insert(sector.charge, sector.reduced_dimension);

    const ProductBasis candidate_right_product(physical_, right_, ProductFusion::adjoint_left);
    for (const auto& sector : left.sectors())
        if (candidate_right_product.size(sector.charge) != 0U)
            left_.insert(sector.charge, sector.reduced_dimension);

    if (left_.size() == 0U || right_.size() == 0U)
        throw std::invalid_argument(
            "vibemaquis MPS candidate bonds have no charge-legal intersection: candidate left " +
            vm::base::text(left.size()) + " sectors, candidate right " +
            vm::base::text(right.size()) + " sectors, kept left " + vm::base::text(left_.size()) +
            ", kept right " + vm::base::text(right_.size()));

    left_product_ = ProductBasis(physical_, left_);
    for (const auto& sector : right_.sectors()) {
        const std::size_t rows = left_product_.size(sector.charge);
        VM_INVARIANT(rows != 0U, "vibemaquis MPS pruning retained an unreachable right sector");
        data_.insert_block(sector.charge, sector.charge, rows, sector.reduced_dimension);
    }
}

double& MpsTensor::element(ReducedCharge physical, ReducedCharge left, ReducedCharge right,
                           std::size_t physical_offset, std::size_t left_offset,
                           std::size_t right_offset) {
    const auto* physical_sector = physical_.find(physical);
    const auto* left_sector = left_.find(left);
    const auto* right_sector = right_.find(right);
    const auto* slice = left_product_.find(physical, left, right);
    VM_INVARIANT(physical_sector != nullptr && left_sector != nullptr && right_sector != nullptr &&
                     slice != nullptr,
                 "vibemaquis MPS element has charge-illegal indices");
    VM_INVARIANT(physical_offset < physical_sector->reduced_dimension &&
                     left_offset < left_sector->reduced_dimension &&
                     right_offset < right_sector->reduced_dimension,
                 "vibemaquis MPS element offset is out of range");
    auto* block = data_.find_block(right, right);
    VM_INVARIANT(block != nullptr, "vibemaquis MPS legal block is absent");
    canonical_ = CanonicalForm::unnormalized;
    return (*block)(slice->offset + physical_offset * left_sector->reduced_dimension + left_offset,
                    right_offset);
}

double MpsTensor::element(ReducedCharge physical, ReducedCharge left, ReducedCharge right,
                          std::size_t physical_offset, std::size_t left_offset,
                          std::size_t right_offset) const noexcept {
    const auto* physical_sector = physical_.find(physical);
    const auto* left_sector = left_.find(left);
    const auto* right_sector = right_.find(right);
    const auto* slice = left_product_.find(physical, left, right);
    if (physical_sector == nullptr || left_sector == nullptr || right_sector == nullptr ||
        slice == nullptr || physical_offset >= physical_sector->reduced_dimension ||
        left_offset >= left_sector->reduced_dimension ||
        right_offset >= right_sector->reduced_dimension)
        return 0.0;
    const auto* block = data_.find_block(right, right);
    return block == nullptr
               ? 0.0
               : (*block)(slice->offset + physical_offset * left_sector->reduced_dimension +
                              left_offset,
                          right_offset);
}

MpsTensor MpsTensor::clone() const {
    MpsTensor result = from_exact_bonds(physical_, left_, right_);
    result.data_ = data_.clone();
    result.canonical_ = canonical_;
    return result;
}

MpsTensor MpsTensor::zero_like() const {
    MpsTensor result = from_exact_bonds(physical_, left_, right_);
    result.canonical_ = CanonicalForm::unnormalized;
    return result;
}

void MpsTensor::fill_random(std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> distribution(0.0, 1.0);
    for (auto& block : data_.blocks())
        for (std::size_t p = 0; p < block.values.size(); ++p)
            block.values.data()[p] = distribution(engine);
    canonical_ = CanonicalForm::unnormalized;
}

void MpsTensor::axpy(double alpha, const MpsTensor& rhs) {
    VM_INVARIANT(same_shape(*this, rhs), "vibemaquis MPS axpy shape mismatch");
    data_.axpy(alpha, rhs.data_);
    canonical_ = CanonicalForm::unnormalized;
}

namespace {

// Runs task(i) for every listed item, across the executor's lanes when there are several.
template <class Task>
void run_each(std::span<const std::size_t> items, vm::execution::TaskExecutor* executor,
              Task&& task) {
    if (executor == nullptr || executor->nlanes() <= 1U || items.size() <= 1U) {
        for (const auto item : items)
            task(item);
        return;
    }
    executor->execute([&](std::size_t lane) {
        for (std::size_t at = lane; at < items.size(); at += executor->nlanes())
            task(items[at]);
    });
}

DenseQr thin_qr(DenseMatrix<double> input, const DenseFactorizationProvider* provider) {
    return provider != nullptr ? provider->qr(std::move(input)) : dense_qr(std::move(input));
}

} // namespace

ReducedBlockMatrix
MpsTensor::left_normalize(vm::execution::TaskExecutor* executor,
                          std::span<const DenseFactorizationProvider* const> providers) {
    ReducedBlockMatrix q_data;
    ReducedBlockMatrix gauge;
    ReducedIndex new_right;
    auto blocks = data_.blocks();
    std::vector<DenseQr> factors(blocks.size());
    std::vector<std::size_t> items(blocks.size());
    std::iota(items.begin(), items.end(), std::size_t{0});
    const auto shapes = qr_shapes(true);
    (void)factorize_shared(
        items, providers, executor, [&](std::size_t item) { return shapes[item]; },
        [&](std::size_t item, const DenseFactorizationProvider* on) {
            factors[item] = thin_qr(std::move(blocks[item].values), on);
        });
    for (std::size_t item = 0U; item < blocks.size(); ++item) {
        const auto& block = blocks[item];
        auto& [q, r] = factors[item];
        new_right.insert(block.source, q.cols());
        auto& q_block = q_data.insert_block(block.source, block.target, q.rows(), q.cols());
        std::copy(q.data(), q.data() + q.size(), q_block.data());
        auto& r_block = gauge.insert_block(block.source, block.target, r.rows(), r.cols());
        std::copy(r.data(), r.data() + r.size(), r_block.data());
    }
    data_ = std::move(q_data);
    right_ = std::move(new_right);
    canonical_ = CanonicalForm::left;
    return gauge;
}

std::vector<std::pair<std::size_t, std::size_t>>
MpsTensor::qr_shapes(bool left_normalization) const {
    std::vector<std::pair<std::size_t, std::size_t>> shapes;
    if (left_normalization) {
        for (const auto& block : data_.blocks())
            shapes.emplace_back(block.values.rows(), block.values.cols());
    } else {
        const ProductBasis right_product(physical_, right_, ProductFusion::adjoint_left);
        for (const auto& sector : left_.sectors()) {
            const auto columns = right_product.size(sector.charge);
            if (columns != 0U)
                shapes.emplace_back(columns, sector.reduced_dimension);
        }
    }
    return shapes;
}

ReducedBlockMatrix MpsTensor::right_paired() const {
    ProductBasis right_product(physical_, right_, ProductFusion::adjoint_left);
    ReducedBlockMatrix paired;
    for (const auto& left_sector : left_.sectors()) {
        const std::size_t columns = right_product.size(left_sector.charge);
        if (columns == 0U)
            continue;
        auto& block = paired.insert_block(left_sector.charge, left_sector.charge,
                                          left_sector.reduced_dimension, columns);
        for (const auto& physical_sector : physical_.sectors()) {
            for (const auto& right_sector : right_.sectors()) {
                const auto* slice = right_product.find(physical_sector.charge, right_sector.charge,
                                                       left_sector.charge);
                const auto* source_slice = left_product_.find(
                    physical_sector.charge, left_sector.charge, right_sector.charge);
                const auto* source = data_.find_block(right_sector.charge, right_sector.charge);
                if (slice == nullptr || source_slice == nullptr || source == nullptr)
                    continue;
                for (std::size_t p = 0; p < physical_sector.reduced_dimension; ++p)
                    for (std::size_t r = 0; r < right_sector.reduced_dimension; ++r)
                        for (std::size_t l = 0; l < left_sector.reduced_dimension; ++l)
                            block(l, slice->offset + p * right_sector.reduced_dimension + r) =
                                (*source)(source_slice->offset + p * left_sector.reduced_dimension +
                                              l,
                                          r);
            }
        }
    }
    return paired;
}

void MpsTensor::replace_from_right_paired(ReducedBlockMatrix paired, ReducedIndex new_left) {
    left_ = std::move(new_left);
    left_product_ = ProductBasis(physical_, left_);
    ReducedBlockMatrix replacement;
    for (const auto& right_sector : right_.sectors()) {
        const std::size_t rows = left_product_.size(right_sector.charge);
        if (rows != 0U)
            replacement.insert_block(right_sector.charge, right_sector.charge, rows,
                                     right_sector.reduced_dimension);
    }
    ProductBasis right_product(physical_, right_, ProductFusion::adjoint_left);
    for (const auto& physical_sector : physical_.sectors()) {
        for (const auto& left_sector : left_.sectors()) {
            const auto* paired_block = paired.find_block(left_sector.charge, left_sector.charge);
            if (paired_block == nullptr)
                continue;
            for (const auto& right_sector : right_.sectors()) {
                const auto* left_slice = left_product_.find(
                    physical_sector.charge, left_sector.charge, right_sector.charge);
                const auto* right_slice = right_product.find(
                    physical_sector.charge, right_sector.charge, left_sector.charge);
                if (left_slice == nullptr || right_slice == nullptr)
                    continue;
                auto* output = replacement.find_block(right_sector.charge, right_sector.charge);
                for (std::size_t p = 0; p < physical_sector.reduced_dimension; ++p)
                    for (std::size_t l = 0; l < left_sector.reduced_dimension; ++l)
                        for (std::size_t r = 0; r < right_sector.reduced_dimension; ++r)
                            (*output)(left_slice->offset + p * left_sector.reduced_dimension + l,
                                      r) =
                                (*paired_block)(l, right_slice->offset +
                                                       p * right_sector.reduced_dimension + r);
            }
        }
    }
    data_ = std::move(replacement);
}

ReducedBlockMatrix
MpsTensor::right_normalize(vm::execution::TaskExecutor* executor,
                           std::span<const DenseFactorizationProvider* const> providers) {
    ReducedBlockMatrix paired = right_paired();
    ReducedBlockMatrix q_paired;
    ReducedBlockMatrix gauge;
    ReducedIndex new_left;
    auto blocks = paired.blocks();
    // An LQ factorization, as the QR of the transpose.
    const auto shapes = qr_shapes(false);
    std::vector<DenseQr> factors(blocks.size());
    std::vector<std::size_t> items(blocks.size());
    std::iota(items.begin(), items.end(), std::size_t{0});
    (void)factorize_shared(
        items, providers, executor, [&](std::size_t item) { return shapes[item]; },
        [&](std::size_t item, const DenseFactorizationProvider* on) {
            auto [q_transposed, r_transposed] =
                thin_qr(dense_transpose_copy(blocks[item].values), on);
            factors[item] = {dense_transpose_copy(q_transposed),
                             dense_transpose_copy(r_transposed)};
        });
    for (std::size_t item = 0U; item < blocks.size(); ++item) {
        const auto& block = blocks[item];
        auto& q = factors[item].q;
        auto& l = factors[item].r;
        new_left.insert(block.source, q.rows());
        auto& q_block = q_paired.insert_block(block.source, block.target, q.rows(), q.cols());
        std::copy(q.data(), q.data() + q.size(), q_block.data());
        auto& l_block = gauge.insert_block(block.source, block.target, l.rows(), l.cols());
        std::copy(l.data(), l.data() + l.size(), l_block.data());
    }
    replace_from_right_paired(std::move(q_paired), std::move(new_left));
    canonical_ = CanonicalForm::right;
    return gauge;
}

void MpsTensor::absorb_left_gauge(const ReducedBlockMatrix& gauge,
                                  vm::execution::TaskExecutor* executor) {
    // A directional two-site truncation may remove complete charge sectors.
    // Gauge absorption therefore intersects the old bond with the returned
    // gauge instead of requiring a block for every pre-truncation sector.
    ReducedIndex new_left;
    for (const auto& gauge_sector : gauge.blocks()) {
        if (!(gauge_sector.source == gauge_sector.target))
            throw std::invalid_argument("vibemaquis left gauge is not charge diagonal: block " +
                                        charge_text(gauge_sector.source) + " -> " +
                                        charge_text(gauge_sector.target));
        const auto* old_sector = left_.find(gauge_sector.source);
        if (old_sector == nullptr || gauge_sector.values.cols() != old_sector->reduced_dimension ||
            gauge_sector.values.rows() == 0U)
            throw std::invalid_argument(
                "vibemaquis left gauge does not match MPS left bond: gauge block " +
                charge_text(gauge_sector.source) + " is " +
                vm::base::text(gauge_sector.values.rows()) + "x" +
                vm::base::text(gauge_sector.values.cols()) + ", " +
                (old_sector == nullptr ? std::string("sector absent from the left bond")
                                       : "left bond sector dimension " +
                                             vm::base::text(old_sector->reduced_dimension)));
        new_left.insert(gauge_sector.source, gauge_sector.values.rows());
    }
    if (new_left.size() == 0U)
        throw std::invalid_argument("vibemaquis left gauge has no retained sector: " +
                                    vm::base::text(gauge.blocks().size()) + " gauge blocks");
    MpsTensor replacement = from_exact_bonds(physical_, new_left, right_);
    VM_INVARIANT(detail::same_index(replacement.right_index(), right_),
                 "vibemaquis left gauge changed the opposite right bond");
    // Routes write disjoint row ranges of the output blocks.
    const auto routes = left_product_.entries();
    const auto absorb = [&](std::size_t item) {
        const auto& route = routes[item];
        const auto* left_sector = left_.find(route.right);
        const auto* right_sector = right_.find(route.result);
        const auto* gauge_block = gauge.find_block(route.right, route.right);
        const auto* output_route =
            replacement.left_product_.find(route.left, route.right, route.result);
        const auto* source_block = std::as_const(data_).find_block(route.result, route.result);
        auto* output_block = replacement.data_.find_block(route.result, route.result);
        if (left_sector == nullptr || right_sector == nullptr || gauge_block == nullptr ||
            output_route == nullptr || source_block == nullptr || output_block == nullptr)
            return;
        VM_INVARIANT(route.extent == left_sector->reduced_dimension,
                     "vibemaquis left gauge requires one-dimensional physical sectors");
        const auto source = vm::linalg::submatrix(vm::linalg::view(*source_block), route.offset, 0U,
                                                  route.extent, right_sector->reduced_dimension);
        const auto output =
            vm::linalg::submatrix(vm::linalg::view(*output_block), output_route->offset, 0U,
                                  output_route->extent, right_sector->reduced_dimension);
        vm::linalg::gemm(1.0, vm::linalg::view(*gauge_block), source, 0.0, output);
    };
    std::vector<std::size_t> order(routes.size());
    for (std::size_t item = 0U; item < order.size(); ++item)
        order[item] = item;
    run_each(order, executor, absorb);
    *this = std::move(replacement);
}

void MpsTensor::absorb_right_gauge(const ReducedBlockMatrix& gauge,
                                   vm::execution::TaskExecutor* executor) {
    ReducedIndex new_right;
    for (const auto& gauge_sector : gauge.blocks()) {
        if (!(gauge_sector.source == gauge_sector.target))
            throw std::invalid_argument("vibemaquis right gauge is not charge diagonal: block " +
                                        charge_text(gauge_sector.source) + " -> " +
                                        charge_text(gauge_sector.target));
        const auto* old_sector = right_.find(gauge_sector.source);
        if (old_sector == nullptr || gauge_sector.values.rows() != old_sector->reduced_dimension ||
            gauge_sector.values.cols() == 0U)
            throw std::invalid_argument(
                "vibemaquis right gauge does not match MPS right bond: gauge block " +
                charge_text(gauge_sector.source) + " is " +
                vm::base::text(gauge_sector.values.rows()) + "x" +
                vm::base::text(gauge_sector.values.cols()) + ", " +
                (old_sector == nullptr ? std::string("sector absent from the right bond")
                                       : "right bond sector dimension " +
                                             vm::base::text(old_sector->reduced_dimension)));
        new_right.insert(gauge_sector.source, gauge_sector.values.cols());
    }
    if (new_right.size() == 0U)
        throw std::invalid_argument("vibemaquis right gauge has no retained sector: " +
                                    vm::base::text(gauge.blocks().size()) + " gauge blocks");
    MpsTensor replacement = from_exact_bonds(physical_, left_, new_right);
    VM_INVARIANT(detail::same_index(replacement.left_index(), left_),
                 "vibemaquis right gauge changed the opposite left bond");
    const auto sectors = right_.sectors();
    const auto absorb = [&](std::size_t item) {
        const auto& right_sector = sectors[item];
        const auto* gauge_block = gauge.find_block(right_sector.charge, right_sector.charge);
        const auto* source_block =
            std::as_const(data_).find_block(right_sector.charge, right_sector.charge);
        auto* output_block = replacement.data_.find_block(right_sector.charge, right_sector.charge);
        if (gauge_block == nullptr || source_block == nullptr || output_block == nullptr)
            return;
        vm::linalg::gemm(1.0, vm::linalg::view(*source_block), vm::linalg::view(*gauge_block), 0.0,
                         vm::linalg::view(*output_block));
    };
    std::vector<std::size_t> order(sectors.size());
    for (std::size_t item = 0U; item < order.size(); ++item)
        order[item] = item;
    run_each(order, executor, absorb);
    *this = std::move(replacement);
}

double MpsTensor::left_isometry_error() const {
    double error = 0.0;
    for (const auto& block : data_.blocks())
        for (std::size_t a = 0; a < block.values.cols(); ++a)
            for (std::size_t b = 0; b < block.values.cols(); ++b) {
                double value = 0.0;
                for (std::size_t row = 0; row < block.values.rows(); ++row)
                    value += block.values(row, a) * block.values(row, b);
                if (!std::isfinite(value))
                    return std::numeric_limits<double>::infinity();
                error = std::max(error, std::abs(value - (a == b ? 1.0 : 0.0)));
            }
    return error;
}

void MpsTensor::certify_right_routing() {
    const auto paired = right_paired();
    for (const auto& block : paired.blocks()) {
        std::vector<bool> used(block.values.cols(), false);
        for (std::size_t row = 0U; row < block.values.rows(); ++row) {
            std::size_t entries = 0U;
            for (std::size_t col = 0U; col < block.values.cols(); ++col) {
                const double value = block.values(row, col);
                if (value == 0.0)
                    continue;
                if (value != 1.0 || used[col])
                    throw std::invalid_argument(
                        "routing tensor rows are not disjoint unit vectors: block " +
                        charge_text(block.source) + ", row " + vm::base::text(row) + ", column " +
                        vm::base::text(col) + ", value " + vm::base::text(value) +
                        (used[col] ? " (column already used)" : ""));
                used[col] = true;
                ++entries;
            }
            if (entries != 1U)
                throw std::invalid_argument(
                    "routing tensor row does not have exactly one entry: block " +
                    charge_text(block.source) + ", row " + vm::base::text(row) + ", " +
                    vm::base::text(entries) + " entries");
        }
    }
    canonical_ = CanonicalForm::right;
}

double MpsTensor::right_isometry_error() const {
    const auto paired = right_paired();
    double error = 0.0;
    for (const auto& block : paired.blocks())
        for (std::size_t a = 0; a < block.values.rows(); ++a)
            for (std::size_t b = 0; b < block.values.rows(); ++b) {
                double value = 0.0;
                for (std::size_t column = 0; column < block.values.cols(); ++column)
                    value += block.values(a, column) * block.values(b, column);
                if (!std::isfinite(value))
                    return std::numeric_limits<double>::infinity();
                error = std::max(error, std::abs(value - (a == b ? 1.0 : 0.0)));
            }
    return error;
}

double MpsTensorOps::dot(const MpsTensor& lhs, const MpsTensor& rhs) const {
    VM_INVARIANT(same_shape(lhs, rhs), "vibemaquis MPS dot shape mismatch");
    return frobenius_inner_product(lhs.data(), rhs.data());
}

} // namespace vibemaquis

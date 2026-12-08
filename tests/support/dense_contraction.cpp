#include "dense_contraction.hpp"

#include "base/invariant.hpp"
#include "block_contraction.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "execution/lane_schedule.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_matrix.hpp"
#include "mpo.hpp"
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace vibemaquis {

namespace {

void validate_mpo_structure(const MpoTensor& mpo) {
    if (mpo.left_dimension() == 0U || mpo.right_dimension() == 0U)
        throw std::invalid_argument("vibemaquis MPO has an empty bond index");
    for (const auto& edge : mpo.entries)
        if (edge.left >= mpo.left_dimension() || edge.right >= mpo.right_dimension())
            throw std::invalid_argument("vibemaquis MPO edge is out of range");
}

void validate_standard_mpo(const MpoTensor& mpo, const LocalAlgebra& algebra) {
    validate_mpo_structure(mpo);
    for (const auto spin : mpo.left_spins)
        if (spin.two_rank < 0 || spin.action != 0)
            throw std::invalid_argument(
                "vibemaquis contraction received an unsupported MPO bond descriptor");
    for (const auto spin : mpo.right_spins)
        if (spin.two_rank < 0 || spin.action != 0)
            throw std::invalid_argument(
                "vibemaquis contraction received an unsupported MPO bond descriptor");
    for (const auto& edge : mpo.entries) {
        if (!std::isfinite(edge.coefficient) ||
            local_operator_index(edge.kind) >= algebra.operators().size())
            throw std::invalid_argument(
                "vibemaquis contraction received an unsupported local operator");
        const auto& op = algebra[edge.kind];
        if (!(couple(mpo.left_spins[edge.left], op.spin) == mpo.right_spins[edge.right]))
            throw std::invalid_argument(
                "vibemaquis contraction MPO/operator spin channel is inconsistent");
    }
}

void validate_standard_shapes(const MpsTensor& ket, const MpsTensor& bra,
                              const LocalAlgebra& algebra) {
    if (!detail::same_index(ket.physical_index(), algebra.physical_index()) ||
        !detail::same_index(bra.physical_index(), algebra.physical_index()))
        throw std::invalid_argument(
            "vibemaquis contraction supports only its matching standard QC local basis");
}

void validate_boundary(const Boundary& boundary, const ReducedIndex& ket, const ReducedIndex& bra) {
    for (std::size_t state = 0; state < boundary.mpo_dimension(); ++state)
        for (const auto& block : boundary[state].blocks()) {
            const auto* ket_sector = ket.find(block.source);
            const auto* bra_sector = bra.find(block.target);
            if (ket_sector == nullptr || bra_sector == nullptr ||
                block.values.rows() != ket_sector->reduced_dimension ||
                block.values.cols() != bra_sector->reduced_dimension)
                throw std::invalid_argument(
                    "vibemaquis boundary contains an unsupported bond sector");
        }
}

double task_recoupling_impl(const MpoTensor& mpo, const MpoEntry& edge, const SiteOperator& op,
                            ReducedCharge ket_left, ReducedCharge ket_right, ReducedCharge bra_left,
                            ReducedCharge bra_right) {
    return detail::task_recoupling(mpo.left_spins[edge.left], mpo.right_spins[edge.right],
                                   edge.coefficient, op, ket_left, ket_right, bra_left, bra_right);
}

DenseMatrix<double>& ensure_boundary_block(Boundary& boundary, std::size_t state, ReducedCharge ket,
                                           ReducedCharge bra, std::size_t ket_dimension,
                                           std::size_t bra_dimension) {
    auto* block = boundary[state].find_block(ket, bra);
    if (block == nullptr) {
        return boundary[state].insert_block(ket, bra, ket_dimension, bra_dimension);
    }
    VM_INVARIANT(block->rows() == ket_dimension && block->cols() == bra_dimension,
                 "vibemaquis boundary block extent mismatch");
    return *block;
}

struct BoundaryRoute {
    ReducedCharge destination;
    std::size_t destination_dimension = 0U;
    std::size_t block_index = 0U;
    const ProductBasisEntry* slice = nullptr;
    const DenseMatrix<double>* block = nullptr;
};

class MpsBoundaryRouteIndex {
public:
    explicit MpsBoundaryRouteIndex(const MpsTensor& tensor) {
        std::map<ReducedCharge, std::size_t> left_order;
        std::map<ReducedCharge, std::size_t> right_order;
        for (std::size_t i = 0U; i < tensor.left_index().sectors().size(); ++i)
            left_order.emplace(tensor.left_index().sectors()[i].charge, i);
        for (std::size_t i = 0U; i < tensor.right_index().sectors().size(); ++i)
            right_order.emplace(tensor.right_index().sectors()[i].charge, i);
        for (const auto& entry : tensor.left_product_basis().entries()) {
            const auto* right = tensor.right_index().find(entry.result);
            const auto* block = tensor.data().find_block(entry.result, entry.result);
            if (right == nullptr || block == nullptr)
                continue;
            const auto* left = tensor.left_index().find(entry.right);
            VM_INVARIANT(left != nullptr, "vibemaquis boundary route left sector is absent");
            const auto& tensor_blocks = tensor.data().blocks();
            const auto block_position =
                std::find_if(tensor_blocks.begin(), tensor_blocks.end(),
                             [&](const auto& candidate) { return &candidate.values == block; });
            VM_INVARIANT(block_position != tensor_blocks.end(),
                         "vibemaquis boundary route block index is absent");
            const auto tensor_block_index =
                static_cast<std::size_t>(std::distance(tensor_blocks.begin(), block_position));
            forward_[{entry.left, entry.right}].push_back(
                {entry.result, right->reduced_dimension, tensor_block_index, &entry, block});
            reverse_[{entry.left, entry.result}].push_back(
                {entry.right, left->reduced_dimension, tensor_block_index, &entry, block});
        }
        const auto sort_by = [](auto& routes, const auto& order) {
            for (auto& [key, values] : routes)
                std::sort(values.begin(), values.end(),
                          [&](const BoundaryRoute& lhs, const BoundaryRoute& rhs) {
                              return order.at(lhs.destination) < order.at(rhs.destination);
                          });
        };
        sort_by(forward_, right_order);
        sort_by(reverse_, left_order);
    }

    [[nodiscard]] std::span<const BoundaryRoute> forward(ReducedCharge physical,
                                                         ReducedCharge left) const noexcept {
        const auto where = forward_.find({physical, left});
        return where == forward_.end() ? std::span<const BoundaryRoute>{} : where->second;
    }
    [[nodiscard]] std::span<const BoundaryRoute> reverse(ReducedCharge physical,
                                                         ReducedCharge right) const noexcept {
        const auto where = reverse_.find({physical, right});
        return where == reverse_.end() ? std::span<const BoundaryRoute>{} : where->second;
    }

private:
    using RouteKey = std::tuple<ReducedCharge, ReducedCharge>;
    std::map<RouteKey, std::vector<BoundaryRoute>> forward_;
    std::map<RouteKey, std::vector<BoundaryRoute>> reverse_;
};

struct BoundaryRouteIndex {
    MpsBoundaryRouteIndex ket;
    MpsBoundaryRouteIndex bra;

    BoundaryRouteIndex(const MpsTensor& ket_tensor, const MpsTensor& bra_tensor)
        : ket(ket_tensor), bra(bra_tensor) {}
};

// One boundary recurrence step, serial and deterministic: a left step (Right false) carries the
// left boundary across the site, a right step the right boundary.
template <bool Right>
Boundary boundary_step(const MpsTensor& bra, const MpsTensor& ket, const Boundary& input,
                       const MpoTensor& mpo, const LocalAlgebra& algebra) {
    if (input.mpo_dimension() != (Right ? mpo.right_dimension() : mpo.left_dimension()))
        throw std::invalid_argument(Right ? "vibemaquis right boundary/MPO dimensions differ"
                                          : "vibemaquis left boundary/MPO dimensions differ");
    validate_standard_shapes(ket, bra, algebra);
    validate_standard_mpo(mpo, algebra);
    if constexpr (Right)
        validate_boundary(input, ket.right_index(), bra.right_index());
    else
        validate_boundary(input, ket.left_index(), bra.left_index());
    Boundary output(Right ? mpo.left_dimension() : mpo.right_dimension());
    std::size_t maximum_dimension = 1U;
    for (const auto* index :
         {&ket.left_index(), &ket.right_index(), &bra.left_index(), &bra.right_index()})
        for (const auto& sector : index->sectors())
            maximum_dimension = std::max(maximum_dimension, sector.reduced_dimension);
    std::vector<double> scratch(
        detail::checked_contraction_product(maximum_dimension, maximum_dimension));
    const BoundaryRouteIndex routes(ket, bra);
    const auto& outer_ket = Right ? ket.right_index() : ket.left_index();
    const auto& outer_bra = Right ? bra.right_index() : bra.left_index();
    for (const auto& edge : mpo.entries) {
        const auto& op = algebra[edge.kind];
        const auto source_state = Right ? edge.right : edge.left;
        const auto destination_state = Right ? edge.left : edge.right;
        for (const auto& op_block : op.blocks.blocks()) {
            const auto* physical_in = ket.physical_index().find(op_block.source);
            const auto* physical_out = bra.physical_index().find(op_block.target);
            if (physical_in == nullptr || physical_out == nullptr)
                continue;
            for (const auto& old : input[source_state].blocks()) {
                const auto* ket_outer = outer_ket.find(old.source);
                const auto* bra_outer = outer_bra.find(old.target);
                if (ket_outer == nullptr || bra_outer == nullptr)
                    continue;
                VM_INVARIANT(old.values.rows() == ket_outer->reduced_dimension &&
                                 old.values.cols() == bra_outer->reduced_dimension,
                             "vibemaquis boundary recurrence extent mismatch");
                const auto ket_routes = Right ? routes.ket.reverse(op_block.source, old.source)
                                              : routes.ket.forward(op_block.source, old.source);
                const auto bra_routes = Right ? routes.bra.reverse(op_block.target, old.target)
                                              : routes.bra.forward(op_block.target, old.target);
                for (const auto& ket_route : ket_routes) {
                    for (const auto& bra_route : bra_routes) {
                        const double recoupling =
                            Right ? task_recoupling_impl(mpo, edge, op, ket_route.destination,
                                                         old.source, bra_route.destination,
                                                         old.target)
                                  : task_recoupling_impl(mpo, edge, op, old.source,
                                                         ket_route.destination, old.target,
                                                         bra_route.destination);
                        if (recoupling == 0.0)
                            continue;
                        auto& destination = ensure_boundary_block(
                            output, destination_state, ket_route.destination, bra_route.destination,
                            ket_route.destination_dimension, bra_route.destination_dimension);
                        VM_INVARIANT(ket_route.block != nullptr && bra_route.block != nullptr,
                                     "vibemaquis boundary recurrence MPS block is absent");
                        // The left bond's dimension strides the physical index within a slice.
                        const auto ket_stride =
                            Right ? ket_route.destination_dimension : ket_outer->reduced_dimension;
                        const auto bra_stride =
                            Right ? bra_route.destination_dimension : bra_outer->reduced_dimension;
                        for (std::size_t pi = 0; pi < physical_in->reduced_dimension; ++pi)
                            for (std::size_t po = 0; po < physical_out->reduced_dimension; ++po) {
                                const double local = recoupling * op_block.values(pi, po);
                                const std::size_t ket_row =
                                    ket_route.slice->offset + pi * ket_stride;
                                const std::size_t bra_row =
                                    bra_route.slice->offset + po * bra_stride;
                                if constexpr (Right)
                                    detail::contract_right_boundary(
                                        *ket_route.block, ket_row, old.values, *bra_route.block,
                                        bra_row, destination, local, scratch);
                                else
                                    detail::contract_left_boundary(
                                        *ket_route.block, ket_row, old.values, *bra_route.block,
                                        bra_row, destination, local, scratch);
                            }
                    }
                }
            }
        }
    }
    return output;
}
} // namespace

namespace detail {
double task_recoupling(const MpoTensor& mpo, const MpoEntry& edge, const SiteOperator& op,
                       ReducedCharge ket_left, ReducedCharge ket_right, ReducedCharge bra_left,
                       ReducedCharge bra_right) {
    return task_recoupling_impl(mpo, edge, op, ket_left, ket_right, bra_left, bra_right);
}

} // namespace detail

Boundary Boundary::identity(const ReducedIndex& bond, std::size_t mpo_dimension,
                            std::size_t active_state) {
    if (mpo_dimension == 0U || active_state >= mpo_dimension)
        throw std::invalid_argument("vibemaquis identity boundary state is out of range");
    Boundary result(mpo_dimension);
    for (const auto& sector : bond.sectors()) {
        auto& block = result[active_state].insert_block(
            sector.charge, sector.charge, sector.reduced_dimension, sector.reduced_dimension);
        for (std::size_t diagonal = 0; diagonal < sector.reduced_dimension; ++diagonal)
            block(diagonal, diagonal) = 1.0;
    }
    return result;
}

Boundary left_boundary_step(const MpsTensor& bra, const MpsTensor& ket, const Boundary& left,
                            const MpoTensor& mpo, const LocalAlgebra& algebra) {
    return boundary_step<false>(bra, ket, left, mpo, algebra);
}

Boundary right_boundary_step(const MpsTensor& bra, const MpsTensor& ket, const Boundary& right,
                             const MpoTensor& mpo, const LocalAlgebra& algebra) {
    return boundary_step<true>(bra, ket, right, mpo, algebra);
}

} // namespace vibemaquis

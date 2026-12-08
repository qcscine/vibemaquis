#include "dense_contraction.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"

#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace vibemaquis {
namespace {

MpoTensor su2_identity_operator() {
    MpoTensor identity;
    identity.left_spins = {{0, 0}};
    identity.right_spins = {{0, 0}};
    identity.entries = {{0U, 0U, LocalOperatorKind::identity, 1.0}};
    return identity;
}

void validate_su2_overlap_layout(std::span<const MpsTensor> bra, std::span<const MpsTensor> ket,
                                 std::span<const LocalAlgebra> algebra) {
    if (bra.size() != ket.size() || bra.size() != algebra.size() || bra.empty())
        throw std::invalid_argument("MPS overlap dimensions mismatch");
    for (std::size_t site = 0U; site < bra.size(); ++site) {
        if (!detail::same_index(bra[site].physical_index(), ket[site].physical_index()) ||
            !detail::same_index(bra[site].physical_index(), algebra[site].physical_index()))
            throw std::invalid_argument("MPS overlap physical layouts mismatch");
        if (site + 1U < bra.size() &&
            (!detail::same_index(bra[site].right_index(), bra[site + 1U].left_index()) ||
             !detail::same_index(ket[site].right_index(), ket[site + 1U].left_index())))
            throw std::invalid_argument("MPS overlap contains a broken MPS bond");
    }
    const auto scalar = [](const ReducedIndex& index) {
        const auto sectors = index.sectors();
        return sectors.size() == 1U && sectors.front().reduced_dimension == 1U;
    };
    if (!scalar(bra.front().left_index()) || !scalar(ket.front().left_index()) ||
        !scalar(bra.back().right_index()) || !scalar(ket.back().right_index()) ||
        bra.front().left_index().sectors().front().charge !=
            ket.front().left_index().sectors().front().charge ||
        bra.back().right_index().sectors().front().charge !=
            ket.back().right_index().sectors().front().charge)
        throw std::invalid_argument("MPS overlap terminal sectors mismatch");
}

} // namespace

double dense_overlap(std::span<const MpsTensor> bra, std::span<const MpsTensor> ket,
                     std::span<const LocalAlgebra> algebra) {
    validate_su2_overlap_layout(bra, ket, algebra);
    const auto identity = su2_identity_operator();
    auto boundary = Boundary::identity(ket.front().left_index(), 1U);
    for (std::size_t site = 0U; site < bra.size(); ++site)
        boundary = left_boundary_step(bra[site], ket[site], boundary, identity, algebra[site]);
    return [&] {
        if (boundary.mpo_dimension() != 1U)
            throw std::runtime_error("MPS overlap did not close its MPO bond");
        const auto ket_target = ket.back().right_index().sectors().front().charge;
        const auto bra_target = bra.back().right_index().sectors().front().charge;
        const auto* block = boundary[0].find_block(ket_target, bra_target);
        if (block == nullptr)
            return 0.0;
        if (block->rows() != 1U || block->cols() != 1U)
            throw std::runtime_error("MPS overlap did not close to a scalar");
        return (*block)(0U, 0U);
    }();
}

} // namespace vibemaquis

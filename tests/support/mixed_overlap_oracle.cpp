#include "mixed_overlap_oracle.hpp"

#include "dense_contraction.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "mpo.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace vibemaquis {
namespace {

MpoTensor identity_tensor() {
    return {{{0, 0}}, {{0, 0}}, {{0U, 0U, LocalOperatorKind::identity, 1.0}}};
}

void validate_su2_states(std::span<const MpsTensor> reference, std::span<const MpsTensor> current,
                         std::span<const LocalAlgebra> algebra) {
    if (reference.size() != current.size() || current.size() != algebra.size() || current.empty())
        throw std::invalid_argument("SU2 mixed overlap dimensions mismatch");
    for (std::size_t site = 0U; site < current.size(); ++site) {
        if (!detail::same_index(reference[site].physical_index(), current[site].physical_index()) ||
            !detail::same_index(current[site].physical_index(), algebra[site].physical_index()))
            throw std::invalid_argument("SU2 mixed overlap physical layouts mismatch");
        if (site + 1U < current.size() &&
            (!detail::same_index(reference[site].right_index(),
                                 reference[site + 1U].left_index()) ||
             !detail::same_index(current[site].right_index(), current[site + 1U].left_index())))
            throw std::invalid_argument("SU2 mixed overlap contains a broken MPS bond");
    }
    const auto scalar = [](const ReducedIndex& index) {
        const auto sectors = index.sectors();
        return sectors.size() == 1U && sectors.front().reduced_dimension == 1U;
    };
    if (!scalar(reference.front().left_index()) || !scalar(current.front().left_index()) ||
        !scalar(reference.back().right_index()) || !scalar(current.back().right_index()) ||
        reference.front().left_index().sectors().front().charge !=
            current.front().left_index().sectors().front().charge ||
        reference.back().right_index().sectors().front().charge !=
            current.back().right_index().sectors().front().charge)
        throw std::invalid_argument("SU2 mixed overlap terminal sectors mismatch");
}

TwoSiteTensor make_two_site_vector(const TwoSiteTensor& reference,
                                   const TwoSiteTensor& current_shape, const Boundary& left,
                                   const Boundary& right, const LocalAlgebra& left_algebra,
                                   const LocalAlgebra& right_algebra) {
    const auto identity = identity_tensor();
    const auto& left_op = left_algebra[LocalOperatorKind::identity];
    const auto& right_op = right_algebra[LocalOperatorKind::identity];
    const auto& edge = identity.entries.front();
    auto output = current_shape.zero_like();

    for (auto& current_block : output.data().blocks())
        for (const auto& reference_block : reference.data().blocks()) {
            for (const auto& current_left : current_shape.left_product_basis().entries()) {
                if (current_left.result != current_block.source)
                    continue;
                for (const auto& reference_left : reference.left_product_basis().entries()) {
                    if (reference_left.result != reference_block.source)
                        continue;
                    const auto* left_boundary =
                        left[0U].find_block(current_left.right, reference_left.right);
                    if (left_boundary == nullptr)
                        continue;
                    const auto* left_operator =
                        left_op.blocks.find_block(current_left.left, reference_left.left);
                    if (left_operator == nullptr)
                        continue;
                    const double left_recoupling = detail::task_recoupling(
                        identity, edge, left_op, current_left.right, current_left.result,
                        reference_left.right, reference_left.result);
                    if (left_recoupling == 0.0)
                        continue;
                    const auto* current_left_physical =
                        current_shape.physical_left_index().find(current_left.left);
                    const auto* reference_left_physical =
                        reference.physical_left_index().find(reference_left.left);
                    const auto* current_left_outside =
                        current_shape.left_index().find(current_left.right);
                    const auto* reference_left_outside =
                        reference.left_index().find(reference_left.right);
                    if (current_left_physical == nullptr || reference_left_physical == nullptr ||
                        current_left_outside == nullptr || reference_left_outside == nullptr)
                        throw std::logic_error("SU2 two-site left route disappeared");

                    for (const auto& current_right :
                         current_shape.right_product_basis().entries()) {
                        if (current_right.result != current_block.source)
                            continue;
                        for (const auto& reference_right :
                             reference.right_product_basis().entries()) {
                            if (reference_right.result != reference_block.source)
                                continue;
                            const auto* right_boundary =
                                right[0U].find_block(current_right.right, reference_right.right);
                            if (right_boundary == nullptr)
                                continue;
                            const auto* right_operator = right_op.blocks.find_block(
                                current_right.left, reference_right.left);
                            if (right_operator == nullptr)
                                continue;
                            const double right_recoupling = detail::task_recoupling(
                                identity, edge, right_op, current_right.result, current_right.right,
                                reference_right.result, reference_right.right);
                            if (right_recoupling == 0.0)
                                continue;
                            const auto* current_right_physical =
                                current_shape.physical_right_index().find(current_right.left);
                            const auto* reference_right_physical =
                                reference.physical_right_index().find(reference_right.left);
                            const auto* current_right_outside =
                                current_shape.right_index().find(current_right.right);
                            const auto* reference_right_outside =
                                reference.right_index().find(reference_right.right);
                            if (current_right_physical == nullptr ||
                                reference_right_physical == nullptr ||
                                current_right_outside == nullptr ||
                                reference_right_outside == nullptr)
                                throw std::logic_error("SU2 two-site right route disappeared");
                            if (left_boundary->rows() != current_left_outside->reduced_dimension ||
                                left_boundary->cols() !=
                                    reference_left_outside->reduced_dimension ||
                                right_boundary->rows() !=
                                    current_right_outside->reduced_dimension ||
                                right_boundary->cols() !=
                                    reference_right_outside->reduced_dimension)
                                throw std::invalid_argument(
                                    "SU2 two-site overlap boundary extents mismatch");

                            for (std::size_t cpl = 0U; cpl < left_operator->rows(); ++cpl)
                                for (std::size_t rpl = 0U; rpl < left_operator->cols(); ++rpl) {
                                    const double left_local =
                                        left_recoupling * (*left_operator)(cpl, rpl);
                                    if (left_local == 0.0)
                                        continue;
                                    for (std::size_t cpr = 0U; cpr < right_operator->rows(); ++cpr)
                                        for (std::size_t rpr = 0U; rpr < right_operator->cols();
                                             ++rpr) {
                                            const double local = left_local * right_recoupling *
                                                                 (*right_operator)(cpr, rpr);
                                            if (local == 0.0)
                                                continue;
                                            for (std::size_t cl = 0U;
                                                 cl < current_left_outside->reduced_dimension; ++cl)
                                                for (std::size_t cr = 0U;
                                                     cr < current_right_outside->reduced_dimension;
                                                     ++cr)
                                                    for (std::size_t rl = 0U;
                                                         rl <
                                                         reference_left_outside->reduced_dimension;
                                                         ++rl)
                                                        for (std::size_t rr = 0U;
                                                             rr < reference_right_outside
                                                                      ->reduced_dimension;
                                                             ++rr) {
                                                            current_block.values(
                                                                current_left.offset +
                                                                    cpl * current_left_outside
                                                                              ->reduced_dimension +
                                                                    cl,
                                                                current_right.offset +
                                                                    cpr * current_right_outside
                                                                              ->reduced_dimension +
                                                                    cr) +=
                                                                local * (*left_boundary)(cl, rl) *
                                                                reference_block.values(
                                                                    reference_left.offset +
                                                                        rpl *
                                                                            reference_left_outside
                                                                                ->reduced_dimension +
                                                                        rl,
                                                                    reference_right.offset +
                                                                        rpr *
                                                                            reference_right_outside
                                                                                ->reduced_dimension +
                                                                        rr) *
                                                                (*right_boundary)(cr, rr);
                                                        }
                                        }
                                }
                        }
                    }
                }
            }
        }
    return output;
}

} // namespace

Su2MixedOverlapEnvironments::Su2MixedOverlapEnvironments(
    std::span<const std::span<const MpsTensor>> references, std::span<const MpsTensor> current,
    std::span<const LocalAlgebra> algebra)
    : references_(references.begin(), references.end()), algebra_(algebra),
      left_(current.size() + 1U), right_(current.size() + 1U) {
    if (current.empty() || current.size() != algebra.size())
        throw std::invalid_argument("SU2 mixed overlap requires a nonempty matching lattice");
    const auto identity = identity_tensor();
    left_[0U].reserve(references_.size());
    right_[current.size()].reserve(references_.size());
    for (const auto reference : references_) {
        validate_su2_states(reference, current, algebra_);
        left_[0U].push_back(Boundary::identity(current.front().left_index(), 1U));
        right_[current.size()].push_back(Boundary::identity(current.back().right_index(), 1U));
    }
    for (std::size_t site = current.size(); site-- > 0U;) {
        std::vector<Boundary> staged;
        staged.reserve(references_.size());
        for (std::size_t reference = 0U; reference < references_.size(); ++reference)
            staged.push_back(right_boundary_step(references_[reference][site], current[site],
                                                 right_[site + 1U][reference], identity,
                                                 algebra_[site]));
        right_[site].swap(staged);
    }
}

std::vector<TwoSiteTensor>
Su2MixedOverlapEnvironments::two_site_vectors(std::size_t first_site,
                                              const TwoSiteTensor& current_shape) const {
    if (first_site + 1U >= algebra_.size())
        throw std::out_of_range("SU2 mixed overlap bond is out of range");
    if (left_[first_site].size() != references_.size() ||
        right_[first_site + 2U].size() != references_.size())
        throw std::logic_error("SU2 mixed overlap boundary generation is unavailable");
    std::vector<TwoSiteTensor> result;
    result.reserve(references_.size());
    for (std::size_t reference = 0U; reference < references_.size(); ++reference) {
        const TwoSiteTensor joined(references_[reference][first_site],
                                   references_[reference][first_site + 1U]);
        result.push_back(make_two_site_vector(joined, current_shape, left_[first_site][reference],
                                              right_[first_site + 2U][reference],
                                              algebra_[first_site], algebra_[first_site + 1U]));
    }
    return result;
}

std::vector<Boundary> Su2MixedOverlapEnvironments::stage_left(std::size_t site,
                                                              const MpsTensor& current) const {
    if (site >= algebra_.size())
        throw std::out_of_range("SU2 mixed overlap left refresh is out of range");
    if (left_[site].size() != references_.size())
        throw std::logic_error("SU2 mixed overlap left source generation is unavailable");
    const auto identity = identity_tensor();
    std::vector<Boundary> staged;
    staged.reserve(references_.size());
    for (std::size_t reference = 0U; reference < references_.size(); ++reference)
        staged.push_back(left_boundary_step(references_[reference][site], current,
                                            left_[site][reference], identity, algebra_[site]));
    return staged;
}

void Su2MixedOverlapEnvironments::commit_left(std::size_t site,
                                              std::vector<Boundary> staged) noexcept {
    assert(site < algebra_.size() && staged.size() == references_.size());
    left_[site + 1U].swap(staged);
    for (std::size_t cut = site + 2U; cut < left_.size(); ++cut)
        left_[cut].clear();
    for (std::size_t cut = 0U; cut <= site; ++cut)
        right_[cut].clear();
}

} // namespace vibemaquis

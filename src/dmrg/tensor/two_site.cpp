#include "dmrg/tensor/two_site.hpp"
#include "base/checked_arithmetic.hpp"
#include "base/text.hpp"

#include "dmrg/runtime/timeline.hpp"
#include "dmrg/support/weights.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/split_factorization.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/dense_matrix.hpp"
#include "linalg/host.hpp"
#include "linalg/orientation.hpp"
#include "linalg/view.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

struct BlockSvd {
    ReducedCharge charge;
    DenseSvd factorization;
};

struct SingularCandidate {
    std::size_t ordinal = 0U;
    ReducedCharge charge;
    double value = 0.0;
    bool eligible = true;
};

struct CandidateSelection {
    std::vector<SingularCandidate> candidates;
    std::size_t nselected = 0U;
    bool maximum_limited = false;
    double weight_scale = 0.0;
    double scaled_total_weight = 0.0;
};

// Dynamic block state selection: the fewest multiplets whose discarded fraction of the weight
// is at most the cutoff, raised to the floor (zero-weight multiplets in their deterministic
// order fill it) and lowered to the maximum, within the multiplets the split has.
CandidateSelection select_singular_candidates(std::span<const BlockSvd> decompositions,
                                              const TruncationLimits& limits,
                                              const char* invalid_message,
                                              const char* empty_message, bool density) {
    CandidateSelection result;
    for (const auto& decomposition : decompositions) {
        const auto* capacity = limits.sector_capacities == nullptr
                                   ? nullptr
                                   : limits.sector_capacities->find(decomposition.charge);
        for (std::size_t ordinal = 0U; ordinal < decomposition.factorization.singular.size();
             ++ordinal) {
            const double value = decomposition.factorization.singular[ordinal];
            if (!std::isfinite(value) || value < 0.0)
                throw std::runtime_error(
                    std::string(invalid_message) + ": value " + vm::base::text(value) +
                    " at ordinal " + vm::base::text(ordinal) + " of charge (N " +
                    vm::base::text(decomposition.charge.particle_number) + ", twice spin " +
                    vm::base::text(decomposition.charge.spin_twice) + ", irrep " +
                    vm::base::text(decomposition.charge.point_group.irrep) + ")");
            const bool eligible = limits.sector_capacities == nullptr ||
                                  (capacity != nullptr && ordinal < capacity->reduced_dimension);
            result.weight_scale = std::max(result.weight_scale, value);
            result.candidates.push_back({ordinal, decomposition.charge, value, eligible});
        }
    }
    std::sort(result.candidates.begin(), result.candidates.end(),
              [](const SingularCandidate& lhs, const SingularCandidate& rhs) {
                  if (lhs.eligible != rhs.eligible)
                      return lhs.eligible;
                  if (lhs.value != rhs.value)
                      return lhs.value > rhs.value;
                  if (lhs.charge != rhs.charge)
                      return lhs.charge < rhs.charge;
                  return lhs.ordinal < rhs.ordinal;
              });
    const auto eligible_end = std::find_if(result.candidates.begin(), result.candidates.end(),
                                           [](const auto& item) { return !item.eligible; });
    const auto positive_end = std::find_if(result.candidates.begin(), eligible_end,
                                           [](const auto& item) { return item.value == 0.0; });
    std::size_t required = static_cast<std::size_t>(positive_end - result.candidates.begin());
    if (result.weight_scale != 0.0)
        for (const auto& item : result.candidates) {
            const double scaled = item.value / result.weight_scale;
            result.scaled_total_weight = std::fma(scaled, scaled, result.scaled_total_weight);
        }
    const double eligible_scale = required == 0U ? 0.0 : result.candidates.front().value;
    double scaled_eligible_weight = 0.0;
    for (std::size_t index = 0U; index < required; ++index) {
        const double scaled = result.candidates[index].value / eligible_scale;
        scaled_eligible_weight = std::fma(scaled, scaled, scaled_eligible_weight);
    }
    double scaled_discarded_weight = 0.0;
    const double target = limits.discarded_weight_cutoff * scaled_eligible_weight;
    while (limits.discarded_weight_cutoff > 0.0 && required > 1U) {
        const double scaled = result.candidates[required - 1U].value / eligible_scale;
        const double next = std::fma(scaled, scaled, scaled_discarded_weight);
        if (next > target)
            break;
        scaled_discarded_weight = next;
        --required;
    }
    result.maximum_limited = required > limits.maximum;
    result.nselected = std::min({std::max(required, limits.minimum),
                                 static_cast<std::size_t>(eligible_end - result.candidates.begin()),
                                 limits.maximum});
    if (result.nselected == 0U || (!density && required == 0U))
        throw std::runtime_error(
            std::string(empty_message) + ": " + vm::base::text(result.candidates.size()) +
            " candidate multiplets, " + vm::base::text(required) +
            " required by the cutoff, limits minimum " + vm::base::text(limits.minimum) +
            " maximum " + vm::base::text(limits.maximum) + " cutoff " +
            vm::base::text(limits.discarded_weight_cutoff));
    return result;
}

// The selected singular vectors per centre-bond charge, in ascending ordinal.
std::map<ReducedCharge, std::vector<std::size_t>>
retained_by_charge(const CandidateSelection& selection) {
    std::map<ReducedCharge, std::vector<std::size_t>> retained;
    for (std::size_t index = 0U; index < selection.nselected; ++index) {
        const auto& candidate = selection.candidates[index];
        retained[candidate.charge].push_back(candidate.ordinal);
    }
    for (auto& [charge, ordinals] : retained)
        std::sort(ordinals.begin(), ordinals.end());
    return retained;
}

TruncationResults truncation_results(const CandidateSelection& selection) {
    TruncationResults result;
    result.bond_dimension = selection.nselected;
    result.maximum_limited = selection.maximum_limited;
    result.smallest_retained = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0U; index < selection.nselected; ++index) {
        const auto& candidate = selection.candidates[index];
        result.retained_multiplets.push_back(
            {candidate.charge, candidate.ordinal, candidate.value});
        result.smallest_retained = std::min(result.smallest_retained, candidate.value);
    }
    double scaled_discarded_weight = 0.0;
    for (std::size_t index = selection.nselected; index < selection.candidates.size(); ++index) {
        const double value = selection.candidates[index].value;
        result.discarded_weight = std::fma(value, value, result.discarded_weight);
        if (!selection.candidates[index].eligible)
            result.capacity_discarded_weight =
                std::fma(value, value, result.capacity_discarded_weight);
        if (selection.weight_scale != 0.0) {
            const double scaled = value / selection.weight_scale;
            scaled_discarded_weight = std::fma(scaled, scaled, scaled_discarded_weight);
        }
    }
    result.discarded_fraction = selection.scaled_total_weight == 0.0
                                    ? 0.0
                                    : scaled_discarded_weight / selection.scaled_total_weight;
    return result;
}

void canonicalize_density_vectors(DenseSvd& factorization, SplitDirection direction,
                                  std::size_t block) {
    constexpr double factor = 64.0 * std::numeric_limits<double>::epsilon();
    const auto rank = factorization.singular.size();
    const auto extent = direction == SplitDirection::left_to_right ? factorization.u.rows()
                                                                   : factorization.vt.cols();
    std::size_t begin = 0U;
    while (begin < rank) {
        if (factorization.singular[begin] == 0.0)
            break;
        std::size_t end = begin + 1U;
        double scale = factorization.singular[begin];
        while (end < rank) {
            if (factorization.singular[end] == 0.0)
                break;
            scale = std::max(scale, factorization.singular[end]);
            if (factorization.singular[begin] - factorization.singular[end] > factor * scale)
                break;
            ++end;
        }
        const auto cluster = end - begin;
        if (cluster == 1U) {
            const auto values =
                direction == SplitDirection::left_to_right
                    ? vm::linalg::VectorView<double>{factorization.u.data() +
                                                         begin * factorization.u.ld(),
                                                     extent}
                    : vm::linalg::VectorView<double>{factorization.vt.data() + begin, extent,
                                                     factorization.vt.ld()};
            (void)vm::linalg::orient_positive(values);
        } else {
            const auto vectors =
                direction == SplitDirection::left_to_right
                    ? vm::linalg::submatrix(vm::linalg::view(factorization.u), 0U, begin, extent,
                                            cluster)
                    : vm::linalg::transpose(vm::linalg::submatrix(
                          vm::linalg::view(factorization.vt), begin, 0U, cluster, extent));
            const auto canonical =
                canonical_eigenspace(vectors, "White / state-averaged density block", begin, block);
            for (std::size_t k = 0U; k < cluster; ++k)
                for (std::size_t coordinate = 0U; coordinate < extent; ++coordinate) {
                    const double value = canonical(coordinate, k);
                    if (direction == SplitDirection::left_to_right)
                        factorization.u(coordinate, begin + k) = value;
                    else
                        factorization.vt(begin + k, coordinate) = value;
                }
        }
        begin = end;
    }
}

} // namespace

double detail::state_avg_singular_value(double singular, double tolerance,
                                        bool preserve_positive_roundoff) {
    if (singular <= 0.0 || (!preserve_positive_roundoff && singular <= tolerance))
        return 0.0;
    return singular;
}

double detail::checked_projection_loss(double norm_squared, double retained_squared,
                                       std::size_t projection_dimension) {
    const double roundoff = 64.0 * std::numeric_limits<double>::epsilon() *
                            static_cast<double>(projection_dimension) * std::max(1.0, norm_squared);
    double discarded = norm_squared - retained_squared;
    if (discarded < 0.0 && discarded >= -roundoff)
        discarded = 0.0;
    if (!std::isfinite(discarded) || discarded < 0.0)
        throw std::runtime_error("state-averaged split projection loss is invalid: norm squared " +
                                 vm::base::text(norm_squared) + ", retained squared " +
                                 vm::base::text(retained_squared) + ", discarded " +
                                 vm::base::text(discarded) + ", projection dimension " +
                                 vm::base::text(projection_dimension));
    return discarded;
}

TwoSiteTensor::TwoSiteTensor(ReducedIndex physical_left, ReducedIndex physical_right,
                             ReducedIndex left, ReducedIndex right)
    : physical_left_(std::move(physical_left)), physical_right_(std::move(physical_right)),
      left_(std::move(left)), right_(std::move(right)), left_product_(physical_left_, left_),
      right_product_(physical_right_, right_, ProductFusion::adjoint_left) {
    for (const auto& sector : left_product_.index().sectors()) {
        const std::size_t columns = right_product_.size(sector.charge);
        if (columns != 0U)
            data_.insert_block(sector.charge, sector.charge, sector.reduced_dimension, columns);
    }
    if (data_.size() == 0U)
        throw std::invalid_argument("vibemaquis two-site tensor has no legal paths: left " +
                                    vm::base::text(left_.size()) + " sectors, right " +
                                    vm::base::text(right_.size()) + " sectors, physical left " +
                                    vm::base::text(physical_left_.size()) + ", physical right " +
                                    vm::base::text(physical_right_.size()));
}

TwoSiteTensor::TwoSiteTensor(const MpsTensor& left, const MpsTensor& right)
    : TwoSiteTensor(left.physical_index(), right.physical_index(), left.left_index(),
                    right.right_index()) {
    if (!detail::same_index(left.right_index(), right.left_index()))
        throw std::invalid_argument(
            "vibemaquis TwoSiteTensor middle bonds differ (constructor): left right bond has " +
            vm::base::text(left.right_index().size()) + " sectors, right left bond has " +
            vm::base::text(right.left_index().size()));

    for (const auto& left_path : left_product_.entries()) {
        const auto* physical_left = physical_left_.find(left_path.left);
        const auto* left_sector = left_.find(left_path.right);
        const auto* middle = left.right_index().find(left_path.result);
        const auto* left_block = left.data_.find_block(left_path.result, left_path.result);
        auto* output_block = data_.find_block(left_path.result, left_path.result);
        if (physical_left == nullptr || left_sector == nullptr || middle == nullptr ||
            left_block == nullptr || output_block == nullptr)
            continue;
        const auto left_slice =
            vm::linalg::submatrix(vm::linalg::view(*left_block), left_path.offset, 0U,
                                  left_path.extent, middle->reduced_dimension);
        for (const auto& right_path : right_product_.entries()) {
            if (right_path.result != left_path.result)
                continue;
            const auto* physical_right = physical_right_.find(right_path.left);
            const auto* right_sector = right_.find(right_path.right);
            const auto* right_slice =
                right.left_product_.find(right_path.left, right_path.result, right_path.right);
            const auto* right_block = right.data_.find_block(right_path.right, right_path.right);
            if (physical_right == nullptr || right_sector == nullptr || right_slice == nullptr ||
                right_block == nullptr)
                continue;
            for (std::size_t p2 = 0U; p2 < physical_right->reduced_dimension; ++p2) {
                const auto right_values = vm::linalg::submatrix(
                    vm::linalg::view(*right_block),
                    right_slice->offset + p2 * middle->reduced_dimension, 0U,
                    middle->reduced_dimension, right_sector->reduced_dimension);
                const auto output_slice =
                    vm::linalg::submatrix(vm::linalg::view(*output_block), left_path.offset,
                                          right_path.offset + p2 * right_sector->reduced_dimension,
                                          left_path.extent, right_sector->reduced_dimension);
                vm::linalg::gemm(1.0, left_slice, right_values, 0.0, output_slice);
            }
        }
    }
}

TwoSiteTensor TwoSiteTensor::shape_for(const MpsTensor& left, const MpsTensor& right) {
    if (!detail::same_index(left.right_index(), right.left_index()))
        throw std::invalid_argument(
            "vibemaquis TwoSiteTensor middle bonds differ (shape_for): left right bond has " +
            vm::base::text(left.right_index().size()) + " sectors, right left bond has " +
            vm::base::text(right.left_index().size()));
    return TwoSiteTensor(left.physical_index(), right.physical_index(), left.left_index(),
                         right.right_index());
}

TwoSiteTensor TwoSiteTensor::clone() const {
    TwoSiteTensor output(physical_left_, physical_right_, left_, right_);
    output.data_ = data_.clone();
    return output;
}

TwoSiteTensor TwoSiteTensor::zero_like() const {
    auto output = clone();
    for (auto& block : output.data_.blocks())
        block.values.fill(0.0);
    return output;
}

namespace {
// Whether truncation limits are well formed: 1 <= minimum <= maximum, cutoff in [0, 1].
bool valid_limits(const TruncationLimits& limits) noexcept {
    return limits.minimum >= 1U && limits.minimum <= limits.maximum &&
           std::isfinite(limits.discarded_weight_cutoff) && limits.discarded_weight_cutoff >= 0.0 &&
           limits.discarded_weight_cutoff <= 1.0;
}
} // namespace

TwoSiteSplitResult TwoSiteTensor::split_l2r(const TruncationLimits& limits,
                                            const SplitExecution& execution) const {
    return split(SplitDirection::left_to_right, limits, execution);
}

TwoSiteSplitResult TwoSiteTensor::split_r2l(const TruncationLimits& limits,
                                            const SplitExecution& execution) const {
    return split(SplitDirection::right_to_left, limits, execution);
}

TwoSiteSplitResult TwoSiteTensor::split_pair(const Su2PairCoupledBasis& basis,
                                             std::span<const double> values,
                                             SplitDirection direction,
                                             const TruncationLimits& limits,
                                             const SplitExecution& execution) const {
    if (values.size() != basis.scalar_size() || !basis.matches_shape(*this))
        throw std::invalid_argument(
            "vibemaquis pair split shape differs: " + vm::base::text(values.size()) +
            " values, basis size " + vm::base::text(basis.scalar_size()) +
            (basis.matches_shape(*this) ? "" : ", basis layout differs"));
    return split(direction, limits, execution, &basis, values);
}

TwoSiteSplitResult TwoSiteTensor::split(SplitDirection direction, const TruncationLimits& limits,
                                        const SplitExecution& execution,
                                        const Su2PairCoupledBasis* pair_basis,
                                        std::span<const double> pair_values) const {
    if (!valid_limits(limits))
        throw std::invalid_argument("vibemaquis two-site truncation options are invalid: minimum " +
                                    vm::base::text(limits.minimum) + ", maximum " +
                                    vm::base::text(limits.maximum) + ", cutoff " +
                                    vm::base::text(limits.discarded_weight_cutoff) +
                                    " (need 1 <= minimum <= maximum, cutoff in [0, 1])");
    const auto blocks = data_.blocks();
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point started) {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    SplitTiming timing;

    std::vector<DenseSvd> factors(blocks.size());
    // A pair-basis vector fills each block's sequential matrix.
    const auto input = [&](std::size_t block, const auto& use) {
        if (pair_basis == nullptr) {
            use(blocks[block].values);
            return;
        }
        DenseMatrix<double> sequential(blocks[block].values.rows(), blocks[block].values.cols());
        pair_basis->fill_sequential_block(pair_values, block, sequential);
        use(sequential);
    };
    using dmrg_detail::Segment;
    std::optional<dmrg_detail::Timeline::Scope> segment(std::in_place, Segment::svd);
    const auto shapes = split_shapes(1U, direction == SplitDirection::left_to_right);
    const auto shared = detail::factorize_split(
        factors, execution, [&](std::size_t block) { return shapes[block]; }, input,
        [](std::size_t, const DenseMatrix<double>& values,
           const DenseFactorizationProvider* provider) {
            return provider != nullptr ? provider->svd(values) : dense_svd(values);
        },
        true, &timing);
    timing.device_svd_seconds = shared.device_seconds;
    timing.host_svd_seconds = shared.host_seconds;
    std::vector<BlockSvd> decompositions(blocks.size());
    for (std::size_t block = 0U; block < blocks.size(); ++block)
        decompositions[block] = {blocks[block].source, std::move(factors[block])};
    auto stage_started = Clock::now();
    segment.emplace(Segment::truncate);

    const auto selection = select_singular_candidates(
        decompositions, limits, "vibemaquis two-site SVD returned an invalid value",
        "vibemaquis two-site truncation removed every multiplet", false);
    auto retained_ordinals = retained_by_charge(selection);
    ReducedIndex bond;
    for (const auto& [charge, ordinals] : retained_ordinals)
        bond.insert(charge, ordinals.size());
    timing.selection_seconds = since(stage_started);
    stage_started = Clock::now();
    segment.emplace(Segment::assemble);

    MpsTensor left_tensor = MpsTensor::from_exact_bonds(physical_left_, left_, bond);
    MpsTensor right_tensor = MpsTensor::from_exact_bonds(physical_right_, bond, right_);
    for (const auto& decomposition : decompositions) {
        const auto found = retained_ordinals.find(decomposition.charge);
        if (found == retained_ordinals.end())
            continue;
        const auto& ordinals = found->second;
        const auto& factors = decomposition.factorization;
        // One element lookup per path fixes the block and its first row; the path's values
        // then follow in column-major order (rows: physical, then outer bond).
        for (const auto& path : left_product_.entries()) {
            if (path.result != decomposition.charge)
                continue;
            const auto* physical = physical_left_.find(path.left);
            const auto* outside = left_.find(path.right);
            double* first =
                &left_tensor.element(path.left, path.right, decomposition.charge, 0U, 0U, 0U);
            const auto rows =
                left_tensor.data().find_block(decomposition.charge, decomposition.charge)->rows();
            const auto extent = physical->reduced_dimension * outside->reduced_dimension;
            for (std::size_t kept = 0; kept < ordinals.size(); ++kept) {
                const std::size_t ordinal = ordinals[kept];
                const double scale =
                    direction == SplitDirection::right_to_left ? factors.singular[ordinal] : 1.0;
                for (std::size_t row = 0; row < extent; ++row)
                    first[row + kept * rows] = factors.u(path.offset + row, ordinal) * scale;
            }
        }
        for (const auto& path : right_product_.entries()) {
            if (path.result != decomposition.charge)
                continue;
            const auto* physical = physical_right_.find(path.left);
            const auto* outside = right_.find(path.right);
            double* first =
                &right_tensor.element(path.left, decomposition.charge, path.right, 0U, 0U, 0U);
            const auto rows = right_tensor.data().find_block(path.right, path.right)->rows();
            for (std::size_t kept = 0; kept < ordinals.size(); ++kept) {
                const std::size_t ordinal = ordinals[kept];
                const double scale =
                    direction == SplitDirection::left_to_right ? factors.singular[ordinal] : 1.0;
                for (std::size_t r = 0; r < outside->reduced_dimension; ++r)
                    for (std::size_t p = 0; p < physical->reduced_dimension; ++p)
                        first[p * ordinals.size() + kept + r * rows] =
                            factors.vt(ordinal, path.offset + p * outside->reduced_dimension + r) *
                            scale;
            }
        }
    }
    if (direction == SplitDirection::left_to_right)
        left_tensor.set_canonical_form(CanonicalForm::left);
    else
        right_tensor.set_canonical_form(CanonicalForm::right);

    timing.assembly_seconds = since(stage_started);
    return {std::move(left_tensor), std::move(right_tensor), truncation_results(selection),
            direction, timing};
}

std::vector<std::pair<std::size_t, std::size_t>> TwoSiteTensor::split_shapes(std::size_t roots,
                                                                             bool rightward) const {
    if (roots == 0U)
        throw std::invalid_argument("split job shapes require roots: roots 0");
    std::vector<std::pair<std::size_t, std::size_t>> shapes;
    for (const auto& block : data_.blocks()) {
        const auto rows = block.values.rows(), cols = block.values.cols();
        shapes.emplace_back(
            rightward ? rows : vm::base::checked_multiply(roots, rows, "split rows overflow"),
            rightward ? vm::base::checked_multiply(roots, cols, "split columns overflow") : cols);
    }
    return shapes;
}

StateAvgSplitResult
TwoSiteTensor::split_state_avg(std::span<const TwoSiteTensor> roots,
                               std::span<const double> weights, SplitDirection direction,
                               const TruncationLimits& limits, double gram_tolerance,
                               const SplitExecution& execution, const ReducedBlockMatrix* density) {
    if (roots.empty() || roots.size() != weights.size() || !valid_limits(limits) ||
        !std::isfinite(gram_tolerance) || gram_tolerance <= 0.0)
        throw std::invalid_argument(
            "state-averaged split controls are invalid: " + vm::base::text(roots.size()) +
            " roots, " + vm::base::text(weights.size()) + " weights, limits minimum " +
            vm::base::text(limits.minimum) + " maximum " + vm::base::text(limits.maximum) +
            " cutoff " + vm::base::text(limits.discarded_weight_cutoff) + ", gram tolerance " +
            vm::base::text(gram_tolerance));
    if (density != nullptr && limits.sector_capacities == nullptr)
        throw std::logic_error("density split requires exact full-chain sector capacities");
    std::vector<double> normalized_weights;
    try {
        normalized_weights = dmrg_detail::normalize_weights(weights, roots.size(),
                                                            dmrg_detail::WeightSupport::positive);
    } catch (const dmrg_detail::WeightError& error) {
        using dmrg_detail::WeightFailure;
        const auto weights_text = [&] {
            std::string text = vm::base::text(weights.size()) + " weights for " +
                               vm::base::text(roots.size()) + " roots [";
            for (std::size_t i = 0U; i < weights.size(); ++i)
                text += (i == 0U ? "" : ", ") + vm::base::text(weights[i]);
            return text + "]";
        };
        switch (error.failure()) {
        case WeightFailure::count:
        case WeightFailure::value:
        case WeightFailure::support:
            throw std::invalid_argument(
                "state-averaged split weights must be finite and positive: " + weights_text());
        case WeightFailure::underflow:
            throw std::invalid_argument(
                "state-averaged split normalized weight underflowed to zero: " + weights_text());
        case WeightFailure::normalization:
            break;
        }
        throw std::invalid_argument("state-averaged split weight normalization overflowed: " +
                                    weights_text());
    }
    const double small_weight_guard =
        64.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(roots.size());
    const bool preserve_positive_roundoff =
        density != nullptr &&
        std::any_of(normalized_weights.begin(), normalized_weights.end(),
                    [&](double weight) { return weight <= small_weight_guard; });
    const auto& layout = roots.front();
    for (const auto& root : roots) {
        if (!detail::same_index(root.physical_left_, layout.physical_left_) ||
            !detail::same_index(root.physical_right_, layout.physical_right_) ||
            !detail::same_index(root.left_, layout.left_) ||
            !detail::same_index(root.right_, layout.right_) ||
            root.data_.size() != layout.data_.size())
            throw std::invalid_argument(
                "state-averaged split root layouts differ: " + vm::base::text(roots.size()) +
                " roots, root has " + vm::base::text(root.data_.size()) +
                " blocks, first root has " + vm::base::text(layout.data_.size()));
    }
    const auto original_blocks = layout.data_.size();
    for (std::size_t block_index = 0U; block_index < original_blocks; ++block_index) {
        const auto& first = layout.data_.blocks()[block_index];
        for (const auto& root : roots) {
            const auto& source = root.data_.blocks()[block_index];
            if (source.source != first.source || source.target != first.target ||
                source.values.rows() != first.values.rows() ||
                source.values.cols() != first.values.cols())
                throw std::invalid_argument(
                    "state-averaged split root block layouts differ: block " +
                    vm::base::text(block_index) + " is " + vm::base::text(source.values.rows()) +
                    "x" + vm::base::text(source.values.cols()) + ", first root has " +
                    vm::base::text(first.values.rows()) + "x" +
                    vm::base::text(first.values.cols()));
            for (std::size_t index = 0U; index < source.values.size(); ++index)
                if (!std::isfinite(source.values.data()[index]))
                    throw std::runtime_error("state-averaged split center is nonfinite: block " +
                                             vm::base::text(block_index) + ", value " +
                                             vm::base::text(index) + " is " +
                                             vm::base::text(source.values.data()[index]));
        }
    }

    // The weighted roots side by side, sqrt(w_1) Psi_1 | ... | sqrt(w_k) Psi_k (stacked for a
    // right-to-left split): their left (right) singular vectors are the eigenvectors of the
    // averaged density sum_i w_i Psi_i Psi_i^T (sum_i w_i Psi_i^T Psi_i), and their squared
    // singular values its eigenvalues. Blocks the devices accept factorize there, the others
    // across the host lanes.
    using Clock = std::chrono::steady_clock;
    const bool rightward = direction == SplitDirection::left_to_right;
    const auto nroots = roots.size();
    const auto nblocks = density != nullptr ? density->size() : original_blocks;
    auto shapes = layout.split_shapes(nroots, rightward);
    std::vector<DenseMatrix<double>> absent(nblocks);
    if (density != nullptr) {
        shapes.clear();
        for (const auto& b : density->blocks()) {
            const auto n = rightward ? layout.left_product_.size(b.source)
                                     : layout.right_product_.size(b.source);
            if (b.source != b.target || b.values.rows() != n || b.values.cols() != n || n == 0U)
                throw std::invalid_argument(
                    "split density has an invalid grown sector: density block is " +
                    vm::base::text(b.values.rows()) + "x" + vm::base::text(b.values.cols()) +
                    ", grown sector size " + vm::base::text(n));
            shapes.emplace_back(n, n);
        }
    }
    const auto charge = [&](std::size_t b) {
        return density != nullptr ? density->blocks()[b].source : layout.data_.blocks()[b].source;
    };
    const auto source_block = [&](std::size_t root, std::size_t b) -> const DenseMatrix<double>& {
        if (const auto* c = roots[root].data_.find_block(charge(b), charge(b)))
            return *c;
        absent[b] = DenseMatrix<double>(layout.left_product_.size(charge(b)),
                                        layout.right_product_.size(charge(b)));
        return absent[b];
    };
    const auto stacked_shape = [&](std::size_t block_index) { return shapes[block_index]; };
    std::vector<DenseSvd> factors(nblocks);
    const auto input = [&](std::size_t block_index, const auto& use) {
        if (density != nullptr) {
            use(density->blocks()[block_index].values);
            return;
        }
        const auto [rows, cols] = stacked_shape(block_index);
        DenseMatrix<double> stacked(rows, cols);
        for (std::size_t root = 0U; root < nroots; ++root) {
            const auto& source = source_block(root, block_index);
            const double scale = std::sqrt(normalized_weights[root]);
            for (std::size_t column = 0U; column < source.cols(); ++column)
                for (std::size_t row = 0U; row < source.rows(); ++row) {
                    const double value = scale * source(row, column);
                    if (rightward)
                        stacked(row, root * source.cols() + column) = value;
                    else
                        stacked(root * source.rows() + row, column) = value;
                }
        }
        use(stacked);
    };
    SplitTiming split_timing;
    const auto shared = detail::factorize_split(
        factors, execution, stacked_shape, input,
        [&](std::size_t block, const DenseMatrix<double>& stacked,
            const DenseFactorizationProvider* provider) {
            if (density != nullptr) {
                if (limits.sector_capacities->find(charge(block)) == nullptr) {
                    double weight = 0.0;
                    for (std::size_t i = 0U; i < stacked.size(); ++i)
                        if (!std::isfinite(stacked.data()[i]))
                            throw std::runtime_error("excluded density sector is nonfinite");
                    for (std::size_t i = 0U; i < stacked.rows(); ++i)
                        weight += stacked(i, i);
                    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
                                             std::max(1.0, std::abs(weight));
                    if (!std::isfinite(weight) || weight < -tolerance)
                        throw std::runtime_error("excluded density sector has invalid trace");
                    return DenseSvd{{}, {std::sqrt(std::max(0.0, weight))}, {}};
                }
                DenseMatrix<double> matrix(stacked.rows(), stacked.cols());
                std::copy_n(stacked.data(), stacked.size(), matrix.data());
                auto eigen = provider != nullptr ? provider->eigen(std::move(matrix))
                                                 : dense_eigen(std::move(matrix));
                const auto n = eigen.values.size();
                DenseSvd f{DenseMatrix<double>(n, n), std::vector<double>(n), {}};
                const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
                                         std::max(1.0, std::abs(eigen.values.back()));
                for (std::size_t j = 0; j < n; ++j) {
                    const double value = eigen.values[n - 1U - j];
                    if (!std::isfinite(value) || value < -tolerance)
                        throw std::runtime_error(
                            "density eigensolve returned an invalid eigenvalue: value " +
                            vm::base::text(value) + " at index " + vm::base::text(j) + " of " +
                            vm::base::text(n) + ", tolerance " + vm::base::text(tolerance));
                    f.singular[j] = std::sqrt(std::max(0.0, value));
                    std::copy_n(eigen.vectors.data() + (n - 1U - j) * n, n, f.u.data() + j * n);
                }
                if (!rightward) {
                    f.vt = dense_transpose_copy(f.u);
                    f.u = {};
                }
                return f;
            }
            auto factorization = provider != nullptr ? provider->svd(stacked) : dense_svd(stacked);
            // Only the shared side is kept.
            (rightward ? factorization.vt : factorization.u) = DenseMatrix<double>{};
            return factorization;
        },
        density == nullptr, &split_timing);

    StateAvgSplitResult result;
    result.timing = split_timing;
    result.timing.device_svd_seconds = shared.device_seconds;
    result.timing.host_svd_seconds = shared.host_seconds;
    auto stage_started = Clock::now();
    std::vector<BlockSvd> decompositions;
    decompositions.reserve(nblocks);
    double global_singular_scale = 0.0;
    for (const auto& factorization : factors)
        for (const double value : factorization.singular)
            global_singular_scale = std::max(global_singular_scale, value);
    for (std::size_t block_index = 0U; block_index < nblocks; ++block_index) {
        auto& factorization = factors[block_index];
        double singular_scale = 0.0;
        for (const double value : factorization.singular) {
            if (!std::isfinite(value) || value < 0.0)
                throw std::runtime_error(
                    "state-averaged split SVD returned an invalid value: block " +
                    vm::base::text(block_index) + ", value " + vm::base::text(value));
            singular_scale = std::max(singular_scale, value);
        }
        // Direct SVD resolves singular values; explicit densities resolve their squares.
        const auto [rows, cols] = stacked_shape(block_index);
        const double roundoff =
            density != nullptr ? std::sqrt(64.0 * std::numeric_limits<double>::epsilon()) *
                                     std::max(1.0, singular_scale)
                               : static_cast<double>(std::max(rows, cols)) *
                                     std::numeric_limits<double>::epsilon() * global_singular_scale;
        for (double& value : factorization.singular)
            value = detail::state_avg_singular_value(value, roundoff, preserve_positive_roundoff);
        if (density == nullptr || limits.sector_capacities->find(charge(block_index)) != nullptr)
            canonicalize_density_vectors(factorization, direction, block_index);
        decompositions.push_back({charge(block_index), std::move(factorization)});
    }

    const auto selection = select_singular_candidates(
        decompositions, limits, "state-averaged split SVD returned an invalid value",
        "state-averaged split removed every multiplet", density != nullptr);
    auto retained_ordinals = retained_by_charge(selection);
    ReducedIndex bond;
    for (const auto& [charge, ordinals] : retained_ordinals) {
        for (std::size_t kept = 0U; kept < ordinals.size(); ++kept)
            if (ordinals[kept] != kept)
                throw std::logic_error(
                    "state-averaged retained ordinals are not a prefix: charge (N " +
                    vm::base::text(charge.particle_number) + ", twice spin " +
                    vm::base::text(charge.spin_twice) + ", irrep " +
                    vm::base::text(charge.point_group.irrep) + "), position " +
                    vm::base::text(kept) + " holds ordinal " + vm::base::text(ordinals[kept]));
        bond.insert(charge, ordinals.size());
    }

    result.timing.selection_seconds =
        std::chrono::duration<double>(Clock::now() - stage_started).count();
    stage_started = Clock::now();
    result.left.reserve(roots.size());
    result.right.reserve(roots.size());
    result.discarded_weights.assign(roots.size(), 0.0);
    result.discarded_fractions.assign(roots.size(), 0.0);
    for (std::size_t root = 0U; root < roots.size(); ++root) {
        auto left_tensor = MpsTensor::from_exact_bonds(layout.physical_left_, layout.left_, bond);
        auto right_tensor =
            MpsTensor::from_exact_bonds(layout.physical_right_, bond, layout.right_);
        double norm_squared = 0.0;
        double retained_squared = 0.0;
        std::size_t projection_dimension = 1U;
        for (std::size_t block_index = 0U; block_index < decompositions.size(); ++block_index) {
            const auto& decomposition = decompositions[block_index];
            const auto found = retained_ordinals.find(decomposition.charge);
            const auto& source = source_block(root, block_index);
            for (std::size_t column = 0U; column < source.cols(); ++column)
                for (std::size_t row = 0U; row < source.rows(); ++row)
                    norm_squared = std::fma(source(row, column), source(row, column), norm_squared);
            if (found == retained_ordinals.end())
                continue;
            const auto& ordinals = found->second;
            projection_dimension = std::max(
                projection_dimension,
                direction == SplitDirection::left_to_right ? source.rows() : source.cols());
            DenseMatrix<double> projected(
                direction == SplitDirection::left_to_right ? ordinals.size() : source.rows(),
                direction == SplitDirection::left_to_right ? source.cols() : ordinals.size());
            const auto retained_view =
                direction == SplitDirection::left_to_right
                    ? vm::linalg::submatrix(vm::linalg::view(decomposition.factorization.u), 0U, 0U,
                                            decomposition.factorization.u.rows(), ordinals.size())
                    : vm::linalg::submatrix(vm::linalg::view(decomposition.factorization.vt), 0U,
                                            0U, ordinals.size(),
                                            decomposition.factorization.vt.cols());
            direction == SplitDirection::left_to_right
                ? vm::linalg::gemm(1.0, vm::linalg::transpose(retained_view),
                                   vm::linalg::view(source), 0.0, vm::linalg::view(projected))
                : vm::linalg::gemm(1.0, vm::linalg::view(source),
                                   vm::linalg::transpose(retained_view), 0.0,
                                   vm::linalg::view(projected));
            for (std::size_t column = 0U; column < projected.cols(); ++column)
                for (std::size_t row = 0U; row < projected.rows(); ++row)
                    retained_squared =
                        std::fma(projected(row, column), projected(row, column), retained_squared);

            for (const auto& path : layout.left_product_.entries()) {
                if (path.result != decomposition.charge)
                    continue;
                const auto* physical = layout.physical_left_.find(path.left);
                const auto* outside = layout.left_.find(path.right);
                for (std::size_t p = 0U; p < physical->reduced_dimension; ++p)
                    for (std::size_t l = 0U; l < outside->reduced_dimension; ++l)
                        for (std::size_t kept = 0U; kept < ordinals.size(); ++kept) {
                            const auto row = path.offset + p * outside->reduced_dimension + l;
                            const double value = direction == SplitDirection::left_to_right
                                                     ? decomposition.factorization.u(row, kept)
                                                     : projected(row, kept);
                            if (value != 0.0)
                                left_tensor.element(path.left, path.right, decomposition.charge, p,
                                                    l, kept) = value;
                        }
            }
            for (const auto& path : layout.right_product_.entries()) {
                if (path.result != decomposition.charge)
                    continue;
                const auto* physical = layout.physical_right_.find(path.left);
                const auto* outside = layout.right_.find(path.right);
                for (std::size_t p = 0U; p < physical->reduced_dimension; ++p)
                    for (std::size_t r = 0U; r < outside->reduced_dimension; ++r)
                        for (std::size_t kept = 0U; kept < ordinals.size(); ++kept) {
                            const auto column = path.offset + p * outside->reduced_dimension + r;
                            const double value = direction == SplitDirection::left_to_right
                                                     ? projected(kept, column)
                                                     : decomposition.factorization.vt(kept, column);
                            if (value != 0.0)
                                right_tensor.element(path.left, decomposition.charge, path.right, p,
                                                     kept, r) = value;
                        }
            }
        }
        const double discarded =
            detail::checked_projection_loss(norm_squared, retained_squared, projection_dimension);
        result.discarded_weights[root] = discarded;
        result.discarded_fractions[root] = norm_squared == 0.0 ? 0.0 : discarded / norm_squared;
        if (direction == SplitDirection::left_to_right)
            left_tensor.set_canonical_form(CanonicalForm::left);
        else
            right_tensor.set_canonical_form(CanonicalForm::right);
        result.left.push_back(std::move(left_tensor));
        result.right.push_back(std::move(right_tensor));
    }

    result.shared_truncation = truncation_results(selection);

    auto& centers = direction == SplitDirection::left_to_right ? result.right : result.left;
    const MpsTensorOps ops;
    const std::size_t count = centers.size();
    std::vector<double> gram(count * count, 0.0);
    double maximum_asymmetry = 0.0;
    double gram_scale = 1.0;
    for (std::size_t column = 0U; column < count; ++column)
        for (std::size_t row = 0U; row < count; ++row) {
            const double value = ops.dot(centers[row], centers[column]);
            if (!std::isfinite(value))
                throw std::runtime_error("state-averaged retained-root Gram is nonfinite: entry (" +
                                         vm::base::text(row) + ", " + vm::base::text(column) +
                                         ") is " + vm::base::text(value));
            gram[row + column * count] = value;
            gram_scale = std::max(gram_scale, std::abs(value));
        }
    for (std::size_t column = 0U; column < count; ++column)
        for (std::size_t row = 0U; row < column; ++row) {
            const double lhs = gram[row + column * count];
            const double rhs = gram[column + row * count];
            maximum_asymmetry = std::max(maximum_asymmetry, std::abs(lhs - rhs));
            gram[row + column * count] = gram[column + row * count] = 0.5 * (lhs + rhs);
        }
    if (maximum_asymmetry > 1.0e-10 * gram_scale)
        throw std::runtime_error(
            "state-averaged retained-root Gram is materially asymmetric: maximum asymmetry " +
            vm::base::text(maximum_asymmetry) + ", limit " + vm::base::text(1.0e-10 * gram_scale) +
            ", " + vm::base::text(count) + " roots");
    std::vector<double> gram_eigenvalues(count, 0.0);
    vm::linalg::symmetric_eigenvectors_upper(
        vm::linalg::column_major_view(gram.data(), count, count),
        vm::linalg::view(gram_eigenvalues));
    if (std::any_of(gram_eigenvalues.begin(), gram_eigenvalues.end(),
                    [](double value) { return !std::isfinite(value); }))
        throw std::runtime_error("state-averaged retained-root Gram eigensolve failed: " +
                                 vm::base::text(count) + " roots, gram eigenvalues not finite");
    const double minimum_eigenvalue = gram_eigenvalues.front();
    const double maximum_eigenvalue = gram_eigenvalues.back();
    const double rank_threshold = 64.0 * std::numeric_limits<double>::epsilon() *
                                  static_cast<double>(count) * std::max(1.0, maximum_eigenvalue);
    if (minimum_eigenvalue <= rank_threshold)
        throw std::invalid_argument(
            "state-averaged retained-root Gram matrix lost numerical rank: smallest eigenvalue " +
            vm::base::text(minimum_eigenvalue) + ", threshold " + vm::base::text(rank_threshold) +
            ", " + vm::base::text(count) + " roots");
    auto scaled_eigenvectors = gram;
    for (std::size_t column = 0U; column < count; ++column)
        vm::linalg::scale(
            1.0 / std::sqrt(gram_eigenvalues[column]),
            vm::linalg::VectorView<double>{scaled_eigenvectors.data() + column * count, count});
    std::vector<double> transform(count * count, 0.0);
    vm::linalg::gemm(
        1.0, vm::linalg::column_major_view(scaled_eigenvectors.data(), count, count),
        vm::linalg::transpose(vm::linalg::column_major_view(gram.data(), count, count)), 0.0,
        vm::linalg::column_major_view(transform.data(), count, count));
    std::vector<MpsTensor> repaired;
    repaired.reserve(count);
    for (std::size_t root = 0U; root < count; ++root) {
        auto destination = ops.zero_like(centers.front());
        for (std::size_t source = 0U; source < count; ++source)
            ops.axpy(transform[source + root * count], centers[source], destination);
        repaired.push_back(std::move(destination));
    }
    double post_repair_error = 0.0;
    for (std::size_t column = 0U; column < count; ++column)
        for (std::size_t row = 0U; row < count; ++row) {
            const double value = ops.dot(repaired[row], repaired[column]);
            if (!std::isfinite(value))
                throw std::runtime_error("state-averaged repaired Gram is nonfinite: entry (" +
                                         vm::base::text(row) + ", " + vm::base::text(column) +
                                         ") is " + vm::base::text(value));
            post_repair_error =
                std::max(post_repair_error, std::abs(value - (row == column ? 1.0 : 0.0)));
        }
    const double repair_tolerance =
        std::max(gram_tolerance,
                 512.0 * std::numeric_limits<double>::epsilon() * static_cast<double>(count));
    if (post_repair_error > repair_tolerance)
        throw std::runtime_error(
            "state-averaged retained-root Gram repair failed: orthonormality error " +
            vm::base::text(post_repair_error) + ", tolerance " + vm::base::text(repair_tolerance));
    centers = std::move(repaired);
    result.timing.assembly_seconds =
        std::chrono::duration<double>(Clock::now() - stage_started).count();
    return result;
}

ReducedBlockMatrix
normalize_outward_l2r(TwoSiteSplitResult& split, vm::execution::TaskExecutor* executor,
                      std::span<const DenseFactorizationProvider* const> providers) {
    if (split.direction != SplitDirection::left_to_right)
        throw std::invalid_argument("vibemaquis l2r gauge requested from r2l split");
    return split.right.left_normalize(executor, providers);
}

ReducedBlockMatrix
normalize_outward_r2l(TwoSiteSplitResult& split, vm::execution::TaskExecutor* executor,
                      std::span<const DenseFactorizationProvider* const> providers) {
    if (split.direction != SplitDirection::right_to_left)
        throw std::invalid_argument("vibemaquis r2l gauge requested from l2r split");
    return split.left.right_normalize(executor, providers);
}

void propagate_outward_l2r(TwoSiteSplitResult& split, MpsTensor& next,
                           vm::execution::TaskExecutor* executor,
                           std::span<const DenseFactorizationProvider* const> providers) {
    auto gauge = normalize_outward_l2r(split, executor, providers);
    next.absorb_left_gauge(gauge, executor);
}

void propagate_outward_r2l(TwoSiteSplitResult& split, MpsTensor& previous,
                           vm::execution::TaskExecutor* executor,
                           std::span<const DenseFactorizationProvider* const> providers) {
    auto gauge = normalize_outward_r2l(split, executor, providers);
    previous.absorb_right_gauge(gauge, executor);
}

} // namespace vibemaquis

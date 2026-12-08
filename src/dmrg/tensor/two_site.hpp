#pragma once

#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace vm::execution {
class Communicator;
class TaskExecutor;
} // namespace vm::execution

namespace vibemaquis {

class DenseFactorizationProvider;
class Su2PairCoupledBasis;
struct DenseSvd;

// A split shares its blocks by cost over the run's providers and host lanes. MPI ranks agree
// on all inputs, factorize each block once, then broadcast from its owner so factors agree
// bitwise. Explicit density splits retain root ownership and the selected device-0 providers.
struct SplitExecution {
    vm::execution::TaskExecutor* executor = nullptr;
    std::span<const DenseFactorizationProvider* const> factorizations = {};
    vm::execution::Communicator* ranks = nullptr;
};

enum class SplitDirection { left_to_right, right_to_left };

struct RetainedMultiplet {
    ReducedCharge charge;
    std::size_t source_ordinal = 0;
    double singular_value = 0.0;

    friend constexpr bool operator==(const RetainedMultiplet&, const RetainedMultiplet&) = default;
};

// How many multiplets a split keeps (dynamic block state selection): the fewest whose
// discarded fraction of the weight is at most `discarded_weight_cutoff`, at least `minimum`
// (zero-weight multiplets fill a floor above the nonzero ones, as virtual states the next
// updates can populate) and at most `maximum`, within the multiplets the split has.
struct TruncationLimits {
    std::size_t minimum = 1U;
    std::size_t maximum = 0U;
    double discarded_weight_cutoff = 0.0;
    // Exact directional ensemble capacities, required when splitting a supplied density.
    const ReducedIndex* sector_capacities = nullptr;
};

struct TruncationResults {
    std::size_t bond_dimension = 0;
    double discarded_weight = 0.0;
    double discarded_fraction = 0.0;
    double smallest_retained = 0.0;
    // The cutoff asked for more multiplets than the maximum allowed.
    bool maximum_limited = false;
    std::vector<RetainedMultiplet> retained_multiplets;
    double capacity_discarded_weight = 0.0;
};

// Host wall time of a split's stages (telemetry only). SVD fields time this rank's local
// factorization work; MPI input hashing/agreement and factor exchange are excluded (the
// enclosing split/SVD timeline includes them).
struct SplitTiming {
    double device_svd_seconds = 0.0; // blocks the SVD provider decomposed
    double host_svd_seconds = 0.0;
    double input_agreement_seconds = 0.0, exchange_seconds = 0.0;
    std::size_t largest_block_rows = 0U, largest_block_cols = 0U;
    double largest_block_seconds = 0.0;
    bool largest_block_device = false;
    double selection_seconds = 0.0;
    double assembly_seconds = 0.0;
};

struct TwoSiteSplitResult {
    MpsTensor left;
    MpsTensor right;
    TruncationResults truncation;
    SplitDirection direction = SplitDirection::left_to_right;
    SplitTiming timing;
};

struct StateAvgSplitResult {
    std::vector<MpsTensor> left;
    std::vector<MpsTensor> right;
    TruncationResults shared_truncation;
    std::vector<double> discarded_weights;
    std::vector<double> discarded_fractions;
    SplitTiming timing; // assembly includes the projection and the retained-root Gram repair
};

namespace detail {
// A state-averaged singular value, or zero at or below the singular-value `tolerance`,
// unless a tiny root weight requires preserving positive roundoff.
[[nodiscard]] double state_avg_singular_value(double singular, double tolerance,
                                              bool preserve_positive_roundoff = false);
[[nodiscard]] double checked_projection_loss(double norm_squared, double retained_squared,
                                             std::size_t projection_dimension);
} // namespace detail

// SU2 two-site tensor with exact row/column pairing. Blocks are keyed by the
// intermediate bond charge. Rows are (physical_left,left), columns are (adjoint
// physical_right,right), with ProductBasis providing exact slices.
class TwoSiteTensor {
public:
    TwoSiteTensor(const MpsTensor& left, const MpsTensor& right);
    [[nodiscard]] static TwoSiteTensor shape_for(const MpsTensor& left, const MpsTensor& right);

    [[nodiscard]] const ReducedIndex& physical_left_index() const noexcept {
        return physical_left_;
    }
    [[nodiscard]] const ReducedIndex& physical_right_index() const noexcept {
        return physical_right_;
    }
    [[nodiscard]] const ReducedIndex& left_index() const noexcept { return left_; }
    [[nodiscard]] const ReducedIndex& right_index() const noexcept { return right_; }
    [[nodiscard]] const ProductBasis& left_product_basis() const noexcept { return left_product_; }
    [[nodiscard]] const ProductBasis& right_product_basis() const noexcept {
        return right_product_;
    }
    [[nodiscard]] const ReducedBlockMatrix& data() const noexcept { return data_; }
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>>
    split_shapes(std::size_t roots, bool rightward) const;
    [[nodiscard]] ReducedBlockMatrix& data() noexcept { return data_; }
    [[nodiscard]] TwoSiteTensor clone() const;
    [[nodiscard]] TwoSiteTensor zero_like() const;

    [[nodiscard]] TwoSiteSplitResult split_l2r(const TruncationLimits& limits,
                                               const SplitExecution& execution = {}) const;
    [[nodiscard]] TwoSiteSplitResult split_r2l(const TruncationLimits& limits,
                                               const SplitExecution& execution = {}) const;
    [[nodiscard]] TwoSiteSplitResult split_pair(const Su2PairCoupledBasis& basis,
                                                std::span<const double> values,
                                                SplitDirection direction,
                                                const TruncationLimits& limits,
                                                const SplitExecution& execution = {}) const;

    // One shared isometry for every root, from the weighted roots side by side; the
    [[nodiscard]] static StateAvgSplitResult
    split_state_avg(std::span<const TwoSiteTensor> roots, std::span<const double> weights,
                    SplitDirection direction, const TruncationLimits& limits, double gram_tolerance,
                    const SplitExecution& execution = {},
                    const ReducedBlockMatrix* density = nullptr);

private:
    TwoSiteTensor(ReducedIndex physical_left, ReducedIndex physical_right, ReducedIndex left,
                  ReducedIndex right);
    [[nodiscard]] TwoSiteSplitResult split(SplitDirection direction, const TruncationLimits& limits,
                                           const SplitExecution& execution,
                                           const Su2PairCoupledBasis* pair_basis = nullptr,
                                           std::span<const double> pair_values = {}) const;

    ReducedIndex physical_left_;
    ReducedIndex physical_right_;
    ReducedIndex left_;
    ReducedIndex right_;
    ProductBasis left_product_;
    ProductBasis right_product_;
    ReducedBlockMatrix data_;
};

// These are the explicit gauge steps used by the pinned two-site optimizer
// after directional S absorption.  The split tensors remain useful without a
// neighbor at a lattice boundary; callers can retain the returned gauge as the
// boundary-compatible writeback value.
[[nodiscard]] ReducedBlockMatrix
normalize_outward_l2r(TwoSiteSplitResult& split, vm::execution::TaskExecutor* executor = nullptr,
                      std::span<const DenseFactorizationProvider* const> providers = {});
[[nodiscard]] ReducedBlockMatrix
normalize_outward_r2l(TwoSiteSplitResult& split, vm::execution::TaskExecutor* executor = nullptr,
                      std::span<const DenseFactorizationProvider* const> providers = {});
void propagate_outward_l2r(TwoSiteSplitResult& split, MpsTensor& next,
                           vm::execution::TaskExecutor* executor = nullptr,
                           std::span<const DenseFactorizationProvider* const> providers = {});
void propagate_outward_r2l(TwoSiteSplitResult& split, MpsTensor& previous,
                           vm::execution::TaskExecutor* executor = nullptr,
                           std::span<const DenseFactorizationProvider* const> providers = {});

} // namespace vibemaquis

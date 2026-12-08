#pragma once

#include "solver/eigensolver.hpp"
#include "solver/vector_projection.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {

class BatchedLayout;
class ReducedBlockMatrix;
struct BatchedAdjointExpansion;
class DenseFactorizationProvider;
class Su2PairCoupledBasis;

struct BatchedSolve {
    solver::EigensolverResult<std::vector<double>> solved;
    std::vector<double> independent_residual_norms;
    double residual_apply_wall_seconds = 0.0;
    solver::ConstraintProjectionDiagnostics projection;
    double maximum_leakage = 0.0;
};

// A member of one layout and one of another: (class, member) each.
struct MemberPair {
    std::uint32_t a_class = 0, a_member = 0, b_class = 0, b_member = 0;
};

// A boundary's values where a backend keeps them, in its canonical batched layout.
class PlannedValues {
public:
    virtual ~PlannedValues() = default;
};
using PlannedHandle = std::shared_ptr<const PlannedValues>;

// A planned step's destination (the planner's destination layout) and its full destination's
// layout tables: classes (members, first block, blocks), blocks (slab, run) and slabs (source,
// target, rows, cols, members, offset).
struct PlannedStepResult {
    PlannedHandle values;
    std::vector<std::uint64_t> classes, blocks, slabs;
};

// The prepared action's work per apply: FLOPs of stage 1, stage 2 and the finals, the outputs
// (final GEMMs), and the largest chunk's and device's FLOPs.
struct PlannedActionCounts {
    double stage1 = 0.0, stage2 = 0.0, finals = 0.0;
    std::size_t outputs = 0U;
    double largest_chunk = 0.0, largest_device = 0.0;
};

// A backend's work so far: local solves, applies and steps, their FLOPs, and the stored states'
// bytes moved to host memory, written to and read from files.
struct PlannedStatistics {
    std::size_t solves = 0U, applies = 0U, steps = 0U;
    double action_flops = 0.0, step_flops = 0.0;
    std::size_t host_spilled_bytes = 0U, disk_spilled_bytes = 0U, disk_read_bytes = 0U;
    // The applies' device time by phase, on the busiest device: gathering the input vector, the
    // action's graphs, summing the output rows.
    double apply_gather_seconds = 0.0, apply_graph_seconds = 0.0, apply_reduce_seconds = 0.0;
    // Inner products: calls, and the bytes and exchange pieces their gathers received.
    std::size_t inner_products = 0U, pair_received_bytes = 0U, pair_pieces = 0U;
};

// Named per-device values: every rank's devices in rank order.
using DeviceTable = std::vector<std::pair<std::string, std::vector<double>>>;

// A backend's devices since the last report: where each device's stream and its thread spent their
// time by phase (seconds), the applies' FLOPs by phase, and memory (bytes).
struct PlannedReport {
    DeviceTable stream_seconds, host_seconds, flops, bytes;
    DeviceTable devices{}, transfer_bytes{}, transfer_counts{}, exchange_stream_seconds{};
    DeviceTable spill_seconds{}, spill_bytes{}, spill_counts{};
};

// Where a sweep's planned work runs: boundary values, planned steps and the prepared action with
// its local solve. Inputs are the planners' words (src/dmrg/plan); layouts stay with the sweep.
class PlannedBackend {
public:
    virtual ~PlannedBackend() = default;

    [[nodiscard]] virtual PlannedHandle load(std::vector<double> values) = 0;
    // The devices' report since the last call (none without devices; every rank calls).
    [[nodiscard]] virtual PlannedReport take_report() { return {}; }
    // The step `words` plans, on the site's blocks (`site`, concatenated column-major) and the
    // source's values; a transition's stage 2 reads the bra's blocks (`bra`; empty: the site's).
    // A source handed over (no other holder) may go as soon as the step has read it. It ends the
    // prepared action (its memory goes to the step).
    [[nodiscard]] virtual PlannedStepResult step(std::span<const std::uint64_t> words,
                                                 std::span<const double> site, PlannedHandle source,
                                                 std::span<const double> bra = {}) = 0;
    // Complete step members form sector Grams; this ends the prepared action.
    [[nodiscard]] virtual ReducedBlockMatrix
    step_density(std::span<const std::vector<std::uint64_t>> words,
                 std::span<const std::vector<double>> sites, std::span<const double> weights,
                 std::span<const double> bra, PlannedHandle source, ReducedBlockMatrix density,
                 double noise) = 0;
    // Keeps the members of `to` (a trimmed copy of `from`) out of `values` in `from` as a stored
    // state, read once by expand: in host memory while the budget allows, else in a file.
    [[nodiscard]] virtual PlannedHandle keep(const PlannedValues& values, const BatchedLayout& from,
                                             const BatchedLayout& to) = 0;
    // A stored state's values (`expansion.stored`) expanded to the layout it is read in.
    [[nodiscard]] virtual PlannedHandle expand(const PlannedValues& stored,
                                               const BatchedAdjointExpansion& expansion) = 0;
    // Per pair, the inner product of member (a_class, a_member) of `left` and (b_class, b_member)
    // of `right` over the blocks they share.
    [[nodiscard]] virtual std::vector<double> inner_products(const PlannedValues& left,
                                                             const BatchedLayout& left_layout,
                                                             const PlannedValues& right,
                                                             const BatchedLayout& right_layout,
                                                             std::span<const MemberPair> pairs) = 0;

    // Prepares the action `words` plans on the left and right states, in `basis`; it holds them
    // until the next.
    virtual void prepare(std::span<const std::uint64_t> words, PlannedHandle left,
                         PlannedHandle right, const Su2PairCoupledBasis& basis,
                         int moving_side = 0) = 0;
    [[nodiscard]] virtual BatchedSolve
    solve(std::span<const std::vector<double>> initial,
          std::span<const std::vector<double>> constraints,
          const solver::EigensolverConfiguration& configuration,
          const std::function<void(const std::function<void()>&)>& account_apply) = 0;
    // The prepared action on pair-basis vectors.
    virtual void apply(std::span<const double> input, std::span<double> output) = 0;
    [[nodiscard]] virtual PlannedActionCounts counts() const = 0;
    [[nodiscard]] virtual PlannedStatistics statistics() const = 0;

    // Lane-major, local-device-minor: provider k runs on local device k % G.
    [[nodiscard]] virtual std::span<const DenseFactorizationProvider* const>
    factorization_providers() const = 0;
    // Devices an action is shared among, and the scratch of one of its chunks (elements).
    [[nodiscard]] virtual std::size_t devices() const = 0;
    [[nodiscard]] virtual std::size_t chunk_elements() const = 0;
    virtual void synchronize() {}
    // Free bytes after full engine construction, globally in device order; host: unlimited.
    [[nodiscard]] virtual std::vector<std::size_t> capacities() const = 0;
    virtual void release_free_memory() {}
};

} // namespace vibemaquis

#pragma once

#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vm::execution {
class TaskExecutor;
}

namespace vibemaquis {

// The pair-J vector with the tiles of one (left bond, right bond) sector pair consecutive
// and each stored transposed (right x left, leading dimension right): a sector pair's
// tiles form an elements x tiles matrix, and a tile is the transpose the action needs.
class BatchedPairVector {
public:
    struct Super {
        ReducedCharge left{};
        ReducedCharge right{};
        std::size_t rows = 0U; // left bond dimension
        std::size_t cols = 0U; // right bond dimension
        std::size_t offset = 0U;
        std::vector<std::size_t> tiles; // pair-basis tile ordinals, in storage order

        [[nodiscard]] std::size_t elements() const noexcept { return rows * cols; }
    };

    BatchedPairVector() = default;
    explicit BatchedPairVector(const Su2PairCoupledBasis& basis);

    [[nodiscard]] std::span<const Super> supers() const noexcept { return supers_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    // Pair-basis arena to this layout, and back.
    void gather(std::span<const double> pair, std::span<double> batched) const;
    void scatter(std::span<const double> batched, std::span<double> pair) const;

private:
    std::vector<Super> supers_;
    std::vector<std::size_t> tile_offsets_; // pair-basis tile ordinal -> pair arena offset
    std::size_t size_ = 0U;
};

// The pair-J action on batched boundary states (src/dmrg/plan/action_plan.hpp and
// action_share.hpp plan and share it). Products group by (left class, right class, centre
// profile). A group whose members pair one to one with one weight runs directly; otherwise the
// planner sums both mixing costs over the sharing block pairs and chooses one side per group:
// each left member's weighted right partners (right-mixed), or each right member's weighted left
// partners (left-mixed). Per chunk: stage 1
// for every (input sector pair s, stage slab) Y_t(m) = X_t L_m over the members its runs read
// (right first, Z_t(m) = X_t^T R_m); stage 2 per run the partial P = R_run^T [Y_1 ... Y_n](run)
// (right first, P_t = Z_t(run)^T L_run); and per output sector pair, out += [P ...] [c F^T; ...]
// over the chunk's partials, the tile transitions F and run weights c stacked. The contraction
// follows Menczer and Legeza, arXiv:2309.16724, Sec. III.A.
// The action's label part: the bond's products over the members of `left` and `right`, grouped
// and merged into runs and mixes. It reads the layouts' classes and members only, so it holds
// for any blocks and dimensions of them; serialized label tables are sealed with the templates
// on the ahead thread, then the planner appends only the current sector geometry.
class BatchedActionTemplates {
public:
    struct Impl;
    explicit BatchedActionTemplates(std::shared_ptr<const Impl> impl);
    [[nodiscard]] const Impl& impl() const noexcept { return *impl_; }
    // The left and right members its products read (sorted).
    [[nodiscard]] const std::array<std::vector<OperatorIdentity>, 2U>&
    operand_members() const noexcept;

private:
    std::shared_ptr<const Impl> impl_;
};
[[nodiscard]] BatchedActionTemplates plan_batched_action_templates(
    const BatchedLayout& left, const BatchedLayout& right, std::span<const PG> orbital_irreps,
    std::size_t first, std::span<const TaggedTerm* const> residual,
    const BoundaryCoefficientPlan* plan, vm::execution::TaskExecutor* executor = nullptr,
    std::size_t gpu_home_devices = 0);

// The identity's two-site action between two states that both carry `member`: the one product
// member (x) 1 (x) 1 (x) member. On transition states <bra|ket> of the root string it maps a pair
// vector of the ket into the bra's pair basis (the projection of the ket's pair).
[[nodiscard]] BatchedActionTemplates plan_identity_action_templates(const BatchedLayout& left,
                                                                    const BatchedLayout& right,
                                                                    const OperatorIdentity& member,
                                                                    bool gpu_homes);

// The left and right members the accepted two-site action of bond `first` reads (sorted), as its
// templates record them in operand_members; value-free.
[[nodiscard]] std::array<std::vector<OperatorIdentity>, 2U>
batched_action_members(std::span<const SymbolicMember> left, std::span<const SymbolicMember> right,
                       std::span<const PG> orbital_irreps, std::size_t first,
                       std::span<const TaggedTerm* const> residual,
                       const BoundaryCoefficientPlan* plan);

// The action planner's input words (src/dmrg/plan/action_plan.hpp) for a bond's templates over
// the layouts and pair basis it runs at: label tables, dimensions and recoupling tables, no values.
[[nodiscard]] std::vector<std::uint64_t>
batched_action_input_words(const BatchedActionTemplates& templates, const BatchedLayout& left,
                           const BatchedLayout& right, const Su2PairCoupledBasis& basis,
                           std::span<const PG> orbital_irreps, std::size_t first,
                           std::size_t chunk_elements, std::size_t devices);
[[nodiscard]] std::vector<std::uint64_t> batched_action_planner_words(
    const BatchedActionTemplates& templates, const BatchedLayout& left, const BatchedLayout& right,
    const Su2PairCoupledBasis& basis, std::span<const PG> orbital_irreps, std::size_t first,
    std::size_t chunk_elements, std::size_t devices, std::array<const BatchedLayout*, 2> stored);
// `layout` with only the members in `keep` (sorted), every block of each kept: a stored state
// trimmed to what one bond's action reads. Absent kept members are ignored.
[[nodiscard]] BatchedLayout trim_batched_layout(const BatchedLayout& layout,
                                                std::span<const OperatorIdentity> keep);
// Host reference: `values` in `from` copied into `to` (a trimmed layout of it).
[[nodiscard]] std::vector<double> copy_batched_members(const BatchedLayout& from,
                                                       std::span<const double> values,
                                                       const BatchedLayout& to);

// Bond dimensions of the normal/complementary Hamiltonian, one per cut 0..n: at
// each cut, the numerical rank of the coefficient matrix between the operators left and
// right of it in the accepted two-site products (the ends are 1). Value-free: needs only
// the coefficient plan and the bond residuals (centre_residuals). With an executor,
// the bonds are evaluated over its lanes.
[[nodiscard]] std::vector<std::size_t>
boundary_bond_dimensions(const BoundaryCoefficientPlan& plan, std::span<const PG> orbital_irreps,
                         std::span<const std::vector<const TaggedTerm*>> residuals,
                         vm::execution::TaskExecutor* executor = nullptr);

} // namespace vibemaquis

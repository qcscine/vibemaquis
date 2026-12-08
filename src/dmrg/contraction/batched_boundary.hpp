#pragma once

#include "dmrg/contraction/symbolic_step.hpp"
#include "dmrg/tensor/mps.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace vm::execution {
class TaskExecutor;
}

namespace vibemaquis {
class TwoSiteTensor;

// One block key of a batched state: the vertical stack of that block of every member
// that has it. Element (i, c, m) lives at offset + i + rows * (m + members * c), so a
// member is a rows x cols matrix with leading dimension rows * members, a run of members
// is a dense vertical stack, and the slab is also a rows x (members * cols) matrix with
// leading dimension rows (column m + members * c).
struct BatchedSlab {
    ReducedCharge source{};
    ReducedCharge target{};
    std::size_t rows = 0U;
    std::size_t cols = 0U;
    std::size_t members = 0U;
    std::size_t offset = 0U;

    [[nodiscard]] std::size_t leading_dimension() const noexcept { return rows * members; }
    [[nodiscard]] std::size_t elements() const noexcept { return rows * cols * members; }
};

struct BatchedBlockShape {
    ReducedCharge source{};
    ReducedCharge target{};
    std::size_t rows = 0U;
    std::size_t cols = 0U;
};

// Operators of equal quantum numbers over the union of their blocks; a block a member
// lacks is zero.
struct BatchedClass {
    OperatorClass quantum;
    std::vector<OperatorIdentity> members;
    struct Block {
        std::size_t slab = 0U;
        std::size_t run = 0U; // row block of member 0 in the slab
    };
    std::vector<Block> blocks;
};

class BatchedLayout {
public:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    struct ClassShape {
        OperatorClass quantum;
        std::vector<OperatorIdentity> members;
        std::vector<BatchedBlockShape> blocks;
    };

    BatchedLayout() = default;
    // Blocks with an empty extent are dropped; slabs are ordered by (source, target).
    explicit BatchedLayout(std::vector<ClassShape> classes);

    [[nodiscard]] std::span<const BatchedClass> classes() const noexcept { return classes_; }
    [[nodiscard]] std::span<const BatchedSlab> slabs() const noexcept { return slabs_; }
    [[nodiscard]] std::size_t elements() const noexcept { return elements_; }
    [[nodiscard]] std::size_t member_count() const noexcept { return lookup_.size(); }
    // (class, member) of an identity, if present.
    [[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>>
    find(const OperatorIdentity& identity) const;
    [[nodiscard]] std::size_t find_block(std::size_t cls, ReducedCharge source,
                                         ReducedCharge target) const noexcept;
    [[nodiscard]] const BatchedSlab& slab(std::size_t cls, std::size_t block) const {
        return slabs_[classes_[cls].blocks[block].slab];
    }
    // Arena offset of one member's block and its leading dimension.
    [[nodiscard]] std::size_t offset(std::size_t cls, std::size_t block, std::size_t member) const {
        const auto& slab = this->slab(cls, block);
        return slab.offset + slab.rows * (classes_[cls].blocks[block].run + member);
    }
    [[nodiscard]] std::size_t leading_dimension(std::size_t cls, std::size_t block) const {
        return slab(cls, block).leading_dimension();
    }
    // Members in class order, with their quantum numbers; index = flat member ordinal.
    [[nodiscard]] std::vector<SymbolicMember> members() const;
    [[nodiscard]] std::size_t flat_begin(std::size_t cls) const { return class_begin_[cls]; }

private:
    std::vector<BatchedClass> classes_;
    std::vector<BatchedSlab> slabs_;
    std::vector<std::size_t> class_begin_;
    std::map<OperatorIdentity, std::pair<std::size_t, std::size_t>> lookup_;
    std::size_t elements_ = 0U;
};

// Storage projection and one expansion into an unchanged full compute layout.
// Offsets describe blocks; a single descriptor kernel handles copies and adjoints.
struct BatchedAdjointExpansion {
    struct Block {
        std::size_t source = 0U, destination = 0U;
        std::size_t source_ld = 0U, destination_ld = 0U;
        std::size_t rows = 0U, cols = 0U;
        bool transposed = false;
        double scale = 1.0;
        std::size_t batch = 1U; // adjacent members with equal shape, stride and adjoint factor
    };
    BatchedLayout stored;
    std::vector<Block> blocks;
    std::size_t full_elements = 0U;
    std::size_t derived_elements = 0U;
};
// `stored` is `produced` trimmed to the canonical members `read` needs; with
// `keep_produced`, `stored` is `produced` itself and a member it holds is copied as it is. With an
// executor, the blocks are compiled over its lanes.
[[nodiscard]] BatchedAdjointExpansion compile_batched_adjoint_expansion(
    const BatchedLayout& produced, const BatchedLayout& read, const BoundaryCoefficientPlan& plan,
    bool right, bool keep_produced = false, vm::execution::TaskExecutor* executor = nullptr);
[[nodiscard]] std::vector<double> expand_batched_adjoint(const BatchedAdjointExpansion& expansion,
                                                         std::span<const double> stored);
// The expansion that reads back a state stored whole: `layout` itself, slab by slab.
[[nodiscard]] BatchedAdjointExpansion whole_state_expansion(const BatchedLayout& layout);
// `elements` values set by `blocks` (scaled, possibly transposed copies out of `from`).
[[nodiscard]] std::vector<double>
expand_blocks(std::span<const BatchedAdjointExpansion::Block> blocks, std::size_t elements,
              std::span<const double> from);

// A step's stage-1 scratch cap, in elements (2 GiB): the step planner's batches stay within it.
inline constexpr std::size_t default_step_scratch_cap = std::size_t{1U} << 28U;

// The dimension-free part of compiling a recorded step: its finals expanded over the source's
// members into kernel groups (source class, local operator, rank, occupation; each (source
// member or temporary, final) pair in order), the pre-combined inputs per source class, the
// finals' phase-C sums and the finals kept (see `stored` below). It reads the source's classes
// and members only, so it holds for any blocks and dimensions of them.
struct BatchedStepSkeleton {
    struct Group {
        bool temporary = false;
        std::size_t cls = 0U;
        LocalOperatorKind kind = LocalOperatorKind::identity;
        int rank = 0;
        bool occupation = false;
        std::vector<std::pair<std::size_t, std::size_t>> members;
    };
    std::vector<Group> groups;
    std::vector<std::vector<std::map<std::size_t, double>>> temporary_terms;
    std::vector<std::map<std::size_t, double>> final_terms;
    std::vector<char> keep;
    std::vector<std::tuple<std::size_t, LocalOperatorKind, int>> shape_only;
    // The destination's classes in layout order, each with its finals in member order (the full
    // destination; a trimmed one keeps the classes with kept finals).
    std::vector<std::pair<OperatorClass, std::vector<std::size_t>>> classes;
};
[[nodiscard]] BatchedStepSkeleton compile_batched_step_skeleton(
    const RecordedStep& step, const BatchedLayout& source, bool right,
    const std::function<OperatorIdentity(const OperatorIdentity&)>& stored = {});

// The step planner's input sections that the record, skeleton, source classes and members and the
// local algebra fix (the skeleton and weights; the local algebra): planned before the absorbed
// site and the source's blocks are known.
struct BatchedStepSymbolicWords {
    std::vector<std::uint64_t> skeleton, algebra;
};
[[nodiscard]] BatchedStepSymbolicWords
batched_step_symbolic_words(const RecordedStep& step, const BatchedStepSkeleton& skeleton,
                            const BatchedLayout& source, const LocalAlgebra& algebra);
// The step planner's input words (src/dmrg/plan/step_plan.hpp) for the recorded step `step` over
// `source` at the kept site `site`: `symbolic` with the source's blocks, the site and the one-site
// recouplings; label tables and dimensions only, no values.
[[nodiscard]] std::vector<std::uint64_t>
batched_step_planner_words(const RecordedStep& step, const BatchedStepSkeleton& skeleton,
                           const BatchedStepSymbolicWords& symbolic, const BatchedLayout& source,
                           const MpsTensor& site, const LocalAlgebra& algebra, bool right,
                           std::size_t site_index, std::size_t scratch_cap,
                           const MpsTensor* bra = nullptr);

// A site's blocks concatenated, each column-major: the step planner's site values.
// Open kept product: native two-site ket blocks and an implicit identity bra.
[[nodiscard]] std::vector<std::uint64_t>
batched_step_planner_words(const RecordedStep& step, const BatchedStepSkeleton& skeleton,
                           const BatchedStepSymbolicWords& symbolic, const BatchedLayout& source,
                           const TwoSiteTensor& site, const LocalAlgebra& algebra, bool right,
                           std::size_t site_index, std::size_t scratch_cap);

[[nodiscard]] std::vector<double> batched_site_values(const MpsTensor& site);

// A step's full destination without blocks: the skeleton's classes, members its finals (what an
// action planned before the step reads of it).
[[nodiscard]] BatchedLayout batched_step_members(const RecordedStep& step,
                                                 const BatchedStepSkeleton& skeleton);
// The full destination of a planned step: the skeleton's classes (members its finals) over the
// planner's layout tables of it (classes: members, first block, blocks; blocks: slab, run; slabs:
// source, target, rows, cols, members, offset).
[[nodiscard]] BatchedLayout batched_step_destination(const RecordedStep& step,
                                                     const BatchedStepSkeleton& skeleton,
                                                     std::span<const std::uint64_t> classes,
                                                     std::span<const std::uint64_t> blocks,
                                                     std::span<const std::uint64_t> slabs);
// The finals a skeleton keeps (sorted), or none when it keeps every final.
[[nodiscard]] std::vector<OperatorIdentity> batched_step_kept(const RecordedStep& step,
                                                              const BatchedStepSkeleton& skeleton);

// A sweep's vacuum state on the bond it starts from: layout and values.
struct BatchedState {
    std::size_t cut = 0U;
    bool right = false;
    BatchedLayout layout;
    std::vector<double> values;
};
[[nodiscard]] BatchedState batched_vacuum_state(const BoundaryCoefficientPlan& plan,
                                                std::span<const MpsTensor> mps, bool right);

// Recorded steps, reused while a sweep revisits a cut with the same members: the recorded
// step depends on nothing else (not on MPS values or dimensions).
class StepRecords {
public:
    [[nodiscard]] const RecordedStep& record(const BoundaryCoefficientPlan& plan, bool right,
                                             std::size_t cut,
                                             std::span<const SymbolicMember> members);

private:
    struct Entry {
        std::vector<SymbolicMember> members;
        RecordedStep step;
    };
    std::map<std::pair<bool, std::size_t>, Entry> entries_;
};

// One direction's boundary recurrence in the batched layout, symbolically: the accepted step
// logic recorded over value-free operators, its layouts, and the planner's words for each step.
class BatchedSweep {
public:
    // Sweeps sharing `records` reuse each other's recorded steps.
    BatchedSweep(std::shared_ptr<const BoundaryCoefficientPlan> plan,
                 std::span<const PG> orbital_irreps, std::span<const MpsTensor> mps, bool right,
                 std::shared_ptr<StepRecords> records = {});

    // The next step's part its layout's members fix: its record and skeleton (stored members kept
    // canonical) and the symbolic planner words.
    struct SymbolicStep {
        std::size_t cut = 0U;
        bool right = false;
        const RecordedStep* step = nullptr;
        BatchedStepSkeleton skeleton;
        BatchedStepSymbolicWords words;
    };
    [[nodiscard]] SymbolicStep symbolic_step();
    // The planner's next step at the absorbed site (left: mps[cut()]; right: mps[cut() - 1]) from
    // its symbolic part: its record and skeleton and the step planner's words.
    struct PlannerStep {
        const RecordedStep* step = nullptr;
        BatchedStepSkeleton skeleton;
        std::vector<std::uint64_t> words;
    };
    [[nodiscard]] PlannerStep planner_step(const MpsTensor& absorbed, SymbolicStep symbolic);
    // Moves past the absorbed site; `full` is the step's full destination.
    void advance(BatchedLayout full);
    [[nodiscard]] std::size_t cut() const noexcept { return cut_; }
    [[nodiscard]] bool right() const noexcept { return right_; }
    [[nodiscard]] const BatchedLayout& layout() const noexcept { return layout_; }

private:
    [[nodiscard]] LocalAlgebra algebra() const; // the next absorbed site's
    std::shared_ptr<const BoundaryCoefficientPlan> plan_;
    std::vector<PG> orbital_irreps_;
    bool right_ = false;
    std::size_t cut_ = 0U;
    BatchedLayout layout_;
    std::shared_ptr<StepRecords> records_;
};

} // namespace vibemaquis

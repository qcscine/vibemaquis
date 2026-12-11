#pragma once

#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/action_calls.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace vibemaquis::plan {

// Instantiate host planning in C++ once: NVCC extended-lambda wrappers have a different
// representation and cannot share weak template definitions with ordinary host objects.
extern template ActionPlan plan_action(const HostExecution&, const Word*, Index, HostArena&,
                                       std::span<const unsigned>, bool);
extern template ActionParts action_parts(const HostExecution&, const ActionPlan&, Word, HostArena&);
extern template ActionShare action_share(const HostExecution&, const ActionPlan&,
                                         const ActionParts&, Word, Word, bool, HostArena&, bool);
extern template Calls action_calls(const HostExecution&, const ActionShare&, const ActionArenas&,
                                   HostArena&);
extern template Calls diagonal_calls(const HostExecution&, const ActionShare&, double*, double*,
                                     double*, HostArena&);

// Reflected triangular modulo, common to every family/rank/adjoint of a pair.
[[nodiscard]] Word operator_home(const OperatorIdentity& identity, Word orbitals, Word devices);
[[nodiscard]] bool pair_operator(OperatorFamily family) noexcept;
[[nodiscard]] bool single_operator(OperatorFamily family) noexcept;

struct MemberView {
    Word owner = 0, offset = 0, rows = 0, cols = 0, leading_dimension = 0;
    bool transposed = false;
    double scale = 1.0; // Includes the stored block's reduced-adjoint sector factor.
    bool present = false;
    OperatorIdentity identity;
};

// A stored block's initial scatter/gather. Neither operation materialises adjoints.
struct GpuHomeCopy {
    Word owner = 0, source = 0, destination = 0, rows = 0, cols = 0, source_ld = 0;
    Word destination_ld = 0;
};

struct GpuHomeBlock {
    Word owner = 0, cls = 0, block = 0, offset = 0, rows = 0, cols = 0;
    // Original class-member ordinals. Self-adjoint pairs have separate blocks so they do
    // not interrupt complete transposed pair spans. Pairs interleave by row/member/column;
    // nonpairs retain contiguous matrices for bounded single streams.
    std::vector<Word> members;
    Word member_stride = 0, column_stride = 0;
};

struct GpuHomeLayout {
    std::vector<Word> elements, slab_begin;
    std::vector<MemberView> members;
    std::vector<GpuHomeCopy> copies;
    std::vector<GpuHomeBlock> blocks;

    [[nodiscard]] const MemberView& member(Word slab, Word row) const;
};

// `stored` may deliberately retain noncanonical measurement strings; only missing logical
// identities use canonical adjoint views. Missing sectors are represented as zero blocks.
[[nodiscard]] GpuHomeLayout gpu_home_layout(const BatchedLayout& stored,
                                            const BatchedLayout& logical, bool right, Word orbitals,
                                            Word devices);

// Host planning, existing nine-word part format. Direct pair/single products execute at the
// pair home; their nonlocal single operands remain explicit dependencies of that home.
[[nodiscard]] ActionParts gpu_home_action_parts(const ActionPlan& action, const GpuHomeLayout& left,
                                                const GpuHomeLayout& right, HostArena& arena);

// Split stage groups by logical matrix, retaining reuse across records. The returned plan and
// rewritten parts feed action_share; the original run tables remain an immutable dispatch input.
[[nodiscard]] ActionPlan gpu_home_action_members(const ActionPlan& action, ActionParts& parts,
                                                 HostArena& arena);

struct GpuHomeTransfer {
    Word source = 0, destination = 0, offset = 0, elements = 0;
    Word level = 0;      // Local-node reductions precede inter-node reductions.
    Word accumulate = 0; // The first contribution to an absent reader is a copy.
};

inline constexpr Word single_batch_bytes = Word{16} << 20U;

} // namespace vibemaquis::plan

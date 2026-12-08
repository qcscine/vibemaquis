#pragma once

#include "dmrg/contraction/projection.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vm::execution {
class TaskExecutor;
}

namespace vibemaquis {
// The two-site centre uses exactly one complementary environment, including at the middle.
[[nodiscard]] constexpr bool stores_pair_complements(std::size_t nsites, bool right,
                                                     std::size_t cut) noexcept {
    return right ? cut <= nsites / 2U + 1U : cut >= nsites / 2U;
}

struct StepRecordingAccess;
struct SymbolicMember;
struct RecordedStep;
struct OperatorIdentity;
using ProjectionCache =
    std::map<std::pair<const TaggedTerm*, std::size_t>, std::vector<ProjectedPath>>;

struct PairKey {
    std::size_t first = 0U;
    std::size_t second = 0U;
    int two_rank = 0;

    friend constexpr bool operator==(PairKey, PairKey) = default;
    friend constexpr bool operator<(PairKey lhs, PairKey rhs) noexcept {
        if (lhs.first != rhs.first)
            return lhs.first < rhs.first;
        if (lhs.second != rhs.second)
            return lhs.second < rhs.second;
        return lhs.two_rank < rhs.two_rank;
    }
};

struct PairComplementKey {
    std::size_t first = 0U;
    std::size_t second = 0U;
    int two_rank = 0;
    int external_particle_delta = 0;

    friend constexpr bool operator==(PairComplementKey, PairComplementKey) = default;
    friend constexpr bool operator<(PairComplementKey lhs, PairComplementKey rhs) noexcept {
        if (lhs.first != rhs.first)
            return lhs.first < rhs.first;
        if (lhs.second != rhs.second)
            return lhs.second < rhs.second;
        if (lhs.two_rank != rhs.two_rank)
            return lhs.two_rank < rhs.two_rank;
        return lhs.external_particle_delta < rhs.external_particle_delta;
    }
};

// One coefficient-bearing product replacing a missing weighted pair on a normal block.
struct NormalPairExpansion {
    PairComplementKey external;
    PairKey internal;
    double coefficient = 0.0;
};

struct SingleComplementKey {
    std::size_t site = 0U;
    int external_particle_delta = 0;
    LocalOperatorKind continuation_kind = LocalOperatorKind::identity;

    friend constexpr bool operator==(SingleComplementKey, SingleComplementKey) = default;
    friend constexpr bool operator<(SingleComplementKey lhs, SingleComplementKey rhs) noexcept {
        if (lhs.site != rhs.site)
            return lhs.site < rhs.site;
        if (lhs.external_particle_delta != rhs.external_particle_delta)
            return lhs.external_particle_delta < rhs.external_particle_delta;
        return lhs.continuation_kind < rhs.continuation_kind;
    }
};

// Immutable, MPS-independent coefficient and transition plan. A solve shares one
// plan across all directional sweeps; only its compact sweep terms remain after construction.
class BoundaryCoefficientPlan {
public:
    BoundaryCoefficientPlan(std::span<const PG> orbital_irreps, std::span<const TaggedTerm> terms,
                            const std::shared_ptr<vm::execution::TaskExecutor>& executor = {});
    [[nodiscard]] std::span<const TaggedTerm> terms() const noexcept;
    [[nodiscard]] OperatorIdentity stored_identity(OperatorIdentity identity) const;
    // Unfiltered, value-free members. Side decisions must use these global keys.
    [[nodiscard]] std::span<const SymbolicMember> global_members(bool right, std::size_t cut) const;
    // The step the global recurrence recorded from every member at `cut`, towards the other
    // end (home thread on first use, like global_members).
    [[nodiscard]] const RecordedStep& global_step(bool right, std::size_t cut) const;

    [[nodiscard]] std::span<const NormalPairExpansion>
    normal_pair_expansions(bool right, std::size_t first) const;
    // Fills the lazy global members and recurrence steps a sweep reads,
    // on the home thread; afterwards any thread may read them.
    void fill_tables() const;

private:
    friend struct StepRecordingAccess;
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace vibemaquis

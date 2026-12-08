#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/symbolic_step.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

// Planned work on operator strings between two states: a string's boundary states carried
// through sites on a PlannedBackend, the ket's blocks in stage 1 of every step and, in a
// transition, the bra's in stage 2; both states padded to one shape first.
namespace vibemaquis::dmrg_detail {

// String `id`'s identity (its Fock-weighted twin with `fock`); string 0 is the root, the identity
// a vacuum carries.
inline constexpr std::uint32_t root_string = 0U;
[[nodiscard]] OperatorIdentity string_identity(std::uint32_t id, bool fock = false);

// Records one step over value-free operators.
class StepBuilder {
public:
    explicit StepBuilder(const BatchedLayout& source);
    [[nodiscard]] std::optional<std::uint32_t> state(const OperatorIdentity& id);
    [[nodiscard]] std::uint32_t apply(std::uint32_t source, LocalOperatorKind kind,
                                      const OperatorClass& quantum, bool occupation);
    [[nodiscard]] std::uint32_t combine(std::vector<std::pair<std::uint32_t, double>> terms,
                                        const OperatorClass& quantum);
    void final(const OperatorIdentity& id, const OperatorClass& quantum, std::uint32_t node);
    [[nodiscard]] RecordedStep take() { return std::move(step_); }
    [[nodiscard]] bool empty() const noexcept { return step_.finals.empty(); }

private:
    std::uint32_t push(SymbolicNode n);
    std::map<OperatorIdentity, std::pair<std::size_t, OperatorClass>> source_;
    std::map<OperatorIdentity, std::uint32_t> state_nodes_;
    RecordedStep step_;
};

// The root string's boundary state at `cut`: the identity on `bond`.
[[nodiscard]] BatchedState string_vacuum(const ReducedIndex& bond, std::size_t cut, bool right);

// Every sector of either index, at the larger reduced dimension.
[[nodiscard]] ReducedIndex union_index(const ReducedIndex& a, const ReducedIndex& b);
// `site` with its bonds enlarged to the supersets `left` and `right`; the new rows and columns
// are zero, so the state it is part of is unchanged.
[[nodiscard]] MpsTensor pad(const MpsTensor& site, const ReducedIndex& left,
                            const ReducedIndex& right);
// Bra and ket padded to the union of their bond shapes, so that both have exactly the same
// index structure (a transition compiles every step for both).
[[nodiscard]] std::pair<std::vector<MpsTensor>, std::vector<MpsTensor>>
common_shapes(std::span<const MpsTensor> bra, std::span<const MpsTensor> ket);

// A boundary state on a backend.
struct PlannedState {
    PlannedHandle values;
    BatchedLayout layout;
};
[[nodiscard]] PlannedState load_state(PlannedBackend& backend, BatchedState state,
                                      std::size_t orbitals);
// `step` of `ket` (site `site`) on `source`, every final kept; with `bra` (the ket's shape), a
// transition. The step owns `source`: moved in, it is released once read (a copied handle keeps
// the caller's state).
[[nodiscard]] PlannedState step_state(PlannedBackend& backend, const RecordedStep& step,
                                      PlannedState source, const MpsTensor& ket,
                                      const MpsTensor* bra, const LocalAlgebra& algebra,
                                      std::size_t site, bool right);
// The root string carried through one site (the identity applied).
[[nodiscard]] RecordedStep carry_root(const BatchedLayout& source);

// <bra|ket> on `backend`: the root string carried left to right through both, padded to one shape
// when their bonds differ; the norm squared when bra and ket are the same sites.
[[nodiscard]] double overlap(PlannedBackend& backend, std::span<const MpsTensor> bra,
                             std::span<const MpsTensor> ket, std::span<const LocalAlgebra> algebra);
[[nodiscard]] double absolute_normalized_overlap(double cross, double bra_norm_squared,
                                                 double ket_norm_squared);
[[nodiscard]] inline bool finite_relative_consistent(double lhs, double rhs,
                                                     double tolerance) noexcept {
    return std::isfinite(lhs) && std::isfinite(rhs) &&
           std::abs(lhs - rhs) <= tolerance * std::max({1.0, std::abs(lhs), std::abs(rhs)});
}

} // namespace vibemaquis::dmrg_detail

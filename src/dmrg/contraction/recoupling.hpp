#pragma once

#include "dmrg/tensor/reduced_tensor.hpp"

#include <array>

namespace vibemaquis {

struct RecouplingKey {
    // ket-left, ket-right, incoming rank, local rank, outgoing rank,
    // bra-left, bra-right. All entries use doubled-spin notation.
    std::array<int, 7> values{};

    friend constexpr bool operator==(RecouplingKey, RecouplingKey) = default;
    friend constexpr auto operator<=>(RecouplingKey, RecouplingKey) = default;
};

// Unit recoupling (3.2) of docs/developer/theory.md §3.2,
// sqrt(d_a d_f d_h d_i) {a b c; d e f; g h i} with b = |a-c| and h = |g-i|,
// evaluated at runtime from the exact libwignernj 9j for any bond spin and
// memoized per thread. Inadmissible triangles are exact zero; operator ranks
// above two and negative labels are rejected.
[[nodiscard]] double unit_recoupling(RecouplingKey key);

namespace detail {
// The standard one-site SU(2) reduced recoupling of an operator between incoming and outgoing
// tensor ranks (doubled spins), scaled by `coefficient`.
[[nodiscard]] double task_recoupling(SpinDescriptor left_rank, SpinDescriptor right_rank,
                                     double coefficient, const SiteOperator& op,
                                     ReducedCharge ket_left, ReducedCharge ket_right,
                                     ReducedCharge bra_left, ReducedCharge bra_right);
} // namespace detail

} // namespace vibemaquis

#pragma once
// Test oracle: the dense host contraction of MPS boundaries over a generic MPO (production runs
// every contraction on the planned engine).

#include "block_contraction.hpp"
#include "dmrg/contraction/recoupling.hpp"
#include "dmrg/tensor/mps.hpp"
#include "mpo.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace vm::execution {
class TaskExecutor;
}

namespace vibemaquis {

// MPO-bond-indexed reduced environment. A block maps the ket bond degeneracy
// space (source) to the bra bond degeneracy space (target).
class Boundary {
public:
    Boundary() = default;
    explicit Boundary(std::size_t mpo_dimension) : blocks_(mpo_dimension) {}

    [[nodiscard]] static Boundary identity(const ReducedIndex& bond, std::size_t mpo_dimension = 1U,
                                           std::size_t active_state = 0U);
    [[nodiscard]] std::size_t mpo_dimension() const noexcept { return blocks_.size(); }
    [[nodiscard]] ReducedBlockMatrix& operator[](std::size_t state) { return blocks_.at(state); }
    [[nodiscard]] const ReducedBlockMatrix& operator[](std::size_t state) const {
        return blocks_.at(state);
    }

private:
    std::vector<ReducedBlockMatrix> blocks_;
};

namespace detail {
// Project-owned standard one-site SU(2) reduced recoupling used by the boundary recurrence and
// the internal factorized two-site compiler.
[[nodiscard]] double task_recoupling(const MpoTensor& mpo, const MpoEntry& edge,
                                     const SiteOperator& op, ReducedCharge ket_left,
                                     ReducedCharge ket_right, ReducedCharge bra_left,
                                     ReducedCharge bra_right);
} // namespace detail

// One boundary recurrence step across a site, serial and deterministic.
[[nodiscard]] Boundary left_boundary_step(const MpsTensor& bra, const MpsTensor& ket,
                                          const Boundary& left, const MpoTensor& mpo,
                                          const LocalAlgebra& algebra);
[[nodiscard]] Boundary right_boundary_step(const MpsTensor& bra, const MpsTensor& ket,
                                           const Boundary& right, const MpoTensor& mpo,
                                           const LocalAlgebra& algebra);

} // namespace vibemaquis

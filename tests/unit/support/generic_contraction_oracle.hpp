#pragma once

// Independent retired generic Hamiltonian action, compiled only by test targets.
#include "dense_contraction.hpp"
#include "environment_factor_oracle.hpp"
#include "two_site_tensor_ops.hpp"

namespace vibemaquis {

// Gate-A independent compiler. Every numerical factor is built directly from
// one-site boundary blocks, LocalAlgebra blocks, ProductBasis slices, and the
// project-owned one-site task_recoupling convention.
class Su2TwoSiteProblem {
public:
    Su2TwoSiteProblem(const TwoSiteTensor& shape, const Boundary& left, const Boundary& right,
                      const MpoTensor& mpo_left, const MpoTensor& mpo_right,
                      const LocalAlgebra& algebra_left, const LocalAlgebra& algebra_right,
                      EnvironmentCompilationControl control = {});
    Su2TwoSiteProblem(TwoSiteTensor&&, const Boundary&, const Boundary&, const MpoTensor&,
                      const MpoTensor&, const LocalAlgebra&, const LocalAlgebra&,
                      EnvironmentCompilationControl = {}) = delete;
    Su2TwoSiteProblem(Su2TwoSiteProblem&&) noexcept;
    Su2TwoSiteProblem& operator=(Su2TwoSiteProblem&&) noexcept;
    Su2TwoSiteProblem(const Su2TwoSiteProblem&) = delete;
    Su2TwoSiteProblem& operator=(const Su2TwoSiteProblem&) = delete;
    ~Su2TwoSiteProblem();

    void apply(const TwoSiteTensor& input, TwoSiteTensor& output) const;
    [[nodiscard]] TwoSiteTensor apply(const TwoSiteTensor& input) const;
    [[nodiscard]] const std::vector<EnvironmentFactor>& contraction_factors() const noexcept {
        return plan_.factors();
    }
    // Private CUDA compilation support: exposes immutable two-site route geometry only.
    [[nodiscard]] const TwoSiteTensor& shape() const noexcept { return *shape_; }
    [[nodiscard]] const std::vector<EnvironmentBlockExtent>& plan_extents() const noexcept {
        return plan_.extents();
    }
    [[nodiscard]] const EnvironmentContractionStatistics& statistics() const noexcept {
        return plan_.statistics();
    }
    [[nodiscard]] std::size_t contraction_scratch_capacity() const noexcept {
        return plan_.scratch_capacity();
    }

private:
    const TwoSiteTensor* shape_ = nullptr;
    EnvironmentContractionPlan plan_;
};

} // namespace vibemaquis

#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/engine.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"
#include "vibemaquis/dmrg.hpp"

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace vibemaquis {

WF compress(const WF& wavefunction, std::size_t bond_dim, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::compression);
    if (bond_dim == 0U)
        throw std::invalid_argument("compression bond_dim must be positive: bond_dim 0");
    const auto snapshot = detail::WFAccess::snapshot(wavefunction);
    if (!snapshot)
        throw std::invalid_argument(
            "compression requires a valid retained wavefunction (bond_dim " +
            vm::base::text(bond_dim) + ")");
    const dmrg_detail::MeasurementLease lease(snapshot.measurement_mutex());
    if (!lease.acquired())
        throw std::runtime_error("wavefunction is already being measured or compression "
                                 "was reentered from a callback");
    const auto* retained = std::get_if<dmrg_detail::Su2RetainedState>(&snapshot.state());
    if (retained == nullptr)
        throw std::invalid_argument("compression requires a retained SU2 state (bond_dim " +
                                    vm::base::text(bond_dim) + ")");

    dmrg_detail::Su2RetainedState state{{}, retained->irreps, retained->target};
    state.sites.reserve(retained->sites.size());
    for (const auto& site : retained->sites) {
        for (const auto& block : site.data().blocks())
            for (std::size_t i = 0U; i < block.values.size(); ++i)
                if (!std::isfinite(block.values.data()[i]))
                    throw std::runtime_error(
                        "compression requires finite wavefunction values: block value " +
                        vm::base::text(i) + " is " + vm::base::text(block.values.data()[i]));
        state.sites.push_back(site.clone());
    }
    dmrg_detail::StateCapture capture{snapshot.metadata(), std::move(state)};
    if (!dmrg_detail::valid_state_capture(capture))
        throw std::invalid_argument("compression requires a valid retained SU2 state (bond_dim " +
                                    vm::base::text(bond_dim) + ")");
    auto& sites = std::get<dmrg_detail::Su2RetainedState>(capture.state).sites;

    std::unique_ptr<vm::execution::TaskExecutor> executor;
    if (const auto threads = vm::execution::resolve_cpu_threads(execution.cpu_threads);
        threads > 1U)
        executor = std::make_unique<vm::execution::TaskExecutor>(threads);
    const vm::linalg::SingleThreadedBlas single_threaded_blas;
    // The truncation SVDs run where the run's would: the engine's devices, or the host lanes.
    auto engine = make_engine(execution);
    const SplitExecution split_on{.executor = executor.get(),
                                  .factorizations = engine->factorization_providers(),
                                  .ranks = vm::execution::world()};
    // Put the orthogonality centre on the first site without truncation. This also
    // handles loaded states and states whose centre was published at either edge.
    for (std::size_t site = sites.size(); site-- > 1U;) {
        auto gauge = sites[site].right_normalize(executor.get());
        sites[site - 1U].absorb_right_gauge(gauge, executor.get());
    }
    // Each bond is truncated once. Zero cutoff keeps all positive Schmidt values
    // that fit under the cap, rather than imposing an additional error threshold.
    for (std::size_t bond = 0U; bond + 1U < sites.size(); ++bond) {
        const TwoSiteTensor pair(sites[bond], sites[bond + 1U]);
        auto split = pair.split_l2r({.maximum = bond_dim}, split_on);
        sites[bond] = std::move(split.left);
        sites[bond + 1U] = std::move(split.right);
    }
    // The left-canonical prefix makes the last tensor's Frobenius norm the
    // physical norm, including for a non-singlet target.
    const auto norm = sites.back().norm();
    if (!std::isfinite(norm) || !(norm > 0.0))
        throw std::runtime_error(
            "compression produced a nonfinite or zero-norm wavefunction: norm " +
            vm::base::text(norm) + ", bond_dim " + vm::base::text(bond_dim));
    sites.back().scale(1.0 / norm);
    capture.metadata.norm_squared = 1.0;
    // The copy is a different state: the source's energy and convergence do not describe it.
    capture.metadata.energy.reset();
    capture.metadata.converged.reset();
    auto result = detail::WFAccess::make(std::move(capture));
    {
        dmrg_detail::OperationRegion cleanup_region(OperationPhase::cleanup);
        engine.reset();
        executor.reset();
    }
    return result;
}

} // namespace vibemaquis

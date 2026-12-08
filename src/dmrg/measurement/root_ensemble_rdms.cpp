#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/measurement/dense_rdm_tensor_access.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/support/weights.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {
namespace {
struct Ensemble {
    std::size_t norbitals = 0U;
    measurement_detail::RDMValues values;
};

// The weighted sum of the requested dense G1 (`ranks` bit 0) and G2 (bit 1) over the roots of
// positive weight, measured in one sweep under one group lease.
Ensemble measure(const DMRGResult& result, std::span<const double> weights, unsigned ranks,
                 const Execution& execution) {
    const auto nroots = result.roots.size();
    if (!published(result.status) || nroots == 0U)
        throw std::runtime_error(
            "root ensemble RDM measurement requires published roots: " + vm::base::text(nroots) +
            " roots, result status not published or no roots");
    constexpr double root_order_tolerance = 1.0e-9;
    for (std::size_t root = 0U; root < nroots; ++root) {
        const auto& current = result.roots[root];
        if (!published(current.status) || current.root_index != root || !current.energy ||
            !std::isfinite(*current.energy) || !current.wf || !current.wf->valid() ||
            (root != 0U &&
             *current.energy + root_order_tolerance < *result.roots[root - 1U].energy))
            throw std::runtime_error(
                "DMRGResult does not own every valid ordered root WF: root " +
                vm::base::text(root) + " has root_index " + vm::base::text(current.root_index) +
                ", energy " +
                (current.energy ? vm::base::text(*current.energy) : std::string("unset")) +
                ", wavefunction " + (current.wf && current.wf->valid() ? "valid" : "missing") +
                ", published " + (published(current.status) ? "yes" : "no"));
    }
    std::vector<double> normalized{1.0};
    if (nroots == 1U) {
        if (!weights.empty() &&
            (weights.size() != 1U || !std::isfinite(weights.front()) || !(weights.front() > 0.0)))
            throw std::invalid_argument("single-root ensemble RDM weight is invalid: got " +
                                        vm::base::text(weights.size()) + " weights" +
                                        (weights.size() == 1U
                                             ? " (value " + vm::base::text(weights.front()) + ")"
                                             : std::string(", expected one")) +
                                        ", the weight must be finite and positive");
    } else {
        if (result.symmetry != Sym::su2)
            throw std::runtime_error("multi-root ensemble RDM measurement requires SU2 roots: " +
                                     vm::base::text(nroots) + " roots with symmetry " +
                                     std::string(to_string(result.symmetry)));
        if ((result.excited_method == MultiRootMethod::state_avg &&
             result.weights.size() != nroots) ||
            (result.excited_method == MultiRootMethod::sequential && !result.weights.empty()) ||
            (result.excited_method != MultiRootMethod::state_avg &&
             result.excited_method != MultiRootMethod::sequential))
            throw std::runtime_error(
                "DMRGResult multi-root method or optimizer weights are invalid: method " +
                std::string(to_string(result.excited_method)) + " with " +
                vm::base::text(result.weights.size()) + " optimizer weights for " +
                vm::base::text(nroots) + " roots");
        if (result.excited_method == MultiRootMethod::state_avg) {
            double sum = 0.0;
            for (double weight : result.weights) {
                if (!std::isfinite(weight) || !(weight > 0.0))
                    throw std::runtime_error(
                        "DMRGResult state-average optimizer weights are invalid: weight " +
                        vm::base::text(weight) + " must be finite and positive");
                sum += weight;
            }
            if (!std::isfinite(sum) ||
                std::abs(sum - 1.0) > 64.0 * std::numeric_limits<double>::epsilon())
                throw std::runtime_error(
                    "DMRGResult state-average optimizer weights are invalid: sum " +
                    vm::base::text(sum) + ", expected 1");
            if (weights.empty())
                weights = result.weights;
        }
        if (!weights.empty() && weights.size() != nroots)
            throw std::invalid_argument(
                "root ensemble RDM weight count does not match the state set: " +
                vm::base::text(weights.size()) + " weights for " + vm::base::text(nroots) +
                " roots");
        try {
            normalized = dmrg_detail::normalize_weights(weights, nroots,
                                                        dmrg_detail::WeightSupport::nonnegative);
        } catch (const dmrg_detail::WeightError& error) {
            using dmrg_detail::WeightFailure;
            const auto failure = error.failure();
            throw std::invalid_argument(
                std::string(failure == WeightFailure::value
                                ? "root ensemble RDM weights must be finite and nonnegative"
                            : failure == WeightFailure::support
                                ? "root ensemble RDM weights must have positive support"
                            : failure == WeightFailure::underflow
                                ? "root ensemble RDM normalized weight underflowed to zero"
                                : "root ensemble RDM weight normalization failed") +
                ": " + vm::base::text(weights.size()) + " weights for " + vm::base::text(nroots) +
                " roots");
        }
    }
    std::vector<detail::WFAccess::Snapshot> snapshots;
    std::vector<std::mutex*> owners;
    snapshots.reserve(nroots);
    owners.reserve(nroots);
    const dmrg_detail::WFMetadata* common_metadata = nullptr;
    const dmrg_detail::Su2RetainedState* common_state = nullptr;
    for (std::size_t root = 0U; root < nroots; ++root) {
        const auto& snapshot =
            snapshots.emplace_back(detail::WFAccess::snapshot(*result.roots[root].wf));
        const auto* metadata = snapshot ? &snapshot.metadata() : nullptr;
        const auto* su2 =
            snapshot ? std::get_if<dmrg_detail::Su2RetainedState>(&snapshot.state()) : nullptr;
        if (!snapshot || su2 == nullptr || metadata->symmetry != Sym::su2 ||
            metadata->norbitals == 0U || !std::isfinite(metadata->norm_squared) ||
            metadata->norm_squared <= 0.0)
            throw std::runtime_error("root ensemble RDM set contains an invalid SU2 root: root " +
                                     vm::base::text(root) + " (valid snapshot " +
                                     (snapshot ? "yes" : "no") + ", SU2 retained state " +
                                     (su2 != nullptr ? "yes" : "no") + ")");
        auto* owner = &snapshot.measurement_mutex();
        if (std::find(owners.begin(), owners.end(), owner) != owners.end())
            throw std::runtime_error("root ensemble RDM root owners are not unique: root " +
                                     vm::base::text(root) +
                                     " shares its wavefunction state with an earlier root");
        if (common_metadata == nullptr) {
            common_metadata = metadata;
            common_state = su2;
        } else if (!dmrg_detail::same_wavefunction_layout(*common_metadata, *metadata) ||
                   !(common_state->target == su2->target) || common_state->irreps != su2->irreps)
            throw std::runtime_error("root ensemble RDM root layouts are inconsistent: root " +
                                     vm::base::text(root) +
                                     " differs from root 0 in orbitals, orbital order, irreps or "
                                     "target state");
        owners.push_back(owner);
    }

    std::vector<measurement_detail::SweepPair> supported;
    std::vector<std::mutex*> mutexes;
    std::vector<double> scale;
    for (std::size_t root = 0U; root < nroots; ++root)
        if (normalized[root] > 0.0) {
            supported.push_back({&snapshots[root].owner(), &snapshots[root].owner()});
            mutexes.push_back(owners[root]);
            scale.push_back(normalized[root]);
        }
    dmrg_detail::MeasurementGroupLease lease(mutexes);
    if (!lease.acquired())
        throw std::runtime_error("one or more wavefunctions are already being measured or "
                                 "measurement was reentered from a callback: " +
                                 vm::base::text(mutexes.size()) + " wavefunctions in the group");
    auto measured = measurement_detail::rdm_densities(supported, ranks, false, {}, execution, true);

    Ensemble out{common_metadata->norbitals, std::move(measured.front())};
    for (auto* values : {&out.values.rdm1, &out.values.rdm2})
        for (double& value : *values)
            value *= scale.front();
    for (std::size_t i = 1U; i < measured.size(); ++i) {
        const std::array<std::pair<std::vector<double>*, const std::vector<double>*>, 2> ranks_of{
            {{&out.values.rdm1, &measured[i].rdm1}, {&out.values.rdm2, &measured[i].rdm2}}};
        for (const auto& [destination, source] : ranks_of)
            for (std::size_t element = 0U; element < destination->size(); ++element)
                (*destination)[element] =
                    std::fma(scale[i], (*source)[element], (*destination)[element]);
    }
    return out;
}
} // namespace

DenseRDMTensor rdm1(const DMRGResult& result, std::span<const double> weights,
                    const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    auto measured = measure(result, weights, 1U, execution);
    return detail::DenseRDMTensorAccess::make(std::move(measured.values.rdm1), measured.norbitals,
                                              1U);
}

DenseRDMTensor rdm2(const DMRGResult& result, std::span<const double> weights,
                    const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    auto measured = measure(result, weights, 2U, execution);
    return detail::DenseRDMTensorAccess::make(std::move(measured.values.rdm2), measured.norbitals,
                                              2U);
}

RDM12 rdm12(const DMRGResult& result, std::span<const double> weights, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    auto measured = measure(result, weights, 3U, execution);
    return {
        detail::DenseRDMTensorAccess::make(std::move(measured.values.rdm1), measured.norbitals, 1U),
        detail::DenseRDMTensorAccess::make(std::move(measured.values.rdm2), measured.norbitals,
                                           2U)};
}

} // namespace vibemaquis

#include "dmrg/roots/root_publication.hpp"
#include "base/text.hpp"

#include "dmrg/support/errors.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <limits>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis {
namespace {

using dmrg_detail::StateCapture;
using dmrg_detail::Su2RetainedState;

void validate_capture(const StateCapture& capture, std::size_t root) {
    if (const auto defect = dmrg_detail::state_capture_defect(capture))
        throw std::invalid_argument("multi-root " + std::string(*defect) + ": root " +
                                    vm::base::text(root));
}

void validate_weights(MultiRootMethod method, std::span<const double> weights, std::size_t nroots) {
    if ((method == MultiRootMethod::state_avg && weights.size() != nroots) ||
        (method != MultiRootMethod::state_avg && !weights.empty()))
        throw std::invalid_argument(
            "invalid multi-root optimizer weights: " + vm::base::text(weights.size()) +
            " weights for " + vm::base::text(nroots) + " roots, method " +
            (method == MultiRootMethod::state_avg ? "state_avg" : "not state_avg") +
            " (state_avg needs one weight per root, other methods none)");
    double sum = 0.0;
    for (std::size_t root = 0U; root < weights.size(); ++root) {
        const double weight = weights[root];
        if (!std::isfinite(weight) || !(weight > 0.0))
            throw std::invalid_argument("invalid multi-root optimizer weights: weight " +
                                        vm::base::text(root) + " is " + vm::base::text(weight) +
                                        ", expected finite and positive");
        sum += weight;
    }
    if (method == MultiRootMethod::state_avg &&
        (!std::isfinite(sum) ||
         std::abs(sum - 1.0) > 64.0 * std::numeric_limits<double>::epsilon()))
        throw std::invalid_argument("invalid multi-root optimizer weights: sum is " +
                                    vm::base::text(sum) + ", expected 1 within 64 epsilon");
}

void validate_candidate(MultiRootMethod method, const std::vector<StateCapture>& captures,
                        const std::vector<RootResult>& roots, double root_order_tolerance,
                        std::span<const double> weights) {
    if (method != MultiRootMethod::sequential && method != MultiRootMethod::state_avg)
        throw std::invalid_argument(
            "invalid multi-root publication method: " + vm::base::text(static_cast<int>(method)) +
            ", expected sequential or state_avg");
    if (!std::isfinite(root_order_tolerance) || root_order_tolerance < 0.0)
        throw std::invalid_argument(
            "multi-root root-order tolerance is invalid: " + vm::base::text(root_order_tolerance) +
            ", expected finite and nonnegative");
    if (captures.empty() || captures.size() != roots.size())
        throw std::invalid_argument("multi-root publication cardinality is inconsistent: " +
                                    vm::base::text(captures.size()) + " captures, " +
                                    vm::base::text(roots.size()) + " root results");
    validate_weights(method, weights, roots.size());
    for (std::size_t root = 0U; root < captures.size(); ++root) {
        validate_capture(captures[root], root);
        if (root != 0U) {
            if (!dmrg_detail::same_wavefunction_layout(captures.front().metadata,
                                                       captures[root].metadata))
                throw std::invalid_argument("multi-root root metadata layouts differ: root " +
                                            vm::base::text(root) + " against root 0");
            const auto& first = std::get<Su2RetainedState>(captures.front().state);
            const auto& current = std::get<Su2RetainedState>(captures[root].state);
            if (!(first.target == current.target) || first.irreps != current.irreps)
                throw std::invalid_argument("multi-root root sectors differ: root " +
                                            vm::base::text(root) + " against root 0");
            for (std::size_t site = 0U; site < first.sites.size(); ++site)
                if (!detail::same_index(first.sites[site].physical_index(),
                                        current.sites[site].physical_index()))
                    throw std::invalid_argument("multi-root root local layouts differ: root " +
                                                vm::base::text(root) + " against root 0, site " +
                                                vm::base::text(site));
        }
        const auto& result = roots[root];
        if (result.objective_kind != RootObjective::physical &&
            result.objective_kind != RootObjective::constrained &&
            result.objective_kind != RootObjective::state_avg)
            throw std::invalid_argument("unsupported multi-root objective in publication: root " +
                                        vm::base::text(root) + ", objective kind " +
                                        vm::base::text(static_cast<int>(result.objective_kind)));
        if (result.root_index != root || !published(result.status))
            throw std::invalid_argument(
                "multi-root root diagnostic is inconsistent: position " + vm::base::text(root) +
                " holds root_index " + vm::base::text(result.root_index) + ", status " +
                vm::base::text(static_cast<int>(result.status)) + " (must be published)");
        if (!result.energy)
            throw std::invalid_argument("published multi-root root has no physical energy: root " +
                                        vm::base::text(root));
        const double energy = *result.energy;
        if (!std::isfinite(energy))
            throw std::invalid_argument("multi-root physical energy is nonfinite: root " +
                                        vm::base::text(root) + " energy " + vm::base::text(energy));
        if (root != 0U && energy + root_order_tolerance < *roots[root - 1U].energy)
            throw std::invalid_argument(
                "multi-root physical energies are nonmonotone: root " + vm::base::text(root) +
                " energy " + vm::base::text(energy) + " is below root " +
                vm::base::text(root - 1U) + " energy " + vm::base::text(*roots[root - 1U].energy) +
                " by more than tolerance " + vm::base::text(root_order_tolerance));
        if (!result.norm || !std::isfinite(*result.norm) || *result.norm <= 0.0)
            throw std::invalid_argument("multi-root diagnostic norm is invalid: root " +
                                        vm::base::text(root) +
                                        (result.norm ? " norm " + vm::base::text(*result.norm)
                                                     : std::string(" has no norm")) +
                                        ", expected finite and positive");
    }
}

void validate_wavefunctions(const std::vector<WF>& wavefunctions) {
    const dmrg_detail::WFMetadata* common = nullptr;
    const Su2RetainedState* common_state = nullptr;
    std::vector<std::mutex*> owners;
    owners.reserve(wavefunctions.size());
    for (std::size_t index = 0U; index < wavefunctions.size(); ++index) {
        const auto& wavefunction = wavefunctions[index];
        const auto snapshot = detail::WFAccess::snapshot(wavefunction);
        const auto* metadata = snapshot ? &snapshot.metadata() : nullptr;
        const auto* state = snapshot ? std::get_if<Su2RetainedState>(&snapshot.state()) : nullptr;
        if (!snapshot || metadata == nullptr || state == nullptr || metadata->symmetry != Sym::su2)
            throw std::invalid_argument("multi-root wavefunction construction failed: root " +
                                        vm::base::text(index) + ", snapshot " +
                                        (snapshot ? "valid" : "invalid") + ", SU(2) state " +
                                        (state != nullptr ? "present" : "missing"));
        if (common == nullptr) {
            common = metadata;
            common_state = state;
        } else if (!dmrg_detail::same_wavefunction_layout(*common, *metadata) ||
                   common_state == nullptr || !(common_state->target == state->target) ||
                   common_state->irreps != state->irreps) {
            throw std::invalid_argument("multi-root root layouts differ: root " +
                                        vm::base::text(index) + " against root 0");
        }
        auto* owner = &snapshot.measurement_mutex();
        if (std::find(owners.begin(), owners.end(), owner) != owners.end())
            throw std::invalid_argument("multi-root root owners are not unique: root " +
                                        vm::base::text(index) +
                                        " shares a measurement owner with an earlier root");
        owners.push_back(owner);
    }
}

} // namespace

namespace detail {

void RootPublication::publish(DMRGResult& output, std::vector<dmrg_detail::StateCapture> captures,
                              double root_order_tolerance) {
    output.status = Status::runtime_failed;
    for (auto& root : output.roots)
        root.wf.reset();
    output.message.clear();
    {
        validate_candidate(output.excited_method, captures, output.roots, root_order_tolerance,
                           output.weights);
        std::vector<WF> wavefunctions;
        wavefunctions.reserve(captures.size());
        for (std::size_t root = 0U; root < captures.size(); ++root) {
            auto& capture = captures[root];
            capture.metadata.energy = output.roots[root].energy;
            capture.metadata.converged = succeeded(output.roots[root].status);
            capture.metadata.root = root;
            auto wavefunction = WFAccess::make(std::move(capture));
            if (!wavefunction.valid())
                throw std::invalid_argument("multi-root wavefunction construction failed: root " +
                                            vm::base::text(root) + " from the capture");
            wavefunctions.push_back(std::move(wavefunction));
        }
        validate_wavefunctions(wavefunctions);
        for (std::size_t root = 0U; root < output.roots.size(); ++root)
            output.roots[root].wf = std::move(wavefunctions[root]);
        // Converged when every root is; a root stopped at max_sweeps makes the run's status.
        const bool converged = std::all_of(output.roots.begin(), output.roots.end(),
                                           [](const auto& root) { return succeeded(root.status); });
        output.message = converged ? "multi-root roots reported"
                                   : "multi-root roots reported; a root stopped at max_sweeps";
        output.status = converged ? Status::converged : Status::max_sweeps;
    }
}

} // namespace detail
} // namespace vibemaquis

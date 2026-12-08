#include "base/gaussian.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/engine.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/roots/root_publication.hpp"
#include "dmrg/run/multi_root_engine.hpp"
#include "dmrg/run/preflight.hpp"
#include "dmrg/run/su2_sweep_driver.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "io/result_record.hpp"
#include "vibemaquis/dmrg.hpp"
#include "vibemaquis/progress.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

// Gaussian entries seeded by seed, sweep and bond.
TwoSiteTensor seeded_normal_like(const TwoSiteTensor& shape, std::uint64_t seed, std::size_t sweep,
                                 std::size_t bond) {
    auto engine = dmrg_detail::bond_engine(seed, sweep, bond);
    auto result = shape.zero_like();
    for (auto& block : result.data().blocks())
        for (std::size_t index = 0U; index < block.values.size(); ++index)
            block.values.data()[index] = vm::base::standard_normal(engine);
    return result;
}

using Clock = std::chrono::steady_clock;
using dmrg_detail::LocalConvergenceError;
using dmrg_detail::ValidationError;

std::vector<MpsTensor> materialize(std::span<const MpsTensor> common, const MpsTensor& center,
                                   std::size_t center_site) {
    std::vector<MpsTensor> state;
    state.reserve(common.size());
    for (std::size_t site = 0U; site < common.size(); ++site) {
        state.push_back(site == center_site ? center.clone() : common[site].clone());
    }
    return state;
}

void canonicalize_for_publication(std::vector<MpsTensor>& state) {
    for (std::size_t bond = 0U; bond + 1U < state.size(); ++bond) {
        const TwoSiteTensor pair(state[bond], state[bond + 1U]);
        auto split =
            pair.split_l2r({.maximum = reduced_bond_dimension(state[bond].right_index()),
                            .discarded_weight_cutoff = std::numeric_limits<double>::denorm_min()});
        state[bond] = std::move(split.left);
        state[bond + 1U] = std::move(split.right);
    }
}

class StateAvgLocalStrategy final : public dmrg_detail::Su2LocalStrategy {
public:
    StateAvgLocalStrategy(std::span<MpsTensor> common, std::vector<MpsTensor>& centers,
                          std::vector<TwoSiteTensor>& initial_pairs,
                          std::span<const double> weights, std::span<const LocalAlgebra> algebra,
                          bool restarted, std::size_t sweep_origin)
        : common_(common), centers_(centers), initial_pairs_(initial_pairs), weights_(weights),
          algebra_(algebra), restarted_(restarted), sweep_origin_(sweep_origin),
          endpoint_energies_(weights.size()) {}
    dmrg_detail::SweepCapabilities capabilities() const override { return {true, true, true}; }
    const TwoSiteTensor& merge(std::size_t sweep, std::size_t first, bool rightward) override {
        pairs_.clear();
        pairs_.reserve(weights_.size());
        const bool fresh = !restarted_ && sweep == 0U && first == 0U;
        if (fresh)
            pairs_ = std::move(initial_pairs_);
        else {
            for (const auto& center : centers_)
                if (rightward)
                    pairs_.emplace_back(center, common_[first + 1U]);
                else
                    pairs_.emplace_back(common_[first], center);
            common_[rightward ? first : first + 1U] = centers_.front().clone();
        }
        return pairs_.front();
    }
    std::vector<std::vector<double>> initial(const Su2PairCoupledBasis& basis) override {
        return from_sequential(basis, pairs_);
    }
    std::vector<double> probe_initial(const Su2PairCoupledBasis& basis, std::uint64_t seed,
                                      std::size_t sweep, std::size_t first) override {
        const auto start = seeded_normal_like(pairs_.front(), seed, sweep, first);
        std::vector<double> result(basis.scalar_size());
        basis.from_sequential(start, result);
        return result;
    }
    std::vector<std::vector<double>> retry_initial(const Su2PairCoupledBasis& basis,
                                                   const BatchedSolve& solved,
                                                   std::vector<double> probe) override {
        auto vectors = to_sequential(basis, solved.solved.eigenvectors);
        auto vector = pairs_.front().clone();
        basis.to_sequential(probe, vector);
        vectors.back() = std::move(vector);
        return from_sequential(basis, vectors);
    }
    void solution(const Su2PairCoupledBasis& basis, BatchedSolve& solved) override {
        density_.reset();
        solutions_ = to_sequential(basis, solved.solved.eigenvectors);
    }
    void white(PlannedSweep& sweep, const Su2PairCoupledBasis&, const BatchedSolve&, bool rightward,
               double weight) override {
        density_.emplace(sweep.density(solutions_, weights_, weight, rightward));
    }
    void split(const Su2PairCoupledBasis&, const BatchedSolve&, bool rightward,
               const TruncationLimits& limits, SplitExecution execution,
               double tolerance) override {
        try {
            split_ = TwoSiteTensor::split_state_avg(
                solutions_, weights_,
                rightward ? SplitDirection::left_to_right : SplitDirection::right_to_left, limits,
                tolerance, execution, density_ ? &*density_ : nullptr);
        } catch (const std::invalid_argument& error) {
            throw ValidationError(error.what());
        }
    }
    const SplitTiming& split_timing() const override { return split_.timing; }
    void gauge(std::size_t first, bool rightward, SplitExecution, bool) override {
        if (rightward)
            common_[first] = split_.left.front().clone();
        else
            common_[first + 1U] = split_.right.front().clone();
        centers_.clear();
        centers_.reserve(weights_.size());
        for (const auto& center : rightward ? split_.right : split_.left)
            centers_.push_back(center.clone());
    }
    void endpoint(dmrg_detail::Su2SweepRoute& route, std::size_t first, bool rightward,
                  const Su2PairCoupledBasis& basis) override {
        for (std::size_t root = 0U; root < weights_.size(); ++root) {
            const auto value =
                route.pair_expectation(rightward ? common_[first] : centers_[root],
                                       rightward ? centers_[root] : common_[first + 1U], basis);
            endpoint_energies_[root] = value.expectation / value.norm_squared;
        }
    }
    void advanced(std::size_t, bool) override {}
    void finish_update() override {
        pairs_.clear();
        solutions_.clear();
        split_ = {};
    }
    dmrg_detail::SweepTruncation truncation(std::size_t root) const override {
        return {split_.shared_truncation.bond_dimension, split_.discarded_weights[root],
                split_.discarded_fractions[root], split_.shared_truncation.maximum_limited,
                split_.shared_truncation.capacity_discarded_weight};
    }
    std::size_t retained_full_dimension(bool rightward) const override {
        return full_bond_dimension(rightward ? split_.left.front().right_index()
                                             : split_.right.front().left_index());
    }
    dmrg_detail::SweepMeasurement measure(dmrg_detail::Su2SweepRoute&,
                                          double core_energy) override {
        dmrg_detail::SweepMeasurement result;
        for (std::size_t root = 0U; root < endpoint_energies_.size(); ++root) {
            const double energy = endpoint_energies_[root];
            if (!std::isfinite(energy))
                throw std::runtime_error("state-averaged sweep contraction is invalid: root " +
                                         vm::base::text(root) + " endpoint energy " +
                                         vm::base::text(energy));
            result.energies.push_back(energy + core_energy);
        }
        return result;
    }
    double checkpoint_state(std::size_t next_sweep, const dmrg_detail::SweepDriverState& state,
                            dmrg_detail::ChkpRuntime& runtime) override {
        const auto endpoint =
            dmrg_detail::sweep_rightward(next_sweep, sweep_origin_) ? 0U : common_.size() - 1U;
        common_[endpoint] = centers_.front().clone();
        // Only the writing rank checkpoints: on a rank-local host engine, not the run's.
        const auto norm2 = dmrg_detail::overlap(*make_engine({}), common_, common_, algebra_);
        auto& section = *runtime.roots;
        section.centers = centers_;
        section.center_site = endpoint;
        section.energies = state.energies;
        return norm2;
    }

private:
    std::vector<std::vector<double>> from_sequential(const Su2PairCoupledBasis& basis,
                                                     std::span<const TwoSiteTensor> pairs) const {
        std::vector<std::vector<double>> result;
        result.reserve(pairs.size());
        for (const auto& pair : pairs) {
            result.emplace_back(basis.scalar_size());
            basis.from_sequential(pair, result.back());
        }
        return result;
    }
    std::vector<TwoSiteTensor> to_sequential(const Su2PairCoupledBasis& basis,
                                             std::span<const std::vector<double>> vectors) const {
        std::vector<TwoSiteTensor> result;
        result.reserve(vectors.size());
        for (const auto& values : vectors) {
            auto vector = pairs_.front().clone();
            basis.to_sequential(values, vector);
            result.push_back(std::move(vector));
        }
        return result;
    }
    std::span<MpsTensor> common_;
    std::vector<MpsTensor>& centers_;
    std::vector<TwoSiteTensor>& initial_pairs_;
    std::span<const double> weights_;
    std::span<const LocalAlgebra> algebra_;
    bool restarted_;
    std::size_t sweep_origin_;
    std::vector<double> endpoint_energies_;
    std::vector<TwoSiteTensor> pairs_, solutions_;
    StateAvgSplitResult split_;
    std::optional<ReducedBlockMatrix> density_;
};

} // namespace

void dmrg_detail::solve_state_avg(const Su2PreparedDMRG& prepared, const DMRGOpts& opts,
                                  RootSetControl& root_control, RunContext execution,
                                  DMRGResult& output, bool warmup,
                                  std::optional<std::size_t> initial_bond_dim) {
    const auto started = root_control.started();
    auto& runtime = *execution.chkp;
    auto* phase_timing = execution.phase_timing;
    auto weights = output.weights;
    std::vector<StateCapture> states;
    if (phase_timing != nullptr)
        phase_timing->preparation = prepared.timing();
    const std::size_t nroots = opts.nroots;
    if (prepared.physical().size() < 2U)
        throw ValidationError("state-averaged optimization requires at least two sites: " +
                              vm::base::text(prepared.physical().size()) + " given");
    if (runtime.options != nullptr || runtime.result_commit || opts.init_method == InitMethod::chkp)
        dmrg_detail::begin_chkp_session(runtime, opts, prepared.integrals(), prepared.irreps(),
                                        prepared.target(), execution.initial_checkpoint,
                                        {.method = dmrg_detail::CheckpointMethod::state_avg,
                                         .nroots = nroots,
                                         .weights = weights});
    runtime.record.input = output.input;
    runtime.record.checkpoint_fallback_reason = output.checkpoint_fallback_reason;
    if (runtime.restart)
        output.restart = runtime.restart->kind;
    // A restart continues from the common sites and every root's centre after its last
    // completed sweep; with other integrals they start a new run in their stored direction.
    auto* restart = runtime.restart ? &*runtime.restart : nullptr;
    const bool continued = restart != nullptr && restart->kind == RestartKind::continued;
    const std::size_t first_sweep = restart == nullptr ? 0U : restart->next_sweep;
    const std::size_t sweep_origin = runtime.sweep_origin;

    dmrg_detail::OperationRegion setup_region(OperationPhase::solve_setup);
    const auto setup_started = Clock::now();
    auto common =
        restart == nullptr
            ? initialize_canonical_mps(prepared.physical(), prepared.target(),
                                       initial_bond_dim.value_or(opts.max_bond_dims.front()), 0U,
                                       execution.seed, prepared.init_occ(), prepared.topology())
            : std::move(std::get<dmrg_detail::Su2RetainedState>(restart->capture.state).sites);

    const std::size_t length = common.size();
    std::vector<TwoSiteTensor> initial_pairs;
    initial_pairs.reserve(nroots);
    if (restart == nullptr)
        initial_pairs.emplace_back(common[0], common[1]);
    for (std::size_t root = 1U; restart == nullptr && root < nroots; ++root) {
        std::vector<MpsTensor> seeded;
        {
            seeded = initialize_canonical_mps(prepared.physical(), prepared.target(),
                                              initial_bond_dim.value_or(opts.max_bond_dims.front()),
                                              0U, dmrg_detail::root_seed(execution.seed, root),
                                              prepared.init_occ(), prepared.topology());
        }

        initial_pairs.emplace_back(seeded[0], seeded[1]);
    }
    std::vector<MpsTensor> centers;
    if (restart != nullptr) {
        auto& roots = *restart->roots;
        const auto endpoint =
            dmrg_detail::sweep_rightward(first_sweep, sweep_origin) ? 0U : length - 1U;
        if (!at_sweep_endpoint(roots.center_site, common.size()) || roots.center_site != endpoint)
            throw ValidationError(
                "state-averaged checkpoint centre is not at its sweep's end: centre site " +
                vm::base::text(roots.center_site) + ", expected " + vm::base::text(endpoint));
        centers = std::move(roots.centers);
    }
    const double mps_seconds = std::chrono::duration<double>(Clock::now() - setup_started).count();

    const auto algebra = prepared.algebra();
    const auto& executor = prepared.executor();
    const auto& plan = prepared.coefficient_plan();
    // The boundary-operator bond dimensions, computed beside the setup.
    dmrg_detail::Preflight preflight;
    preflight.start(plan, prepared.irreps(), prepared.terms(), executor->nlanes());
    // A restart that converged or used its sweeps needs no boundaries.
    std::optional<dmrg_detail::Su2SweepRoute> route;
    if ((restart == nullptr || !restart->converged) && first_sweep < opts.max_sweeps)
        route.emplace(common, plan, prepared.irreps(), prepared.terms(), executor, opts, execution,
                      dmrg_detail::sweep_rightward(first_sweep, sweep_origin));

    output.roots.resize(nroots);
    for (std::size_t root = 0U; root < nroots; ++root) {
        auto& result = output.roots[root];
        result.root_index = root;
        if (continued)
            result.energy = restart->roots->energies[root];
        result.objective_kind = RootObjective::state_avg;
        result.local_niterations = 0U;
        result.updates.reserve(opts.max_sweeps * (length - 1U));
        result.sweeps.reserve(opts.max_sweeps);
    }
    root_control.emit(StateAvgBeginProgress{});
    root_control.emit(dmrg_detail::progress_preflight_complete(length, preflight.dimensions()));
    if (phase_timing != nullptr) {
        phase_timing->updates.reserve(opts.max_sweeps * (length - 1U));
        dmrg_detail::accumulate_setup(
            phase_timing->setup,
            {.mps_wall_seconds = mps_seconds,
             .initial_boundary_wall_seconds = route ? route->initial_boundary_seconds() : 0.0,
             .device_wall_seconds = route ? route->device_seconds() : 0.0,
             .preflight_prepare_wall_seconds = preflight.prepare_seconds(),
             .preflight_wall_seconds = preflight.seconds(),
             .preflight_wait_seconds = preflight.wait_seconds(),
             .total_wall_seconds =
                 std::chrono::duration<double>(Clock::now() - setup_started).count(),
             .segment_seconds = route ? route->setup_segments() : dmrg_detail::SegmentSeconds{},
             .cuda = route ? route->setup_report() : std::nullopt});
    }

    dmrg_detail::SweepDriverState sweep_state;
    sweep_state.root_energies.resize(nroots);
    sweep_state.energies.resize(nroots, 0.0);
    if (continued) {
        sweep_state.objectives.previous = restart->previous_energy;
        sweep_state.objectives.earlier = restart->earlier_energy;
        sweep_state.energies = restart->roots->energies;
        const auto earlier = vm::io::earlier_root_energies(restart->result_record);
        for (std::size_t root = 0U; root < nroots; ++root) {
            sweep_state.root_energies[root].previous = sweep_state.energies[root];
            if (root < earlier.size())
                sweep_state.root_energies[root].earlier = earlier[root];
        }
        sweep_state.converged = restart->converged;
        sweep_state.final_direction = dmrg_detail::sweep_rightward(first_sweep, sweep_origin)
                                          ? SweepDirection::right_to_left
                                          : SweepDirection::left_to_right;
        sweep_state.stability = restart->stability;
    }
    if (opts.stability_check)
        for (auto& root : output.roots)
            root.instabilities = sweep_state.stability.instabilities;
    StateAvgLocalStrategy local(common, centers, initial_pairs, weights, algebra,
                                restart != nullptr, sweep_origin);
    dmrg_detail::SweepDriver{.prepared = prepared,
                             .opts = opts,
                             .progress = root_control,
                             .execution = execution,
                             .sites = common,
                             .roots = output.roots,
                             .route = route ? &*route : nullptr,
                             .local = local,
                             .publication = dmrg_detail::SweepPublication::state_avg,
                             .first_sweep = first_sweep,
                             .sweep_origin = sweep_origin,
                             .started = started,
                             .weights = weights,
                             .warmup = warmup}
        .run(sweep_state);
    const auto& energies = sweep_state.energies;
    const auto final_direction = sweep_state.final_direction;
    const bool provisional = sweep_state.converged;
    if (warmup) {
        WarmupResult record;
        record.bond_dim = opts.max_bond_dims.front();
        record.selected_root = static_cast<std::size_t>(
            std::min_element(energies.begin(), energies.end()) - energies.begin());
        for (std::size_t sweep = 0U; sweep < output.roots.front().sweeps.size(); ++sweep) {
            WarmupSweep trace;
            trace.sweep_index = sweep;
            trace.wall_seconds = output.roots.front().sweeps[sweep].wall_seconds;
            for (const auto& root : output.roots)
                trace.energies.push_back(root.sweeps[sweep].energy);
            record.sweeps.push_back(std::move(trace));
        }
        const auto site = final_direction == SweepDirection::left_to_right ? length - 1U : 0U;
        // All other sites are common isometries. Normalize only the chosen center; retain
        // every bond basis and tensor extent from the warm-up, without another split.
        auto state = materialize(common, centers[record.selected_root], site);
        const double norm2 = dmrg_detail::overlap(execution.engine->get(), state, state, algebra);
        if (!std::isfinite(norm2) || norm2 <= 0.0)
            throw ValidationError("warm-up selected state has invalid norm: root " +
                                  vm::base::text(record.selected_root) + " squared norm " +
                                  vm::base::text(norm2));
        MpsTensorOps{}.scale(1.0 / std::sqrt(norm2), state[site]);
        dmrg_detail::StateCapture capture;
        capture.metadata = dmrg_detail::make_wavefunction_metadata(opts, prepared.irreps(), 1.0);
        capture.state = dmrg_detail::Su2RetainedState{
            std::move(state), std::vector<PG>(prepared.irreps().begin(), prepared.irreps().end()),
            prepared.target()};
        *execution.state_capture = std::move(capture);
        record.wall_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        output.warmup = std::move(record);
        output.status = Status::converged;
        output.message = "state-averaged warm-up completed";
        return;
    }
    const std::size_t site = final_direction == SweepDirection::left_to_right ? length - 1U : 0U;
    if (route)
        route->release();

    dmrg_detail::OperationRegion publication_region(OperationPhase::publication);
    std::vector<std::vector<MpsTensor>> final_states;
    final_states.reserve(nroots);
    std::vector<double> norms(nroots, 0.0);
    for (std::size_t root = 0U; root < nroots; ++root) {
        final_states.push_back(materialize(common, centers[root], site));
        dmrg_detail::OperationRegion validation_region(OperationPhase::final_validation);
        const double norm2 = dmrg_detail::overlap(execution.engine->get(), final_states.back(),
                                                  final_states.back(), algebra);
        if (!std::isfinite(norm2) || norm2 <= 0.0)
            throw ValidationError("final state-averaged norm validation failed: root " +
                                  vm::base::text(root) + " squared norm " + vm::base::text(norm2) +
                                  " before normalization");
        MpsTensorOps{}.scale(1.0 / std::sqrt(norm2), final_states.back()[site]);
        canonicalize_for_publication(final_states.back());
        norms[root] = dmrg_detail::overlap(execution.engine->get(), final_states.back(),
                                           final_states.back(), algebra);
        if (!std::isfinite(norms[root]) || norms[root] <= 0.0)
            throw ValidationError("final state-averaged norm validation failed: root " +
                                  vm::base::text(root) + " squared norm " +
                                  vm::base::text(norms[root]) + " after normalization");
        if (root != 0U && energies[root] + 1.0e-9 < energies[root - 1U])
            throw ValidationError(
                "state-averaged physical energies are nonmonotone: root " + vm::base::text(root) +
                " energy " + vm::base::text(energies[root]) + " is below root " +
                vm::base::text(root - 1U) + " energy " + vm::base::text(energies[root - 1U]));
    }
    {
        dmrg_detail::OperationRegion validation_region(OperationPhase::final_validation);
        for (std::size_t i = 0U; i < nroots; ++i)
            for (std::size_t j = 0U; j < i; ++j) {
                const double normalized = dmrg_detail::absolute_normalized_overlap(
                    dmrg_detail::overlap(execution.engine->get(), final_states[i], final_states[j],
                                         algebra),
                    norms[i], norms[j]);
                output.roots[i].absolute_normalized_overlaps.push_back(normalized);
                if (!std::isfinite(normalized) || normalized > 1.0e-8)
                    throw ValidationError("final state-averaged Gram validation failed: roots " +
                                          vm::base::text(j) + " and " + vm::base::text(i) +
                                          " have normalized overlap " + vm::base::text(normalized) +
                                          ", expected finite and at most 1e-8");
            }
    }
    states.reserve(nroots);
    double objective = 0.0;
    for (std::size_t root = 0U; root < nroots; ++root) {
        objective = std::fma(weights[root], energies[root], objective);
        auto& result = output.roots[root];
        // Converged, or the last sweep's states published unconverged.
        result.status = provisional ? Status::converged : Status::max_sweeps;
        result.message = provisional ? "SU2 simultaneous state-averaged root converged"
                                     : "state-averaged sweep convergence was not reached before "
                                       "max_sweeps";
        result.energy = energies[root];
        result.norm = std::sqrt(norms[root]);
        result.objective = objective;
        result.wall_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        dmrg_detail::StateCapture capture;
        capture.metadata = dmrg_detail::make_wavefunction_metadata(Sym::su2, opts.orbital_order,
                                                                   prepared.irreps(), norms[root]);
        capture.state = dmrg_detail::Su2RetainedState{
            std::move(final_states[root]),
            std::vector<PG>(prepared.irreps().begin(), prepared.irreps().end()), prepared.target()};
        states.push_back(std::move(capture));
    }
    for (auto& result : output.roots)
        result.objective = objective;
    detail::RootPublication::publish(output, std::move(states), 1.0e-9);
}

} // namespace vibemaquis

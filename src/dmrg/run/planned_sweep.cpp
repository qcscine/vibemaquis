#include "dmrg/run/planned_sweep.hpp"
#include "base/text.hpp"
#include "dmrg/support/weights.hpp"

#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/runtime/timeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis {
PlannedSweep::PlannedSweep(
    std::shared_ptr<const BoundaryCoefficientPlan> plan, std::span<const PG> irreps,
    std::span<const TaggedTerm> terms, std::span<const MpsTensor> sites, PlannedBackend& engine,
    bool first_rightward, std::shared_ptr<vm::execution::TaskExecutor> executor,
    const std::function<void(std::size_t, bool, const BatchedLayout&)>& initial_progress,
    bool defer_initial_boundaries)
    : irreps_(irreps.begin(), irreps.end()), plan_(std::move(plan)), executor_(std::move(executor)),
      residuals_(boundary_detail::centre_residuals(terms, sites.size())),
      records_(std::make_shared<StepRecords>()), backend_(engine), left_states_(sites.size() + 1U),
      right_states_(sites.size() + 1U),
      planning_(executor_ ? std::make_shared<vm::execution::TaskExecutor>(executor_->nlanes())
                          : nullptr) {
    // The coefficient plan's lazy tables, filled on its owner thread: templates are also planned
    // on the thread ahead.
    {
        const dmrg_detail::Timeline::Scope filling(dmrg_detail::Segment::tables);
        plan_->fill_tables();
    }
    if (defer_initial_boundaries)
        return;
    // The first sweep reads the boundaries on its far side: built from that end.
    BatchedSweep untouched(plan_, irreps_, sites, first_rightward, records_);
    auto values = backend_.load(batched_vacuum_state(*plan_, sites, first_rightward).values);
    for (std::size_t site = 0U; site < sites.size(); ++site) {
        const auto cut = untouched.cut();
        const bool report = initial_progress && first_rightward && cut >= 2U;
        if (report)
            initial_progress(cut - 1U, true, untouched.layout());
        auto symbolic = [&] {
            const dmrg_detail::Timeline::Scope planning(dmrg_detail::Segment::symbolic);
            return untouched.symbolic_step();
        }();
        step(untouched, values, sites, first_rightward ? cut >= 2U : cut + 2U <= sites.size(),
             std::move(symbolic));
        if (report)
            initial_progress(cut - 1U, false, untouched.layout());
    }
}

void PlannedSweep::replace_suffix(std::span<const MpsTensor> sites, std::size_t cut) {
    join();
    ready_ = {};
    operand_members_.reset();
    for (auto& state : right_states_)
        state.reset();
    BatchedSweep right(plan_, irreps_, sites, true, records_);
    auto values = backend_.load(batched_vacuum_state(*plan_, sites, true).values);
    while (right.cut() > cut)
        step(right, values, sites, false, right.symbolic_step());
    auto [layout, expansion] = canonical_storage(right.layout(), cut, true);
    auto stored = backend_.keep(*values, right.layout(), expansion.stored);
    stored_bytes_ += expansion.stored.elements() * sizeof(double);
    read_bytes_ += layout.elements() * sizeof(double);
    right_states_[cut].emplace(Stored{std::move(stored), std::move(layout), std::move(expansion)});
    backend_.synchronize();
}

void PlannedSweep::start_sweep(std::span<const MpsTensor> sites, bool rightward) {
    join();
    ready_ = {};
    for (auto& state : rightward ? left_states_ : right_states_)
        state.reset();
    // No reset() before emplace: it trips a false GCC 14+ -Wmaybe-uninitialized.
    moving_.emplace(plan_, irreps_, sites, !rightward, records_);
    moving_values_ = backend_.load(batched_vacuum_state(*plan_, sites, !rightward).values);
}

void PlannedSweep::prepare(std::size_t first, bool rightward, const Su2PairCoupledBasis& basis) {
    if (!moving_)
        throw std::logic_error("planned sweep has no moving state: preparing bond " +
                               vm::base::text(first));
    const auto cut = rightward ? first + 2U : first;
    const auto& untouched = rightward ? right_states_[cut] : left_states_[cut];
    if (!untouched)
        throw std::logic_error("planned sweep untouched state is absent: bond " +
                               vm::base::text(first) + ", cut " + vm::base::text(cut));
    std::optional<dmrg_detail::Timeline::Scope> expanding(std::in_place,
                                                          dmrg_detail::Segment::expand);
    auto read = backend_.expand(*untouched->values, untouched->expansion);
    expanding.reset();
    const auto& left = rightward ? moving_->layout() : untouched->layout;
    const auto& right = rightward ? untouched->layout : moving_->layout();
    std::optional<dmrg_detail::Timeline::Scope> timed(std::in_place,
                                                      dmrg_detail::Segment::action_words);
    join();
    std::optional<BatchedActionTemplates> templates;
    if (ready_.templates && ready_.first == first && ready_.rightward == rightward) {
        // Planned ahead over the members the step left: they are the moving state's.
        const auto& a = ready_.moving->classes();
        const auto& b = moving_->layout().classes();
        if (a.size() != b.size() ||
            !std::equal(a.begin(), a.end(), b.begin(), [](const auto& x, const auto& y) {
                return x.quantum == y.quantum && x.members == y.members;
            }))
            throw std::logic_error("planned sweep templates planned for other members: bond " +
                                   vm::base::text(first) + ", " + vm::base::text(a.size()) +
                                   " planned classes against " + vm::base::text(b.size()) +
                                   " in the moving state");
        templates = std::move(ready_.templates);
    } else {
        templates = plan_batched_action_templates(left, right, irreps_, first, residuals_[first],
                                                  plan_.get(), executor_.get());
    }
    ready_.templates.reset();
    ready_.moving.reset();
    operand_members_ = templates->operand_members();
    const auto words = batched_action_planner_words(*templates, left, right, basis, irreps_, first,
                                                    backend_.chunk_elements(), backend_.devices());
    timed.reset();
    // Ahead, while this bond prepares and solves: its step, the next bond's templates.
    ahead_ = std::async(std::launch::async, [this, first, rightward] {
        Ahead out;
        const auto storage_start = std::chrono::steady_clock::now();
        out.storage = canonical_storage(moving_->layout(), moving_->cut(), moving_->right());
        out.storage_plan_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - storage_start).count();
        out.step = moving_->symbolic_step();
        const auto following = rightward ? first + 1U : first - 1U; // when there is a next bond
        const Stored* untouched = nullptr;
        if (rightward ? first + 3U <= irreps_.size() : first >= 1U)
            if (const auto& stored =
                    (rightward ? right_states_
                               : left_states_)[rightward ? following + 2U : following])
                untouched = &*stored;
        if (untouched != nullptr) {
            out.moving = batched_step_members(*out.step->step, out.step->skeleton);
            out.templates = plan_batched_action_templates(
                rightward ? *out.moving : untouched->layout,
                rightward ? untouched->layout : *out.moving, irreps_, following,
                residuals_[following], plan_.get(), planning_.get());
            out.first = following;
            out.rightward = rightward;
        }
        return out;
    });
    backend_.prepare(words, rightward ? moving_values_ : read, rightward ? read : moving_values_,
                     basis, int(!rightward));
}

ReducedBlockMatrix PlannedSweep::density(std::span<const TwoSiteTensor> roots,
                                         std::span<const double> weights, double noise,
                                         bool rightward) {
    if (roots.empty() || roots.size() != weights.size() || !std::isfinite(noise) || noise <= 0.0)
        throw std::invalid_argument("White density needs roots and a positive finite weight: " +
                                    vm::base::text(roots.size()) + " roots, " +
                                    vm::base::text(weights.size()) + " weights, noise " +
                                    vm::base::text(noise));
    join();
    const auto normalized =
        dmrg_detail::normalize_weights(weights, roots.size(), dmrg_detail::WeightSupport::positive);
    const auto& shape = roots.front();
    const Su2PairCoupledBasis layout(shape);
    for (const auto& root : roots)
        if (!layout.matches_shape(root))
            throw std::invalid_argument(
                "White root layouts differ: " + vm::base::text(roots.size()) +
                " roots, one does not match the first root's shape");
    const auto& grown = rightward ? shape.left_product_basis() : shape.right_product_basis();
    const auto site = rightward ? moving_->cut() : moving_->cut() - 1U;
    const auto cut = rightward ? site + 1U : site;
    const auto selected = crossing_boundary_members(*plan_, irreps_, cut, !rightward,
                                                    residuals_[rightward ? cut : cut - 2U]);
    ReducedBlockMatrix rho;
    for (const auto& sector : grown.index().sectors())
        rho.insert_block(sector.charge, sector.charge, sector.reduced_dimension,
                         sector.reduced_dimension);
    std::vector<std::vector<double>> sites;
    for (const auto& psi : roots) {
        auto& values = sites.emplace_back();
        for (const auto& b : psi.data().blocks())
            values.insert(values.end(), b.values.data(), b.values.data() + b.values.size());
    }
    const auto& recorded = ready_.step ? *ready_.step->step
                                       : records_->record(*plan_, !rightward, moving_->cut(),
                                                          moving_->layout().members());
    std::vector<std::vector<std::uint64_t>> words(backend_.devices());
    const LocalAlgebra algebra(irreps_[site]);
    for (std::size_t device = 0; device < words.size(); ++device) {
        auto step = recorded;
        step.finals.clear();
        std::size_t ordinal = 0U;
        for (const auto& final : recorded.finals)
            if (std::binary_search(selected.begin(), selected.end(), final.first.identity)) {
                if (ordinal++ % words.size() == device)
                    step.finals.push_back(final);
            }
        const auto skeleton = compile_batched_step_skeleton(step, moving_->layout(), !rightward);
        const auto symbolic =
            batched_step_symbolic_words(step, skeleton, moving_->layout(), algebra);
        words[device] =
            batched_step_planner_words(step, skeleton, symbolic, moving_->layout(), shape, algebra,
                                       !rightward, site, default_step_scratch_cap);
    }
    return backend_.step_density(words, sites, normalized, {}, moving_values_, std::move(rho),
                                 noise);
}

void PlannedSweep::join() {
    if (ahead_.valid()) {
        ready_ = ahead_.get();
        storage_plan_seconds_ += ready_.storage_plan_seconds;
    }
}

PlannedReport PlannedSweep::take_report() {
    auto report = backend_.take_report();
    report.host_seconds.emplace_back(
        "lookahead_storage_plan",
        std::vector<double>(backend_.devices(), std::exchange(storage_plan_seconds_, 0.0)));
    return report;
}

void PlannedSweep::advance(std::span<const MpsTensor> sites, std::size_t first, bool rightward) {
    auto& untouched = rightward ? right_states_[first + 2U] : left_states_[first];
    if (!untouched)
        throw std::logic_error("planned sweep consumed state is absent: bond " +
                               vm::base::text(first) +
                               (rightward ? ", left_to_right" : ", right_to_left"));
    untouched.reset();
    join();
    auto symbolic = std::move(ready_.step);
    ready_.step.reset();
    step(*moving_, moving_values_, sites, true,
         symbolic ? std::move(*symbolic) : moving_->symbolic_step());
}

PlannedSweep::PairExpectation PlannedSweep::pair_expectation(const MpsTensor& left,
                                                             const MpsTensor& right,
                                                             const Su2PairCoupledBasis& basis) {
    std::vector<double> centre(basis.scalar_size()), applied(basis.scalar_size());
    basis.join(left, right, centre);
    backend_.apply(centre, applied);
    PairExpectation result;
    for (std::size_t index = 0U; index < centre.size(); ++index) {
        result.expectation += centre[index] * applied[index];
        result.norm_squared += centre[index] * centre[index];
    }
    return result;
}

void PlannedSweep::step(BatchedSweep& sweep, PlannedHandle& values,
                        std::span<const MpsTensor> sites, bool keep,
                        BatchedSweep::SymbolicStep symbolic) {
    const auto cut = sweep.cut();
    const bool right = sweep.right();
    // The state it leaves, kept for the next sweep.
    if (keep) {
        const dmrg_detail::Timeline::Scope storing(dmrg_detail::Segment::store);
        auto [layout, expansion] = ready_.storage ? std::move(*ready_.storage)
                                                  : canonical_storage(sweep.layout(), cut, right);
        ready_.storage.reset();
        auto stored = backend_.keep(*values, sweep.layout(), expansion.stored);
        stored_bytes_ += expansion.stored.elements() * sizeof(double);
        read_bytes_ += layout.elements() * sizeof(double);
        (right ? right_states_ : left_states_)[cut].emplace(
            Stored{std::move(stored), std::move(layout), std::move(expansion)});
    }
    const auto& absorbed = sites[right ? cut - 1U : cut];
    std::optional<dmrg_detail::Timeline::Scope> stepping(std::in_place,
                                                         dmrg_detail::Segment::symbolic);
    auto planned = sweep.planner_step(absorbed, std::move(symbolic));
    stepping.emplace(dmrg_detail::Segment::step);
    // Handed over: the backend may free the source once the step has read it.
    auto result =
        backend_.step(planned.words, batched_site_values(absorbed), std::move(values), {});
    stepping.emplace(dmrg_detail::Segment::expand);
    auto full = batched_step_destination(*planned.step, planned.skeleton, result.classes,
                                         result.blocks, result.slabs);
    const auto kept = batched_step_kept(*planned.step, planned.skeleton);
    // A trimmed destination holds the canonical finals; the rest are their adjoints.
    if (kept.empty())
        values = std::move(result.values);
    else
        values = backend_.expand(*result.values, compile_batched_adjoint_expansion(
                                                     trim_batched_layout(full, kept), full, *plan_,
                                                     right, true, planning_.get()));
    stepping.reset();
    sweep.advance(std::move(full));
}

std::pair<BatchedLayout, BatchedAdjointExpansion>
PlannedSweep::canonical_storage(const BatchedLayout& layout, std::size_t cut, bool right) const {
    // A stored state is read once more, by the action of the same bond in the other direction:
    // it keeps only the members that action reads, those of the last prepared action, else (the
    // first states) of a value-free product census.
    std::vector<OperatorIdentity> members;
    if (operand_members_) {
        members = (*operand_members_)[right ? 1U : 0U];
    } else {
        const auto first = right ? cut - 2U : cut;
        const auto left_members =
            right ? std::vector<SymbolicMember>(plan_->global_members(false, first).begin(),
                                                plan_->global_members(false, first).end())
                  : layout.members();
        const auto right_members =
            right ? layout.members()
                  : std::vector<SymbolicMember>(plan_->global_members(true, first + 2U).begin(),
                                                plan_->global_members(true, first + 2U).end());
        members = batched_action_members(left_members, right_members, irreps_, first,
                                         residuals_[first], plan_.get())[right ? 1U : 0U];
    }
    // The side descriptor also reads the scalar's metadata, even when no product reads its
    // values (a sparse Hamiltonian can have only complements on a side).
    const OperatorIdentity scalar{OperatorFamily::normal_scalar};
    const auto scalar_position = std::lower_bound(members.begin(), members.end(), scalar);
    if (scalar_position == members.end() || *scalar_position != scalar)
        members.insert(scalar_position, scalar);
    auto kept = trim_batched_layout(layout, members);
    auto expansion =
        compile_batched_adjoint_expansion(layout, kept, *plan_, right, false, planning_.get());
    return {std::move(kept), std::move(expansion)};
}

} // namespace vibemaquis

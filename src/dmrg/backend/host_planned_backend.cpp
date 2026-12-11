#include "dmrg/backend/host_planned_backend.hpp"
#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/backend/action_counts.hpp"
#include "dmrg/backend/member_products.hpp"
#include "dmrg/backend/planned_solve.hpp"
#include "dmrg/backend/stored_states.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/action_host.hpp"
#include "dmrg/plan/host_gemm.hpp"
#include "dmrg/plan/step_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <source_location>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace vibemaquis {
namespace {

// Values in memory, or kept: in the stored states (`ticket`) until expanded, then gone.
struct HostValues final : PlannedValues {
    explicit HostValues(std::vector<double> values) : data(std::move(values)) {}
    mutable std::vector<double> data;
    mutable StoredStates::Ticket ticket;
    mutable bool kept = false;
};
const std::vector<double>& data_of(const PlannedValues& values) {
    const auto& held = static_cast<const HostValues&>(values);
    if (held.kept)
        throw std::logic_error("planned host values were kept: only expand reads them");
    return held.data;
}
PlannedHandle hold(std::vector<double> values) {
    return std::make_shared<const HostValues>(std::move(values));
}

// Call batches of a host step (elements).
constexpr plan::Word step_batch_cap = plan::Word{1U} << 24U;

struct PairOps : Su2PairVectorOps {
    std::size_t scalar_size(const std::vector<double>& value) const noexcept {
        return value.size();
    }
    bool same_layout(const std::vector<double>& a, const std::vector<double>& b) const noexcept {
        return a.size() == b.size();
    }
};

} // namespace

// The prepared action: its plan, every device's share with its listed calls over fixed arenas
// (the input and output vectors in the batched layout, which every share accumulates into) and
// the diagonal in the pair basis.
struct HostPlannedBackend::Action {
    struct Share {
        plan::ActionShare share;
        plan::Calls calls;
        std::vector<double> mix, stage, partial;
    };
    PlannedHandle left, right;
    BatchedPairVector vector;
    plan::HostArena arena;
    std::vector<Share> shares;
    std::vector<double> input, output, diagonal; // the batched layout
    PlannedActionCounts counts;
};

HostPlannedBackend::HostPlannedBackend(HostPlannedOptions options)
    : options_(std::move(options)),
      lanes_([lanes = vm::execution::resolve_cpu_threads(options_.lanes)] {
          return lanes > 1U ? std::make_unique<vm::execution::TaskExecutor>(lanes) : nullptr;
      }()),
      store_(std::make_unique<StoredStates>(options_.host_budget, options_.scratch_dir)) {
    if (options_.devices == 0U || options_.chunk_elements == 0U ||
        options_.step_round_elements == 0U)
        throw std::invalid_argument(
            "planned host backend options are invalid: devices " +
            vm::base::text(options_.devices) + ", chunk_elements " +
            vm::base::text(options_.chunk_elements) + ", step_round_elements " +
            vm::base::text(options_.step_round_elements) + " must all be nonzero");
}
HostPlannedBackend::~HostPlannedBackend() {
    {
        dmrg_detail::OperationRegion timing(OperationDetail::cleanup_host);
        store_.reset();
        action_.reset();
    }
    dmrg_detail::OperationRegion timing(OperationDetail::cleanup_threads);
    lanes_.reset();
}

PlannedStatistics HostPlannedBackend::statistics() const {
    auto out = statistics_;
    std::tie(out.disk_spilled_bytes, out.disk_read_bytes) = store_->disk_totals();
    return out;
}

PlannedHandle HostPlannedBackend::keep(const PlannedValues& values, const BatchedLayout& from,
                                       const BatchedLayout& to) {
    auto stored = std::make_shared<HostValues>(std::vector<double>{});
    stored->ticket = store_->keep(copy_batched_members(from, data_of(values), to));
    stored->kept = true;
    return stored;
}

PlannedHandle HostPlannedBackend::load(BatchedState state, std::size_t orbitals) {
    if (orbitals == 0 || state.cut > orbitals || state.values.size() != state.layout.elements())
        throw std::invalid_argument("planned host load has inconsistent boundary metadata");
    return hold(std::move(state.values));
}

PlannedStepResult HostPlannedBackend::step(std::span<const std::uint64_t> words,
                                           std::span<const double> site, PlannedHandle source,
                                           std::span<const double> bra) {
    action_.reset(); // a step ends the prepared action
    auto run = plan::run_planned_step_host(
        words.data(), static_cast<plan::Index>(words.size()), site.data(),
        bra.empty() ? nullptr : bra.data(), data_of(*source).data(), options_.devices,
        options_.step_round_elements, step_batch_cap, options_.step_fold_every_fit, lanes_.get());
    ++statistics_.steps;
    statistics_.step_flops += run.flops;
    return {hold(std::move(run.destination)), std::move(run.classes), std::move(run.blocks),
            std::move(run.slabs)};
}

PlannedHandle HostPlannedBackend::expand(const PlannedValues& stored,
                                         const BatchedAdjointExpansion& expansion,
                                         const BatchedLayout& logical) {
    if (logical.elements() != expansion.full_elements)
        throw std::invalid_argument("planned host expansion has inconsistent logical geometry");
    const auto& held = static_cast<const HostValues&>(stored);
    if (!held.kept)
        return hold(expand_batched_adjoint(expansion, held.data));
    return hold(expand_batched_adjoint(expansion, held.ticket.take())); // read once: then gone
}

std::vector<double> HostPlannedBackend::inner_products(const PlannedValues& left,
                                                       const BatchedLayout& left_layout,
                                                       const PlannedValues& right,
                                                       const BatchedLayout& right_layout,
                                                       std::span<const MemberPair> pairs) {
    const std::array<std::uint64_t, 2> cuts{0U, right_layout.elements()};
    const auto gram = plan_member_gram(left_layout, pairs, right_layout, cuts);
    // The needed columns side by side, then one GEMM per (class pair, block): a class pair's
    // products on one lane, its matrix accumulated in order.
    const auto copy = [&](const std::vector<double>& from, const MemberGram::Part& part) {
        std::vector<double> to(part.elements);
        plan::host_for(lanes_.get(), plan::Index(part.copies.size()), [&](plan::Index i) {
            const auto& c = part.copies[std::size_t(i)];
            for (std::uint64_t col = 0U; col < c.cols; ++col)
                std::copy_n(from.data() + c.from + c.ld * col, c.rows,
                            to.data() + c.to + c.rows * col);
        });
        return to;
    };
    const auto x = copy(data_of(left), gram.left.front());
    const auto y = copy(data_of(right), gram.right.front());
    const auto& products = gram.products.front();
    std::vector<double> sums(gram.gram_elements, 0.0);
    std::vector<std::size_t> groups{0U}; // [groups[g], groups[g + 1]): one class pair's products
    for (std::size_t i = 1U; i <= products.size(); ++i)
        if (i == products.size() || products[i].gram != products[i - 1U].gram)
            groups.push_back(i);
    plan::host_for(lanes_.get(), plan::Index(groups.size() - 1U), [&](plan::Index g) {
        for (auto i = groups[std::size_t(g)]; i < groups[std::size_t(g) + 1U]; ++i) {
            const auto& p = products[i];
            plan::host_gemm(true, p.na, p.nb, p.e, x.data() + p.a, p.e, y.data() + p.b, p.e, true,
                            sums.data() + p.gram, p.ldc);
        }
    });
    std::vector<double> out(pairs.size());
    for (std::size_t i = 0U; i < pairs.size(); ++i)
        out[i] = sums[gram.pair_entry[i]];
    ++statistics_.inner_products;
    return out;
}

void HostPlannedBackend::prepare(std::span<const std::uint64_t> words, PlannedHandle left,
                                 PlannedHandle right, const Su2PairCoupledBasis& basis, int) {
    action_.reset();
    auto action = std::make_unique<Action>();
    action->left = std::move(left);
    action->right = std::move(right);
    action->vector = BatchedPairVector(basis);
    const plan::HostExecution host;
    auto& arena = action->arena;
    const auto planned =
        plan::plan_action(host, words.data(), static_cast<plan::Index>(words.size()), arena);
    const auto devices = static_cast<plan::Word>(options_.devices);
    const auto parts = plan::action_parts(host, planned, devices, arena);
    const auto size = action->vector.size();
    action->input.assign(size, 0.0);
    action->output.assign(size, 0.0);
    std::vector<double> diagonal(size, 0.0);
    const auto& left_values = data_of(*action->left);
    const auto& right_values = data_of(*action->right);
    auto& counts = action->counts;
    action->shares.resize(options_.devices);
    const auto arenas_of = [&](Action::Share& s) {
        return plan::ActionArenas{action->input.data(),
                                  action->output.data(),
                                  const_cast<double*>(left_values.data()),
                                  const_cast<double*>(right_values.data()),
                                  s.partial.data(),
                                  s.stage.data(),
                                  s.share.weights,
                                  s.mix.data()};
    };
    for (plan::Word d = 0U; d < devices; ++d) {
        auto& s = action->shares[d];
        s.share = plan::action_share(host, planned, parts, d, options_.chunk_elements, false, arena,
                                     false);
        const auto& share = s.share;
        s.mix.resize(share.mix_elements);
        s.stage.resize(share.stage_elements);
        s.partial.resize(share.partial_elements);
    }
    for (plan::Word d = 0U; d < devices; ++d) {
        auto& s = action->shares[d];
        const auto& share = s.share;
        const auto arenas = arenas_of(s);
        s.calls = plan::action_calls(host, share, arenas, arena);
        plan::prepare_action_host(share, s.calls, arenas, diagonal.data(), lanes_.get());
        merge_counts(counts, share_counts(s.calls));
    }
    action->diagonal = std::move(diagonal);
    action_ = std::move(action);
}

void HostPlannedBackend::run_action() {
    auto& action = *action_;
    std::fill(action.output.begin(), action.output.end(), 0.0);
    for (const auto& s : action.shares)
        plan::apply_action_host(s.share, s.calls, lanes_.get());
    ++statistics_.applies;
    statistics_.action_flops += action.counts.stage1 + action.counts.stage2 + action.counts.finals;
}

void HostPlannedBackend::apply(std::span<const double> input, std::span<double> output) {
    if (!action_)
        throw std::logic_error("planned host backend has no prepared action: apply called first");
    action_->vector.gather(input, action_->input);
    run_action();
    action_->vector.scatter(action_->output, output);
}

std::vector<double> HostPlannedBackend::diagonal() const {
    if (!action_)
        throw std::logic_error(
            "planned host backend has no prepared action: diagonal requested first");
    std::vector<double> pair(action_->diagonal.size());
    action_->vector.scatter(action_->diagonal, pair);
    return pair;
}

PlannedActionCounts HostPlannedBackend::counts() const {
    return action_ ? action_->counts : PlannedActionCounts{};
}

// Davidson runs on vectors in the batched layout (as on the GPU): the inputs are gathered once,
// each apply copies into and out of the action's arenas, the eigenvectors are scattered once.
BatchedSolve
HostPlannedBackend::solve(std::span<const std::vector<double>> initial,
                          std::span<const std::vector<double>> constraints,
                          const solver::EigensolverConfiguration& configuration,
                          const std::function<void(const std::function<void()>&)>& account_apply) {
    if (initial.empty())
        throw std::invalid_argument("planned solve needs initial vectors: got none (" +
                                    vm::base::text(constraints.size()) + " constraints)" +
                                    vm::base::call_site(std::source_location::current()));
    if (!action_)
        throw std::logic_error("planned host backend has no prepared action: solve called first");
    ++statistics_.solves;
    auto& action = *action_;
    const auto gathered = [&](std::span<const std::vector<double>> pair) {
        std::vector<std::vector<double>> out;
        for (const auto& v : pair) {
            if (v.size() != action.input.size())
                throw std::invalid_argument(
                    "batched solve input size differs: host backend vector of " +
                    vm::base::text(v.size()) + " elements, action input " +
                    vm::base::text(action.input.size()));
            action.vector.gather(v, out.emplace_back(v.size()));
        }
        return out;
    };
    const auto batched_initial = gathered(initial), batched_constraints = gathered(constraints);
    const auto apply_batched = [&](const std::vector<double>& input, std::vector<double>& output) {
        std::copy(input.begin(), input.end(), action.input.begin());
        run_action();
        output.assign(action.output.begin(), action.output.end());
    };
    return solve_batched<std::vector<double>>(
        std::span<const std::vector<double>>(batched_initial),
        std::span<const std::vector<double>>(batched_constraints), action.diagonal, PairOps{},
        apply_batched,
        [&](const std::vector<double>& input, std::vector<double>& output) {
            account_apply([&] { apply_batched(input, output); });
        },
        configuration, std::nullopt,
        [&](solver::EigensolverResult<std::vector<double>>&& solved) {
            for (auto& vector : solved.eigenvectors) {
                std::vector<double> pair(vector.size());
                action.vector.scatter(vector, pair);
                vector = std::move(pair);
            }
            return std::move(solved);
        });
}

} // namespace vibemaquis

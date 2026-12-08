#include "dmrg/measurement/rdm_sweep.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/backend/planning_backend.hpp"

#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/symbolic_step.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/su2_rdm_candidates.hpp"
#include "dmrg/run/transition.hpp"
#include "dmrg/runtime/execution_guard.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "dmrg/tensor/wf_state.hpp"
#include "execution/communicator.hpp"
#include "execution/task_executor.hpp"
#include "linalg/blas_threads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace vibemaquis::measurement_detail {
namespace {

using dmrg_detail::common_shapes;
using dmrg_detail::StepBuilder;
using dmrg_detail::string_identity;
constexpr auto root = dmrg_detail::root_string;

// The numerical identity of one local step: what an environment kernel applies.
struct NumericStep {
    std::size_t site = 0U;
    LocalOperatorKind kind = LocalOperatorKind::identity;
    int in_spin = 0, out_spin = 0, in_n = 0, out_n = 0;
    unsigned in_pg = 0U, out_pg = 0U;
    friend bool operator==(const NumericStep&, const NumericStep&) = default;
};

NumericStep numeric(const su2_rdm::PlanStep& s, LocalOperatorKind kind) {
    return {s.site,
            kind,
            s.incoming_spin_twice,
            s.outgoing_spin_twice,
            s.incoming_particle,
            s.outgoing_particle,
            s.incoming_point_group.irrep,
            s.outgoing_point_group.irrep};
}

std::size_t hash_step(const NumericStep& s) noexcept {
    std::size_t h = s.site;
    for (const std::size_t v :
         {static_cast<std::size_t>(s.kind), static_cast<std::size_t>(s.in_spin + 64),
          static_cast<std::size_t>(s.out_spin + 64), static_cast<std::size_t>(s.in_n + 64),
          static_cast<std::size_t>(s.out_n + 64), static_cast<std::size_t>(s.in_pg),
          static_cast<std::size_t>(s.out_pg)})
        h = h * 0x100000001b3ULL ^ v;
    return h;
}

// One operator string of one side: its parent string, the local step that appends to it,
// and the carrier that transports it across sites without operators.
struct StringNode {
    std::uint32_t parent = root;
    NumericStep local;
    std::optional<LocalOperatorKind> carrier;
    OperatorClass quantum;
    // Left: bonds [site + 1, last]; right: bonds [first, site]; root: from the edge.
    std::size_t first = 0U, last = 0U;
};

class Forest {
public:
    Forest(bool right, std::size_t nsites) : right_(right) {
        StringNode r;
        r.quantum = {0, 0, PG{}};
        r.first = right ? nsites : 0U;
        r.last = right ? nsites : 0U;
        nodes_.push_back(r);
    }
    [[nodiscard]] std::uint32_t intern(std::uint32_t parent, const NumericStep& local,
                                       const OperatorClass& quantum) {
        const auto [where, inserted] =
            ids_.try_emplace({parent, local}, static_cast<std::uint32_t>(nodes_.size()));
        if (inserted) {
            StringNode n;
            n.parent = parent;
            n.local = local;
            n.quantum = quantum;
            n.first = n.last = right_ ? local.site : local.site + 1U;
            nodes_.push_back(n);
        } else if (!(nodes_[where->second].quantum == quantum))
            throw std::logic_error("RDM sweep string class is inconsistent: node " +
                                   vm::base::text(where->second) + " (parent " +
                                   vm::base::text(parent) + ", site " + vm::base::text(local.site) +
                                   ") interned with two operator classes");
        return where->second;
    }
    void carrier(std::uint32_t id, LocalOperatorKind kind) {
        auto& c = nodes_[id].carrier;
        if (c && *c != kind)
            throw std::logic_error("RDM sweep string carrier is inconsistent: node " +
                                   vm::base::text(id) + " has carrier kind " +
                                   vm::base::text(static_cast<int>(*c)) + ", requested kind " +
                                   vm::base::text(static_cast<int>(kind)));
        c = kind;
    }
    // The string is read at `bond` (an evaluation or a child's spawn).
    void use(std::uint32_t id, std::size_t bond) {
        auto& n = nodes_[id];
        if (right_)
            n.first = std::min(n.first, bond);
        else
            n.last = std::max(n.last, bond);
    }
    [[nodiscard]] const std::vector<StringNode>& nodes() const noexcept { return nodes_; }

private:
    bool right_;
    std::vector<StringNode> nodes_;
    struct KeyHash {
        std::size_t operator()(const std::pair<std::uint32_t, NumericStep>& k) const noexcept {
            return hash_step(k.second) * 0x9e3779b97f4a7c15ULL ^ k.first;
        }
    };
    std::unordered_map<std::pair<std::uint32_t, NumericStep>, std::uint32_t, KeyHash> ids_;
};

struct XKey {
    std::uint32_t right = root;
    NumericStep dot;
    friend bool operator==(const XKey&, const XKey&) = default;
};
struct XKeyHash {
    std::size_t operator()(const XKey& k) const noexcept {
        return hash_step(k.dot) * 0x9e3779b97f4a7c15ULL ^ k.right;
    }
};

// One string-building operation of a split candidate: a carrier on the current string, or a
// local step that appends to it and yields a string of class `quantum`.
struct SplitOp {
    bool carrier = false;
    LocalOperatorKind kind = LocalOperatorKind::identity;
    NumericStep step;
    OperatorClass quantum;
};
// One candidate split at its home site; its left ops then right ops (from the right end)
// are `ops[begin, middle)` and `ops[middle, end)` of its batch.
struct Split {
    std::size_t owner = 0U, slot = 0U;
    bool transition_only = false;
    double coefficient = 0.0;
    NumericStep dot;
    std::size_t begin = 0U, middle = 0U, end = 0U;
};

struct Work {
    std::uint32_t left = root, x = 0U;
    double coefficient = 0.0;
    // The element's slot and whether only transition pairs measure it (24 bytes in all).
    std::size_t slot : 63 = 0U;
    std::size_t transition_only : 1 = 0U;
};

// Emits a string's plain and Fock-weighted finals: `kind` applied to `source` (the parent,
// or the string itself when carrying), plus e_site times the occupation-weighted plain term.
void emit(StepBuilder& builder, std::uint32_t source, std::uint32_t target, LocalOperatorKind kind,
          const OperatorClass& quantum, bool fock, double energy) {
    const auto plain = builder.state(string_identity(source, false));
    if (!plain)
        throw std::logic_error("RDM sweep string is not live where it is read: source node " +
                               vm::base::text(source) + ", target node " + vm::base::text(target));
    builder.final(string_identity(target, false), quantum,
                  builder.apply(*plain, kind, quantum, false));
    if (!fock)
        return;
    std::vector<std::pair<std::uint32_t, double>> terms;
    if (const auto weighted = builder.state(string_identity(source, true)))
        terms.emplace_back(builder.apply(*weighted, kind, quantum, false), 1.0);
    if (energy != 0.0)
        terms.emplace_back(builder.apply(*plain, kind, quantum, true), energy);
    if (terms.empty())
        return;
    builder.final(string_identity(target, true), quantum,
                  terms.size() == 1U && terms.front().second == 1.0
                      ? terms.front().first
                      : builder.combine(std::move(terms), quantum));
}

// The sites right-canonical (copies), every value checked finite.
std::vector<MpsTensor> right_canonical(std::span<const MpsTensor> sites,
                                       vm::execution::TaskExecutor* executor,
                                       std::span<const DenseFactorizationProvider* const> providers,
                                       bool shapes) {
    std::vector<MpsTensor> o;
    o.reserve(sites.size());
    for (const auto& x : sites) {
        for (const auto& b : x.data().blocks())
            for (std::size_t i = 0; i < b.values.size(); ++i)
                if (!std::isfinite(b.values.data()[i]))
                    throw SweepNumericalError(
                        "retained SU2 state is nonfinite: value " +
                        vm::base::text(b.values.data()[i]) + " at flat index " + vm::base::text(i) +
                        " of a block of " + vm::base::text(b.values.size()) + " values");
        o.push_back(shapes ? x.zero_like() : x.clone());
    }
    for (std::size_t i = o.size(); i-- > 1U;) {
        if (shapes)
            planning::normalize_shapes(o[i], o[i - 1U], false, executor, providers);
        else {
            auto g = o[i].right_normalize(executor, providers);
            o[i - 1].absorb_right_gauge(g);
        }
    }
    return o;
}

class Plan {
public:
    Plan(std::size_t nsites)
        : left_(false, nsites), right_(true, nsites), works_(nsites), x_ids_(nsites),
          x_keys_(nsites) {}

    // Splits one candidate at the site of its (rank + 1)-th leaf; thread-safe.
    static void split(const su2_rdm::PlanCandidate& c, std::uint8_t rank, std::size_t slot,
                      bool transition_only, std::vector<SplitOp>& ops, std::vector<Split>& splits) {
        const auto& steps = c.steps;
        std::size_t gpu_home_step = steps.size(), leaves = 0U;
        for (std::size_t i = 0; i < steps.size(); ++i) {
            if (steps[i].explicit_carrier)
                continue;
            leaves += steps[i].local_identity.nleaves;
            if (leaves >= std::size_t{rank} + 1U) {
                gpu_home_step = i;
                break;
            }
        }
        if (gpu_home_step == steps.size())
            throw std::logic_error(
                "RDM sweep candidate has too few operators: " + vm::base::text(steps.size()) +
                " steps hold " + vm::base::text(leaves) + " leaves, rank " + vm::base::text(rank) +
                " needs " + vm::base::text(std::size_t{rank} + 1U) + " (slot " +
                vm::base::text(slot) + ")");
        Split out;
        out.owner = steps[gpu_home_step].site;
        out.slot = slot;
        out.transition_only = transition_only;
        out.coefficient = c.coefficient;
        const auto kind_of = [&](const su2_rdm::PlanStep& s) {
            const auto k = su2_rdm::local_step_kind(s);
            out.coefficient *= k.scale;
            return k.kind;
        };
        out.begin = ops.size();
        // Left string: local steps before the home, carriers between and after them.
        for (std::size_t i = 0; i < gpu_home_step; ++i) {
            const auto& s = steps[i];
            if (s.explicit_carrier)
                ops.push_back({true, kind_of(s), {}, {}});
            else
                ops.push_back(
                    {false,
                     {},
                     numeric(s, kind_of(s)),
                     {s.outgoing_spin_twice, s.outgoing_particle, s.outgoing_point_group}});
        }
        out.middle = ops.size();
        // Right string: local steps after the home, built from the right end.
        for (std::size_t i = steps.size(); i-- > gpu_home_step + 1U;) {
            const auto& s = steps[i];
            if (s.explicit_carrier)
                ops.push_back({true, kind_of(s), {}, {}});
            else
                ops.push_back(
                    {false,
                     {},
                     numeric(s, kind_of(s)),
                     {s.incoming_spin_twice, -s.incoming_particle, s.incoming_point_group}});
        }
        out.end = ops.size();
        out.dot = numeric(steps[gpu_home_step], kind_of(steps[gpu_home_step]));
        splits.push_back(out);
    }

    // Interning, in a fixed split order: the left string (one lane) and the right string with
    // its X (another lane) touch disjoint state; work() then records the split.
    std::uint32_t left_string(const Split& c, std::span<const SplitOp> ops) {
        std::uint32_t left = root;
        for (auto i = c.begin; i < c.middle; ++i) {
            const auto& o = ops[i];
            if (o.carrier) {
                left_.carrier(left, o.kind);
                continue;
            }
            left_.use(left, o.step.site);
            left = left_.intern(left, o.step, o.quantum);
        }
        left_.use(left, c.owner);
        return left;
    }
    std::uint32_t x_string(const Split& c, std::span<const SplitOp> ops) {
        std::uint32_t right = root;
        for (auto i = c.middle; i < c.end; ++i) {
            const auto& o = ops[i];
            if (o.carrier) {
                right_.carrier(right, o.kind);
                continue;
            }
            right_.use(right, o.step.site + 1U);
            right = right_.intern(right, o.step, o.quantum);
        }
        right_.use(right, c.owner + 1U);
        const XKey key{right, c.dot};
        auto& xs = x_ids_[c.owner];
        const auto [where, inserted] = xs.try_emplace(key, static_cast<std::uint32_t>(xs.size()));
        if (inserted)
            x_keys_[c.owner].push_back(key);
        return where->second;
    }
    void work(const Split& c, std::uint32_t left, std::uint32_t x) {
        works_[c.owner].push_back({left, x, c.coefficient, c.slot, c.transition_only});
    }

    Forest left_, right_;
    std::vector<std::vector<Work>> works_;
    std::vector<std::unordered_map<XKey, std::uint32_t, XKeyHash>> x_ids_;
    std::vector<std::vector<XKey>> x_keys_;
};

// The strings, X keys and works a pair's sweep carries.
struct Selection {
    std::vector<std::uint8_t> left, right;         // strings needed (root always)
    std::vector<std::vector<std::uint8_t>> x;      // per home, X keys needed
    std::vector<std::vector<std::uint32_t>> works; // per home, indices of its works
};

// Shared leases and compatibility checks for retained-state pair measurements.
class RetainedPairs {
public:
    RetainedPairs(std::span<const SweepPair> pairs, bool already_leased) {
        // Every distinct wavefunction: its snapshot and, unless the caller holds it, its lease.
        for (const auto& pair : pairs)
            for (const auto* wf : {pair.bra, pair.ket}) {
                if (wf == nullptr)
                    throw std::invalid_argument(
                        "RDM sweep pair has no wavefunction: pair " +
                        vm::base::text(&pair - pairs.data()) + " of " +
                        vm::base::text(pairs.size()) +
                        (pair.bra == nullptr ? " has no bra" : " has no ket"));
                if (std::find(distinct.begin(), distinct.end(), wf) == distinct.end())
                    distinct.push_back(wf);
            }
        // Copied handles share one state and its mutex: lease each state once.
        std::vector<const std::mutex*> leased;
        snapshots.reserve(distinct.size());
        for (const auto* wf : distinct) {
            snapshots.push_back(detail::WFAccess::snapshot(*wf));
            if (!snapshots.back())
                throw std::runtime_error("measurement requires a valid retained wavefunction: "
                                         "distinct wavefunction " +
                                         vm::base::text(snapshots.size() - 1U) + " of " +
                                         vm::base::text(distinct.size()));
            auto& mutex = snapshots.back().measurement_mutex();
            if (!already_leased && std::ranges::find(leased, &mutex) == leased.end()) {
                leased.push_back(&mutex);
                leases.emplace_back(mutex);
                if (!leases.back().acquired())
                    throw std::runtime_error(
                        "wavefunction is already being measured or measurement "
                        "was reentered from a callback: distinct wavefunction " +
                        vm::base::text(snapshots.size() - 1U) + " of " +
                        vm::base::text(distinct.size()));
            }
            const auto& m = snapshots.back().metadata();
            if (m.symmetry != Sym::su2 ||
                !std::holds_alternative<dmrg_detail::Su2RetainedState>(snapshots.back().state()))
                throw std::runtime_error(
                    "RDM sweep requires a retained SU2 state: distinct wavefunction " +
                    vm::base::text(snapshots.size() - 1U) + " of " +
                    vm::base::text(distinct.size()) + " is not SU2");
        }
        const auto& metadata = snapshot_of(pairs.front().ket).metadata();
        const auto& retained = retained_of(pairs.front().ket);
        for (const auto* wf : distinct) {
            const auto& m = snapshot_of(wf).metadata();
            const auto& r = retained_of(wf);
            if (!dmrg_detail::same_wavefunction_layout(m, metadata) ||
                !(r.target == retained.target))
                throw std::invalid_argument(
                    "wavefunctions differ in orbitals, orbital "
                    "order, irreps or target state: wavefunction " +
                    vm::base::text(std::find(distinct.begin(), distinct.end(), wf) -
                                   distinct.begin()) +
                    " has " + vm::base::text(m.norbitals) + " orbitals, wavefunction 0 has " +
                    vm::base::text(metadata.norbitals));
        }
    }
    const detail::WFAccess::Snapshot& snapshot_of(const WF* wf) const {
        return snapshots[static_cast<std::size_t>(std::find(distinct.begin(), distinct.end(), wf) -
                                                  distinct.begin())];
    }
    const dmrg_detail::Su2RetainedState& retained_of(const WF* wf) const {
        return std::get<dmrg_detail::Su2RetainedState>(snapshot_of(wf).state());
    }

    double normalization(const SweepPair& pair) const {
        const double bra_squared = snapshot_of(pair.bra).metadata().norm_squared;
        const double ket_squared = snapshot_of(pair.ket).metadata().norm_squared;
        // On the diagonal use the norm squared; take square roots first to avoid overflow.
        return pair.bra == pair.ket ? ket_squared : std::sqrt(bra_squared) * std::sqrt(ket_squared);
    }

private:
    std::vector<const WF*> distinct;
    std::vector<detail::WFAccess::Snapshot> snapshots;
    std::deque<dmrg_detail::MeasurementLease> leases;
};

} // namespace

SweepResult measure_rdm_sweep(const WF& wavefunction, const SweepRequest& request) {
    const SweepPair pair{&wavefunction, &wavefunction};
    SweepTiming timing;
    auto timed = request;
    timed.timing = request.timing ? request.timing : &timing;
    MeasurementWall wall(*timed.timing);
    const auto started = std::chrono::steady_clock::now();
    auto backend = make_engine(request.engine);
    const auto created =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    auto result = measure_rdm_sweeps(std::span(&pair, 1U), timed, *backend);
    const auto destroying = std::chrono::steady_clock::now();
    backend.reset();
    timed.timing->sweep_seconds.emplace_back("engine_create", created);
    timed.timing->sweep_seconds.emplace_back(
        "engine_destroy",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - destroying).count());
    return std::move(result.front());
}

std::vector<SweepResult> measure_rdm_sweeps(std::span<const SweepPair> pairs,
                                            const SweepRequest& request, PlannedBackend& backend,
                                            std::span<const std::size_t> planning_capacity) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    SweepTiming owned_timing;
    auto timed_request = request;
    if (timed_request.timing == nullptr)
        timed_request.timing = &owned_timing;
    *timed_request.timing = {};
    MeasurementWall call_wall(*timed_request.timing);
    if (pairs.empty())
        return {};
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const auto since = [](Clock::time_point t0) {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };
    // Sweep-thread seconds by phase; steps and inner products include the engine's own phases.
    double plan_seconds = 0.0, gauge_seconds = 0.0, step_seconds = 0.0, pair_seconds = 0.0,
           inner_seconds = 0.0;
    double storage_seconds = 0.0, normalization_seconds = 0.0, pass_plan_seconds = 0.0;
    std::size_t pair_count = 0U, pass_count = 0U;
    const RetainedPairs states(pairs, request.leased);
    const auto& metadata = states.snapshot_of(pairs.front().ket).metadata();
    const auto& retained = states.retained_of(pairs.front().ket);
    const auto k = metadata.norbitals;
    const bool fock = !request.fock_diagonal.empty();
    if (fock && request.fock_diagonal.size() != k)
        throw std::invalid_argument("fock_diagonal must hold one energy per orbital: got " +
                                    vm::base::text(request.fock_diagonal.size()) +
                                    " energies for " + vm::base::text(k) +
                                    " orbitals (RDM sweep request)");
    std::vector<double> energy(k, 0.0);
    if (fock)
        for (std::size_t internal = 0; internal < k; ++internal)
            energy[internal] = request.fock_diagonal[metadata.internal_to_original[internal]];

    std::vector<LocalAlgebra> algebra;
    algebra.reserve(retained.irreps.size());
    for (const auto pg : retained.irreps)
        algebra.emplace_back(pg);

    // Plan: split every candidate of every element at its home site.
    for (const auto& e : request.elements)
        if (e.rank < 1U || e.rank > 4U || e.slot >= request.nslots)
            throw std::invalid_argument("RDM sweep element is malformed: rank " +
                                        vm::base::text(e.rank) + " (expected 1 to 4), slot " +
                                        vm::base::text(e.slot) + " (expected below " +
                                        vm::base::text(request.nslots) + ")");
    std::vector<SweepResult> results(pairs.size());
    for (auto& result : results) {
        result.values.assign(request.nslots, 0.0);
        if (fock)
            result.fock_values.assign(request.nslots, 0.0);
    }
    if (request.elements.empty())
        return results;
    std::unique_ptr<vm::execution::TaskExecutor> executor;
    if (const auto threads = vm::execution::resolve_cpu_threads(request.engine.cpu_threads);
        threads > 1U)
        executor = std::make_unique<vm::execution::TaskExecutor>(threads);

    // Candidates are expanded and split in parallel, a batch of elements at a time, then
    // interned in element order so string numbering does not depend on the lane count.
    Plan plan(k);
    {
        const auto lanes = executor ? executor->nlanes() : std::size_t{1U};
        constexpr std::size_t batch = std::size_t{1U} << 16U;
        std::vector<std::vector<SplitOp>> ops(lanes);
        std::vector<std::vector<Split>> splits(lanes);
        std::vector<std::uint32_t> lefts, xs;
        for (std::size_t first = 0; first < request.elements.size(); first += batch) {
            const auto count = std::min(batch, request.elements.size() - first);
            const auto expand = [&](std::size_t lane) {
                ops[lane].clear();
                splits[lane].clear();
                for (auto i = first + count * lane / lanes; i < first + count * (lane + 1U) / lanes;
                     ++i) {
                    const auto& e = request.elements[i];
                    su2_rdm::SelectedProbe probe;
                    probe.particle_rank = e.rank;
                    probe.naxes = static_cast<std::uint8_t>(2U * e.rank);
                    for (std::size_t a = 0; a < probe.naxes; ++a) {
                        if (e.axes[a] >= k)
                            throw std::invalid_argument(
                                "RDM sweep element axis is out of range: axis " +
                                vm::base::text(a) + " is orbital " + vm::base::text(e.axes[a]) +
                                " of " + vm::base::text(k) + " orbitals (element " +
                                vm::base::text(i) + ", rank " + vm::base::text(e.rank) + ")");
                        probe.paired_axes[a] = metadata.original_to_internal[e.axes[a]];
                    }
                    for (const auto& candidate :
                         su2_rdm::element_candidates(retained.irreps, probe))
                        Plan::split(candidate, e.rank, e.slot, e.transition_only, ops[lane],
                                    splits[lane]);
                }
            };
            if (executor)
                executor->execute(expand);
            else
                expand(0U);
            std::size_t total = 0U;
            for (const auto& lane : splits)
                total += lane.size();
            lefts.resize(total);
            xs.resize(total);
            const auto intern = [&](bool right) {
                std::size_t i = 0U;
                for (std::size_t lane = 0; lane < lanes; ++lane)
                    for (const auto& c : splits[lane])
                        if (right)
                            xs[i++] = plan.x_string(c, ops[lane]);
                        else
                            lefts[i++] = plan.left_string(c, ops[lane]);
            };
            if (executor && lanes >= 2U)
                executor->execute([&](std::size_t lane) {
                    if (lane < 2U)
                        intern(lane == 1U);
                });
            else {
                intern(false);
                intern(true);
            }
            std::size_t i = 0U;
            for (const auto& lane : splits)
                for (const auto& c : lane) {
                    plan.work(c, lefts[i], xs[i]);
                    ++i;
                }
        }
    }
    plan_seconds = since(started);
    const auto& left_nodes = plan.left_.nodes();
    const auto& right_nodes = plan.right_.nodes();

    // Whole first-site groups, including the empty left string at its home site.
    std::vector<std::size_t> first(left_nodes.size(), k);
    for (std::uint32_t id = 1; id < left_nodes.size(); ++id)
        first[id] = left_nodes[id].parent == root ? left_nodes[id].local.site
                                                  : first[left_nodes[id].parent];
    const auto group_of = [&](const Work& w, std::size_t site) {
        return w.left == root ? site : first[w.left];
    };
    const auto select = [&](bool transition, std::size_t begin, std::size_t end) {
        Selection selected;
        selected.left.assign(left_nodes.size(), 0U);
        selected.right.assign(right_nodes.size(), 0U);
        selected.left[root] = selected.right[root] = 1U;
        selected.works.resize(k);
        selected.x.resize(k);
        for (std::size_t site = 0; site < k; ++site)
            selected.x[site].assign(plan.x_keys_[site].size(), 0U);
        for (std::size_t site = 0; site < k; ++site) {
            const auto& works = plan.works_[site];
            for (std::uint32_t i = 0; i < works.size(); ++i) {
                const auto& w = works[i];
                if ((w.transition_only != 0U && !transition) || group_of(w, site) < begin ||
                    group_of(w, site) >= end)
                    continue;
                selected.works[site].push_back(i);
                for (auto id = w.left; id != root && selected.left[id] == 0U;
                     id = left_nodes[id].parent)
                    selected.left[id] = 1U;
                if (selected.x[site][w.x] != 0U)
                    continue;
                selected.x[site][w.x] = 1U;
                for (auto id = plan.x_keys_[site][w.x].right;
                     id != root && selected.right[id] == 0U; id = right_nodes[id].parent)
                    selected.right[id] = 1U;
            }
        }
        return selected;
    };

    // A pair's MPS, right-canonical; a transition pads bra and ket to common bond shapes, then
    // both gauge alike (thin QR), once per pair.
    struct PairWork {
        std::vector<MpsTensor> ket, bra;
        bool transition = false;
    };
    // One engine over every device and rank; its factorizations gauge the MPS, as the solve's do.
    // `shapes`: planning a pass, the MPS's block shapes without values (thin QR keeps
    // min(rows, cols)).
    const auto prepare = [&](const SweepPair& pair, PlannedBackend& engine, bool shapes) {
        const auto providers = engine.factorization_providers();
        const auto t0 = Clock::now();
        PairWork work;
        work.transition = pair.bra != pair.ket;
        if (work.transition) {
            auto [bra_sites, ket_sites] = common_shapes(states.retained_of(pair.bra).sites,
                                                        states.retained_of(pair.ket).sites);
            work.ket = right_canonical(ket_sites, executor.get(), providers, shapes);
            work.bra = right_canonical(bra_sites, executor.get(), providers, shapes);
        } else
            work.ket = right_canonical(states.retained_of(pair.ket).sites, executor.get(),
                                       providers, shapes);
        gauge_seconds += since(t0);
        return work;
    };

    // (class, member) of an identity in a layout, if present.
    using Place = std::optional<std::pair<std::size_t, std::size_t>>;
    constexpr auto none = std::numeric_limits<std::size_t>::max();

    // One pair's sweep (its MPS gauged as the sweep moves).
    const auto sweep = [&](SweepResult& result, PairWork work, const Selection& selected,
                           PlannedBackend& backend, bool shapes) {
        const auto providers = backend.factorization_providers();
        const bool transition = work.transition;
        auto& mps = work.ket;
        auto& bra = work.bra;
        // A planned step of the ket on `source` (its stage-2 values the bra's in a transition):
        // the destination's values and layout (every final kept).
        using State = dmrg_detail::PlannedState;
        // The step owns `source`: moved in, it goes once read, as in the solve.
        const auto run = [&](const RecordedStep& step, State source, std::size_t site, bool right) {
            const auto t0 = Clock::now();
            auto out = dmrg_detail::step_state(backend, step, std::move(source), mps[site],
                                               transition ? &bra[site] : nullptr, algebra[site],
                                               site, right);
            step_seconds += since(t0);
            return out;
        };
        const auto load = [&](BatchedState vacuum_state) {
            const auto t0 = Clock::now();
            auto result = dmrg_detail::load_state(backend, std::move(vacuum_state), k);
            storage_seconds += since(t0);
            return result;
        };

        // Right pass: absorb sites L-1 .. 1 and keep each bond's strings for the evaluation
        // that reads them (home = bond - 1).
        // Each kept in the engine's store (device, host, files) as the solve's boundaries are,
        // and read back once.
        std::map<std::size_t, PlannedHandle> right_states;
        std::map<std::size_t, BatchedLayout> right_layouts;
        const auto keep_right = [&](std::size_t cut, const State& kept) {
            const auto t0 = Clock::now();
            right_states.emplace(cut, backend.keep(*kept.values, kept.layout, kept.layout));
            right_layouts.emplace(cut, kept.layout);
            storage_seconds += since(t0);
        };
        {
            auto state = load(dmrg_detail::string_vacuum(mps.back().right_index(), k, true));
            std::size_t cut = k;
            // The moving state's bond is read by an evaluation: keep it when the next step
            // consumes it (or at the end).
            bool pending = !selected.works[k - 1U].empty();
            for (std::size_t site = k - 1U; site >= 1U; --site) {
                StepBuilder builder(state.layout);
                for (std::uint32_t id = 0; id < right_nodes.size(); ++id) {
                    if (selected.right[id] == 0U)
                        continue;
                    const auto& n = right_nodes[id];
                    const bool spawned = id != root && n.local.site == site;
                    const bool carried = (id == root || n.local.site > site) && n.first <= site;
                    if (spawned && n.first <= site)
                        emit(builder, n.parent, id, n.local.kind, n.quantum, fock, energy[site]);
                    else if (carried) {
                        if (!n.carrier)
                            throw std::logic_error("RDM sweep right string has no carrier: node " +
                                                   vm::base::text(id) + " at site " +
                                                   vm::base::text(site));
                        emit(builder, id, id, *n.carrier, n.quantum, fock, energy[site]);
                    }
                }
                if (builder.empty())
                    break;
                const auto step = builder.take();
                if (pending) // kept before the step consumes it
                    keep_right(site + 1U, state);
                state = run(step, std::move(state), site, true);
                cut = site;
                pending = !selected.works[site - 1U].empty();
            }
            if (pending)
                keep_right(cut, state);
        }

        // Left sweep: evaluate at each home site, then absorb it.
        auto left_state = load(dmrg_detail::string_vacuum(mps.front().left_index(), 0U, false));
        for (std::size_t site = 0; site < k; ++site) {
            const auto& indices = selected.works[site];
            if (!indices.empty()) {
                const auto& works = plan.works_[site];
                // X: each needed right string carried through the centre with its home's step.
                State right_state = [&] {
                    const auto t0 = Clock::now();
                    auto layout = std::move(right_layouts.at(site + 1U));
                    auto values = backend.expand(*right_states.at(site + 1U),
                                                 whole_state_expansion(layout), layout);
                    right_states.erase(site + 1U);
                    right_layouts.erase(site + 1U);
                    storage_seconds += since(t0);
                    return State{std::move(values), std::move(layout)};
                }();
                StepBuilder builder(right_state.layout);
                for (std::uint32_t x = 0; x < plan.x_keys_[site].size(); ++x) {
                    if (selected.x[site][x] == 0U)
                        continue;
                    const auto& key = plan.x_keys_[site][x];
                    const auto& r = right_nodes[key.right];
                    const auto& algebra_op = algebra[site][key.dot.kind];
                    const OperatorClass quantum{
                        key.dot.in_spin, r.quantum.particle_delta + algebra_op.particle_delta,
                        r.quantum.point_group_flux + algebra_op.point_group_delta};
                    emit(builder, key.right, x, key.dot.kind, quantum, fock, energy[site]);
                }
                const auto x_step = builder.take();
                const auto x_state = run(x_step, std::move(right_state), site, true);
                const auto& x_layout = x_state.layout;

                // Every (left string, X) pair the works read, numbered in work order.
                const auto& l_layout = left_state.layout;
                auto t0 = Clock::now();
                std::vector<MemberPair> pairs;
                struct Reads {
                    std::size_t plain = none, left_weighted = none, x_weighted = none;
                };
                std::vector<Reads> reads(indices.size());
                {
                    std::vector<Place> left_plain(left_nodes.size()), left_fock(left_nodes.size());
                    std::vector<bool> left_seen(left_nodes.size());
                    std::vector<Place> x_plain(plan.x_keys_[site].size()),
                        x_fock(plan.x_keys_[site].size());
                    for (std::uint32_t x = 0; x < x_plain.size(); ++x) {
                        if (selected.x[site][x] == 0U)
                            continue;
                        x_plain[x] = x_layout.find(string_identity(x, false));
                        if (fock)
                            x_fock[x] = x_layout.find(string_identity(x, true));
                    }
                    const auto pair = [&](const Place& l, const Place& x) {
                        if (!l || !x)
                            return none;
                        pairs.push_back({static_cast<std::uint32_t>(l->first),
                                         static_cast<std::uint32_t>(l->second),
                                         static_cast<std::uint32_t>(x->first),
                                         static_cast<std::uint32_t>(x->second)});
                        return pairs.size() - 1U;
                    };
                    pairs.reserve(indices.size() * (fock ? 3U : 1U));
                    for (std::size_t i = 0; i < indices.size(); ++i) {
                        const auto& w = works[indices[i]];
                        if (!left_seen[w.left]) {
                            left_seen[w.left] = true;
                            left_plain[w.left] = l_layout.find(string_identity(w.left, false));
                            if (fock)
                                left_fock[w.left] = l_layout.find(string_identity(w.left, true));
                        }
                        reads[i].plain = pair(left_plain[w.left], x_plain[w.x]);
                        if (fock) {
                            reads[i].left_weighted = pair(left_fock[w.left], x_plain[w.x]);
                            reads[i].x_weighted = pair(left_plain[w.left], x_fock[w.x]);
                        }
                    }
                }
                pair_count += pairs.size();
                pair_seconds += since(t0);
                t0 = Clock::now();
                const auto values = backend.inner_products(*left_state.values, l_layout,
                                                           *x_state.values, x_layout, pairs);
                inner_seconds += since(t0);
                t0 = Clock::now();
                const auto value = [&](std::size_t i) { return i == none ? 0.0 : values[i]; };
                for (std::size_t i = 0; i < indices.size(); ++i) {
                    const auto& w = works[indices[i]];
                    result.values[w.slot] += w.coefficient * value(reads[i].plain);
                    if (fock)
                        result.fock_values[w.slot] +=
                            w.coefficient *
                            (value(reads[i].left_weighted) + value(reads[i].x_weighted));
                }
                pair_seconds += since(t0);
            }
            if (site + 1U == k)
                break;
            // Absorb the site with its left-canonical tensor.
            {
                const auto t0 = Clock::now();
                const auto normalize = [&](std::vector<MpsTensor>& sites) {
                    if (shapes)
                        planning::normalize_shapes(sites[site], sites[site + 1U], true,
                                                   executor.get(), providers);
                    else {
                        auto gauge = sites[site].left_normalize(executor.get(), providers);
                        sites[site + 1U].absorb_left_gauge(gauge);
                    }
                };
                normalize(mps);
                if (transition)
                    normalize(bra);
                gauge_seconds += since(t0);
            }
            StepBuilder builder(left_state.layout);
            for (std::uint32_t id = 0; id < left_nodes.size(); ++id) {
                if (selected.left[id] == 0U)
                    continue;
                const auto& n = left_nodes[id];
                const bool spawned = id != root && n.local.site == site;
                const bool carried =
                    (id == root || n.local.site < site) && n.last >= site + 1U && !spawned;
                if (spawned && n.last >= site + 1U)
                    emit(builder, n.parent, id, n.local.kind, n.quantum, fock, energy[site]);
                else if (carried) {
                    if (!n.carrier)
                        throw std::logic_error("RDM sweep left string has no carrier: node " +
                                               vm::base::text(id) + " at site " +
                                               vm::base::text(site));
                    emit(builder, id, id, *n.carrier, n.quantum, fock, energy[site]);
                }
            }
            if (builder.empty())
                break;
            const auto step = builder.take();
            left_state = run(step, std::move(left_state), site, false);
        }
    };

    {
        // The gauge factorizations run their blocks on task lanes with single-threaded BLAS, as
        // the solver's do: a threaded BLAS (an OpenMP OpenBLAS sized by OMP_NUM_THREADS) on
        // every lane would oversubscribe the cores.
        const vm::linalg::SingleThreadedBlas single_threaded_blas;
        const auto available = backend.capacities();
        const auto capacities =
            planning_capacity.empty() ? std::span(available) : planning_capacity;
        if (capacities.size() != backend.devices())
            throw std::invalid_argument("RDM planning capacities do not match the device count: " +
                                        vm::base::text(capacities.size()) + " capacities for " +
                                        vm::base::text(backend.devices()) + " devices");
        std::vector<std::vector<Selection>> pair_passes(pairs.size());
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const auto t0 = Clock::now();
            const auto saved = std::tuple{gauge_seconds, step_seconds,  storage_seconds,
                                          pair_seconds,  inner_seconds, pair_count};
            const bool transition = pairs[p].bra != pairs[p].ket;
            std::vector<std::size_t> groups;
            for (std::size_t site = 0; site < k; ++site)
                for (const auto& w : plan.works_[site])
                    if (w.transition_only == 0U || transition)
                        groups.push_back(group_of(w, site));
            std::sort(groups.begin(), groups.end());
            groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
            auto& passes = pair_passes[p];
            const auto bisect = [&](auto&& self, std::size_t begin, std::size_t end) -> void {
                auto selected = select(transition, groups[begin], groups[end - 1U] + 1U);
                // QR scheduling is local to each process; its footprint repeats on each rank.
                const auto count = [&]<class Planner>() {
                    Planner planner(backend.devices(), backend.chunk_elements(), 0U,
                                    backend.factorization_providers().size() /
                                        device_factorizations_per_gpu);
                    planner.replay = true;
                    auto work = prepare(pairs[p], planner, true);
                    SweepResult ignored;
                    ignored.values.resize(request.nslots);
                    if (fock)
                        ignored.fock_values.resize(request.nslots);
                    sweep(ignored, std::move(work), selected, planner, true);
                    planner.flush_gauge();
                    return planner.peak;
                };
                const auto peak = count.template operator()<planning::PlanningBackend>();
                for (std::size_t d = 0; d < capacities.size(); ++d)
                    if (peak[d] > capacities[d]) {
                        if (end - begin == 1U)
                            throw std::runtime_error("RDM first-site group " +
                                                     std::to_string(groups[begin]) + " device " +
                                                     std::to_string(d) + " requires " +
                                                     std::to_string(peak[d]) + " bytes; capacity " +
                                                     std::to_string(capacities[d]) + " bytes");
                        const auto middle = begin + (end - begin) / 2U;
                        self(self, begin, middle);
                        self(self, middle, end);
                        return;
                    }
                passes.push_back(std::move(selected));
            };
            if (!groups.empty())
                bisect(bisect, 0U, groups.size());
            std::tie(gauge_seconds, step_seconds, storage_seconds, pair_seconds, inner_seconds,
                     pair_count) = saved;
            pass_plan_seconds += since(t0);
        }
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const bool transition = pairs[p].bra != pairs[p].ket;
            auto work = prepare(pairs[p], backend, false);
            for (const auto& selected : pair_passes[p]) {
                PairWork copy;
                copy.transition = transition;
                for (const auto& site : work.ket)
                    copy.ket.push_back(site.clone());
                for (const auto& site : work.bra)
                    copy.bra.push_back(site.clone());
                sweep(results[p], std::move(copy), selected, backend, false);
                backend.release_free_memory();
                ++pass_count;
            }
        }
    }

    const auto normalization_started = Clock::now();
    for (std::size_t p = 0; p < pairs.size(); ++p) {
        const auto norm = states.normalization(pairs[p]);
        for (auto& v : results[p].values)
            v /= norm;
        for (auto& v : results[p].fock_values)
            v /= norm;
    }
    normalization_seconds = since(normalization_started);
    if (timed_request.timing != nullptr) {
        const auto statistics = backend.statistics();
        timed_request.timing->step_flops = statistics.step_flops;
        timed_request.timing->report = backend.take_report();
        timed_request.timing->sweep_seconds = {{"symbolic_plan", plan_seconds},
                                               {"pass_plan", pass_plan_seconds},
                                               {"gauge", gauge_seconds},
                                               {"steps", step_seconds},
                                               {"pair_lists", pair_seconds},
                                               {"inner_products", inner_seconds},
                                               {"boundary_storage", storage_seconds},
                                               {"normalization", normalization_seconds}};
        timed_request.timing->counts = {
            {"passes", double(pass_count)},
            {"steps", double(statistics.steps)},
            {"inner_products", double(statistics.inner_products)},
            {"pairs", double(pair_count)},
            {"pair_received_bytes", double(statistics.pair_received_bytes)},
            {"pair_pieces", double(statistics.pair_pieces)}};
    }
    return results;
}

} // namespace vibemaquis::measurement_detail

namespace vibemaquis {

double overlap(const WF& bra, const WF& ket, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    const measurement_detail::SweepPair pair{&bra, &ket};
    const measurement_detail::RetainedPairs states(std::span(&pair, 1U), false);
    const auto& retained = states.retained_of(&ket);
    std::vector<LocalAlgebra> algebra;
    algebra.reserve(retained.irreps.size());
    for (const auto pg : retained.irreps)
        algebra.emplace_back(pg);
    auto backend = make_engine(execution);
    return dmrg_detail::overlap(*backend, states.retained_of(&bra).sites, retained.sites, algebra) /
           states.normalization(pair);
}

} // namespace vibemaquis

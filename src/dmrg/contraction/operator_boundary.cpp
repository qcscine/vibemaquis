#include "dmrg/contraction/operator_boundary.hpp"
#include "base/text.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/conventions.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/contraction/symbolic_step.hpp"
#include "dmrg/runtime/timeline.hpp"

#include "execution/task_executor.hpp"
#include <exception>
#include <thread>
#include <unordered_set>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>

namespace vibemaquis {
namespace {

// The term's active factors as site:operator-kind pairs, naming the failing term.
std::string term_text(const TaggedTerm& term) {
    std::string text =
        "term with " + vm::base::text(term.active_factors().size()) + " active factors (site:kind";
    for (const auto& factor : term.active_factors())
        text +=
            " " + vm::base::text(factor.site) + ":" + vm::base::text(static_cast<int>(factor.kind));
    return text + ")";
}

std::string identity_text(const OperatorIdentity& id) {
    return "(family " + vm::base::text(static_cast<int>(id.family)) + ", first " +
           vm::base::text(id.first) + ", second " + vm::base::text(id.second) + ", two-rank " +
           vm::base::text(id.two_rank) + ", external delta " +
           vm::base::text(id.external_particle_delta) + ")";
}

// Relative bound of the coefficient invariants (closure proportionality, Hermitian
// partner rows); exact rows agree to a few ulp.
constexpr double coefficient_tolerance = 1e-12; // numeric-literal: invariant tolerance

template <class Step, class Operator>
Operator onsite_pair(Step& step, const Operator& scalar, int particle_delta, int two_rank,
                     bool right) {
    const auto& member = onsite_pair_member(particle_delta, two_rank);
    auto value = step.apply(scalar, member.kind(right), two_rank);
    if (member.factor != 1.0)
        step.scale(value, member.factor);
    return value;
}

bool is_carrier(LocalOperatorKind kind) noexcept {
    return kind == LocalOperatorKind::identity || kind == LocalOperatorKind::identity_full ||
           kind == LocalOperatorKind::fill;
}

int side_particle_delta(const TaggedTerm& term, std::size_t cut, bool left,
                        std::span<const PG> orbital_irreps) {
    int result = 0;
    for (const auto& factor : term.active_factors()) {
        if (!is_carrier(factor.kind) && ((factor.site < cut) == left))
            result += shared_local_algebra(orbital_irreps[factor.site])[factor.kind].particle_delta;
    }
    return result;
}

LocalOperatorKind single_kind_at(const TaggedTerm& term, std::size_t site) {
    const auto factor =
        std::find_if(term.active_factors().begin(), term.active_factors().end(),
                     [site](const TaggedFactor& candidate) {
                         return candidate.site == site && !is_carrier(candidate.kind);
                     });
    if (factor == term.active_factors().end())
        throw std::logic_error("single continuation factor is absent: site " +
                               vm::base::text(site) + ", " + term_text(term));
    return factor->kind;
}

std::vector<std::size_t> source_sites(const TaggedTerm& term, std::size_t cut, bool left) {
    std::vector<std::size_t> result;
    result.reserve(term.source_indices.size());
    for (const int site : term.source_indices) {
        if (site >= 0 && ((static_cast<std::size_t>(site) < cut) == left))
            result.push_back(static_cast<std::size_t>(site));
    }
    std::sort(result.begin(), result.end());
    return result;
}

const TaggedTerm& term_value(const TaggedTerm& term) noexcept {
    return term;
}
const TaggedTerm& term_value(const TaggedTerm* term) noexcept {
    return *term;
}

const std::vector<ProjectedPath>& projection_values(ProjectionCache* cache, const TaggedTerm& term,
                                                    std::size_t cut,
                                                    std::span<const PG> orbital_irreps,
                                                    std::vector<ProjectedPath>& temporary) {
    if (cache == nullptr) {
        temporary = project_tagged_path(term, cut, orbital_irreps);
        return temporary;
    }
    const auto key = std::pair{&term, cut};
    const auto found = cache->find(key);
    if (found != cache->end())
        return found->second;
    return cache->emplace(key, project_tagged_path(term, cut, orbital_irreps)).first->second;
}

std::array<std::size_t, 2U> ordered_pair_sites(const TaggedTerm& term, std::size_t cut, bool left,
                                               int particle_delta,
                                               std::span<const PG> orbital_irreps) {
    const auto sites = source_sites(term, cut, left);
    if (sites.size() != 2U)
        throw std::logic_error("pair complement support is not binary: cut " + vm::base::text(cut) +
                               ", " + (left ? "left" : "right") + " side has " +
                               vm::base::text(sites.size()) + " source sites, " + term_text(term));
    if (particle_delta != 0 || sites[0] == sites[1])
        return {sites[0], sites[1]};
    std::optional<std::size_t> creator;
    std::optional<std::size_t> annihilator;
    for (const auto& factor : term.active_factors()) {
        if (is_carrier(factor.kind) || ((factor.site < cut) != left))
            continue;
        const int delta =
            shared_local_algebra(orbital_irreps[factor.site])[factor.kind].particle_delta;
        if (delta == 1)
            creator = factor.site;
        if (delta == -1)
            annihilator = factor.site;
    }
    if (!creator || !annihilator)
        throw std::logic_error(
            "neutral-pair orientation is unresolved: cut " + vm::base::text(cut) + ", " +
            (left ? "left" : "right") + " side, creator " + (creator ? "found" : "missing") +
            ", annihilator " + (annihilator ? "found" : "missing") + ", " + term_text(term));
    return {*creator, *annihilator};
}

// The operator state one recurrence step consumes and produces, for host operators or
// value-free handles.
template <class Op>
struct SymbolicState {
    std::vector<std::optional<Op>> creation;
    std::vector<std::optional<Op>> annihilation;
    Op scalar{};
    std::map<PairKey, Op> creation_pairs;
    std::map<PairKey, Op> annihilation_pairs;
    std::map<PairKey, Op> neutral_pairs;
    std::map<PairComplementKey, Op> pairs;
    std::map<SingleComplementKey, Op> four_body;
    std::map<SingleComplementKey, Op> one_body;
    std::optional<Op> scalar_complement;
};

template <class Op>
const Op& resident_prefix(const SymbolicState<Op>& state, const TaggedTerm& term, std::size_t cut,
                          bool left, int two_rank, std::span<const PG> orbital_irreps) {
    const auto sites = source_sites(term, cut, left);
    const int delta = side_particle_delta(term, cut, left, orbital_irreps);
    if (sites.empty()) {
        if (two_rank != 0 || delta != 0)
            throw std::logic_error("empty resident prefix is not scalar: cut " +
                                   vm::base::text(cut) + ", two-rank " + vm::base::text(two_rank) +
                                   ", particle delta " + vm::base::text(delta) + ", " +
                                   term_text(term));
        return state.scalar;
    }
    if (sites.size() == 1U) {
        if (two_rank != 1 || std::abs(delta) != 1)
            throw std::logic_error("resident single prefix has invalid metadata: cut " +
                                   vm::base::text(cut) + ", two-rank " + vm::base::text(two_rank) +
                                   " (expected 1), particle delta " + vm::base::text(delta) +
                                   " (expected +-1), " + term_text(term));
        const auto& family = delta > 0 ? state.creation : state.annihilation;
        if (sites.front() >= family.size() || !family[sites.front()])
            throw std::logic_error("resident single prefix is absent: site " +
                                   vm::base::text(sites.front()) + ", particle delta " +
                                   vm::base::text(delta) + ", " + vm::base::text(family.size()) +
                                   " sites in the state");
        return *family[sites.front()];
    }
    if (sites.size() == 2U) {
        const auto ordered = ordered_pair_sites(term, cut, left, delta, orbital_irreps);
        const auto& family = delta > 0   ? state.creation_pairs
                             : delta < 0 ? state.annihilation_pairs
                                         : state.neutral_pairs;
        const auto found = family.find({ordered[0], ordered[1], two_rank});
        if (found == family.end())
            throw std::logic_error("resident pair prefix is absent: pair (" +
                                   vm::base::text(ordered[0]) + ", " + vm::base::text(ordered[1]) +
                                   "), two-rank " + vm::base::text(two_rank) + ", particle delta " +
                                   vm::base::text(delta));
        return found->second;
    }
    throw std::logic_error("direct exception has more than a pair prefix: cut " +
                           vm::base::text(cut) + ", " + (left ? "left" : "right") + " side has " +
                           vm::base::text(sites.size()) + " source sites, " + term_text(term));
}

// A coefficient written for the coincident-orbital local kind applies to the
// stored pair member with the reciprocal of the member's generated factor.
double pair_basis_ratio(std::array<std::size_t, 2U> sites, int particle_delta, int two_rank) {
    if (sites[0] != sites[1])
        return 1.0;
    if (particle_delta != 0 && std::abs(particle_delta) != 2)
        throw std::logic_error("onsite pair has invalid particle flux: particle delta " +
                               vm::base::text(particle_delta) + " (expected 0 or +-2), two-rank " +
                               vm::base::text(two_rank) + ", site " + vm::base::text(sites[0]));
    return onsite_pair_member(particle_delta, two_rank).reciprocal;
}

using PairCoefficientRow = std::vector<std::pair<PairKey, double>>;
using PairCoefficients = std::map<PairComplementKey, PairCoefficientRow>;

auto find_coefficient(const PairCoefficientRow& row, PairKey key) {
    const auto found =
        std::lower_bound(row.begin(), row.end(), key,
                         [](const auto& entry, PairKey value) { return entry.first < value; });
    return found != row.end() && found->first == key ? found : row.end();
}

template <class Op, class Engine>
void accumulate_pair_coefficients(const PairCoefficients& coefficients, std::size_t site,
                                  bool right, const std::map<PairKey, Op>& creation,
                                  const std::map<PairKey, Op>& annihilation,
                                  const std::map<PairKey, Op>& neutral,
                                  std::map<PairComplementKey, Op>& destination, Engine& step,
                                  bool all = false) {
    struct Job {
        PairComplementKey external;
        std::vector<std::pair<const Op*, double>> sources;
        std::optional<Op> result;
    };
    std::vector<Job> jobs;
    jobs.reserve(coefficients.size());
    for (const auto& [external, expansion] : coefficients) {
        Job job;
        job.external = external;
        for (const auto& [internal, coefficient] : expansion) {
            if (coefficient == 0.0 ||
                (!all && (right ? std::min(internal.first, internal.second)
                                : std::max(internal.first, internal.second)) != site))
                continue;
            const int owned_delta = -external.external_particle_delta;
            const auto& family = owned_delta > 0   ? creation
                                 : owned_delta < 0 ? annihilation
                                                   : neutral;
            const auto source = family.find(internal);
            if (source == family.end())
                throw std::logic_error(std::string(right ? "right sweep bare pair is absent"
                                                         : "left sweep bare pair is absent") +
                                       ": pair (" + vm::base::text(internal.first) + ", " +
                                       vm::base::text(internal.second) + "), two-rank " +
                                       vm::base::text(internal.two_rank) + ", owned delta " +
                                       vm::base::text(owned_delta) + ", site " +
                                       vm::base::text(site));
            job.sources.emplace_back(&source->second, coefficient);
            if constexpr (std::is_same_v<Op, SymbolicOperator>)
                if (all)
                    step.crossover_pair(external, internal, source->second, coefficient);
        }
        if (job.sources.empty())
            continue;
        const auto where = destination.find(external);
        if (where != destination.end())
            job.result.emplace(std::move(where->second));
        jobs.push_back(std::move(job));
    }
    const auto execute_job = [&](std::size_t index) {
        auto& job = jobs[index];
        for (const auto& [source, coefficient] : job.sources) {
            if (!job.result)
                job.result.emplace(step.scaled_copy(*source, coefficient));
            else
                step.axpy(*job.result, coefficient, *source);
        }
    };
    for (std::size_t index = 0U; index < jobs.size(); ++index)
        execute_job(index);
    for (auto& job : jobs) {
        const auto where = destination.find(job.external);
        if (where == destination.end())
            destination.emplace(job.external, std::move(*job.result));
        else
            where->second = std::move(*job.result);
    }
}

template <class Terms>
PairCoefficients
compile_pair_coefficients(std::size_t nsites, std::size_t cut, bool owned_left, const Terms& terms,
                          std::span<const PG> orbital_irreps,
                          std::optional<std::size_t> injection_site_filter = std::nullopt,
                          ProjectionCache* projection_cache = nullptr) {
    if (nsites == 0U || orbital_irreps.size() != nsites || cut > nsites)
        throw std::invalid_argument("pair complement lattice is inconsistent: nsites " +
                                    vm::base::text(nsites) + ", orbital irreps " +
                                    vm::base::text(orbital_irreps.size()) + ", cut " +
                                    vm::base::text(cut));
    PairCoefficients coefficients;
    for (const auto& entry : terms) {
        const auto& term = term_value(entry);
        const auto owned_sites = source_sites(term, cut, owned_left);
        const auto external_sites = source_sites(term, cut, !owned_left);
        if (owned_sites.size() != 2U || external_sites.size() != 2U)
            continue;
        const int owned_delta = side_particle_delta(term, cut, owned_left, orbital_irreps);
        const int external_delta = side_particle_delta(term, cut, !owned_left, orbital_irreps);
        if (external_delta != -owned_delta)
            throw std::logic_error("charge-pair complement is not particle neutral: cut " +
                                   vm::base::text(cut) + ", owned delta " +
                                   vm::base::text(owned_delta) + ", external delta " +
                                   vm::base::text(external_delta) + ", " + term_text(term));
        const auto internal_sites =
            ordered_pair_sites(term, cut, owned_left, owned_delta, orbital_irreps);
        if (injection_site_filter &&
            (owned_left ? std::max(internal_sites[0], internal_sites[1])
                        : std::min(internal_sites[0], internal_sites[1])) != *injection_site_filter)
            continue;
        const auto ordered_external =
            ordered_pair_sites(term, cut, !owned_left, external_delta, orbital_irreps);
        std::vector<ProjectedPath> temporary_projection;
        for (const auto& component :
             projection_values(projection_cache, term, cut, orbital_irreps, temporary_projection)) {
            if (component.two_rank != 0 && component.two_rank != 2)
                throw std::logic_error("charge-pair complement has invalid rank: two-rank " +
                                       vm::base::text(component.two_rank) +
                                       " (expected 0 or 2), cut " + vm::base::text(cut) + ", " +
                                       term_text(term));
            const PairKey internal{internal_sites[0], internal_sites[1], component.two_rank};
            const PairComplementKey external{ordered_external[0], ordered_external[1],
                                             component.two_rank, external_delta};
            const double basis_ratio =
                pair_basis_ratio(internal_sites, owned_delta, component.two_rank) *
                pair_basis_ratio(ordered_external, external_delta, component.two_rank);
            coefficients[external].emplace_back(internal,
                                                term.coefficient * component.weight * basis_ratio);
        }
    }
    for (auto& [external, row] : coefficients) {
        (void)external;
        // Equal keys keep input order, so the sums retain the map's rounding.
        std::stable_sort(row.begin(), row.end(),
                         [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
        std::size_t size = 0U;
        for (std::size_t first = 0U; first < row.size();) {
            const auto key = row[first].first;
            double weight = 0.0;
            do {
                weight += row[first++].second;
            } while (first < row.size() && row[first].first == key);
            row[size++] = {key, weight};
        }
        row.resize(size);
        row.shrink_to_fit();
    }
    return coefficients;
}

} // namespace

namespace {

struct SingleComplementTransition {
    std::size_t injection_site = 0U;
    PairComplementKey pair;
    SingleComplementKey single;
    LocalOperatorKind local_kind = LocalOperatorKind::identity;
    double scale = 0.0;
};

struct SingleTransitionLess {
    bool operator()(const SingleComplementTransition& lhs,
                    const SingleComplementTransition& rhs) const noexcept {
        return std::tuple{lhs.injection_site,
                          lhs.pair.first,
                          lhs.pair.second,
                          lhs.pair.two_rank,
                          lhs.pair.external_particle_delta,
                          lhs.single.site,
                          lhs.single.external_particle_delta,
                          lhs.single.continuation_kind,
                          lhs.local_kind} < std::tuple{rhs.injection_site,
                                                       rhs.pair.first,
                                                       rhs.pair.second,
                                                       rhs.pair.two_rank,
                                                       rhs.pair.external_particle_delta,
                                                       rhs.single.site,
                                                       rhs.single.external_particle_delta,
                                                       rhs.single.continuation_kind,
                                                       rhs.local_kind};
    }
};

struct DirectSinglePath {
    std::span<const TaggedFactor> factors;
    std::vector<int> ranks;
};

struct DirectSinglePathLess {
    bool operator()(const DirectSinglePath& lhs, const DirectSinglePath& rhs) const noexcept {
        if (active_factors_less(lhs.factors, rhs.factors))
            return true;
        if (active_factors_less(rhs.factors, lhs.factors))
            return false;
        return lhs.ranks < rhs.ranks;
    }
};

// The structural scale is a frozen function of the term's projection key, so terms that
// share a transition key must select the identical table value.
template <class Transition, class Less>
void insert_transition(std::set<Transition, Less>& unique, const Transition& transition) {
    const auto [where, inserted] = unique.insert(transition);
    if (!inserted && where->scale != transition.scale)
        throw std::logic_error(
            "transition key selects two structural scales: " + vm::base::text(where->scale) +
            " and " + vm::base::text(transition.scale));
}

template <class Terms>
std::vector<SingleComplementTransition>
compile_right_single_transitions(std::size_t cut, const Terms& terms,
                                 std::span<const PG> orbital_irreps,
                                 std::optional<std::size_t> injection_site_filter = std::nullopt) {
    std::set<SingleComplementTransition, SingleTransitionLess> unique;
    for (const auto& entry : terms) {
        const auto& term = term_value(entry);
        const auto owned_sites = source_sites(term, cut, false);
        const auto external_sites = source_sites(term, cut, true);
        if (owned_sites.size() != 3U || external_sites.size() != 1U)
            continue;
        const std::size_t injection_site = owned_sites.front();
        if (injection_site_filter && injection_site != *injection_site_filter)
            continue;
        if (std::count(owned_sites.begin(), owned_sites.end(), injection_site) != 1)
            continue;
        const std::size_t pair_cut = injection_site + 1U;
        const auto suffix_sites = source_sites(term, pair_cut, false);
        const auto pair_external_sites = source_sites(term, pair_cut, true);
        if (suffix_sites.size() != 2U || pair_external_sites.size() != 2U)
            continue;
        const auto local =
            std::find_if(term.active_factors().begin(), term.active_factors().end(),
                         [&](const TaggedFactor& factor) {
                             return factor.site == injection_site && !is_carrier(factor.kind);
                         });
        if (local == term.active_factors().end())
            throw std::logic_error(
                "right single-complement injection factor is absent: injection site " +
                vm::base::text(injection_site) + ", cut " + vm::base::text(cut) + ", " +
                term_text(term));
        const int final_external_delta = side_particle_delta(term, cut, true, orbital_irreps);
        if (std::abs(final_external_delta) != 1)
            throw std::logic_error(
                "right single complement has invalid external flux: external delta " +
                vm::base::text(final_external_delta) + " (expected +-1), cut " +
                vm::base::text(cut) + ", " + term_text(term));
        const int pair_external_delta = side_particle_delta(term, pair_cut, true, orbital_irreps);
        const auto pair_sites =
            ordered_pair_sites(term, pair_cut, true, pair_external_delta, orbital_irreps);
        // Only three separately carried suffix legs recouple here; a suffix reduced on one
        // site is a direct right single.
        if (std::count_if(term.active_factors().begin(), term.active_factors().end(),
                          [cut](const auto& factor) {
                              return factor.site >= cut && !is_carrier(factor.kind);
                          }) != 3)
            continue;
        const auto local_spin =
            shared_local_algebra(orbital_irreps[injection_site])[local->kind].spin;
        for (const auto& [pair_rank, scale] :
             structural_scales(ScaleFamily::right_single, term, cut, pair_cut, orbital_irreps)) {
            if (couple({1, 0}, local_spin).two_rank != pair_rank || scale == 0.0)
                continue;
            insert_transition(unique,
                              {injection_site,
                               {pair_sites[0], pair_sites[1], pair_rank, pair_external_delta},
                               {external_sites.front(), final_external_delta,
                                single_kind_at(term, external_sites.front())},
                               local->kind,
                               scale});
        }
    }
    return {unique.begin(), unique.end()};
}

struct RightPromotionRecord {
    SingleComplementTransition transition;
    PairKey internal;
    int owned_delta = 0;
    double coefficient = 0.0;
};

std::vector<RightPromotionRecord>
compile_right_promotion_records(std::size_t site, std::span<const TaggedTerm* const> terms,
                                std::span<const PG> orbital_irreps,
                                ProjectionCache& projection_cache) {
    const std::size_t old_cut = site + 1U;
    std::vector<RightPromotionRecord> records;
    for (const auto* term_pointer : terms) {
        const auto& term = *term_pointer;
        const std::span<const TaggedTerm> one{&term, 1U};
        for (const auto& transition :
             compile_right_single_transitions(site, one, orbital_irreps, site)) {
            if (transition.injection_site != site)
                continue;
            const int owned_delta = side_particle_delta(term, old_cut, false, orbital_irreps);
            const auto internal_sites =
                ordered_pair_sites(term, old_cut, false, owned_delta, orbital_irreps);
            const auto external_sites = ordered_pair_sites(
                term, old_cut, true, transition.pair.external_particle_delta, orbital_irreps);
            if (external_sites[0] != transition.pair.first ||
                external_sites[1] != transition.pair.second)
                throw std::logic_error(
                    "right sweep transition pair orientation differs: external pair (" +
                    vm::base::text(external_sites[0]) + ", " + vm::base::text(external_sites[1]) +
                    "), transition pair (" + vm::base::text(transition.pair.first) + ", " +
                    vm::base::text(transition.pair.second) + "), site " + vm::base::text(site) +
                    ", " + term_text(term));
            std::vector<ProjectedPath> temporary_projection;
            for (const auto& component : projection_values(&projection_cache, term, old_cut,
                                                           orbital_irreps, temporary_projection)) {
                if (component.two_rank != transition.pair.two_rank)
                    continue;
                const PairKey internal{internal_sites[0], internal_sites[1], component.two_rank};
                const double coefficient =
                    term.coefficient * component.weight *
                    pair_basis_ratio(internal_sites, owned_delta, component.two_rank) *
                    pair_basis_ratio(external_sites, transition.pair.external_particle_delta,
                                     component.two_rank);
                if (coefficient != 0.0)
                    records.push_back({transition, internal, owned_delta, coefficient});
            }
        }
    }
    return records;
}

struct PairClosureKey {
    PairComplementKey pair;
    std::optional<SingleComplementKey> single;
    LocalOperatorKind local = LocalOperatorKind::identity;
    friend bool operator<(const PairClosureKey& a, const PairClosureKey& b) {
        const auto key = [](const PairClosureKey& x) {
            return std::tuple{x.pair.first,
                              x.pair.second,
                              x.pair.two_rank,
                              x.pair.external_particle_delta,
                              x.single.has_value(),
                              x.single ? x.single->site : 0U,
                              x.single ? x.single->external_particle_delta : 0,
                              x.single ? x.single->continuation_kind : LocalOperatorKind::identity,
                              x.local};
        };
        return key(a) < key(b);
    }
};
struct PairClosure {
    PairClosureKey key;
    PairCoefficientRow normal;
    double scale = 0.0;
};

SingleComplementKey canonical_single(SingleComplementKey key, bool right) {
    // The coupling-action variants have identical reduced matrices. The external single
    // closes rank 1 to 0 on the left, and opens 0 to 1 on the right.
    key.continuation_kind =
        key.external_particle_delta > 0
            ? (right ? LocalOperatorKind::create_fill : LocalOperatorKind::create)
            : (right ? LocalOperatorKind::destroy_fill : LocalOperatorKind::destroy);
    return key;
}

std::vector<PairClosure> compile_pair_closures(std::size_t site, bool right, std::size_t nsites,
                                               std::span<const TaggedTerm* const> terms,
                                               std::span<const PG> irreps, ProjectionCache& cache,
                                               bool weighted) {
    const auto old_cut = right ? site + 1U : site;
    const auto next_cut = right ? site : site + 1U;
    std::map<PairClosureKey, std::map<PairKey, double>> rows;
    // Weighted closures reuse the public pair complement times one exact structural scale per
    // key; every term reaching a key must select the identical table value.
    std::map<PairClosureKey, double> scales;
    const auto add = [&](PairClosureKey key, PairKey internal, double weight, double scale) {
        if (key.single) {
            key.single = canonical_single(*key.single, right);
            const int local_delta =
                key.pair.external_particle_delta - key.single->external_particle_delta;
            // Use the same physical matrix with the action appropriate to this tree.
            const bool up = right ? key.pair.two_rank == 2 : key.pair.two_rank == 0;
            key.local = local_delta > 0
                            ? (right ? (up ? LocalOperatorKind::create_couple_up
                                           : LocalOperatorKind::create)
                                     : (up ? LocalOperatorKind::create_fill
                                           : LocalOperatorKind::create_fill_couple_down))
                            : (right ? (up ? LocalOperatorKind::destroy_couple_up
                                           : LocalOperatorKind::destroy)
                                     : (up ? LocalOperatorKind::destroy_fill
                                           : LocalOperatorKind::destroy_fill_couple_down));
        }
        rows[key][internal] += weight;
        if (!weighted)
            return;
        const auto [where, inserted] = scales.emplace(key, scale);
        if (!inserted && where->second != scale)
            throw std::logic_error(
                "closure key selects two structural scales: " + vm::base::text(where->second) +
                " and " + vm::base::text(scale) + ", site " + vm::base::text(site));
    };
    if (right)
        for (const auto& record : compile_right_promotion_records(site, terms, irreps, cache))
            add({record.transition.pair, record.transition.single, record.transition.local_kind},
                record.internal, record.coefficient * record.transition.scale,
                record.transition.scale);
    for (const auto* entry : terms) {
        const auto& term = *entry;
        const auto owned = source_sites(term, next_cut, !right);
        const auto external = source_sites(term, next_cut, right);
        const auto prefix = source_sites(term, old_cut, !right);
        if (prefix.size() != 2U || owned.empty() || (right ? owned.front() : owned.back()) != site)
            continue;
        const bool single = owned.size() == 3U && external.size() == 1U;
        const bool scalar = owned.size() == 4U && external.empty();
        if (!single && !scalar)
            continue;
        if (right && single) {
            const auto factors = std::count_if(
                term.active_factors().begin(), term.active_factors().end(),
                [next_cut](const auto& f) { return f.site >= next_cut && !is_carrier(f.kind); });
            if (factors == 3)
                continue; // recoupled above
        }
        const auto local =
            std::find_if(term.active_factors().begin(), term.active_factors().end(),
                         [site](const auto& f) { return f.site == site && !is_carrier(f.kind); });
        if (local == term.active_factors().end())
            throw std::logic_error("closure local factor is absent: site " + vm::base::text(site) +
                                   ", cut " + vm::base::text(next_cut) + ", " + term_text(term));
        const auto index = static_cast<std::size_t>(local - term.active_factors().begin());
        const int delta = side_particle_delta(term, old_cut, !right, irreps);
        const auto internal = ordered_pair_sites(term, old_cut, !right, delta, irreps);
        const auto outside = ordered_pair_sites(term, old_cut, right, -delta, irreps);
        std::vector<StructuralScale> term_scales;
        if (weighted)
            term_scales =
                structural_scales(right ? ScaleFamily::right_closure : ScaleFamily::left_closure,
                                  term, next_cut, old_cut, irreps,
                                  outside[0] != outside[1] ? OutsidePair::distinct
                                  : delta == 0             ? OutsidePair::onsite_neutral
                                                           : OutsidePair::onsite_charge);
        const auto append = [&](int rank, double coefficient) {
            double scale = 0.0;
            if (weighted) {
                const auto found =
                    std::find_if(term_scales.begin(), term_scales.end(),
                                 [rank](const auto& row) { return row.two_rank == rank; });
                if (found == term_scales.end())
                    throw std::logic_error("closure rank has no structural scale: rank " +
                                           vm::base::text(rank) + " among " +
                                           vm::base::text(term_scales.size()) + " scales, site " +
                                           vm::base::text(site) + ", " + term_text(term));
                scale = found->scale;
            }
            PairClosureKey key{{outside[0], outside[1], rank, -delta}, {}, local->kind};
            if (single)
                key.single = SingleComplementKey{external[0],
                                                 side_particle_delta(term, next_cut, right, irreps),
                                                 single_kind_at(term, external[0])};
            add(key, {internal[0], internal[1], rank},
                coefficient * pair_basis_ratio(internal, delta, rank), scale);
        };
        if (right)
            append(term.bond_spins[index + 1U].two_rank, term.coefficient);
        else {
            std::vector<ProjectedPath> temporary;
            for (const auto& component :
                 projection_values(&cache, term, next_cut, irreps, temporary))
                append(index == 0U ? 0 : component.left_path[index - 1U],
                       term.coefficient * component.weight);
        }
    }
    PairCoefficients base;
    if (weighted) {

        base =
            compile_pair_coefficients(nsites, old_cut, !right, terms, irreps, std::nullopt, &cache);
    }
    std::vector<PairClosure> result;
    for (auto& [key, row] : rows) {
        std::erase_if(row, [](const auto& x) { return x.second == 0.0; });
        if (row.empty())
            continue;
        PairClosure closure{key, {}, 0.0};
        if (!weighted) {
            closure.normal.assign(row.begin(), row.end());
        } else {
            const auto& reference = base.at(key.pair);
            closure.scale = scales.at(key);
            // Invariant: the closure's terms are exactly those of the public pair, each
            // carrying the key's structural ratio.
            for (const auto& [internal, weight] : reference) {
                const double desired = row.contains(internal) ? row.at(internal) : 0.0;
                if (std::abs(desired - closure.scale * weight) >
                    coefficient_tolerance * (1.0 + std::abs(desired)))
                    throw std::logic_error("closure differs from public pair coefficients: pair (" +
                                           vm::base::text(internal.first) + ", " +
                                           vm::base::text(internal.second) + "), two-rank " +
                                           vm::base::text(internal.two_rank) + ", closure " +
                                           vm::base::text(desired) + ", expected " +
                                           vm::base::text(closure.scale * weight));
            }
            for (const auto& [internal, weight] : row) {
                const auto found = find_coefficient(reference, internal);
                const double other = found != reference.end() ? found->second : 0.0;
                if (std::abs(weight - closure.scale * other) >
                    coefficient_tolerance * (1.0 + std::abs(weight)))
                    throw std::logic_error("closure has an unrepresented pair coefficient: pair (" +
                                           vm::base::text(internal.first) + ", " +
                                           vm::base::text(internal.second) + "), two-rank " +
                                           vm::base::text(internal.two_rank) + ", closure " +
                                           vm::base::text(weight) + ", expected " +
                                           vm::base::text(closure.scale * other));
            }
        }
        result.push_back(std::move(closure));
    }
    return result;
}

} // namespace

namespace {

struct ScalarComplementTransition {
    std::size_t injection_site = 0U;
    SingleComplementKey single;
    LocalOperatorKind local_kind = LocalOperatorKind::identity;
    double scale = 0.0;
};

struct ScalarTransitionLess {
    bool operator()(const ScalarComplementTransition& lhs,
                    const ScalarComplementTransition& rhs) const noexcept {
        return std::tuple{lhs.injection_site, lhs.single.site, lhs.single.external_particle_delta,
                          lhs.single.continuation_kind, lhs.local_kind} <
               std::tuple{rhs.injection_site, rhs.single.site, rhs.single.external_particle_delta,
                          rhs.single.continuation_kind, rhs.local_kind};
    }
};

// The scalar reached from the doublet single after the injection site; its scale is the
// generated right-scalar structural scale (docs/developer/theory.md §3.6).
ScalarComplementTransition right_scalar_transition(const TaggedTerm& term,
                                                   std::size_t injection_site,
                                                   LocalOperatorKind local_kind, int single_delta,
                                                   std::span<const PG> orbital_irreps) {
    for (const auto& [single_rank, scale] : structural_scales(
             ScaleFamily::right_scalar, term, injection_site, injection_site + 1U, orbital_irreps))
        if (single_rank == 1)
            return {injection_site, {injection_site, single_delta, local_kind}, local_kind, scale};
    throw std::logic_error("right scalar transition has no doublet single row: injection site " +
                           vm::base::text(injection_site) + ", single delta " +
                           vm::base::text(single_delta) + ", " + term_text(term));
}

std::vector<ScalarComplementTransition>
compile_right_scalar_transitions(std::size_t site, std::span<const TaggedTerm* const> terms,
                                 std::span<const PG> orbital_irreps) {
    const std::size_t old_cut = site + 1U;
    std::set<ScalarComplementTransition, ScalarTransitionLess> unique;
    for (const auto* term_pointer : terms) {
        const auto& term = *term_pointer;
        const auto owned_sites = source_sites(term, site, false);
        if (owned_sites.size() != 4U || !source_sites(term, site, true).empty() ||
            owned_sites.front() != site ||
            std::count(owned_sites.begin(), owned_sites.end(), site) != 1)
            continue;
        if (source_sites(term, old_cut, false).size() != 3U ||
            source_sites(term, old_cut, true).size() != 1U)
            continue;
        const auto local = std::find_if(term.active_factors().begin(), term.active_factors().end(),
                                        [&](const TaggedFactor& factor) {
                                            return factor.site == site && !is_carrier(factor.kind);
                                        });
        if (local == term.active_factors().end())
            throw std::logic_error("right sweep scalar injection factor is absent: site " +
                                   vm::base::text(site) + ", " + term_text(term));
        const int single_delta = side_particle_delta(term, old_cut, true, orbital_irreps);
        insert_transition(
            unique, right_scalar_transition(term, site, local->kind, single_delta, orbital_irreps));
    }
    return {unique.begin(), unique.end()};
}

std::vector<ScalarComplementTransition>
compile_left_scalar_transitions_for_site(std::size_t site, std::span<const TaggedTerm* const> terms,
                                         std::span<const PG> orbital_irreps);

} // namespace

bool pair_coefficients_have_adjoints(const PairCoefficients& coefficients) {
    for (const auto& [key, row] : coefficients) {
        auto partner = key;
        if (key.external_particle_delta != 0)
            partner.external_particle_delta = -key.external_particle_delta;
        else
            std::swap(partner.first, partner.second);
        const auto other = coefficients.find(partner);
        if (other == coefficients.end())
            return false;
        for (const auto& [internal, weight] : row) {
            auto paired = internal;
            if (key.external_particle_delta == 0)
                std::swap(paired.first, paired.second);
            const auto found = find_coefficient(other->second, paired);
            if (found == other->second.end())
                return false;
            // Hermitian closure: the partner row is this row times the adjoint key
            // scales of the external and the internal pair members.
            const int stored_delta = key.external_particle_delta == 0 ? 0 : 2;
            const double factor =
                adjoint_scale(stored_delta, key.first == key.second, key.two_rank) *
                adjoint_scale(stored_delta, internal.first == internal.second, internal.two_rank);
            if (std::abs(factor * weight - found->second) >
                coefficient_tolerance * std::max({1.0, std::abs(weight), std::abs(found->second)}))
                return false;
        }
    }
    return true;
}

namespace {
bool direct_injection(const TaggedTerm& term, bool right, std::size_t site) {
    if (term.topology == IntegralTopology::core)
        return false;
    const auto cut = right ? site : site + 1U;
    std::size_t owned = 0U, external = 0U, local = 0U, prefix = 0U;
    for (const int source : term.source_indices) {
        if (source < 0)
            continue;
        const auto orbital = static_cast<std::size_t>(source);
        ((orbital < cut) != right ? owned : external)++;
        local += orbital == site;
        prefix += right ? orbital > site : orbital < site;
    }
    if (local == 0U || prefix == 2U)
        return false;
    if (external == 0U)
        return (owned == 2U || owned == 4U) && local != 1U;
    if (external != 1U)
        return false;
    if (owned == 1U)
        return true;
    const auto factors = term.active_factors();
    const auto owned_factors =
        std::count_if(factors.begin(), factors.end(), [cut](const auto& factor) {
            return factor.site >= cut && !is_carrier(factor.kind);
        });
    return owned == 3U && (local != 1U || (right && owned_factors != 3));
}
} // namespace

struct BoundaryCoefficientPlan::Impl {
    bool pair_adjoint = true;
    const std::thread::id gpu_home_thread = std::this_thread::get_id();

    mutable std::array<std::vector<std::vector<SymbolicMember>>, 2> global_members;
    // The recorded step from each cut of the global recurrence (filled with global_members).
    mutable std::array<std::vector<RecordedStep>, 2> global_steps;
    std::map<std::pair<bool, std::size_t>, std::vector<NormalPairExpansion>> action_pairs;

    // Whether the two-site centre on `right` carries normal pairs that the
    // action expands: the side without resident complements.
    static bool expands_normal_pairs(std::size_t nsites, bool right, std::size_t first) {
        const auto cut = right ? first + 2U : first;
        return !stores_pair_complements(nsites, right, cut);
    }
    // The action's expansion of the block's normal pairs (see normal_pair_expansions).
    std::vector<NormalPairExpansion>
    normal_pair_expansion(bool right, std::size_t first,
                          std::span<const std::vector<const TaggedTerm*>> terms_by_site) const {
        const auto nsites = orbital_irreps.size();
        const auto after = first + 2U;
        const auto cut = right ? after : first;
        std::vector<const TaggedTerm*> selected;
        for (auto site = first; site < after; ++site)
            selected.insert(selected.end(), terms_by_site[site].begin(), terms_by_site[site].end());
        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());

        const auto coefficients =
            compile_pair_coefficients(nsites, cut, !right, selected, orbital_irreps);
        std::vector<NormalPairExpansion> output;
        for (const auto& [external, row] : coefficients) {
            const bool two_block = right ? external.first < first && external.second < first
                                         : external.first >= after && external.second >= after;
            if (two_block)
                continue;
            for (const auto& [internal, weight] : row)
                if (weight != 0.0)
                    output.push_back({external, internal, weight});
        }
        return output;
    }
    std::vector<PG> orbital_irreps;
    std::vector<TaggedTerm> terms;
    std::array<std::vector<std::vector<TaggedTerm>>, 2> direct_terms;
    std::vector<std::vector<PairClosure>> left_closures;
    std::vector<std::vector<PairClosure>> right_closures;
    PairCoefficients left_switch_pairs;
    PairCoefficients right_switch_pairs;
    std::vector<PairCoefficients> left_pair;
    std::vector<PairCoefficients> right_pair;

    std::vector<std::vector<ScalarComplementTransition>> left_scalar;
    std::vector<std::vector<ScalarComplementTransition>> right_scalar;
};

BoundaryCoefficientPlan::BoundaryCoefficientPlan(
    std::span<const PG> orbital_irreps, std::span<const TaggedTerm> terms,
    const std::shared_ptr<vm::execution::TaskExecutor>& executor) {
    std::optional<dmrg_detail::Timeline::Scope> timing(std::in_place,
                                                       dmrg_detail::Segment::coefficient_index);
    if (orbital_irreps.empty())
        throw std::invalid_argument("coefficient plan has an empty lattice: no orbital irreps, " +
                                    vm::base::text(terms.size()) + " terms");
    auto data = std::make_shared<Impl>();
    data->orbital_irreps.assign(orbital_irreps.begin(), orbital_irreps.end());
    const auto nsites = orbital_irreps.size();
    std::vector<std::vector<const TaggedTerm*>> terms_by_site(nsites);
    for (const auto& term : terms) {
        for (const auto& factor : term.active_factors())
            if (factor.site >= nsites)
                throw std::out_of_range("coefficient plan factor is outside the lattice: site " +
                                        vm::base::text(factor.site) + ", sites " +
                                        vm::base::text(nsites) + ", " + term_text(term));
        for (auto entry = term.source_indices.begin(); entry != term.source_indices.end();
             ++entry) {
            const int source = *entry;
            if (source >= 0) {
                const auto site = static_cast<std::size_t>(source);
                if (site >= nsites)
                    throw std::out_of_range(
                        "coefficient plan source is outside the lattice: site " +
                        vm::base::text(site) + ", sites " + vm::base::text(nsites) + ", " +
                        term_text(term));
                if (std::find(term.source_indices.begin(), entry, source) == entry)
                    terms_by_site[site].push_back(&term);
            }
        }
    }
    data->left_closures.resize(nsites);
    data->right_closures.resize(nsites);
    data->left_pair.resize(nsites);
    data->right_pair.resize(nsites);

    data->left_scalar.resize(nsites);
    data->right_scalar.resize(nsites);
    const auto compile_site = [&](std::size_t site) {
        ProjectionCache projection_cache;
        const auto& site_terms = terms_by_site[site];
        {
            data->left_closures[site] = compile_pair_closures(
                site, false, nsites, site_terms, orbital_irreps, projection_cache,
                stores_pair_complements(nsites, false, site));
            data->right_closures[site] = compile_pair_closures(
                site, true, nsites, site_terms, orbital_irreps, projection_cache,
                stores_pair_complements(nsites, true, site + 1U));
        }

        data->left_scalar[site] =
            compile_left_scalar_transitions_for_site(site, site_terms, orbital_irreps);
        if (stores_pair_complements(nsites, false, site + 1U))
            data->left_pair[site] = compile_pair_coefficients(
                nsites, site + 1U, true, site_terms, orbital_irreps, site, &projection_cache);

        data->right_scalar[site] =
            compile_right_scalar_transitions(site, site_terms, orbital_irreps);
        if (stores_pair_complements(nsites, true, site))
            data->right_pair[site] = compile_pair_coefficients(
                nsites, site, false, site_terms, orbital_irreps, site, &projection_cache);
    };
    // The sites, the crossover coefficients and every two-site centre's normal-pair expansion
    // (all of which the sweep reads) are independent: one pool over the lanes, largest first.
    const auto crossover = nsites / 2U;
    using Key = std::pair<bool, std::size_t>;
    std::vector<Key> keys;
    for (std::size_t first = 0U; first + 1U < nsites; ++first)
        for (const bool right : {false, true})
            if (Impl::expands_normal_pairs(nsites, right, first))
                keys.emplace_back(right, first);
    std::vector<std::vector<NormalPairExpansion>> expansions(keys.size());
    // Tasks: sites [0, nsites), then the two crossover sets, then the keys;
    // each with the number of terms it reads as its cost.
    struct Task {
        std::size_t index = 0U;
        std::size_t cost = 0U;
    };
    std::vector<Task> tasks;
    for (std::size_t site = 0U; site < nsites; ++site)
        tasks.push_back({site, terms_by_site[site].size()});
    for (std::size_t index = 0U; index < 2U; ++index)
        tasks.push_back({nsites + index, terms.size()});
    for (std::size_t index = 0U; index < keys.size(); ++index) {
        const auto first = std::get<1>(keys[index]);
        tasks.push_back(
            {nsites + 2U + index, terms_by_site[first].size() + terms_by_site[first + 1U].size()});
    }
    std::stable_sort(tasks.begin(), tasks.end(),
                     [](const Task& lhs, const Task& rhs) { return lhs.cost > rhs.cost; });
    const auto run = [&](const Task& task) {
        if (task.index < nsites) {
            compile_site(task.index);
            return;
        }

        if (task.index == nsites)
            data->left_switch_pairs =
                compile_pair_coefficients(nsites, crossover, true, terms, orbital_irreps);
        else if (task.index == nsites + 1U)
            data->right_switch_pairs =
                compile_pair_coefficients(nsites, crossover + 1U, false, terms, orbital_irreps);
        else {
            const auto key = task.index - nsites - 2U;
            const auto [right, first] = keys[key];
            expansions[key] = data->normal_pair_expansion(right, first, terms_by_site);
        }
    };
    timing.emplace(dmrg_detail::Segment::coefficient_compile);
    if (executor && executor->nlanes() > 1U) {
        std::atomic<std::size_t> next{0U};
        executor->execute([&](std::size_t) {
            for (auto task = next++; task < tasks.size(); task = next++)
                run(tasks[task]);
        });
    } else {
        for (const auto& task : tasks)
            run(task);
    }
    timing.emplace(dmrg_detail::Segment::coefficient_finalize);
    for (std::size_t index = 0U; index < keys.size(); ++index)
        data->action_pairs.emplace(keys[index], std::move(expansions[index]));
    data->pair_adjoint = pair_coefficients_have_adjoints(data->left_switch_pairs) &&
                         pair_coefficients_have_adjoints(data->right_switch_pairs);
    for (std::size_t site = 0U; site < nsites; ++site)
        data->pair_adjoint = data->pair_adjoint &&
                             pair_coefficients_have_adjoints(data->left_pair[site]) &&
                             pair_coefficients_have_adjoints(data->right_pair[site]);
    // Direct injections and centre residuals keep their original term and summation order.
    std::vector<bool> retained(terms.size(), false);
    for (const auto& residual : boundary_detail::centre_residuals(terms, nsites))
        for (const auto* term : residual)
            retained[static_cast<std::size_t>(term - terms.data())] = true;
    for (std::size_t i = 0U; i < terms.size(); ++i)
        retained[i] = retained[i] || terms[i].topology == IntegralTopology::core;
    data->terms.reserve(
        static_cast<std::size_t>(std::count(retained.begin(), retained.end(), true)));
    for (std::size_t i = 0U; i < terms.size(); ++i)
        if (retained[i])
            data->terms.push_back(terms[i]);
    // Recurrences retain only direct injections, not the full source-site pointer index.
    for (const bool right : {false, true}) {
        auto& direct = data->direct_terms[right ? 1U : 0U];
        direct.resize(nsites);
        for (std::size_t site = 0U; site < nsites; ++site)
            for (const auto* term : terms_by_site[site])
                if (direct_injection(*term, right, site))
                    direct[site].push_back(*term);
    }
    impl_ = std::move(data);
}

namespace {

template <class Terms>
std::vector<ScalarComplementTransition>
compile_left_scalar_transitions(std::size_t cut, const Terms& terms,
                                std::span<const PG> orbital_irreps,
                                std::optional<std::size_t> injection_site_filter = std::nullopt) {
    std::set<ScalarComplementTransition, ScalarTransitionLess> unique;
    for (const auto& entry : terms) {
        const auto& term = term_value(entry);
        const auto owned_sites = source_sites(term, cut, true);
        const auto external_sites = source_sites(term, cut, false);
        if (owned_sites.size() != 4U || !external_sites.empty())
            continue;
        const std::size_t injection_site = owned_sites.back();
        if (injection_site_filter && injection_site != *injection_site_filter)
            continue;
        if (std::count(owned_sites.begin(), owned_sites.end(), injection_site) != 1)
            continue;
        if (source_sites(term, injection_site, true).size() != 3U ||
            source_sites(term, injection_site, false).size() != 1U)
            continue;
        const auto local =
            std::find_if(term.active_factors().begin(), term.active_factors().end(),
                         [&](const TaggedFactor& factor) {
                             return factor.site == injection_site && !is_carrier(factor.kind);
                         });
        if (local == term.active_factors().end())
            throw std::logic_error("scalar-complement injection factor is absent: injection site " +
                                   vm::base::text(injection_site) + ", cut " + vm::base::text(cut) +
                                   ", " + term_text(term));
        const int single_delta = side_particle_delta(term, injection_site, false, orbital_irreps);
        const auto local_spin =
            shared_local_algebra(orbital_irreps[injection_site])[local->kind].spin;
        for (const auto& [single_rank, scale] : structural_scales(
                 ScaleFamily::left_scalar, term, cut, injection_site, orbital_irreps)) {
            if (single_rank != 1 || couple({single_rank, 0}, local_spin).two_rank != 0)
                continue;
            insert_transition(
                unique,
                {injection_site, {injection_site, single_delta, local->kind}, local->kind, scale});
        }
    }
    return {unique.begin(), unique.end()};
}

std::vector<ScalarComplementTransition>
compile_left_scalar_transitions_for_site(std::size_t site, std::span<const TaggedTerm* const> terms,
                                         std::span<const PG> orbital_irreps) {
    return compile_left_scalar_transitions(site + 1U, terms, orbital_irreps, site);
}

} // namespace

namespace {

template <class Op, class Engine, class AddSingle, class AddScalar>
void apply_pair_closures(std::span<const PairClosure> closures, const SymbolicState<Op>& state,
                         bool weighted, Engine& step, AddSingle&& add_single,
                         AddScalar&& add_scalar) {
    for (const auto& closure : closures) {
        std::optional<Op> combined;
        const Op* source = nullptr;
        double scale = 1.0;
        if (weighted) {
            const auto where = state.pairs.find(closure.key.pair);
            if (where == state.pairs.end())
                throw std::logic_error("switched closure pair is absent: pair (" +
                                       vm::base::text(closure.key.pair.first) + ", " +
                                       vm::base::text(closure.key.pair.second) + "), two-rank " +
                                       vm::base::text(closure.key.pair.two_rank) +
                                       ", external delta " +
                                       vm::base::text(closure.key.pair.external_particle_delta));
            source = &where->second;
            scale = closure.scale;
        } else {
            const int delta = -closure.key.pair.external_particle_delta;
            const auto& family = delta > 0   ? state.creation_pairs
                                 : delta < 0 ? state.annihilation_pairs
                                             : state.neutral_pairs;
            for (const auto& [key, coefficient] : closure.normal) {
                const auto& value = family.at(key);
                if (!combined)
                    combined = step.scaled_copy(value, coefficient);
                else
                    step.axpy(*combined, coefficient, value);
            }
            source = &*combined;
        }
        const int rank = closure.key.single ? 1 : 0;
        auto value = step.apply(*source, closure.key.local, rank);
        if (closure.key.single)
            add_single(*closure.key.single, scale, value);
        else
            add_scalar(scale, value);
    }
}

template <class Op, class Engine, class Plan>
SymbolicState<Op> record_left_step(const Plan& plan, std::span<const PG> irreps,
                                   std::span<const std::vector<TaggedTerm>> direct_terms,
                                   std::size_t site, const SymbolicState<Op>& state, Engine& step) {
    const std::size_t nsites = irreps.size();
    const std::size_t next_cut = site + 1U;
    const bool weighted = stores_pair_complements(nsites, false, site);
    const bool next_weighted = stores_pair_complements(nsites, false, next_cut);
    const bool crossover = !weighted && next_weighted;
    SymbolicState<Op> next;

    // Complete paths before mutating the lower-order boundary that owns them.
    std::optional<Op> next_scalar;
    const auto add_scalar = [&](double coefficient, const Op& source) {
        if (coefficient == 0.0)
            return;
        if (!next_scalar) {
            auto value = step.scaled_copy(source, coefficient);
            next_scalar.emplace(std::move(value));
        } else {
            step.axpy(*next_scalar, coefficient, source);
        }
    };
    if (state.scalar_complement)
        add_scalar(1.0, step.apply(*state.scalar_complement, LocalOperatorKind::identity, 0));

    std::set<SingleComplementKey> closed_singles;
    for (const auto& transition : plan.left_scalar[site]) {
        if (transition.injection_site != site)
            continue;
        const auto key = canonical_single(transition.single, false);
        if (!closed_singles.insert(key).second)
            continue;
        const auto source = state.four_body.find(key);
        if (source == state.four_body.end())
            throw std::logic_error("left sweep scalar prefix is absent: site " +
                                   vm::base::text(key.site) + ", external delta " +
                                   vm::base::text(key.external_particle_delta) + ", sweep site " +
                                   vm::base::text(site));
        add_scalar(transition.scale, step.apply(source->second, transition.local_kind, 0));
    }
    for (const auto& [key, value] : state.one_body)
        if (key.site == site)
            add_scalar(1.0, step.apply(value, key.continuation_kind, 0));

    const auto transport_single = [&](const auto& source) {
        return step.transform(
            source, [&](const auto& key, const auto&) { return key.site != site; },
            [](const auto&, const auto&) { return LocalOperatorKind::fill; },
            [](const auto&, const auto&) { return 1; });
    };
    auto next_scalar_singles = transport_single(state.four_body);
    auto next_one_body_singles = transport_single(state.one_body);
    const auto add_scalar_single = [&](const SingleComplementKey& key, double coefficient,
                                       const Op& source) {
        if (coefficient == 0.0)
            return;
        const auto destination = next_scalar_singles.find(key);
        if (destination == next_scalar_singles.end()) {
            auto value = step.scaled_copy(source, coefficient);
            next_scalar_singles.emplace(key, std::move(value));
        } else {
            step.axpy(destination->second, coefficient, source);
        }
    };

    apply_pair_closures(plan.left_closures[site], state, weighted, step, add_scalar_single,
                        add_scalar);

    // One-body crossings and repeated-index three-body prefixes do not pass through
    // the two-operator recurrence.  Inject each such path exactly at its final owned
    // site; later sweep steps merely transport the resulting doublet.
    struct DirectSingleCoefficients {
        std::map<SingleComplementKey, double> four_body;
        std::map<SingleComplementKey, double> one_body;
        const Op* prefix = nullptr;
        LocalOperatorKind local_kind = LocalOperatorKind::identity;
        int target_rank = 0;
    };
    std::map<DirectSinglePath, DirectSingleCoefficients, DirectSinglePathLess> direct_single_paths;
    for (const auto& term : direct_terms[site]) {
        const auto owned_sites = source_sites(term, next_cut, true);
        const auto external_sites = source_sites(term, next_cut, false);
        const bool crossing_one_body =
            owned_sites.size() == 1U && external_sites.size() == 1U && owned_sites.back() == site;
        const bool repeated_three_body =
            owned_sites.size() == 3U && external_sites.size() == 1U && owned_sites.back() == site &&
            std::count(owned_sites.begin(), owned_sites.end(), site) != 1;
        if (!crossing_one_body && !repeated_three_body)
            continue;
        if (source_sites(term, site, true).size() == 2U)
            continue;
        const int external_delta = side_particle_delta(term, next_cut, false, irreps);
        const SingleComplementKey key{external_sites.front(), external_delta,
                                      single_kind_at(term, external_sites.front())};
        for (const auto& component : project_tagged_path(term, next_cut, irreps)) {
            std::size_t factor_cut = 0U;
            while (factor_cut < term.active_factors().size() &&
                   term.active_factors()[factor_cut].site < next_cut)
                ++factor_cut;
            DirectSinglePath path;
            path.factors = term.active_factors().first(factor_cut);
            path.ranks.assign(component.left_path.begin(),
                              component.left_path.begin() +
                                  static_cast<std::ptrdiff_t>(factor_cut));
            auto& coefficients = direct_single_paths[std::move(path)];
            const auto local =
                std::find_if(term.active_factors().begin(), term.active_factors().end(),
                             [site](const TaggedFactor& factor) {
                                 return factor.site == site && !is_carrier(factor.kind);
                             });
            if (local == term.active_factors().end())
                throw std::logic_error("left direct single local factor is absent: site " +
                                       vm::base::text(site) + ", cut " + vm::base::text(next_cut) +
                                       ", " + term_text(term));
            const auto local_index =
                static_cast<std::size_t>(std::distance(term.active_factors().begin(), local));
            const int prefix_rank = local_index == 0U ? 0 : component.left_path[local_index - 1U];
            const auto* prefix = &resident_prefix(state, term, site, true, prefix_rank, irreps);
            const int target_rank = component.left_path[local_index];
            if (coefficients.prefix != nullptr &&
                (coefficients.prefix != prefix || coefficients.local_kind != local->kind ||
                 coefficients.target_rank != target_rank))
                throw std::logic_error(
                    "left direct single aggregation is ambiguous: site " + vm::base::text(site) +
                    ", local kind " + vm::base::text(static_cast<int>(local->kind)) +
                    ", target rank " + vm::base::text(target_rank) + ", " + term_text(term));
            coefficients.prefix = prefix;
            coefficients.local_kind = local->kind;
            coefficients.target_rank = target_rank;
            if (repeated_three_body)
                coefficients.four_body[canonical_single(key, false)] +=
                    term.coefficient * component.weight;
            if (crossing_one_body)
                coefficients.one_body[key] += term.coefficient * component.weight;
        }
    }
    for (const auto& [path, coefficients] : direct_single_paths) {
        (void)path;
        if (coefficients.prefix == nullptr)
            throw std::logic_error("left direct single prefix is absent: site " +
                                   vm::base::text(site) + ", local kind " +
                                   vm::base::text(static_cast<int>(coefficients.local_kind)) +
                                   ", target rank " + vm::base::text(coefficients.target_rank));
        auto value =
            step.apply(*coefficients.prefix, coefficients.local_kind, coefficients.target_rank);
        if (value.two_rank != 1)
            throw std::logic_error("left sweep direct single path is incomplete: site " +
                                   vm::base::text(site) + ", result two-rank " +
                                   vm::base::text(value.two_rank) + " (expected 1)");
        for (const auto& [key, coefficient] : coefficients.four_body)
            add_scalar_single(key, coefficient, value);
        for (const auto& [key, coefficient] : coefficients.one_body) {
            const auto destination = next_one_body_singles.find(key);
            if (destination == next_one_body_singles.end()) {
                auto weighted = step.scaled_copy(value, coefficient);
                next_one_body_singles.emplace(key, std::move(weighted));
            } else {
                step.axpy(destination->second, coefficient, value);
            }
        }
    }

    // Advance the resident normal operators by one exact recurrence step.
    const auto transport_normal_pairs = [&](const auto& source) {
        return step.transform(
            source, [](const auto&, const auto&) { return true; },
            [](const auto&, const auto&) { return LocalOperatorKind::identity; },
            [](const auto& key, const auto&) { return key.two_rank; });
    };
    auto next_creation_pairs = transport_normal_pairs(state.creation_pairs);
    for (std::size_t first = 0U; first < site; ++first) {
        if (!state.creation[first])
            continue;
        next_creation_pairs.emplace(
            PairKey{first, site, 0},
            step.apply(*state.creation[first], LocalOperatorKind::create, 0));
        next_creation_pairs.emplace(
            PairKey{first, site, 2},
            step.apply(*state.creation[first], LocalOperatorKind::create_couple_up, 2));
    }

    auto next_annihilation_pairs = transport_normal_pairs(state.annihilation_pairs);
    for (std::size_t first = 0U; first < site; ++first) {
        if (!state.annihilation[first])
            continue;
        next_annihilation_pairs.emplace(
            PairKey{first, site, 0},
            step.apply(*state.annihilation[first], LocalOperatorKind::destroy, 0));
        next_annihilation_pairs.emplace(
            PairKey{first, site, 2},
            step.apply(*state.annihilation[first], LocalOperatorKind::destroy_couple_up, 2));
    }

    auto next_neutral_pairs = transport_normal_pairs(state.neutral_pairs);
    for (std::size_t annihilator = 0U; annihilator < site; ++annihilator) {
        if (!state.annihilation[annihilator])
            continue;
        next_neutral_pairs.emplace(
            PairKey{site, annihilator, 0},
            step.apply(*state.annihilation[annihilator], LocalOperatorKind::create, 0));
        next_neutral_pairs.emplace(
            PairKey{site, annihilator, 2},
            step.apply(*state.annihilation[annihilator], LocalOperatorKind::create_couple_up, 2));
    }
    for (std::size_t creator = 0U; creator < site; ++creator) {
        if (!state.creation[creator])
            continue;
        next_neutral_pairs.emplace(
            PairKey{creator, site, 0},
            step.apply(*state.creation[creator], LocalOperatorKind::destroy, 0));
        next_neutral_pairs.emplace(
            PairKey{creator, site, 2},
            step.apply(*state.creation[creator], LocalOperatorKind::destroy_couple_up, 2));
    }

    next_creation_pairs.emplace(PairKey{site, site, 0},
                                onsite_pair(step, state.scalar, 2, 0, false));
    next_annihilation_pairs.emplace(PairKey{site, site, 0},
                                    onsite_pair(step, state.scalar, -2, 0, false));
    next_neutral_pairs.emplace(PairKey{site, site, 0},
                               onsite_pair(step, state.scalar, 0, 0, false));
    next_neutral_pairs.emplace(PairKey{site, site, 2},
                               onsite_pair(step, state.scalar, 0, 2, false));

    next.creation.resize(nsites);
    next.annihilation.resize(nsites);
    for (std::size_t orbital = 0U; orbital < site; ++orbital) {
        if (state.creation[orbital])
            next.creation[orbital] =
                step.apply(*state.creation[orbital], LocalOperatorKind::fill, 1);
        if (state.annihilation[orbital])
            next.annihilation[orbital] =
                step.apply(*state.annihilation[orbital], LocalOperatorKind::fill, 1);
    }
    next.creation[site] = step.apply(state.scalar, LocalOperatorKind::create_fill, 1);
    next.annihilation[site] = step.apply(state.scalar, LocalOperatorKind::destroy_fill, 1);
    next.scalar = step.apply(state.scalar, LocalOperatorKind::identity, 0);
    next.creation_pairs = std::move(next_creation_pairs);
    next.annihilation_pairs = std::move(next_annihilation_pairs);
    next.neutral_pairs = std::move(next_neutral_pairs);

    // A 2|2 coefficient home either survives this step (identity transport) or is
    // injected when its second internal orbital enters the block.
    if (next_weighted) {
        auto next_pairs = step.transform(
            state.pairs,
            [&](const auto& key, const auto&) {
                return key.first >= next_cut && key.second >= next_cut;
            },
            [](const auto&, const auto&) { return LocalOperatorKind::identity; },
            [](const auto& key, const auto&) { return key.two_rank; });

        const auto& pair_coefficients = crossover ? plan.left_switch_pairs : plan.left_pair[site];
        accumulate_pair_coefficients(pair_coefficients, site, false, next.creation_pairs,
                                     next.annihilation_pairs, next.neutral_pairs, next_pairs, step,
                                     crossover);
        next.pairs = std::move(next_pairs);
    }

    // Direct scalar paths are injected only on the step where their last source
    // orbital becomes owned.  This covers one-body onsite terms and repeated-index
    // four-body paths, which intentionally bypass the pair/single ladder.
    struct DirectScalarCoefficients {
        double coefficient = 0.0;
        const Op* prefix = nullptr;
        LocalOperatorKind local_kind = LocalOperatorKind::identity;
        int target_rank = 0;
        double prefix_scale = 1.0;
    };
    std::map<DirectSinglePath, DirectScalarCoefficients, DirectSinglePathLess> direct_scalar_paths;
    for (const auto& term : direct_terms[site]) {
        if (term.topology == IntegralTopology::core)
            continue;
        const auto owned_sites = source_sites(term, next_cut, true);
        const auto external_sites = source_sites(term, next_cut, false);
        const bool owned_one_body = owned_sites.size() == 2U && external_sites.empty() &&
                                    owned_sites.back() == site &&
                                    std::count(owned_sites.begin(), owned_sites.end(), site) != 1;
        const bool repeated_four_body =
            owned_sites.size() == 4U && external_sites.empty() && owned_sites.back() == site &&
            std::count(owned_sites.begin(), owned_sites.end(), site) != 1;
        if (!owned_one_body && !repeated_four_body)
            continue;
        if (source_sites(term, site, true).size() == 2U)
            continue;
        for (const auto& component : project_tagged_path(term, next_cut, irreps)) {
            DirectSinglePath path{term.active_factors(), component.left_path};
            const auto local =
                std::find_if(term.active_factors().begin(), term.active_factors().end(),
                             [site](const TaggedFactor& factor) {
                                 return factor.site == site && !is_carrier(factor.kind);
                             });
            if (local == term.active_factors().end())
                throw std::logic_error("left direct scalar local factor is absent: site " +
                                       vm::base::text(site) + ", cut " + vm::base::text(next_cut) +
                                       ", " + term_text(term));
            const auto local_index =
                static_cast<std::size_t>(std::distance(term.active_factors().begin(), local));
            const int prefix_rank = local_index == 0U ? 0 : component.left_path[local_index - 1U];
            const auto* prefix = &resident_prefix(state, term, site, true, prefix_rank, irreps);
            const int target_rank = component.left_path[local_index];
            double prefix_scale = 1.0;
            const auto prefix_sites = source_sites(term, site, true);
            if (prefix_sites.size() == 2U) {
                const int prefix_delta = side_particle_delta(term, site, true, irreps);
                prefix_scale =
                    pair_basis_ratio({prefix_sites[0], prefix_sites[1]}, prefix_delta, prefix_rank);
            }
            auto& coefficients = direct_scalar_paths[std::move(path)];
            if (coefficients.prefix != nullptr &&
                (coefficients.prefix != prefix || coefficients.local_kind != local->kind ||
                 coefficients.target_rank != target_rank ||
                 coefficients.prefix_scale != prefix_scale))
                throw std::logic_error(
                    "left direct scalar aggregation is ambiguous: site " + vm::base::text(site) +
                    ", local kind " + vm::base::text(static_cast<int>(local->kind)) +
                    ", target rank " + vm::base::text(target_rank) + ", prefix scale " +
                    vm::base::text(prefix_scale) + ", " + term_text(term));
            coefficients.prefix = prefix;
            coefficients.local_kind = local->kind;
            coefficients.target_rank = target_rank;
            coefficients.prefix_scale = prefix_scale;
            coefficients.coefficient += term.coefficient * component.weight;
        }
    }
    for (const auto& [path, coefficients] : direct_scalar_paths) {
        (void)path;
        if (coefficients.prefix == nullptr)
            throw std::logic_error("left direct scalar prefix is absent: site " +
                                   vm::base::text(site) + ", local kind " +
                                   vm::base::text(static_cast<int>(coefficients.local_kind)) +
                                   ", target rank " + vm::base::text(coefficients.target_rank));
        auto value =
            step.apply(*coefficients.prefix, coefficients.local_kind, coefficients.target_rank);
        step.scale(value, coefficients.prefix_scale);
        if (value.two_rank != 0)
            throw std::logic_error("left sweep direct scalar path is incomplete: site " +
                                   vm::base::text(site) + ", result two-rank " +
                                   vm::base::text(value.two_rank) + " (expected 0)");
        add_scalar(coefficients.coefficient, value);
    }

    next.four_body = std::move(next_scalar_singles);
    next.one_body = std::move(next_one_body_singles);
    next.scalar_complement = std::move(next_scalar);

    if (next_weighted) {
        next.creation_pairs.clear();
        next.annihilation_pairs.clear();
        next.neutral_pairs.clear();
    }
    return next;
}

template <class Op, class Engine, class Plan>
SymbolicState<Op> record_right_step(const Plan& plan, std::span<const PG> irreps,
                                    std::span<const std::vector<TaggedTerm>> direct_terms,
                                    std::size_t old_cut, const SymbolicState<Op>& state,
                                    Engine& step) {
    const std::size_t nsites = irreps.size();
    const std::size_t site = old_cut - 1U;
    const std::size_t next_cut = site;
    const bool weighted = stores_pair_complements(nsites, true, old_cut);
    const bool next_weighted = stores_pair_complements(nsites, true, next_cut);
    const bool crossover = !weighted && next_weighted;
    SymbolicState<Op> next;

    // The right three-operator recurrence uses the source-specific recoupling key,
    // not the public pair key alone.  Form that coefficient-bearing pair from the
    // resident normal pairs at the adjacent cut, without replaying the suffix.

    std::optional<Op> next_scalar;
    const auto add_scalar = [&](double coefficient, const Op& source) {
        if (coefficient == 0.0)
            return;
        if (!next_scalar) {
            auto value = step.scaled_copy(source, coefficient);
            next_scalar.emplace(std::move(value));
        } else {
            step.axpy(*next_scalar, coefficient, source);
        }
    };
    if (state.scalar_complement)
        add_scalar(1.0, step.apply(*state.scalar_complement, LocalOperatorKind::identity, 0));

    std::set<SingleComplementKey> closed_singles;
    for (const auto& transition : plan.right_scalar[site]) {
        const auto key = canonical_single(transition.single, true);
        if (!closed_singles.insert(key).second)
            continue;
        const auto source = state.four_body.find(key);
        if (source == state.four_body.end())
            throw std::logic_error("right sweep scalar prefix is absent: site " +
                                   vm::base::text(key.site) + ", external delta " +
                                   vm::base::text(key.external_particle_delta) + ", sweep site " +
                                   vm::base::text(site));
        add_scalar(transition.scale, step.apply(source->second, transition.local_kind, 0));
    }
    for (const auto& [key, value] : state.one_body)
        if (key.site == site)
            add_scalar(1.0, step.apply(value, key.continuation_kind, 0));

    const auto transport_single = [&](const auto& source) {
        return step.transform(
            source, [&](const auto& key, const auto&) { return key.site != site; },
            [](const auto&, const auto&) { return LocalOperatorKind::fill; },
            [](const auto&, const auto&) { return 1; });
    };
    auto next_scalar_singles = transport_single(state.four_body);
    auto next_one_body_singles = transport_single(state.one_body);
    const auto add_to = [&](auto& destination, const SingleComplementKey& key, double coefficient,
                            const Op& source) {
        if (coefficient == 0.0)
            return;
        const auto where = destination.find(key);
        if (where == destination.end()) {
            auto value = step.scaled_copy(source, coefficient);
            destination.emplace(key, std::move(value));
        } else {
            step.axpy(where->second, coefficient, source);
        }
    };

    apply_pair_closures(
        plan.right_closures[site], state, weighted, step,
        [&](const auto& key, double coefficient, const Op& value) {
            add_to(next_scalar_singles, key, coefficient, value);
        },
        add_scalar);

    struct RightDirectSingleCoefficients {
        std::map<SingleComplementKey, double> four_body;
        std::map<SingleComplementKey, double> one_body;
        const Op* prefix = nullptr;
        LocalOperatorKind local_kind = LocalOperatorKind::identity;
        int target_rank = 0;
        double prefix_scale = 1.0;
    };
    std::map<DirectSinglePath, RightDirectSingleCoefficients, DirectSinglePathLess>
        direct_single_paths;
    for (const auto& term : direct_terms[site]) {
        const auto owned_sites = source_sites(term, next_cut, false);
        const auto external_sites = source_sites(term, next_cut, true);
        const bool crossing_one_body =
            owned_sites.size() == 1U && external_sites.size() == 1U && owned_sites.front() == site;
        const std::size_t owned_factor_count = static_cast<std::size_t>(
            std::count_if(term.active_factors().begin(), term.active_factors().end(),
                          [next_cut](const TaggedFactor& factor) {
                              return factor.site >= next_cut && !is_carrier(factor.kind);
                          }));
        const bool repeated_three_body =
            owned_sites.size() == 3U && external_sites.size() == 1U &&
            owned_sites.front() == site &&
            (std::count(owned_sites.begin(), owned_sites.end(), site) != 1 ||
             owned_factor_count != 3U);
        if (!crossing_one_body && !repeated_three_body)
            continue;
        if (source_sites(term, old_cut, false).size() == 2U)
            continue;
        const int external_delta = side_particle_delta(term, next_cut, true, irreps);
        const SingleComplementKey key{external_sites.front(), external_delta,
                                      single_kind_at(term, external_sites.front())};
        const auto local = std::find_if(term.active_factors().begin(), term.active_factors().end(),
                                        [site](const TaggedFactor& factor) {
                                            return factor.site == site && !is_carrier(factor.kind);
                                        });
        if (local == term.active_factors().end())
            throw std::logic_error("right direct single local factor is absent: site " +
                                   vm::base::text(site) + ", cut " + vm::base::text(next_cut) +
                                   ", " + term_text(term));
        const auto local_index =
            static_cast<std::size_t>(std::distance(term.active_factors().begin(), local));
        const int prefix_rank = term.bond_spins[local_index + 1U].two_rank;
        const auto* prefix = &resident_prefix(state, term, old_cut, false, prefix_rank, irreps);
        const int target_rank = term.bond_spins[local_index].two_rank;
        double prefix_scale = 1.0;
        const auto prefix_sites = source_sites(term, old_cut, false);
        if (prefix_sites.size() == 2U) {
            const int prefix_delta = side_particle_delta(term, old_cut, false, irreps);
            prefix_scale =
                pair_basis_ratio({prefix_sites[0], prefix_sites[1]}, prefix_delta, prefix_rank);
        }
        DirectSinglePath path;
        const auto first_factor = static_cast<std::size_t>(
            std::lower_bound(
                term.active_factors().begin(), term.active_factors().end(), next_cut,
                [](const TaggedFactor& factor, std::size_t cut) { return factor.site < cut; }) -
            term.active_factors().begin());
        path.factors = term.active_factors().subspan(first_factor);
        for (std::size_t factor = first_factor; factor < term.factor_count; ++factor)
            path.ranks.push_back(term.bond_spins[factor].two_rank);
        auto& coefficients = direct_single_paths[std::move(path)];
        if (coefficients.prefix != nullptr &&
            (coefficients.prefix != prefix || coefficients.local_kind != local->kind ||
             coefficients.target_rank != target_rank || coefficients.prefix_scale != prefix_scale))
            throw std::logic_error(
                "right direct single aggregation is ambiguous: site " + vm::base::text(site) +
                ", local kind " + vm::base::text(static_cast<int>(local->kind)) + ", target rank " +
                vm::base::text(target_rank) + ", prefix scale " + vm::base::text(prefix_scale) +
                ", " + term_text(term));
        coefficients.prefix = prefix;
        coefficients.local_kind = local->kind;
        coefficients.target_rank = target_rank;
        coefficients.prefix_scale = prefix_scale;
        if (repeated_three_body)
            coefficients.four_body[canonical_single(key, true)] += term.coefficient;
        if (crossing_one_body)
            coefficients.one_body[key] += term.coefficient;
    }
    for (const auto& [path, coefficients] : direct_single_paths) {
        (void)path;
        if (coefficients.prefix == nullptr)
            throw std::logic_error("right direct single prefix is absent: site " +
                                   vm::base::text(site) + ", local kind " +
                                   vm::base::text(static_cast<int>(coefficients.local_kind)) +
                                   ", target rank " + vm::base::text(coefficients.target_rank));
        auto value =
            step.apply(*coefficients.prefix, coefficients.local_kind, coefficients.target_rank);
        step.scale(value, coefficients.prefix_scale);
        if (value.two_rank != 1)
            throw std::logic_error("right sweep direct single path is incomplete: site " +
                                   vm::base::text(site) + ", result two-rank " +
                                   vm::base::text(value.two_rank) + " (expected 1)");
        for (const auto& [key, coefficient] : coefficients.four_body)
            add_to(next_scalar_singles, key, coefficient, value);
        for (const auto& [key, coefficient] : coefficients.one_body)
            add_to(next_one_body_singles, key, coefficient, value);
    }

    // Advance the resident right normal boundary by one recurrence step.
    const auto transport_normal_pairs = [&](const auto& source) {
        return step.transform(
            source, [](const auto&, const auto&) { return true; },
            [](const auto&, const auto&) { return LocalOperatorKind::identity; },
            [](const auto& key, const auto&) { return key.two_rank; });
    };
    auto next_creation_pairs = transport_normal_pairs(state.creation_pairs);
    for (std::size_t second = old_cut; second < nsites; ++second) {
        if (!state.creation[second])
            continue;
        next_creation_pairs.emplace(
            PairKey{site, second, 0},
            step.apply(*state.creation[second], LocalOperatorKind::create_fill, 0));
        next_creation_pairs.emplace(
            PairKey{site, second, 2},
            step.apply(*state.creation[second], LocalOperatorKind::create_fill_couple_down, 2));
    }

    auto next_annihilation_pairs = transport_normal_pairs(state.annihilation_pairs);
    for (std::size_t second = old_cut; second < nsites; ++second) {
        if (!state.annihilation[second])
            continue;
        next_annihilation_pairs.emplace(
            PairKey{site, second, 0},
            step.apply(*state.annihilation[second], LocalOperatorKind::destroy_fill, 0));
        next_annihilation_pairs.emplace(PairKey{site, second, 2},
                                        step.apply(*state.annihilation[second],
                                                   LocalOperatorKind::destroy_fill_couple_down, 2));
    }

    auto next_neutral_pairs = transport_normal_pairs(state.neutral_pairs);
    for (std::size_t creator = old_cut; creator < nsites; ++creator) {
        if (!state.creation[creator])
            continue;
        next_neutral_pairs.emplace(
            PairKey{creator, site, 0},
            step.apply(*state.creation[creator], LocalOperatorKind::destroy_fill, 0));
        next_neutral_pairs.emplace(
            PairKey{creator, site, 2},
            step.apply(*state.creation[creator], LocalOperatorKind::destroy_fill_couple_down, 2));
    }
    for (std::size_t annihilator = old_cut; annihilator < nsites; ++annihilator) {
        if (!state.annihilation[annihilator])
            continue;
        next_neutral_pairs.emplace(
            PairKey{site, annihilator, 0},
            step.apply(*state.annihilation[annihilator], LocalOperatorKind::create_fill, 0));
        next_neutral_pairs.emplace(PairKey{site, annihilator, 2},
                                   step.apply(*state.annihilation[annihilator],
                                              LocalOperatorKind::create_fill_couple_down, 2));
    }

    next_creation_pairs.emplace(PairKey{site, site, 0},
                                onsite_pair(step, state.scalar, 2, 0, true));
    next_annihilation_pairs.emplace(PairKey{site, site, 0},
                                    onsite_pair(step, state.scalar, -2, 0, true));
    next_neutral_pairs.emplace(PairKey{site, site, 0}, onsite_pair(step, state.scalar, 0, 0, true));
    next_neutral_pairs.emplace(PairKey{site, site, 2}, onsite_pair(step, state.scalar, 0, 2, true));

    next.creation.resize(nsites);
    next.annihilation.resize(nsites);
    for (std::size_t orbital = old_cut; orbital < nsites; ++orbital) {
        if (state.creation[orbital])
            next.creation[orbital] =
                step.apply(*state.creation[orbital], LocalOperatorKind::fill, 1);
        if (state.annihilation[orbital])
            next.annihilation[orbital] =
                step.apply(*state.annihilation[orbital], LocalOperatorKind::fill, 1);
    }
    next.creation[site] = step.apply(state.scalar, LocalOperatorKind::create, 1);
    next.annihilation[site] = step.apply(state.scalar, LocalOperatorKind::destroy, 1);
    next.scalar = step.apply(state.scalar, LocalOperatorKind::identity, 0);
    next.creation_pairs = std::move(next_creation_pairs);
    next.annihilation_pairs = std::move(next_annihilation_pairs);
    next.neutral_pairs = std::move(next_neutral_pairs);

    if (next_weighted) {
        auto next_pairs = step.transform(
            state.pairs,
            [&](const auto& key, const auto&) {
                return key.first < next_cut && key.second < next_cut;
            },
            [](const auto&, const auto&) { return LocalOperatorKind::identity; },
            [](const auto& key, const auto&) { return key.two_rank; });

        const auto& pair_coefficients = crossover ? plan.right_switch_pairs : plan.right_pair[site];
        accumulate_pair_coefficients(pair_coefficients, site, true, next.creation_pairs,
                                     next.annihilation_pairs, next.neutral_pairs, next_pairs, step,
                                     crossover);
        next.pairs = std::move(next_pairs);
    }

    struct RightDirectScalarCoefficients {
        double coefficient = 0.0;
        const Op* prefix = nullptr;
        LocalOperatorKind local_kind = LocalOperatorKind::identity;
        int target_rank = 0;
        double prefix_scale = 1.0;
    };
    std::map<DirectSinglePath, RightDirectScalarCoefficients, DirectSinglePathLess>
        direct_scalar_paths;
    for (const auto& term : direct_terms[site]) {
        if (term.topology == IntegralTopology::core)
            continue;
        const auto owned_sites = source_sites(term, next_cut, false);
        const auto external_sites = source_sites(term, next_cut, true);
        const bool owned_one_body = owned_sites.size() == 2U && external_sites.empty() &&
                                    owned_sites.front() == site &&
                                    std::count(owned_sites.begin(), owned_sites.end(), site) != 1;
        const bool repeated_four_body =
            owned_sites.size() == 4U && external_sites.empty() && owned_sites.front() == site &&
            std::count(owned_sites.begin(), owned_sites.end(), site) != 1;
        if (!owned_one_body && !repeated_four_body)
            continue;
        if (source_sites(term, old_cut, false).size() == 2U)
            continue;
        DirectSinglePath path;
        const auto first_factor = static_cast<std::size_t>(
            std::lower_bound(
                term.active_factors().begin(), term.active_factors().end(), next_cut,
                [](const TaggedFactor& factor, std::size_t cut) { return factor.site < cut; }) -
            term.active_factors().begin());
        path.factors = term.active_factors().subspan(first_factor);
        for (std::size_t factor = first_factor; factor < term.factor_count; ++factor)
            path.ranks.push_back(term.bond_spins[factor].two_rank);
        const auto local = std::find_if(term.active_factors().begin(), term.active_factors().end(),
                                        [site](const TaggedFactor& factor) {
                                            return factor.site == site && !is_carrier(factor.kind);
                                        });
        if (local == term.active_factors().end())
            throw std::logic_error("right direct scalar local factor is absent: site " +
                                   vm::base::text(site) + ", cut " + vm::base::text(next_cut) +
                                   ", " + term_text(term));
        const auto local_index =
            static_cast<std::size_t>(std::distance(term.active_factors().begin(), local));
        const int prefix_rank = term.bond_spins[local_index + 1U].two_rank;
        const auto* prefix = &resident_prefix(state, term, old_cut, false, prefix_rank, irreps);
        const int target_rank = term.bond_spins[local_index].two_rank;
        double prefix_scale = 1.0;
        const auto prefix_sites = source_sites(term, old_cut, false);
        if (prefix_sites.size() == 2U) {
            const int prefix_delta = side_particle_delta(term, old_cut, false, irreps);
            prefix_scale =
                pair_basis_ratio({prefix_sites[0], prefix_sites[1]}, prefix_delta, prefix_rank);
        }
        auto& coefficients = direct_scalar_paths[std::move(path)];
        if (coefficients.prefix != nullptr &&
            (coefficients.prefix != prefix || coefficients.local_kind != local->kind ||
             coefficients.target_rank != target_rank || coefficients.prefix_scale != prefix_scale))
            throw std::logic_error(
                "right direct scalar aggregation is ambiguous: site " + vm::base::text(site) +
                ", local kind " + vm::base::text(static_cast<int>(local->kind)) + ", target rank " +
                vm::base::text(target_rank) + ", prefix scale " + vm::base::text(prefix_scale) +
                ", " + term_text(term));
        coefficients.prefix = prefix;
        coefficients.local_kind = local->kind;
        coefficients.target_rank = target_rank;
        coefficients.prefix_scale = prefix_scale;
        coefficients.coefficient += term.coefficient;
    }
    for (const auto& [path, coefficients] : direct_scalar_paths) {
        (void)path;
        if (coefficients.prefix == nullptr)
            throw std::logic_error("right direct scalar prefix is absent: site " +
                                   vm::base::text(site) + ", local kind " +
                                   vm::base::text(static_cast<int>(coefficients.local_kind)) +
                                   ", target rank " + vm::base::text(coefficients.target_rank));
        auto value =
            step.apply(*coefficients.prefix, coefficients.local_kind, coefficients.target_rank);
        step.scale(value, coefficients.prefix_scale);
        if (value.two_rank != 0)
            throw std::logic_error("right sweep direct scalar path is incomplete: site " +
                                   vm::base::text(site) + ", result two-rank " +
                                   vm::base::text(value.two_rank) + " (expected 0)");
        add_scalar(coefficients.coefficient, value);
    }

    next.four_body = std::move(next_scalar_singles);
    next.one_body = std::move(next_one_body_singles);
    next.scalar_complement = std::move(next_scalar);

    if (next_weighted) {
        next.creation_pairs.clear();
        next.annihilation_pairs.clear();
        next.neutral_pairs.clear();
    }
    return next;
}

} // namespace

namespace {

// Records a recurrence step over value-free operators. An unread combination is
// extended in place; every other change creates a node, so earlier readers keep the
// value they read.
class SymbolicEngine {
public:
    SymbolicEngine(RecordedStep& graph, const LocalAlgebra& algebra)
        : graph_(graph), algebra_(algebra) {}

    SymbolicOperator state(const OperatorClass& quantum, std::uint32_t index) {
        SymbolicNode node;
        node.kind = SymbolicNode::Kind::state;
        node.quantum = quantum;
        node.state = index;
        return push(std::move(node));
    }

    SymbolicOperator apply(const SymbolicOperator& source, LocalOperatorKind local_kind,
                           int target_two_rank) {
        const auto& local = algebra_[local_kind];
        SymbolicNode node;
        node.kind = SymbolicNode::Kind::apply;
        node.quantum = {target_two_rank, source.particle_delta + local.particle_delta,
                        source.point_group_flux + local.point_group_delta};
        node.source = source.node;
        node.local_kind = local_kind;
        graph_.nodes[source.node].read = true;
        return push(std::move(node));
    }

    template <class Map, class Select, class Kind, class Rank>
    Map transform(const Map& source, Select&& select, Kind&& kind, Rank&& rank) {
        Map result;
        for (const auto& [key, value] : source)
            if (select(key, value))
                result.emplace(key, apply(value, kind(key, value), rank(key, value)));
        return result;
    }

    void scale(SymbolicOperator& value, double coefficient) {
        auto& node = graph_.nodes[value.node];
        if (node.kind == SymbolicNode::Kind::combination && !node.read) {
            for (auto& term : node.terms)
                term.second *= coefficient;
            return;
        }
        value = combination(value, {{value.node, coefficient}});
    }

    void axpy(SymbolicOperator& destination, double coefficient, const SymbolicOperator& source) {
        if (destination.two_rank != source.two_rank ||
            destination.particle_delta != source.particle_delta ||
            !(destination.point_group_flux == source.point_group_flux))
            throw std::logic_error("symbolic combination metadata mismatch: destination two-rank " +
                                   vm::base::text(destination.two_rank) + " delta " +
                                   vm::base::text(destination.particle_delta) +
                                   ", source two-rank " + vm::base::text(source.two_rank) +
                                   " delta " + vm::base::text(source.particle_delta));
        graph_.nodes[source.node].read = true;
        auto& node = graph_.nodes[destination.node];
        if (node.kind == SymbolicNode::Kind::combination && !node.read) {
            node.terms.emplace_back(source.node, coefficient);
            return;
        }
        destination =
            combination(destination, {{destination.node, 1.0}, {source.node, coefficient}});
    }

    SymbolicOperator scaled_copy(const SymbolicOperator& source, double coefficient) {
        return combination(source, {{source.node, coefficient}});
    }

    void crossover_pair(PairComplementKey target, PairKey source, const SymbolicOperator& value,
                        double coefficient) {
        const auto family = target.external_particle_delta < 0   ? OperatorFamily::creation_pair
                            : target.external_particle_delta > 0 ? OperatorFamily::annihilation_pair
                                                                 : OperatorFamily::neutral_pair;
        const OperatorIdentity identity{family, source.first, source.second, source.two_rank, 0};
        auto& conversion = graph_.pair_conversion;
        if (conversion.bare.size() >= std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("crossover has too many bare pair members");
        const auto [found, inserted] =
            bare_pairs_.emplace(identity, static_cast<std::uint32_t>(conversion.bare.size()));
        if (inserted)
            conversion.bare.push_back(
                {{identity, {value.two_rank, value.particle_delta, value.point_group_flux}},
                 value.node});
        const OperatorIdentity destination{OperatorFamily::pair_complement, target.first,
                                           target.second, target.two_rank,
                                           target.external_particle_delta};
        if (conversion.rows.empty() || conversion.rows.back().target != destination)
            conversion.rows.push_back({destination, {}});
        conversion.rows.back().terms.emplace_back(found->second, coefficient);
    }

private:
    SymbolicOperator push(SymbolicNode node) {
        if (graph_.nodes.size() >= std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error(
                "symbolic step has too many nodes: " + vm::base::text(graph_.nodes.size()) +
                " nodes, limit " + vm::base::text(std::numeric_limits<std::uint32_t>::max()));
        const auto index = static_cast<std::uint32_t>(graph_.nodes.size());
        const SymbolicOperator result{node.quantum.two_rank, node.quantum.particle_delta,
                                      node.quantum.point_group_flux, index};
        graph_.nodes.push_back(std::move(node));
        return result;
    }

    SymbolicOperator combination(const SymbolicOperator& like,
                                 std::vector<std::pair<std::uint32_t, double>> terms) {
        for (const auto& [node, coefficient] : terms) {
            (void)coefficient;
            graph_.nodes[node].read = true;
        }
        SymbolicNode node;
        node.kind = SymbolicNode::Kind::combination;
        node.quantum = {like.two_rank, like.particle_delta, like.point_group_flux};
        node.terms = std::move(terms);
        return push(std::move(node));
    }

    RecordedStep& graph_;
    const LocalAlgebra& algebra_;
    std::map<OperatorIdentity, std::uint32_t> bare_pairs_;
};

} // namespace

// Records vacuum members and symbolic steps from the immutable coefficient plan.
struct StepRecordingAccess {
    static std::vector<std::pair<SymbolicMember, double>>
    vacuum(const BoundaryCoefficientPlan& plan, bool right) {
        if (!plan.impl_)
            throw std::invalid_argument(
                "vacuum state requires a coefficient plan: plan is empty (" +
                std::string(right ? "right" : "left") + " vacuum)");
        std::vector<std::pair<SymbolicMember, double>> result;
        result.push_back({{{OperatorFamily::normal_scalar, 0U, 0U, 0, 0}, {0, 0, PG{}}}, 1.0});
        (void)right;
        return result;
    }

    static RecordedStep record(const BoundaryCoefficientPlan& plan, bool right, std::size_t cut,
                               std::span<const SymbolicMember> members) {
        if (!plan.impl_)
            throw std::invalid_argument(
                "symbolic step requires a coefficient plan: plan is empty (" +
                std::string(right ? "right" : "left") + " step at cut " + vm::base::text(cut) +
                ")");
        const auto& data = *plan.impl_;
        const auto nsites = data.orbital_irreps.size();
        if (right ? (cut == 0U || cut > nsites) : cut >= nsites)
            throw std::out_of_range("symbolic step has no site to absorb: cut " +
                                    vm::base::text(cut) + ", " + (right ? "right" : "left") +
                                    " step, " + vm::base::text(nsites) + " sites");
        const std::size_t site = right ? cut - 1U : cut;
        RecordedStep graph;
        graph.ownership_crossover =
            !stores_pair_complements(nsites, right, cut) &&
            stores_pair_complements(nsites, right, right ? cut - 1U : cut + 1U);
        const LocalAlgebra algebra(data.orbital_irreps[site]);
        SymbolicEngine engine(graph, algebra);
        SymbolicState<SymbolicOperator> state;
        state.creation.resize(nsites);
        state.annihilation.resize(nsites);
        bool scalar = false;
        for (std::size_t index = 0U; index < members.size(); ++index) {
            const auto& [id, quantum] = members[index];
            const auto handle = engine.state(quantum, static_cast<std::uint32_t>(index));
            const bool inserted = [&] {
                switch (id.family) {
                case OperatorFamily::creation:
                case OperatorFamily::annihilation: {
                    auto& family =
                        id.family == OperatorFamily::creation ? state.creation : state.annihilation;
                    if (id.first >= nsites || family[id.first])
                        return false;
                    family[id.first] = handle;
                    return true;
                }
                case OperatorFamily::creation_pair:
                    return state.creation_pairs
                        .emplace(PairKey{id.first, id.second, id.two_rank}, handle)
                        .second;
                case OperatorFamily::annihilation_pair:
                    return state.annihilation_pairs
                        .emplace(PairKey{id.first, id.second, id.two_rank}, handle)
                        .second;
                case OperatorFamily::neutral_pair:
                    return state.neutral_pairs
                        .emplace(PairKey{id.first, id.second, id.two_rank}, handle)
                        .second;
                case OperatorFamily::normal_scalar:
                    if (scalar)
                        return false;
                    state.scalar = handle;
                    scalar = true;
                    return true;
                case OperatorFamily::pair_complement:
                    return state.pairs
                        .emplace(PairComplementKey{id.first, id.second, id.two_rank,
                                                   id.external_particle_delta},
                                 handle)
                        .second;
                case OperatorFamily::four_body_single:
                case OperatorFamily::one_body_single: {
                    auto& family = id.family == OperatorFamily::four_body_single ? state.four_body
                                                                                 : state.one_body;
                    return family
                        .emplace(SingleComplementKey{id.first, id.external_particle_delta,
                                                     static_cast<LocalOperatorKind>(id.second)},
                                 handle)
                        .second;
                }
                case OperatorFamily::scalar_complement:
                    if (state.scalar_complement)
                        return false;
                    state.scalar_complement = handle;
                    return true;
                case OperatorFamily::rdm_string:
                    throw std::logic_error(
                        "a measurement string is not a Hamiltonian boundary member: member " +
                        identity_text(id));
                }
                return false;
            }();
            if (!inserted)
                throw std::invalid_argument("symbolic state has a duplicate member: member " +
                                            vm::base::text(index) + " " + identity_text(id));
        }
        if (!scalar)
            throw std::invalid_argument("symbolic state has no normal scalar: " +
                                        vm::base::text(members.size()) + " members");

        auto next = right ? record_right_step(data, data.orbital_irreps, data.direct_terms[1U], cut,
                                              state, engine)
                          : record_left_step(data, data.orbital_irreps, data.direct_terms[0U], cut,
                                             state, engine);
        const auto final = [&](OperatorIdentity id, const SymbolicOperator& op) {
            graph.finals.push_back(
                {{id, {op.two_rank, op.particle_delta, op.point_group_flux}}, op.node});
        };
        for (std::size_t orbital = 0U; orbital < nsites; ++orbital) {
            if (next.creation[orbital])
                final({OperatorFamily::creation, orbital, 0U, 0, 0}, *next.creation[orbital]);
            if (next.annihilation[orbital])
                final({OperatorFamily::annihilation, orbital, 0U, 0, 0},
                      *next.annihilation[orbital]);
        }
        const auto pairs = [&](OperatorFamily family, const auto& values) {
            for (const auto& [key, op] : values)
                final({family, key.first, key.second, key.two_rank, 0}, op);
        };
        pairs(OperatorFamily::creation_pair, next.creation_pairs);
        pairs(OperatorFamily::annihilation_pair, next.annihilation_pairs);
        pairs(OperatorFamily::neutral_pair, next.neutral_pairs);
        final({OperatorFamily::normal_scalar, 0U, 0U, 0, 0}, next.scalar);
        for (const auto& [key, op] : next.pairs)
            final({OperatorFamily::pair_complement, key.first, key.second, key.two_rank,
                   key.external_particle_delta},
                  op);
        const auto singles = [&](OperatorFamily family, const auto& values) {
            for (const auto& [key, op] : values)
                final({family, key.site, static_cast<std::size_t>(key.continuation_kind), 0,
                       key.external_particle_delta},
                      op);
        };
        singles(OperatorFamily::four_body_single, next.four_body);
        singles(OperatorFamily::one_body_single, next.one_body);
        if (next.scalar_complement)
            final({OperatorFamily::scalar_complement, 0U, 0U, 0, 0}, *next.scalar_complement);
        return graph;
    }
};

std::vector<std::pair<SymbolicMember, double>> vacuum_state(const BoundaryCoefficientPlan& plan,
                                                            bool right) {
    return StepRecordingAccess::vacuum(plan, right);
}

RecordedStep record_step(const BoundaryCoefficientPlan& plan, bool right, std::size_t cut,
                         std::span<const SymbolicMember> state) {
    // The global recurrence already recorded every cut's step from all its members.
    const auto global = plan.global_members(right, cut);

    const auto same =
        std::equal(state.begin(), state.end(), global.begin(), global.end(),
                   [](const auto& lhs, const auto& rhs) {
                       return lhs.identity == rhs.identity && lhs.quantum == rhs.quantum;
                   });
    if (same)
        return plan.global_step(right, cut);
    return StepRecordingAccess::record(plan, right, cut, state);
}

RecordedStep crossover_bare_step(const RecordedStep& step) {
    if (!step.ownership_crossover)
        throw std::invalid_argument("bare crossover step requested outside the complement switch");
    RecordedStep bare;
    bare.nodes = step.nodes;
    bare.finals = step.pair_conversion.bare;
    return bare;
}

std::span<const TaggedTerm> BoundaryCoefficientPlan::terms() const noexcept {
    return impl_->terms;
}

std::span<const NormalPairExpansion>
BoundaryCoefficientPlan::normal_pair_expansions(bool right, std::size_t first) const {
    const auto nsites = impl_->orbital_irreps.size();
    if (first >= nsites || nsites - first < 2U)
        throw std::invalid_argument("normal pair expansion has an invalid two-site centre: first " +
                                    vm::base::text(first) + ", sites " + vm::base::text(nsites));
    if (!Impl::expands_normal_pairs(nsites, right, first))
        return {};
    return impl_->action_pairs.at({right, first});
}

void BoundaryCoefficientPlan::fill_tables() const {
    for (const bool right : {false, true})
        (void)global_members(right, 0U);
}

std::span<const SymbolicMember> BoundaryCoefficientPlan::global_members(bool right,
                                                                        std::size_t cut) const {
    const auto nsites = impl_->orbital_irreps.size();
    if (cut > nsites)
        throw std::out_of_range("global member cut is outside the lattice: cut " +
                                vm::base::text(cut) + ", sites " + vm::base::text(nsites));
    // Filled once, on the home thread (both sides together, each on its own thread);
    // afterwards any thread reads it.
    auto& cuts = impl_->global_members[right ? 1U : 0U];
    if (cuts.empty()) {
        if (std::this_thread::get_id() != impl_->gpu_home_thread)
            throw std::logic_error("global member cache must be filled on its home thread: " +
                                   std::string(right ? "right" : "left") + " side, cut " +
                                   vm::base::text(cut));
        const auto fill = [&](bool side) {
            auto& members = impl_->global_members[side ? 1U : 0U];
            auto& steps = impl_->global_steps[side ? 1U : 0U];
            members.resize(nsites + 1U);
            steps.resize(nsites + 1U);
            const auto start = side ? nsites : 0U;
            for (const auto& [member, scale] : StepRecordingAccess::vacuum(*this, side)) {
                (void)scale;
                members[start].push_back(member);
            }
            for (std::size_t s = 0U; s < nsites; ++s) {
                const auto old_cut = side ? nsites - s : s;
                const auto next_cut = side ? old_cut - 1U : old_cut + 1U;
                auto graph = StepRecordingAccess::record(*this, side, old_cut, members[old_cut]);
                for (const auto& [member, node] : graph.finals) {
                    (void)node;
                    members[next_cut].push_back(member);
                }
                // In the batched layout's order, so the sweeps' states record the same steps.
                std::sort(
                    members[next_cut].begin(), members[next_cut].end(),
                    [&](const auto& lhs, const auto& rhs) { return layout_order(lhs, rhs, side); });
                steps[old_cut] = std::move(graph);
            }
        };
        const bool other_empty = impl_->global_members[right ? 0U : 1U].empty();
        if (other_empty) {
            std::exception_ptr failure;
            std::thread other([&] {
                try {
                    fill(!right);
                } catch (...) {
                    failure = std::current_exception();
                }
            });
            try {
                fill(right);
            } catch (...) {
                other.join();
                throw;
            }
            other.join();
            if (failure)
                std::rethrow_exception(failure);
        } else
            fill(right);
    }
    return cuts[cut];
}

const RecordedStep& BoundaryCoefficientPlan::global_step(bool right, std::size_t cut) const {
    const auto nsites = impl_->orbital_irreps.size();
    if (right ? cut == 0U || cut > nsites : cut >= nsites)
        throw std::out_of_range("global step cut is outside the lattice: cut " +
                                vm::base::text(cut) + ", " + (right ? "right" : "left") +
                                " side, " + vm::base::text(nsites) + " sites");
    (void)global_members(right, cut);
    return impl_->global_steps[right ? 1U : 0U][cut];
}

OperatorIdentity BoundaryCoefficientPlan::stored_identity(OperatorIdentity identity) const {
    if (identity.family == OperatorFamily::pair_complement && !impl_->pair_adjoint)
        return identity;
    return adjoint_key(identity).stored;
}

} // namespace vibemaquis

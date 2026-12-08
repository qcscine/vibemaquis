#include "dmrg/contraction/batched_action.hpp"
#include "base/text.hpp"

#include "base/timing.hpp"
#include "dmrg/contraction/product_enumeration.hpp"
#include "dmrg/contraction/recoupling.hpp"
#include "dmrg/contraction/symbolic_step.hpp"
#include "dmrg/runtime/timeline.hpp"
#include "execution/lane_schedule.hpp"
#include "execution/task_executor.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/host.hpp"
#include "solver/eigensolver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace vibemaquis {
namespace {

using Clock = std::chrono::steady_clock;

std::string identity_text(const OperatorIdentity& id) {
    return "(family " + vm::base::text(static_cast<int>(id.family)) + ", first " +
           vm::base::text(id.first) + ", second " + vm::base::text(id.second) + ", two-rank " +
           vm::base::text(id.two_rank) + ", external delta " +
           vm::base::text(id.external_particle_delta) + ")";
}

// A linear combination of at most two members of one side (merged single complements).
struct BatchedOperand {
    int two_rank = 0;
    int particle_delta = 0;
    PG point_group_flux;
    std::array<std::pair<OperatorIdentity, double>, 2U> terms{};
    std::size_t count = 0U;
};

// One side's members keyed as the accepted product enumeration reads them.
class BatchedSide {
public:
    BatchedSide(const BatchedLayout& layout, std::size_t nsites)
        : BatchedSide(layout.members(), nsites) {}
    BatchedSide(std::span<const SymbolicMember> members, std::size_t nsites)
        : creation_(nsites), annihilation_(nsites) {
        using Family = OperatorFamily;
        for (const auto& [id, quantum] : members) {
            const BatchedOperand op{quantum.two_rank,
                                    quantum.particle_delta,
                                    quantum.point_group_flux,
                                    {{{id, 1.0}, {}}},
                                    1U};
            switch (id.family) {
            case Family::creation:
                creation_.at(id.first) = op;
                break;
            case Family::annihilation:
                annihilation_.at(id.first) = op;
                break;
            case Family::creation_pair:
                creation_pairs_.emplace(PairKey{id.first, id.second, id.two_rank}, op);
                break;
            case Family::annihilation_pair:
                annihilation_pairs_.emplace(PairKey{id.first, id.second, id.two_rank}, op);
                break;
            case Family::neutral_pair:
                neutral_pairs_.emplace(PairKey{id.first, id.second, id.two_rank}, op);
                break;
            case Family::normal_scalar:
                scalar_ = op;
                break;
            case Family::pair_complement:
                pairs_.emplace(
                    PairComplementKey{id.first, id.second, id.two_rank, id.external_particle_delta},
                    op);
                break;
            case Family::four_body_single:
            case Family::one_body_single:
                (id.family == Family::four_body_single ? four_body_ : one_body_)
                    .emplace(SingleComplementKey{id.first, id.external_particle_delta,
                                                 static_cast<LocalOperatorKind>(id.second)},
                             op);
                break;
            case Family::scalar_complement:
                scalar_complement_ = op;
                break;
            case Family::rdm_string:
                throw std::logic_error(
                    "a measurement string is not a Hamiltonian action operand: member " +
                    identity_text(id));
            }
        }
        if (!scalar_)
            throw std::invalid_argument(
                "batched action side has no normal scalar: " + vm::base::text(members.size()) +
                " members, " + vm::base::text(creation_.size()) + " sites");
    }

    [[nodiscard]] const BatchedOperand& scalar() const { return *scalar_; }
    [[nodiscard]] const std::optional<BatchedOperand>& scalar_complement() const noexcept {
        return scalar_complement_;
    }
    [[nodiscard]] const BatchedOperand& single(std::size_t site, int delta) const {
        const auto& family = delta > 0 ? creation_ : annihilation_;
        if (delta == 0 || site >= family.size() || !family[site])
            throw std::logic_error("batched action single operator is absent: site " +
                                   vm::base::text(site) + ", delta " + vm::base::text(delta) +
                                   ", sites " + vm::base::text(family.size()));
        return *family[site];
    }
    [[nodiscard]] const BatchedOperand& bare_pair(const PairComplementKey& key) const {
        const auto& family = key.external_particle_delta > 0   ? creation_pairs_
                             : key.external_particle_delta < 0 ? annihilation_pairs_
                                                               : neutral_pairs_;
        const auto where = family.find({key.first, key.second, key.two_rank});
        if (where == family.end())
            throw std::logic_error(
                "batched action pair operator is absent: pair (" + vm::base::text(key.first) +
                ", " + vm::base::text(key.second) + "), two-rank " + vm::base::text(key.two_rank) +
                ", external delta " + vm::base::text(key.external_particle_delta));
        return where->second;
    }
    [[nodiscard]] const auto& pairs() const noexcept { return pairs_; }
    [[nodiscard]] const auto& four_body() const noexcept { return four_body_; }
    [[nodiscard]] const auto& one_body() const noexcept { return one_body_; }

private:
    std::vector<std::optional<BatchedOperand>> creation_;
    std::vector<std::optional<BatchedOperand>> annihilation_;
    std::map<PairKey, BatchedOperand> creation_pairs_;
    std::map<PairKey, BatchedOperand> annihilation_pairs_;
    std::map<PairKey, BatchedOperand> neutral_pairs_;
    std::optional<BatchedOperand> scalar_;
    std::optional<BatchedOperand> scalar_complement_;
    std::map<PairComplementKey, BatchedOperand> pairs_;
    std::map<SingleComplementKey, BatchedOperand> four_body_;
    std::map<SingleComplementKey, BatchedOperand> one_body_;
};

// The left single complements the action consumes: four-body complements, plus the
// one-body complements `include` admits, merged with a four-body complement of the same key.
template <class Include>
const std::map<SingleComplementKey, BatchedOperand>&
merge_left_singles(const std::map<SingleComplementKey, BatchedOperand>& four_body,
                   const std::map<SingleComplementKey, BatchedOperand>& one_body,
                   const Include& include,
                   std::map<SingleComplementKey, BatchedOperand>& left_singles) {
    left_singles = four_body;
    for (const auto& [key, op] : one_body) {
        if (!include(key))
            continue;
        const auto [where, inserted] = left_singles.try_emplace(key, op);
        if (inserted)
            continue;
        auto& merged = where->second;
        if (merged.two_rank != op.two_rank || merged.particle_delta != op.particle_delta ||
            !(merged.point_group_flux == op.point_group_flux) || merged.count != 1U)
            throw std::logic_error(
                "batched action single merge metadata differs: site " + vm::base::text(key.site) +
                ", external delta " + vm::base::text(key.external_particle_delta) +
                ", stored two-rank " + vm::base::text(merged.two_rank) + " delta " +
                vm::base::text(merged.particle_delta) + " count " + vm::base::text(merged.count) +
                ", merged two-rank " + vm::base::text(op.two_rank) + " delta " +
                vm::base::text(op.particle_delta));
        merged.terms[1] = op.terms[0];
        merged.count = 2U;
    }
    return left_singles;
}

struct GroupKey {
    std::size_t left_class = 0U;
    std::size_t right_class = 0U;
    LocalOperatorKind first_kind = LocalOperatorKind::identity;
    LocalOperatorKind second_kind = LocalOperatorKind::identity;
    int middle = 0;
    friend bool operator<(const GroupKey& lhs, const GroupKey& rhs) noexcept {
        return std::tuple{lhs.left_class, lhs.right_class, static_cast<int>(lhs.first_kind),
                          static_cast<int>(lhs.second_kind), lhs.middle} <
               std::tuple{rhs.left_class, rhs.right_class, static_cast<int>(rhs.first_kind),
                          static_cast<int>(rhs.second_kind), rhs.middle};
    }
};

struct Pairing {
    std::size_t left = 0U;
    std::size_t right = 0U;
    double weight = 0.0;
    friend bool operator<(const Pairing& lhs, const Pairing& rhs) noexcept {
        return std::pair{lhs.left, lhs.right} < std::pair{rhs.left, rhs.right};
    }
};

// A run of consecutive left slab rows paired with consecutive right rows: of the right slab
// (right_row its first member row), or, mixed, of the mix columns [column, column + members)
// of mix block `mix_block`, addressed in the mix scratch of the chunk that combines them.
// Left-mixed, the reverse: consecutive right slab rows paired with mix columns of combined
// left members (left unused). Rows, not offsets: any layout of the same slabs addresses it.
struct Run {
    double coefficient = 0.0;
    std::size_t left = 0U;
    std::size_t members = 0U;
    bool mixed = false;
    std::size_t right_row = 0U;
    std::size_t mix_block = 0U;
    std::size_t column = 0U;
    bool left_mixed = false;
};

using View = vm::linalg::MatrixView<const double>;
using MutableView = vm::linalg::MatrixView<double>;

} // namespace

BatchedPairVector::BatchedPairVector(const Su2PairCoupledBasis& basis) {
    const auto tiles = basis.tiles();
    std::map<std::pair<ReducedCharge, ReducedCharge>, std::size_t> index; // sector pair -> super
    tile_offsets_.resize(tiles.size());
    for (std::size_t ordinal = 0U; ordinal < tiles.size(); ++ordinal) {
        const auto& tile = tiles[ordinal];
        tile_offsets_[ordinal] = tile.arena_offset;
        const auto key = std::pair{tile.key.left_bond, tile.key.right_bond};
        auto [where, inserted] = index.try_emplace(key, supers_.size());
        if (inserted)
            supers_.push_back(
                {tile.key.left_bond, tile.key.right_bond, tile.rows, tile.columns, 0U, {}});
        auto& super = supers_[where->second];
        if (super.rows != tile.rows || super.cols != tile.columns)
            throw std::logic_error("batched pair vector sector pair has two tile shapes: tile " +
                                   vm::base::text(ordinal) + " is " + vm::base::text(tile.rows) +
                                   "x" + vm::base::text(tile.columns) + ", sector pair holds " +
                                   vm::base::text(super.rows) + "x" + vm::base::text(super.cols));
        super.tiles.push_back(ordinal);
    }
    for (auto& super : supers_) {
        super.offset = size_;
        size_ += super.elements() * super.tiles.size();
    }
    if (size_ != basis.scalar_size())
        throw std::logic_error(
            "batched pair vector changes the vector dimension: " + vm::base::text(size_) +
            " batched, " + vm::base::text(basis.scalar_size()) + " pair-coupled");
}

void BatchedPairVector::gather(std::span<const double> pair, std::span<double> batched) const {
    if (pair.size() != size_ || batched.size() != size_)
        throw std::invalid_argument(
            "batched pair vector gather has a wrong size: pair " + vm::base::text(pair.size()) +
            ", batched " + vm::base::text(batched.size()) + ", expected " + vm::base::text(size_));
    for (const auto& super : supers_)
        for (std::size_t t = 0U; t < super.tiles.size(); ++t) {
            const double* in = pair.data() + tile_offsets_[super.tiles[t]];
            double* out = batched.data() + super.offset + t * super.elements();
            for (std::size_t column = 0U; column < super.cols; ++column)
                for (std::size_t row = 0U; row < super.rows; ++row)
                    out[column + row * super.cols] = in[row + column * super.rows];
        }
}

void BatchedPairVector::scatter(std::span<const double> batched, std::span<double> pair) const {
    if (pair.size() != size_ || batched.size() != size_)
        throw std::invalid_argument(
            "batched pair vector scatter has a wrong size: pair " + vm::base::text(pair.size()) +
            ", batched " + vm::base::text(batched.size()) + ", expected " + vm::base::text(size_));
    for (const auto& super : supers_)
        for (std::size_t t = 0U; t < super.tiles.size(); ++t) {
            const double* in = batched.data() + super.offset + t * super.elements();
            double* out = pair.data() + tile_offsets_[super.tiles[t]];
            for (std::size_t column = 0U; column < super.cols; ++column)
                for (std::size_t row = 0U; row < super.rows; ++row)
                    out[row + column * super.rows] = in[column + row * super.cols];
        }
}

namespace {

// f(0), ..., f(count - 1), over the executor's lanes when given (in any order).
template <class Function>
void for_each_index(vm::execution::TaskExecutor* executor, std::size_t count, Function&& f) {
    if (executor == nullptr || executor->nlanes() < 2U || count < 2U) {
        for (std::size_t index = 0U; index < count; ++index)
            f(index);
        return;
    }
    // Lanes claim blocks of indices: one shared counter per index contends.
    const auto grain = std::max<std::size_t>(1U, count / (8U * executor->nlanes()));
    std::atomic<std::size_t> next{0U};
    executor->execute([&](std::size_t) {
        for (auto begin = next.fetch_add(grain); begin < count; begin = next.fetch_add(grain))
            for (auto index = begin; index < std::min(count, begin + grain); ++index)
                f(index);
    });
}

} // namespace

namespace {

// Weighted groups' mixes: the combined side's members per column of the other side.
struct Mix {
    bool left = false;                                             // combines left members
    std::vector<std::size_t> columns;                              // the column members, in order
    std::vector<std::pair<std::size_t, std::size_t>> column_range; // combined [low, high]
    std::size_t weights = 0U; // W (combined x columns) at program.weights[weights]
    std::size_t low = 0U;     // first combined member W spans
    std::size_t count = 0U;   // combined members W spans
};

} // namespace

// Phases 1-3: products, runs and transitions; a bound plan adds phases 4-5: ownership, input
// groups, chunks and mix placement. Dimensions only weigh choices here; the emission addresses
// the actual layouts.
// A bond's products grouped (left class, right class, profile), each nonempty group's merged
// pairings as runs (direct groups) or as both sides' mixes with the runs over their columns
// (weighted groups), rows relative to the blocks they meet in a plan.
struct BatchedActionTemplates::Impl {
    struct Group {
        GroupKey key;
        bool nonempty = false;
        bool direct = false;
        std::array<std::size_t, 2U> distinct{}; // distinct left and right members paired
        double lefts = 0.0, rights = 0.0;       // weighted: distinct left members, right uses
        std::vector<Run> direct_runs;
        std::array<Mix, 2U> mixes; // [0] combines right members, [1] left ones
        std::array<std::vector<double>, 2U> weights;
        std::array<std::vector<Run>, 2U> mixed_runs; // [0] right-mixed, [1] left-mixed
    };
    std::vector<Group> groups;
    std::size_t products = 0U;
    std::size_t group_count = 0U;
    std::array<std::vector<OperatorIdentity>, 2U> operand_members;
    double seconds = 0.0;
};

BatchedActionTemplates::BatchedActionTemplates(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}
const std::array<std::vector<OperatorIdentity>, 2U>&
BatchedActionTemplates::operand_members() const noexcept {
    return impl_->operand_members;
}

namespace {

// Each nonempty group's merged pairings as runs (direct groups) or both sides' mixes with the runs
// over their columns (weighted groups), into `out`.
void group_runs(BatchedActionTemplates::Impl& out, std::map<GroupKey, std::vector<Pairing>>& groups,
                vm::execution::TaskExecutor* executor) {
    out.group_count = groups.size();
    // Each nonempty group's merged pairings as runs and mixes, before they meet the blocks.
    std::vector<std::pair<const GroupKey*, std::vector<Pairing>*>> group_list;
    group_list.reserve(groups.size());
    for (auto& [key, pairs] : groups)
        group_list.emplace_back(&key, &pairs);
    std::vector<BatchedActionTemplates::Impl::Group> templates(group_list.size());
    for_each_index(executor, group_list.size(), [&](std::size_t group_index) {
        const auto& key = *group_list[group_index].first;
        auto& pairs = *group_list[group_index].second;
        auto& group = templates[group_index];
        group.key = key;
        std::sort(pairs.begin(), pairs.end());
        // Merge repeated (left, right) pairings.
        std::vector<Pairing> merged;
        for (const auto& pairing : pairs) {
            if (!merged.empty() && merged.back().left == pairing.left &&
                merged.back().right == pairing.right)
                merged.back().weight += pairing.weight;
            else
                merged.push_back(pairing);
        }
        std::erase_if(merged, [](const Pairing& pairing) { return pairing.weight == 0.0; });
        if (merged.empty())
            return;
        group.nonempty = true;
        {
            std::vector<std::size_t> lefts, rights;
            for (const auto& pairing : merged) {
                lefts.push_back(pairing.left);
                rights.push_back(pairing.right);
            }
            for (auto* list : {&lefts, &rights}) {
                std::sort(list->begin(), list->end());
                list->erase(std::unique(list->begin(), list->end()), list->end());
            }
            group.distinct = {lefts.size(), rights.size()};
        }
        bool direct = true;
        for (std::size_t index = 1U; direct && index < merged.size(); ++index)
            direct = merged[index].left != merged[index - 1U].left &&
                     merged[index].weight == merged.front().weight;
        std::map<std::size_t, std::size_t> right_uses;
        for (const auto& pairing : merged)
            if (++right_uses[pairing.right] != 1U)
                direct = false;
        group.direct = direct;
        if (direct) {
            // Runs of consecutive left and right members, rows relative to the blocks' runs.
            for (std::size_t index = 0U; index < merged.size(); ++index) {
                const bool continues = index != 0U &&
                                       merged[index].left == merged[index - 1U].left + 1U &&
                                       merged[index].right == merged[index - 1U].right + 1U;
                if (!continues)
                    group.direct_runs.push_back({merged.front().weight, merged[index].left, 0U,
                                                 false, merged[index].right});
                ++group.direct_runs.back().members;
            }
            return;
        }
        std::size_t distinct_left = 0U;
        for (std::size_t index = 0U; index < merged.size(); ++index)
            distinct_left += index == 0U || merged[index].left != merged[index - 1U].left;
        group.lefts = static_cast<double>(distinct_left);
        group.rights = static_cast<double>(right_uses.size());
        // The mix of one side ([0] combines right members, [1] left ones): its columns (members
        // of the other side) and W, from the pairings as (column member, combined member,
        // weight); and the runs over its columns, rows relative to the blocks' runs.
        for (std::size_t side = 0U; side < 2U; ++side) {
            const bool left_side = side == 1U;
            auto& mix = group.mixes[side];
            mix.left = left_side;
            std::vector<std::tuple<std::size_t, std::size_t, double>> entries;
            entries.reserve(merged.size());
            for (const auto& pairing : merged)
                entries.emplace_back(left_side ? pairing.right : pairing.left,
                                     left_side ? pairing.left : pairing.right, pairing.weight);
            std::sort(entries.begin(), entries.end());
            auto low = std::numeric_limits<std::size_t>::max();
            std::size_t high = 0U;
            for (const auto& [column, combined, weight] : entries) {
                (void)weight;
                if (mix.columns.empty() || mix.columns.back() != column) {
                    mix.columns.push_back(column);
                    mix.column_range.emplace_back(combined, combined);
                }
                mix.column_range.back().first = std::min(mix.column_range.back().first, combined);
                mix.column_range.back().second = std::max(mix.column_range.back().second, combined);
                low = std::min(low, combined);
                high = std::max(high, combined);
            }
            mix.low = low;
            mix.count = high - low + 1U;
            auto& weights = group.weights[side];
            weights.assign(mix.count * mix.columns.size(), 0.0);
            std::size_t column = 0U;
            for (std::size_t index = 0U; index < entries.size(); ++index) {
                const auto& [member, combined, weight] = entries[index];
                if (index != 0U && member != std::get<0>(entries[index - 1U]))
                    ++column;
                weights[(combined - low) + column * mix.count] = weight;
            }
            auto& runs = group.mixed_runs[side];
            const auto& columns = mix.columns;
            for (std::size_t index = 0U; index < columns.size(); ++index) {
                const bool continues = index != 0U && columns[index] == columns[index - 1U] + 1U;
                if (!continues) {
                    Run run;
                    run.coefficient = 1.0;
                    run.column = index;
                    if (left_side) {
                        run.right_row = columns[index];
                        run.left_mixed = true;
                    } else {
                        run.left = columns[index];
                        run.mixed = true;
                    }
                    runs.push_back(run);
                }
                ++runs.back().members;
            }
        }
    });
    for (auto& group : templates)
        if (group.nonempty)
            out.groups.push_back(std::move(group));
}

} // namespace

BatchedActionTemplates plan_batched_action_templates(
    const BatchedLayout& left, const BatchedLayout& right, std::span<const PG> orbital_irreps,
    std::size_t first, std::span<const TaggedTerm* const> residual,
    const BoundaryCoefficientPlan* plan, vm::execution::TaskExecutor* executor) {
    const auto started = Clock::now();
    const auto nsites = orbital_irreps.size();
    auto impl = std::make_shared<BatchedActionTemplates::Impl>();
    auto& out = *impl;
    // 1. The accepted product list over members; group by classes, profile and weight.
    const BatchedSide left_side(left, nsites);
    const BatchedSide right_side(right, nsites);
    std::map<SingleComplementKey, BatchedOperand> left_singles;
    const auto merge = [&](const auto& four_body, const auto& one_body,
                           const auto& include) -> const auto& {
        return merge_left_singles(four_body, one_body, include, left_singles);
    };
    std::map<GroupKey, std::vector<Pairing>> groups;
    // Members any product reads, flagged by flat ordinal (also those of zero products).
    std::array<std::vector<char>, 2U> read{std::vector<char>(left.member_count(), 0),
                                           std::vector<char>(right.member_count(), 0)};
    using Found = std::optional<std::pair<std::size_t, std::size_t>>;
    const auto mark = [&](const BatchedLayout& layout, std::vector<char>& flags,
                          const OperatorIdentity& identity) {
        const auto found = layout.find(identity);
        if (found)
            flags[layout.flat_begin(found->first) + found->second] = 1;
        return found;
    };
    const auto append = [&](const BatchedOperand& left_op, LocalOperatorKind first_kind, int middle,
                            LocalOperatorKind second_kind, const BatchedOperand& right_op,
                            double coefficient, bool) {
        std::array<Found, 2U> lws, rws;
        for (std::size_t l = 0U; l < left_op.count; ++l)
            lws[l] = mark(left, read[0], left_op.terms[l].first);
        for (std::size_t r = 0U; r < right_op.count; ++r)
            rws[r] = mark(right, read[1], right_op.terms[r].first);
        if (coefficient == 0.0)
            return;
        for (std::size_t l = 0U; l < left_op.count; ++l)
            for (std::size_t r = 0U; r < right_op.count; ++r) {
                const auto& lw = lws[l];
                const auto& rw = rws[r];
                if (!lw || !rw)
                    throw std::logic_error("batched action product member is absent: left term " +
                                           identity_text(left_op.terms[l].first) +
                                           (lw ? " found" : " absent") + ", right term " +
                                           identity_text(right_op.terms[r].first) +
                                           (rw ? " found" : " absent"));
                groups[{lw->first, rw->first, first_kind, second_kind, middle}].push_back(
                    {lw->second, rw->second,
                     coefficient * left_op.terms[l].second * right_op.terms[r].second});
                ++out.products;
            }
    };
    boundary_detail::enumerate_two_site_products(left_side, right_side, orbital_irreps, nsites,
                                                 first, residual, merge, append,
                                                 boundary_detail::ProductPartition(plan, first));
    for (std::size_t side = 0U; side < 2U; ++side) {
        const auto& layout = side == 0U ? left : right;
        auto& members = out.operand_members[side];
        for (std::size_t c = 0U; c < layout.classes().size(); ++c)
            for (std::size_t m = 0U; m < layout.classes()[c].members.size(); ++m)
                if (read[side][layout.flat_begin(c) + m] != 0)
                    members.push_back(layout.classes()[c].members[m]);
        std::sort(members.begin(), members.end());
    }
    group_runs(out, groups, executor);
    out.seconds = std::chrono::duration<double>(Clock::now() - started).count();
    return BatchedActionTemplates(std::move(impl));
}

BatchedActionTemplates plan_identity_action_templates(const BatchedLayout& left,
                                                      const BatchedLayout& right,
                                                      const OperatorIdentity& member) {
    const auto started = Clock::now();
    auto impl = std::make_shared<BatchedActionTemplates::Impl>();
    auto& out = *impl;
    const auto l = left.find(member);
    const auto r = right.find(member);
    if (!l || !r)
        throw std::invalid_argument("identity action member is absent from a side: member " +
                                    identity_text(member) + (l ? "" : ", absent from left") +
                                    (r ? "" : ", absent from right"));
    std::map<GroupKey, std::vector<Pairing>> groups;
    groups[{l->first, r->first, LocalOperatorKind::identity, LocalOperatorKind::identity, 0}]
        .push_back({l->second, r->second, 1.0});
    out.products = 1U;
    out.operand_members = {std::vector{member}, std::vector{member}};
    group_runs(out, groups, nullptr);
    out.seconds = std::chrono::duration<double>(Clock::now() - started).count();
    return BatchedActionTemplates(std::move(impl));
}

std::vector<std::uint64_t>
batched_action_planner_words(const BatchedActionTemplates& templates, const BatchedLayout& left,
                             const BatchedLayout& right, const Su2PairCoupledBasis& basis,
                             std::span<const PG> orbital_irreps, std::size_t first,
                             std::size_t chunk_elements, std::size_t devices) {
    const auto& made = templates.impl();
    const BatchedPairVector vector(basis);
    // Sections: tag, rows, width, then rows x width words (doubles and ints as their bits).
    std::vector<std::uint64_t> out{0x564d54504c303031ULL}; // "VMTPL001"
    const auto section = [&](std::uint64_t tag, std::size_t width) {
        out.insert(out.end(), {tag, 0U, width});
        return out.size() - 2U;
    };
    const auto row = [&](std::size_t at, std::initializer_list<std::uint64_t> words) {
        out.insert(out.end(), words);
        ++out[at];
    };
    const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
    const auto integer = [](std::int64_t value) { return static_cast<std::uint64_t>(value); };
    const auto charge = [](ReducedCharge c) {
        return static_cast<std::uint64_t>(static_cast<std::uint16_t>(c.spin_twice)) |
               static_cast<std::uint64_t>(static_cast<std::uint16_t>(c.particle_number + 32768))
                   << 16U |
               static_cast<std::uint64_t>(c.point_group.irrep) << 32U;
    };
    const LocalAlgebra algebras[2] = {LocalAlgebra(orbital_irreps[first]),
                                      LocalAlgebra(orbital_irreps[first + 1U])};
    auto at = section(1U, 6U);
    row(at, {first, made.products, made.group_count, devices, chunk_elements,
             algebras[0].operators().size()});
    std::vector<std::uint64_t> direct, mixes_out, columns_out, mixed_out, weights_out;
    at = section(2U, 17U);
    for (const auto& group : made.groups) {
        const auto mix_index = mixes_out.size() / 6U;
        const auto direct_begin = direct.size() / 4U;
        for (const auto& run : group.direct_runs)
            direct.insert(direct.end(),
                          {bits(run.coefficient), run.left, run.members, run.right_row});
        std::array<std::uint64_t, 2U> runs_begin{}, runs_count{};
        if (!group.direct)
            for (std::size_t side = 0U; side < 2U; ++side) {
                const auto& mix = group.mixes[side];
                mixes_out.insert(mixes_out.end(),
                                 {mix.left ? 1U : 0U, mix.columns.size(), mix.low, mix.count,
                                  columns_out.size() / 3U, weights_out.size()});
                for (std::size_t c = 0U; c < mix.columns.size(); ++c)
                    columns_out.insert(
                        columns_out.end(),
                        {mix.columns[c], mix.column_range[c].first, mix.column_range[c].second});
                for (const auto w : group.weights[side])
                    weights_out.push_back(bits(w));
                runs_begin[side] = mixed_out.size() / 5U;
                runs_count[side] = group.mixed_runs[side].size();
                for (const auto& run : group.mixed_runs[side])
                    mixed_out.insert(mixed_out.end(),
                                     {run.left, run.right_row, run.members, run.column,
                                      (run.mixed ? 1U : 0U) | (run.left_mixed ? 2U : 0U)});
            }
        row(at, {group.key.left_class, group.key.right_class,
                 static_cast<std::uint64_t>(group.key.first_kind),
                 static_cast<std::uint64_t>(group.key.second_kind), integer(group.key.middle),
                 group.direct ? 1U : 0U, bits(group.lefts), bits(group.rights), direct_begin,
                 group.direct_runs.size(), runs_begin[0], runs_count[0], runs_begin[1],
                 runs_count[1], group.distinct[0], group.distinct[1], mix_index});
    }
    at = section(3U, 4U);
    out.insert(out.end(), direct.begin(), direct.end());
    out[at] = direct.size() / 4U;
    at = section(4U, 6U);
    out.insert(out.end(), mixes_out.begin(), mixes_out.end());
    out[at] = mixes_out.size() / 6U;
    at = section(5U, 3U);
    out.insert(out.end(), columns_out.begin(), columns_out.end());
    out[at] = columns_out.size() / 3U;
    at = section(6U, 5U);
    out.insert(out.end(), mixed_out.begin(), mixed_out.end());
    out[at] = mixed_out.size() / 5U;
    at = section(7U, 1U);
    out.insert(out.end(), weights_out.begin(), weights_out.end());
    out[at] = weights_out.size();
    const std::array<const BatchedLayout*, 2U> sides{&left, &right};
    for (std::size_t side = 0U; side < 2U; ++side) {
        const auto& layout = *sides[side];
        std::vector<std::uint64_t> blocks;
        at = section(8U + 3U * side, 4U);
        for (const auto& cls : layout.classes()) {
            row(at, {integer(cls.quantum.two_rank), blocks.size() / 2U, cls.blocks.size(),
                     cls.members.size()});
            for (const auto& block : cls.blocks)
                blocks.insert(blocks.end(), {block.slab, block.run});
        }
        at = section(9U + 3U * side, 2U);
        out.insert(out.end(), blocks.begin(), blocks.end());
        out[at] = blocks.size() / 2U;
        at = section(10U + 3U * side, 6U);
        for (const auto& slab : layout.slabs())
            row(at, {charge(slab.source), charge(slab.target), slab.rows, slab.cols, slab.members,
                     slab.offset});
    }
    std::vector<std::uint64_t> super_tiles;
    at = section(14U, 7U);
    for (const auto& super : vector.supers()) {
        row(at, {charge(super.left), charge(super.right), super.rows, super.cols, super.offset,
                 super_tiles.size(), super.tiles.size()});
        super_tiles.insert(super_tiles.end(), super.tiles.begin(), super.tiles.end());
    }
    at = section(15U, 1U);
    out.insert(out.end(), super_tiles.begin(), super_tiles.end());
    out[at] = super_tiles.size();
    std::vector<std::uint64_t> overlaps;
    at = section(16U, 9U);
    for (std::size_t ordinal = 0U; ordinal < basis.tiles().size(); ++ordinal) {
        const auto& key = basis.tiles()[ordinal].key;
        const int low =
            std::max(std::abs(key.physical_left.spin_twice - key.left_bond.spin_twice),
                     std::abs(key.physical_right.spin_twice - key.right_bond.spin_twice));
        const int high = std::min(key.physical_left.spin_twice + key.left_bond.spin_twice,
                                  key.physical_right.spin_twice + key.right_bond.spin_twice);
        const auto begin = overlaps.size() / 2U;
        for (int middle = low; middle <= high; ++middle)
            if (const double value = basis.overlap(ordinal, middle); value != 0.0)
                overlaps.insert(overlaps.end(), {integer(middle), bits(value)});
        row(at, {charge(key.left_bond), charge(key.right_bond), charge(key.physical_left),
                 charge(key.physical_right), key.physical_left_ordinal, key.physical_right_ordinal,
                 integer(key.pair_spin_twice), begin, overlaps.size() / 2U - begin});
    }
    at = section(17U, 2U);
    out.insert(out.end(), overlaps.begin(), overlaps.end());
    out[at] = overlaps.size() / 2U;
    std::vector<std::uint64_t> local_blocks;
    at = section(18U, 5U);
    for (std::size_t site = 0U; site < 2U; ++site)
        for (std::size_t kind = 0U; kind < algebras[site].operators().size(); ++kind) {
            const auto& op = algebras[site][static_cast<LocalOperatorKind>(kind)];
            const auto begin = local_blocks.size() / 3U;
            for (const auto& block : op.blocks.blocks())
                local_blocks.insert(local_blocks.end(),
                                    {charge(block.source), charge(block.target),
                                     bits(block.values.rows() == 1U && block.values.cols() == 1U
                                              ? block.values(0U, 0U)
                                              : std::numeric_limits<double>::quiet_NaN())});
            row(at,
                {site, kind, integer(op.spin.two_rank), begin, local_blocks.size() / 3U - begin});
        }
    at = section(19U, 3U);
    out.insert(out.end(), local_blocks.begin(), local_blocks.end());
    out[at] = local_blocks.size() / 3U;
    // The unit recouplings over every key a bond of these spins can ask for: a dense table
    // indexed (a, c - a + 1, d, e, f, g - a + 2, i - g + 1) for ket left a, ket right c,
    // ranks d, e, f, bra left g and bra right i (see unit_recoupling).
    {
        int largest = 0;
        for (const auto& tile : basis.tiles())
            largest =
                std::max({largest, tile.key.left_bond.spin_twice, tile.key.right_bond.spin_twice,
                          tile.key.left_bond.spin_twice + tile.key.physical_left.spin_twice});
        const int spins = largest + 4; // numeric-literal: ranks reach two past a bond spin
        at = section(20U, 1U);
        out.push_back(static_cast<std::uint64_t>(spins));
        for (int a = 0; a <= spins; ++a)
            for (int dc = -1; dc <= 1; ++dc)
                for (int d = 0; d <= 2; ++d)
                    for (int e = 0; e <= 2; ++e)
                        for (int f = 0; f <= 2; ++f)
                            for (int dg = -2; dg <= 2; ++dg)
                                for (int di = -1; di <= 1; ++di) {
                                    const int c = a + dc, g = a + dg, i = g + di;
                                    out.push_back(
                                        bits(c < 0 || g < 0 || i < 0
                                                 ? 0.0
                                                 : unit_recoupling({{{a, c, d, e, f, g, i}}})));
                                }
        out[at] = out.size() - at - 2U;
    }
    return out;
}

std::array<std::vector<OperatorIdentity>, 2U>
batched_action_members(std::span<const SymbolicMember> left, std::span<const SymbolicMember> right,
                       std::span<const PG> orbital_irreps, std::size_t first,
                       std::span<const TaggedTerm* const> residual,
                       const BoundaryCoefficientPlan* plan) {
    const auto nsites = orbital_irreps.size();
    const BatchedSide left_side(left, nsites);
    const BatchedSide right_side(right, nsites);
    std::map<SingleComplementKey, BatchedOperand> left_singles;
    const auto merge = [&](const auto& four_body, const auto& one_body,
                           const auto& include) -> const auto& {
        return merge_left_singles(four_body, one_body, include, left_singles);
    };
    std::array<std::set<OperatorIdentity>, 2U> members;
    const auto append = [&](const BatchedOperand& left_op, LocalOperatorKind, int,
                            LocalOperatorKind, const BatchedOperand& right_op, double, bool) {
        for (std::size_t l = 0U; l < left_op.count; ++l)
            members[0].insert(left_op.terms[l].first);
        for (std::size_t r = 0U; r < right_op.count; ++r)
            members[1].insert(right_op.terms[r].first);
    };
    boundary_detail::enumerate_two_site_products(left_side, right_side, orbital_irreps, nsites,
                                                 first, residual, merge, append,
                                                 boundary_detail::ProductPartition(plan, first));
    return {std::vector<OperatorIdentity>(members[0].begin(), members[0].end()),
            std::vector<OperatorIdentity>(members[1].begin(), members[1].end())};
}

std::vector<OperatorIdentity>
crossing_boundary_members(const BoundaryCoefficientPlan& plan, std::span<const PG> irreps,
                          std::size_t cut, bool right,
                          std::span<const TaggedTerm* const> residual) {
    if (cut == 0U || cut >= irreps.size() || (right ? cut < 2U : cut + 1U >= irreps.size()))
        throw std::invalid_argument("crossing members need two environment sites: cut " +
                                    vm::base::text(cut) + ", " + (right ? "right" : "left") +
                                    " side, " + vm::base::text(irreps.size()) + " sites");
    const auto first = right ? cut - 2U : cut;
    const BatchedSide left(plan.global_members(false, first), irreps.size());
    const BatchedSide rhs(plan.global_members(true, first + 2U), irreps.size());
    std::map<SingleComplementKey, BatchedOperand> singles;
    const auto merge = [&](const auto& four, const auto& one, const auto& include) -> const auto& {
        return merge_left_singles(four, one, include, singles);
    };
    using Key = std::tuple<OperatorIdentity, OperatorIdentity, int, int, int>;
    std::map<Key, double> coefficients;
    const auto append = [&](const BatchedOperand& l, LocalOperatorKind a, int rank,
                            LocalOperatorKind b, const BatchedOperand& r, double scale, bool) {
        for (std::size_t i = 0U; i < l.count; ++i)
            for (std::size_t j = 0U; j < r.count; ++j) {
                const auto kept = right ? r.terms[j].first : l.terms[i].first;
                const auto env = right ? l.terms[i].first : r.terms[j].first;
                if (kept.family == OperatorFamily::normal_scalar ||
                    kept.family == OperatorFamily::scalar_complement ||
                    (env.family == OperatorFamily::normal_scalar &&
                     boundary_detail::is_carrier(a) && boundary_detail::is_carrier(b)))
                    continue;
                coefficients[{kept, env, static_cast<int>(a), rank, static_cast<int>(b)}] +=
                    scale * l.terms[i].second * r.terms[j].second;
            }
    };
    boundary_detail::enumerate_two_site_products(left, rhs, irreps, irreps.size(), first, residual,
                                                 merge, append,
                                                 boundary_detail::ProductPartition(&plan, first));
    std::set<OperatorIdentity> members;
    for (const auto& [key, value] : coefficients)
        if (value != 0.0)
            members.insert(std::get<0>(key));
    return {members.begin(), members.end()};
}

BatchedLayout trim_batched_layout(const BatchedLayout& layout,
                                  std::span<const OperatorIdentity> keep) {
    std::vector<BatchedLayout::ClassShape> classes;
    for (const auto& cls : layout.classes()) {
        BatchedLayout::ClassShape shape{cls.quantum, {}, {}};
        for (const auto& member : cls.members)
            if (std::binary_search(keep.begin(), keep.end(), member))
                shape.members.push_back(member);
        if (shape.members.empty())
            continue;
        for (const auto& block : cls.blocks) {
            const auto& slab = layout.slabs()[block.slab];
            shape.blocks.push_back({slab.source, slab.target, slab.rows, slab.cols});
        }
        classes.push_back(std::move(shape));
    }
    return BatchedLayout(std::move(classes));
}

std::vector<double> copy_batched_members(const BatchedLayout& from, std::span<const double> values,
                                         const BatchedLayout& to) {
    if (values.size() != from.elements())
        throw std::invalid_argument(
            "batched member copy has a wrong source size: " + vm::base::text(values.size()) +
            " values, expected " + vm::base::text(from.elements()));
    std::vector<double> result(to.elements(), 0.0);
    for (std::size_t c = 0U; c < to.classes().size(); ++c) {
        const auto& cls = to.classes()[c];
        for (std::size_t b = 0U; b < cls.blocks.size(); ++b) {
            const auto& slab = to.slab(c, b);
            for (std::size_t m = 0U; m < cls.members.size(); ++m) {
                const auto found = from.find(cls.members[m]);
                if (!found)
                    throw std::logic_error("batched member copy source lacks a member: class " +
                                           vm::base::text(c) + ", member " +
                                           identity_text(cls.members[m]));
                const auto fb = from.find_block(found->first, slab.source, slab.target);
                if (fb == BatchedLayout::npos)
                    continue; // a block the member lacks: zero
                const auto source = from.offset(found->first, fb, found->second);
                const auto source_ld = from.leading_dimension(found->first, fb);
                const auto target = to.offset(c, b, m);
                for (std::size_t col = 0U; col < slab.cols; ++col)
                    std::copy_n(values.data() + source + col * source_ld, slab.rows,
                                result.data() + target + col * slab.leading_dimension());
            }
        }
    }
    return result;
}

namespace {

// One side of a cut: a boundary member and the centre-site operators on the same side.
struct CutOperator {
    OperatorIdentity member;
    int first_kind = -1;
    int middle_two_rank = -1;
    int second_kind = -1;

    friend auto operator<=>(const CutOperator&, const CutOperator&) = default;
};

// Numerical rank of the coefficient matrix between left and right cut operators, summed
// over its connected blocks (operators of different quantum numbers never share one).
std::size_t cut_rank(const std::map<std::pair<CutOperator, CutOperator>, double>& coefficients) {
    std::map<CutOperator, std::size_t> left_index, right_index;
    for (const auto& [key, value] : coefficients) {
        left_index.try_emplace(key.first, left_index.size());
        right_index.try_emplace(key.second, right_index.size());
    }
    // Union-find over left rows (0..L) and right columns (L..L+R).
    const auto nleft = left_index.size();
    std::vector<std::size_t> parent(nleft + right_index.size());
    std::iota(parent.begin(), parent.end(), 0U);
    const auto root = [&](std::size_t node) {
        while (parent[node] != node)
            node = parent[node] = parent[parent[node]];
        return node;
    };
    for (const auto& [key, value] : coefficients)
        parent[root(left_index.at(key.first))] = root(nleft + right_index.at(key.second));
    struct Block {
        std::map<std::size_t, std::size_t> rows, cols;
        std::vector<std::tuple<std::size_t, std::size_t, double>> entries;
    };
    std::map<std::size_t, Block> blocks;
    for (const auto& [key, value] : coefficients) {
        const auto row = left_index.at(key.first);
        const auto column = right_index.at(key.second);
        auto& block = blocks[root(row)];
        const auto r = block.rows.try_emplace(row, block.rows.size()).first->second;
        const auto c = block.cols.try_emplace(column, block.cols.size()).first->second;
        block.entries.emplace_back(r, c, value);
    }
    std::size_t rank = 0U;
    for (const auto& [id, block] : blocks) {
        DenseMatrix<double> matrix(block.rows.size(), block.cols.size());
        matrix.fill(0.0);
        for (const auto& [r, c, value] : block.entries)
            matrix(r, c) += value;
        const auto svd = dense_svd(matrix);
        const double largest = svd.singular.empty() ? 0.0 : svd.singular.front();
        for (const double value : svd.singular)
            if (value > 1.0e-10 * largest) // numeric-literal: numerical-rank cutoff
                ++rank;
    }
    return rank;
}

} // namespace

std::vector<std::size_t>
boundary_bond_dimensions(const BoundaryCoefficientPlan& plan, std::span<const PG> orbital_irreps,
                         std::span<const std::vector<const TaggedTerm*>> residuals,
                         vm::execution::TaskExecutor* executor) {
    const auto nsites = orbital_irreps.size();
    std::vector<std::size_t> dimensions(nsites + 1U, 1U);
    if (nsites < 2U)
        return dimensions;
    if (residuals.size() + 1U != nsites)
        throw std::invalid_argument(
            "bond dimensions need one residual list per bond: " + vm::base::text(residuals.size()) +
            " residual lists, " + vm::base::text(nsites) + " sites");
    const auto members = [](const auto& entries) {
        std::vector<SymbolicMember> result;
        result.reserve(entries.size());
        for (const auto& [member, unused] : entries)
            result.push_back(member);
        return result;
    };
    // Value-free states: left at cuts 0..nsites-2, right at cuts 2..nsites.
    std::vector<std::vector<SymbolicMember>> left(nsites + 1U), right(nsites + 1U);
    left[0] = members(vacuum_state(plan, false));
    // The plan's global recurrence (which the sweeps reuse) gives every cut's members.
    for (std::size_t cut = 0U; cut + 2U < nsites; ++cut) {
        const auto global = plan.global_members(false, cut + 1U);
        left[cut + 1U].assign(global.begin(), global.end());
    }
    right[nsites] = members(vacuum_state(plan, true));
    for (std::size_t cut = nsites; cut > 2U; --cut) {
        const auto global = plan.global_members(true, cut - 1U);
        right[cut - 1U].assign(global.begin(), global.end());
    }

    // Split each cut from a bond whose centre lies on its smaller side. This counts the
    // implemented boundary labels; linearly dependent complements can make it exceed the
    // minimal operator Schmidt rank. Cut c < n - c uses bond c - 2 (split after the
    // centre), cut c >= n - c uses bond c (split before it), and cuts 1 and n - 1 use the end
    // bonds, split between the two centre sites.
    const auto offset_of = [&](std::size_t cut) -> std::pair<std::size_t, std::size_t> {
        if (cut == 1U)
            return {0U, 1U};
        if (cut + 1U == nsites)
            return {nsites - 2U, 1U};
        return cut >= nsites - cut ? std::pair{cut, std::size_t{0U}}
                                   : std::pair{cut - 2U, std::size_t{2U}};
    };
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> requests(nsites - 1U);
    for (std::size_t cut = 1U; cut < nsites; ++cut) {
        const auto [bond, offset] = offset_of(cut);
        requests[bond].emplace_back(cut, offset);
    }
    // Every bond reads only the plan's caches (its members, filled above, and the normal-pair
    // expansions the plan compiled) and writes its own cuts: the bonds run over the lanes.
    for_each_index(executor, nsites - 1U, [&](std::size_t first) {
        if (requests[first].empty())
            return;
        const BatchedSide left_side(left[first], nsites);
        const BatchedSide right_side(right[first + 2U], nsites);
        std::map<SingleComplementKey, BatchedOperand> left_singles;
        const auto merge = [&](const auto& four_body, const auto& one_body,
                               const auto& include) -> const auto& {
            return merge_left_singles(four_body, one_body, include, left_singles);
        };
        std::array<std::map<std::pair<CutOperator, CutOperator>, double>, 3U> split;
        std::array<bool, 3U> wanted{};
        for (const auto& [cut, offset] : requests[first])
            wanted[offset] = true;
        const auto append = [&](const BatchedOperand& left_op, LocalOperatorKind first_kind,
                                int middle, LocalOperatorKind second_kind,
                                const BatchedOperand& right_op, double coefficient, bool) {
            if (coefficient == 0.0)
                return;
            const auto one = static_cast<int>(first_kind);
            const auto two = static_cast<int>(second_kind);
            for (std::size_t l = 0U; l < left_op.count; ++l)
                for (std::size_t r = 0U; r < right_op.count; ++r) {
                    const double weight =
                        coefficient * left_op.terms[l].second * right_op.terms[r].second;
                    const auto& lm = left_op.terms[l].first;
                    const auto& rm = right_op.terms[r].first;
                    if (wanted[0])
                        split[0][{{lm, -1, -1, -1}, {rm, one, middle, two}}] += weight;
                    if (wanted[1])
                        split[1][{{lm, one, middle, -1}, {rm, -1, -1, two}}] += weight;
                    if (wanted[2])
                        split[2][{{lm, one, middle, two}, {rm, -1, -1, -1}}] += weight;
                }
        };
        boundary_detail::enumerate_two_site_products(
            left_side, right_side, orbital_irreps, nsites, first, residuals[first], merge, append,
            boundary_detail::ProductPartition(&plan, first));
        for (const auto& [cut, offset] : requests[first]) {
            std::erase_if(split[offset], [](const auto& entry) { return entry.second == 0.0; });
            dimensions[cut] = cut_rank(split[offset]);
        }
    });
    return dimensions;
}

} // namespace vibemaquis

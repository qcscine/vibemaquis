#include "dmrg/contraction/batched_boundary.hpp"
#include "base/text.hpp"
#include "base/timing.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/recoupling.hpp"
#include "dmrg/tensor/index_identity.hpp"
#include "execution/task_executor.hpp"

#include "linalg/host.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

namespace vibemaquis {
namespace {

std::string identity_text(const OperatorIdentity& id) {
    return "(family " + vm::base::text(static_cast<int>(id.family)) + ", first " +
           vm::base::text(id.first) + ", second " + vm::base::text(id.second) + ", two-rank " +
           vm::base::text(id.two_rank) + ", external delta " +
           vm::base::text(id.external_particle_delta) + ")";
}

std::string charge_text(const ReducedCharge& charge) {
    return "(N " + vm::base::text(charge.particle_number) + ", twice spin " +
           vm::base::text(charge.spin_twice) + ", irrep " +
           vm::base::text(charge.point_group.irrep) + ")";
}

// A skeleton's kernel group: (temporary or source class, local operator, rank, occupation).
struct GroupKey {
    bool temporary = false;
    std::size_t cls = 0U;
    LocalOperatorKind kind = LocalOperatorKind::identity;
    int rank = 0;
    bool occupation = false;
    friend bool operator<(const GroupKey& lhs, const GroupKey& rhs) noexcept {
        return std::tuple{lhs.temporary, lhs.cls, static_cast<int>(lhs.kind), lhs.rank,
                          lhs.occupation} < std::tuple{rhs.temporary, rhs.cls,
                                                       static_cast<int>(rhs.kind), rhs.rank,
                                                       rhs.occupation};
    }
};

// Canonical member order within a class: families in declaration order, then keys such
// that a step only appends new members at the end of their family and removes members
// from its end (left boundary: singles and pairs by their last orbital, complements by
// their first orbital, descending; mirrored on the right). A left complement and the
// right bare pair with the same key then sort alike, so action products pair runs.
std::array<long, 6U> canonical_order(const OperatorIdentity& id, bool right) {
    using Family = OperatorFamily;
    const auto first = static_cast<long>(id.first);
    const auto second = static_cast<long>(id.second);
    const auto high = std::max(first, second);
    const auto low = std::min(first, second);
    const auto family = static_cast<long>(id.family);
    switch (id.family) {
    case Family::creation:
    case Family::annihilation:
        return {family, right ? -first : first, 0, 0, 0, 0};
    case Family::creation_pair:
    case Family::annihilation_pair:
    case Family::neutral_pair:
        return right ? std::array<long, 6U>{family, -low, -high, first, id.two_rank, 0}
                     : std::array<long, 6U>{family, high, low, first, id.two_rank, 0};
    case Family::pair_complement:
        return right ? std::array<long, 6U>{family, high,        low,
                                            first,  id.two_rank, id.external_particle_delta}
                     : std::array<long, 6U>{family, -low,        -high,
                                            first,  id.two_rank, id.external_particle_delta};
    case Family::four_body_single:
    case Family::one_body_single:
        return {family, right ? first : -first, second, id.external_particle_delta, 0, 0};
    case Family::normal_scalar:
    case Family::scalar_complement:
    case Family::rdm_string:
        break;
    }
    return {family, first, second, id.two_rank, id.external_particle_delta, 0};
}

} // namespace

bool layout_order(const SymbolicMember& lhs, const SymbolicMember& rhs, bool right) {
    if (!(lhs.quantum == rhs.quantum))
        return lhs.quantum < rhs.quantum;
    return canonical_order(lhs.identity, right) < canonical_order(rhs.identity, right);
}

BatchedLayout::BatchedLayout(std::vector<ClassShape> classes) {
    using Key = std::pair<ReducedCharge, ReducedCharge>;
    std::map<Key, BatchedSlab> slabs;
    std::vector<std::vector<std::pair<Key, std::size_t>>> runs(classes.size());
    for (std::size_t c = 0U; c < classes.size(); ++c) {
        std::sort(classes[c].blocks.begin(), classes[c].blocks.end(),
                  [](const BatchedBlockShape& lhs, const BatchedBlockShape& rhs) {
                      return std::pair{lhs.source, lhs.target} < std::pair{rhs.source, rhs.target};
                  });
        for (const auto& block : classes[c].blocks) {
            if (block.rows == 0U || block.cols == 0U || classes[c].members.empty())
                continue;
            if (!runs[c].empty() && runs[c].back().first == Key{block.source, block.target})
                throw std::invalid_argument(
                    "batched layout class repeats a block: class " + vm::base::text(c) +
                    ", block " + charge_text(block.source) + " -> " + charge_text(block.target));
            auto& slab = slabs[{block.source, block.target}];
            if (slab.members != 0U && (slab.rows != block.rows || slab.cols != block.cols))
                throw std::invalid_argument(
                    "batched layout classes disagree on a block shape: block " +
                    charge_text(block.source) + " -> " + charge_text(block.target) + ", class " +
                    vm::base::text(c) + " has " + vm::base::text(block.rows) + "x" +
                    vm::base::text(block.cols) + ", earlier classes " + vm::base::text(slab.rows) +
                    "x" + vm::base::text(slab.cols));
            slab.source = block.source;
            slab.target = block.target;
            slab.rows = block.rows;
            slab.cols = block.cols;
            runs[c].emplace_back(Key{block.source, block.target}, slab.members);
            slab.members += classes[c].members.size();
        }
    }
    std::map<Key, std::size_t> slab_index;
    for (auto& [key, slab] : slabs) {
        slab.offset = elements_;
        elements_ += slab.elements();
        slab_index.emplace(key, slabs_.size());
        slabs_.push_back(slab);
    }
    std::size_t flat = 0U;
    for (std::size_t c = 0U; c < classes.size(); ++c) {
        BatchedClass entry;
        entry.quantum = classes[c].quantum;
        entry.members = std::move(classes[c].members);
        for (const auto& [key, run] : runs[c])
            entry.blocks.push_back({slab_index.at(key), run});
        class_begin_.push_back(flat);
        for (std::size_t member = 0U; member < entry.members.size(); ++member)
            if (!lookup_.emplace(entry.members[member], std::pair{c, member}).second)
                throw std::invalid_argument("batched layout repeats a member: class " +
                                            vm::base::text(c) + ", member " +
                                            identity_text(entry.members[member]));
        flat += entry.members.size();
        classes_.push_back(std::move(entry));
    }
}

std::optional<std::pair<std::size_t, std::size_t>>
BatchedLayout::find(const OperatorIdentity& identity) const {
    const auto where = lookup_.find(identity);
    if (where == lookup_.end())
        return std::nullopt;
    return where->second;
}

std::size_t BatchedLayout::find_block(std::size_t cls, ReducedCharge source,
                                      ReducedCharge target) const noexcept {
    const auto& blocks = classes_[cls].blocks;
    for (std::size_t block = 0U; block < blocks.size(); ++block) {
        const auto& slab = slabs_[blocks[block].slab];
        if (slab.source == source && slab.target == target)
            return block;
    }
    return npos;
}

std::vector<SymbolicMember> BatchedLayout::members() const {
    std::vector<SymbolicMember> result;
    result.reserve(lookup_.size());
    for (const auto& entry : classes_)
        for (const auto& member : entry.members)
            result.push_back({member, entry.quantum});
    return result;
}

BatchedStepSkeleton compile_batched_step_skeleton(
    const RecordedStep& step, const BatchedLayout& source, bool right,
    const std::function<OperatorIdentity(const OperatorIdentity&)>& stored) {
    const auto& nodes = step.nodes;
    const auto nfinals = step.finals.size();

    std::vector<std::pair<std::size_t, std::size_t>> state_member;
    state_member.reserve(source.member_count());
    for (std::size_t c = 0U; c < source.classes().size(); ++c)
        for (std::size_t j = 0U; j < source.classes()[c].members.size(); ++j)
            state_member.emplace_back(c, j);
    std::unordered_map<std::uint32_t, std::size_t> final_of;
    for (std::size_t f = 0U; f < nfinals; ++f)
        if (!final_of.emplace(step.finals[f].second, f).second)
            throw std::logic_error("batched boundary finals share a node: final " +
                                   vm::base::text(f) + " and node " +
                                   vm::base::text(step.finals[f].second));

    // Source space: a node as a sum of consumed state members.
    const auto expand_source = [&](auto&& self, std::uint32_t node, double scale,
                                   std::map<std::size_t, double>& out) -> void {
        const auto& entry = nodes.at(node);
        switch (entry.kind) {
        case SymbolicNode::Kind::state:
            out[entry.state] += scale;
            return;
        case SymbolicNode::Kind::apply:
            throw std::logic_error(
                "batched boundary kernel input is not a state combination: node " +
                vm::base::text(node) + " applies an operator");
        case SymbolicNode::Kind::combination:
            for (const auto& [term, coefficient] : entry.terms)
                self(self, term, scale * coefficient, out);
            return;
        }
    };
    // Destination space: a final as a sum of kernel applications and other finals.
    std::vector<std::map<std::uint32_t, double>> inline_terms(nfinals);
    std::vector<std::map<std::size_t, double>> final_terms(nfinals);
    const auto expand_final = [&](auto&& self, std::size_t f, std::uint32_t node, double scale,
                                  bool root) -> void {
        if (!root)
            if (const auto where = final_of.find(node); where != final_of.end()) {
                final_terms[f][where->second] += scale;
                return;
            }
        const auto& entry = nodes.at(node);
        switch (entry.kind) {
        case SymbolicNode::Kind::state:
            throw std::logic_error(
                "batched boundary final reads the consumed state directly: final " +
                vm::base::text(f) + ", node " + vm::base::text(node));
        case SymbolicNode::Kind::apply:
            inline_terms[f][node] += scale;
            return;
        case SymbolicNode::Kind::combination:
            for (const auto& [term, coefficient] : entry.terms)
                self(self, f, term, scale * coefficient, false);
            return;
        }
    };
    for (std::size_t f = 0U; f < nfinals; ++f)
        expand_final(expand_final, f, step.finals[f].second, 1.0, true);
    for (std::size_t f = 0U; f < nfinals; ++f)
        for (const auto& [g, weight] : final_terms[f]) {
            (void)weight;
            if (!final_terms[g].empty())
                throw std::logic_error("batched boundary finals combine in a chain: final " +
                                       vm::base::text(f) + " includes final " + vm::base::text(g) +
                                       " which itself combines others");
        }

    // Canonical output: the finals computed are the canonical ones, those whose partner is no
    // final, and those a computed final's phase C reads (finals never chain).
    std::vector<char> keep(nfinals, 1);
    if (stored) {
        std::set<OperatorIdentity> identities;
        for (const auto& final : step.finals)
            identities.insert(final.first.identity);
        for (std::size_t f = 0U; f < nfinals; ++f) {
            const auto& identity = step.finals[f].first.identity;
            const auto partner = stored(identity);
            keep[f] = partner == identity || !identities.contains(partner) ? 1 : 0;
        }
        for (std::size_t f = 0U; f < nfinals; ++f)
            if (keep[f] != 0)
                for (const auto& [g, weight] : final_terms[f]) {
                    (void)weight;
                    keep[g] = 1;
                }
    }
    // Kernel shapes of finals not computed: their blocks still shape the full layout.
    std::vector<std::tuple<std::size_t, LocalOperatorKind, int>> shape_only;

    // Pre-combine each final's kernel inputs per (kind, rank, class): every application then
    // has unit weight and one destination.
    std::map<GroupKey, std::vector<std::pair<std::size_t, std::size_t>>> groups;
    std::vector<std::vector<std::map<std::size_t, double>>> temporary_terms(
        source.classes().size());
    for (std::size_t f = 0U; f < nfinals; ++f) {
        std::map<std::tuple<int, int, std::size_t, bool>, std::map<std::size_t, double>> inputs;
        for (const auto& [apply, coefficient] : inline_terms[f]) {
            if (coefficient == 0.0)
                continue;
            const auto& entry = nodes[apply];
            std::map<std::size_t, double> expansion;
            expand_source(expand_source, entry.source, coefficient, expansion);
            if (expansion.empty())
                continue;
            const auto cls = state_member.at(expansion.begin()->first).first;
            for (const auto& [flat, weight] : expansion) {
                (void)weight;
                if (state_member.at(flat).first != cls)
                    throw std::logic_error("batched boundary kernel input spans classes: final " +
                                           vm::base::text(f) + ", state member " +
                                           vm::base::text(flat) + " is in class " +
                                           vm::base::text(state_member.at(flat).first) +
                                           ", expected class " + vm::base::text(cls));
            }
            auto& combined = inputs[{static_cast<int>(entry.local_kind), entry.quantum.two_rank,
                                     cls, entry.occupation}];
            for (const auto& [flat, weight] : expansion)
                combined[state_member[flat].second] += weight;
        }
        for (auto& [key, combined] : inputs) {
            const auto [kind, rank, cls, occupation] = key;
            std::erase_if(combined, [](const auto& entry) { return entry.second == 0.0; });
            if (combined.empty())
                continue;
            if (keep[f] == 0) {
                shape_only.emplace_back(cls, static_cast<LocalOperatorKind>(kind), rank);
                continue;
            }
            if (combined.size() == 1U && combined.begin()->second == 1.0) {
                groups[{false, cls, static_cast<LocalOperatorKind>(kind), rank, occupation}]
                    .emplace_back(combined.begin()->first, f);
                continue;
            }
            groups[{true, cls, static_cast<LocalOperatorKind>(kind), rank, occupation}]
                .emplace_back(temporary_terms[cls].size(), f);
            temporary_terms[cls].push_back(std::move(combined));
        }
    }

    BatchedStepSkeleton out;
    out.groups.reserve(groups.size());
    for (auto& [key, members] : groups) {
        std::sort(members.begin(), members.end());
        out.groups.push_back(
            {key.temporary, key.cls, key.kind, key.rank, key.occupation, std::move(members)});
    }
    out.temporary_terms = std::move(temporary_terms);
    out.final_terms = std::move(final_terms);
    out.keep = std::move(keep);
    out.shape_only = std::move(shape_only);
    // Destination layout: finals by class, in canonical order.
    std::map<OperatorClass, std::vector<std::size_t>> class_finals;
    for (std::size_t f = 0U; f < nfinals; ++f)
        class_finals[step.finals[f].first.quantum].push_back(f);
    for (auto& [quantum, finals] : class_finals) {
        std::sort(finals.begin(), finals.end(), [&](std::size_t lhs, std::size_t rhs) {
            return layout_order(step.finals[lhs].first, step.finals[rhs].first, right);
        });
        out.classes.emplace_back(quantum, std::move(finals));
    }
    return out;
}

BatchedState batched_vacuum_state(const BoundaryCoefficientPlan& plan,
                                  std::span<const MpsTensor> mps, bool right) {
    if (mps.empty())
        throw std::invalid_argument("batched vacuum state requires a nonempty MPS");
    const auto& bond = right ? mps.back().right_index() : mps.front().left_index();
    const auto vacuum = vacuum_state(plan, right);
    BatchedLayout::ClassShape shape;
    shape.quantum = {0, 0, PG{}};
    for (const auto& [member, scale] : vacuum) {
        (void)scale;
        shape.members.push_back(member.identity);
    }
    for (const auto& sector : bond.sectors())
        shape.blocks.push_back(
            {sector.charge, sector.charge, sector.reduced_dimension, sector.reduced_dimension});
    BatchedState state;
    state.cut = right ? mps.size() : 0U;
    state.right = right;
    state.layout = BatchedLayout({shape});
    state.values.assign(state.layout.elements(), 0.0);
    for (std::size_t member = 0U; member < vacuum.size(); ++member)
        for (std::size_t b = 0U; b < state.layout.classes()[0].blocks.size(); ++b) {
            const auto& slab = state.layout.slab(0U, b);
            const auto offset = state.layout.offset(0U, b, member);
            for (std::size_t i = 0U; i < slab.rows; ++i)
                state.values[offset + i + i * slab.leading_dimension()] = vacuum[member].second;
        }
    return state;
}

const RecordedStep& StepRecords::record(const BoundaryCoefficientPlan& plan, bool right,
                                        std::size_t cut, std::span<const SymbolicMember> members) {
    const auto same = [&](const Entry& entry) {
        return std::equal(entry.members.begin(), entry.members.end(), members.begin(),
                          members.end(), [](const auto& lhs, const auto& rhs) {
                              return lhs.identity == rhs.identity && lhs.quantum == rhs.quantum;
                          });
    };
    // A state of all the cut's members takes the plan's recorded step.
    {
        const auto global = plan.global_members(right, cut);
        if (std::equal(global.begin(), global.end(), members.begin(), members.end(),
                       [](const auto& lhs, const auto& rhs) {
                           return lhs.identity == rhs.identity && lhs.quantum == rhs.quantum;
                       })) {
            return plan.global_step(right, cut);
        }
    }
    auto& entry = entries_[{right, cut}];
    if (!entry.members.empty() && same(entry)) {
        return entry.step;
    }
    entry.step = record_step(plan, right, cut, members);
    entry.members.assign(members.begin(), members.end());
    return entry.step;
}

BatchedSweep::BatchedSweep(std::shared_ptr<const BoundaryCoefficientPlan> plan,
                           std::span<const PG> orbital_irreps, std::span<const MpsTensor> mps,
                           bool right, std::shared_ptr<StepRecords> records)
    : plan_(std::move(plan)), orbital_irreps_(orbital_irreps.begin(), orbital_irreps.end()),
      right_(right), cut_(right ? mps.size() : 0U),
      records_(records ? std::move(records) : std::make_shared<StepRecords>()) {
    if (!plan_)
        throw std::invalid_argument("batched sweep requires a coefficient plan: plan is null (" +
                                    vm::base::text(mps.size()) + " sites)");
    layout_ = batched_vacuum_state(*plan_, mps, right).layout;
}

// The step planner's input words: sections [tag, rows, width, words] (doubles and ints as their
// bits; a charge as spin | (particles + 32768) << 16 | irrep << 32).
std::uint64_t batched_charge_word(ReducedCharge c) {
    return std::uint64_t(std::uint16_t(c.spin_twice)) |
           (std::uint64_t(std::uint16_t(c.particle_number + 32768)) << 16U) |
           (std::uint64_t(c.point_group.irrep) << 32U);
}
ReducedCharge batched_charge_from_word(std::uint64_t word) {
    return {int(word & 0xffffU), int((word >> 16U) & 0xffffU) - 32768, PG{unsigned(word >> 32U)}};
}
BatchedLayoutWords batched_layout_words(const BatchedLayout& layout) {
    BatchedLayoutWords out;
    for (const auto& cls : layout.classes()) {
        out.classes.insert(out.classes.end(),
                           {std::uint64_t(std::int64_t(cls.quantum.two_rank)),
                            out.blocks.size() / 2, cls.blocks.size(), cls.members.size()});
        for (const auto& block : cls.blocks)
            out.blocks.insert(out.blocks.end(), {block.slab, block.run});
        for (const auto& id : cls.members)
            out.identities.insert(out.identities.end(),
                                  {std::uint64_t(id.family), id.first, id.second,
                                   std::uint64_t(std::int64_t(id.two_rank)),
                                   std::uint64_t(std::int64_t(id.external_particle_delta))});
        out.class_begin.push_back(out.identities.size() / 5);
    }
    for (const auto& slab : layout.slabs())
        out.slabs.insert(out.slabs.end(),
                         {batched_charge_word(slab.source), batched_charge_word(slab.target),
                          slab.rows, slab.cols, slab.members, slab.offset});
    return out;
}

namespace step_words {
using RC = ReducedCharge;
using Words = std::vector<std::uint64_t>;
std::uint64_t bits(double x) {
    return std::bit_cast<std::uint64_t>(x);
}
struct Writer {
    Words out{0x564d535445503031ULL}; // "VMSTEP01"
    std::size_t at = 0U;
    void section(std::uint64_t tag, std::size_t width) {
        out.insert(out.end(), {tag, 0U, width});
        at = out.size() - 2U;
    }
    void row(std::initializer_list<std::uint64_t> words) {
        out.insert(out.end(), words);
        ++out[at];
    }
};
// The places of a step's finals: (class, member) in the full destination and in the kept one (or
// none); the kept destination's classes (members, full class).
constexpr auto none = ~std::uint64_t{0};
struct Places {
    std::vector<std::array<std::uint64_t, 4>> place;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> kept_classes;
};
Places places(const BatchedStepSkeleton& skeleton, std::size_t nfinals) {
    Places out;
    out.place.assign(nfinals, {none, none, none, none});
    for (std::size_t c = 0U; c < skeleton.classes.size(); ++c) {
        std::uint64_t kept = 0U;
        for (std::size_t m = 0U; m < skeleton.classes[c].second.size(); ++m) {
            const auto f = skeleton.classes[c].second[m];
            out.place[f][0] = c;
            out.place[f][1] = m;
            if (skeleton.keep[f] != 0) {
                out.place[f][2] = out.kept_classes.size();
                out.place[f][3] = kept++;
            }
        }
        if (kept != 0U)
            out.kept_classes.emplace_back(kept, c);
    }
    return out;
}
// The one-site recoupling rows of left spin a: detail::task_recoupling(left d, right f, 1, op rank
// e, kl a, kr c, bl g, br i) over c - a in [-1, 1], d, f <= 4, e <= 2, g - a in [-4, 4], i - g in
// [-1, 1]. A table of spins, built once per a for every step.
const std::vector<std::uint64_t>& recoupling_rows(int a) {
    static std::mutex lock;
    static std::map<int, std::vector<std::uint64_t>> tables;
    const std::lock_guard<std::mutex> hold(lock);
    auto [found, fresh] = tables.try_emplace(a);
    if (fresh) {
        SiteOperator op;
        for (int dc = -1; dc <= 1; ++dc)
            for (int d = 0; d <= 4; ++d)
                for (int e = 0; e <= 2; ++e)
                    for (int f = 0; f <= 4; ++f)
                        for (int dg = -4; dg <= 4; ++dg)
                            for (int di = -1; di <= 1; ++di) {
                                const int c = a + dc, g = a + dg, i = g + di;
                                double x = 0.0;
                                if (c >= 0 && g >= 0 && i >= 0) {
                                    op.spin.two_rank = e;
                                    x = detail::task_recoupling({d, 0}, {f, 0}, 1.0, op, {a, 0, {}},
                                                                {c, 0, {}}, {g, 0, {}}, {i, 0, {}});
                                }
                                found->second.push_back(bits(x));
                            }
    }
    return found->second;
}
// The step planner's sections the skeleton, the source's classes and members and the local algebra
// fix: 2-14 (skeleton, finals, destination classes, phases A and C, weights) and 22-23 (the local
// algebra).
BatchedStepSymbolicWords symbolic_words(const RecordedStep& step,
                                        const BatchedStepSkeleton& skeleton,
                                        const BatchedLayout& source, const LocalAlgebra& algebra) {
    const auto nfinals = step.finals.size();
    const auto [place, kept_classes] = places(skeleton, nfinals);
    Writer w;
    w.out.clear();
    // skeleton groups and their (member or temporary row, final) pairs
    w.section(2U, 7U);
    std::uint64_t pairs = 0U;
    for (const auto& g : skeleton.groups) {
        w.row({g.temporary ? 1U : 0U, g.cls, static_cast<std::uint64_t>(g.kind),
               static_cast<std::uint64_t>(g.rank), g.occupation ? 1U : 0U, pairs,
               g.members.size()});
        pairs += g.members.size();
    }
    w.section(3U, 2U);
    for (const auto& g : skeleton.groups)
        for (const auto& [m, f] : g.members)
            w.row({m, f});
    w.section(4U, 4U); // shape-only kernels: (class, kind, rank, full destination class)
    for (const auto& [c, k, r] : skeleton.shape_only) {
        const OperatorClass output{
            r, source.classes()[c].quantum.particle_delta + algebra[k].particle_delta,
            source.classes()[c].quantum.point_group_flux + algebra[k].point_group_delta};
        std::uint64_t dc = none;
        for (std::size_t i = 0U; i < skeleton.classes.size(); ++i)
            if (skeleton.classes[i].first == output)
                dc = i;
        w.row({c, static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(r), dc});
    }
    // finals: full destination (class, member), destination (class, member) or none
    w.section(5U, 4U);
    for (const auto& p : place)
        w.row({p[0], p[1], p[2], p[3]});
    // destination classes (full, then the kept destination's): members, and the full class
    w.section(6U, 2U);
    for (const auto& c : skeleton.classes)
        w.row({c.second.size(), static_cast<std::uint64_t>(c.first.two_rank)});
    w.section(7U, 2U);
    for (const auto& [members, full_class] : kept_classes)
        w.row({members, full_class});
    // phase A per source class with temporaries: dense (first, sources, targets, W) or rows
    std::vector<std::uint64_t> weights, rows, terms;
    w.section(8U, 7U);
    for (std::size_t c = 0U; c < skeleton.temporary_terms.size(); ++c) {
        const auto& r = skeleton.temporary_terms[c];
        if (r.empty())
            continue;
        std::size_t first = source.classes()[c].members.size(), last = 0U, nonzeros = 0U;
        for (const auto& row : r)
            for (const auto& [m, weight] : row) {
                (void)weight;
                first = std::min(first, m);
                last = std::max(last, m);
                ++nonzeros;
            }
        const auto sources = last - first + 1U, targets = r.size();
        const bool dense = sources >= 2U && targets >= 2U &&
                           (step.ownership_crossover || 4U * nonzeros >= sources * targets);
        w.row({c, dense ? 1U : 0U, first, sources, targets,
               dense ? weights.size() : rows.size() / 2U, r.size()});
        if (dense) {
            std::vector<double> m(sources * targets, 0.0);
            for (std::size_t t = 0U; t < targets; ++t)
                for (const auto& [member, weight] : r[t])
                    m[member - first + sources * t] = weight;
            for (const auto x : m)
                weights.push_back(bits(x));
            continue;
        }
        for (const auto& row : r) {
            rows.insert(rows.end(), {terms.size() / 2U, row.size()});
            for (const auto& [member, weight] : row)
                terms.insert(terms.end(), {member, bits(weight)});
        }
    }
    // phase C per destination class: dense (first target, first source, sources, targets, W) or
    // rows (target, terms)
    std::vector<std::uint64_t> crows, cterms;
    std::vector<std::array<std::uint64_t, 8>> cdesc;
    for (std::size_t dc = 0U; dc < kept_classes.size(); ++dc) {
        std::map<std::size_t, std::map<std::size_t, double>> ws;
        std::size_t nonzeros = 0U;
        for (std::size_t f = 0U; f < nfinals; ++f) {
            if (skeleton.keep[f] == 0)
                continue;
            if (place[f][2] != dc)
                continue;
            for (const auto& [g, weight] : skeleton.final_terms[f]) {
                if (weight == 0.0)
                    continue;
                ws[place[f][3]][place[g][3]] += weight;
                ++nonzeros;
            }
        }
        if (ws.empty())
            continue;
        std::size_t fs = ~0ULL, ls = 0U;
        for (const auto& [t, row] : ws)
            for (const auto& [m, x] : row) {
                (void)x;
                fs = std::min(fs, m);
                ls = std::max(ls, m);
            }
        const auto ft = ws.begin()->first, lt = ws.rbegin()->first;
        const auto sources = ls - fs + 1U, targets = lt - ft + 1U;
        const bool disjoint = ls < ft || lt < fs;
        if (disjoint && sources >= 2U && 4U * nonzeros >= sources * targets) {
            cdesc.push_back({dc, 1U, ft, fs, sources, targets, weights.size(), 0U});
            std::vector<double> m(sources * targets, 0.0);
            for (const auto& [t, row] : ws)
                for (const auto& [s, x] : row)
                    m[(s - fs) + (t - ft) * sources] = x;
            for (const auto x : m)
                weights.push_back(bits(x));
            continue;
        }
        cdesc.push_back({dc, 0U, crows.size() / 3U, ws.size(), 0U, 0U, 0U, 0U});
        for (const auto& [t, row] : ws) {
            crows.insert(crows.end(), {t, cterms.size() / 2U, row.size()});
            for (const auto& [s, x] : row)
                cterms.insert(cterms.end(), {s, bits(x)});
        }
    }
    w.section(9U, 2U);
    for (std::size_t i = 0U; i < rows.size(); i += 2U)
        w.row({rows[i], rows[i + 1U]});
    w.section(10U, 2U);
    for (std::size_t i = 0U; i < terms.size(); i += 2U)
        w.row({terms[i], terms[i + 1U]});
    w.section(11U, 8U);
    for (const auto& d : cdesc)
        w.row({d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]});
    w.section(12U, 3U);
    for (std::size_t i = 0U; i < crows.size(); i += 3U)
        w.row({crows[i], crows[i + 1U], crows[i + 2U]});
    w.section(13U, 2U);
    for (std::size_t i = 0U; i < cterms.size(); i += 2U)
        w.row({cterms[i], cterms[i + 1U]});
    w.section(14U, 1U);
    for (const auto x : weights)
        w.row({x});
    // GpuHome dispatch needs identities, not the slab's old contiguous-column placement.
    const auto identity = [&](const OperatorIdentity& key) {
        w.row({static_cast<std::uint64_t>(key.family), key.first, key.second,
               static_cast<std::uint64_t>(key.two_rank),
               static_cast<std::uint64_t>(key.external_particle_delta)});
    };
    w.section(30U, 5U);
    for (const auto& cls : source.classes())
        for (const auto& key : cls.members)
            identity(key);
    w.section(31U, 5U);
    for (const auto& final : step.finals)
        identity(final.first.identity);
    w.section(35U, 3U); // full destination quantum classes, including classes with no blocks
    for (const auto& cls : skeleton.classes)
        w.row({static_cast<std::uint64_t>(cls.first.two_rank),
               static_cast<std::uint64_t>(cls.first.particle_delta),
               cls.first.point_group_flux.irrep});
    w.section(32U, 6U); // renormalised bare identity and graph node
    for (const auto& [member, node] : step.pair_conversion.bare) {
        const auto& key = member.identity;
        w.row({static_cast<std::uint64_t>(key.family), key.first, key.second,
               static_cast<std::uint64_t>(key.two_rank),
               static_cast<std::uint64_t>(key.external_particle_delta), node});
    }
    w.section(33U, 3U); // original final, bare ordinal, coefficient bits (original row order)
    std::map<OperatorIdentity, std::uint64_t> final_of;
    for (std::size_t i = 0; i < step.finals.size(); ++i)
        final_of.emplace(step.finals[i].first.identity, i);
    for (const auto& row : step.pair_conversion.rows)
        if (const auto target = final_of.find(row.target);
            target != final_of.end() && skeleton.keep[target->second] != 0)
            for (const auto& [bare, coefficient] : row.terms)
                w.row({target->second, bare, bits(coefficient)});
    BatchedStepSymbolicWords out;
    out.skeleton = std::move(w.out);
    w.out.clear();
    // the local algebra: per kind (two rank, first block, blocks); blocks (source, target, value)
    w.section(22U, 3U);
    std::uint64_t lb = 0U;
    for (std::size_t k = 0U; k < algebra.operators().size(); ++k) {
        const auto& op = algebra[static_cast<LocalOperatorKind>(k)];
        w.row({static_cast<std::uint64_t>(op.spin.two_rank), lb, op.blocks.blocks().size()});
        lb += op.blocks.blocks().size();
    }
    w.section(23U, 3U);
    for (std::size_t k = 0U; k < algebra.operators().size(); ++k)
        for (const auto& b : algebra[static_cast<LocalOperatorKind>(k)].blocks.blocks()) {
            if (b.values.rows() != 1U || b.values.cols() != 1U)
                throw std::logic_error("step dump: local blocks are 1 x 1: operator kind " +
                                       vm::base::text(k) + " has a " +
                                       vm::base::text(b.values.rows()) + "x" +
                                       vm::base::text(b.values.cols()) + " block");
            w.row({batched_charge_word(b.source), batched_charge_word(b.target),
                   bits(b.values(0U, 0U))});
        }
    out.algebra = std::move(w.out);
    return out;
}
// The step planner's input words (src/dmrg/plan/step_plan.hpp): the skeleton, the source layout,
// the kept site, the local algebra and the one-site recouplings.
Words planner_words(const RecordedStep& step, const BatchedStepSkeleton& skeleton,
                    const BatchedStepSymbolicWords& symbolic, const BatchedLayout& source,
                    const MpsTensor& site, const LocalAlgebra& algebra, bool right,
                    std::size_t site_index, std::size_t scratch_cap, const MpsTensor* bra) {
    Writer w;
    const auto nfinals = step.finals.size();
    const bool trimmed =
        std::find(skeleton.keep.begin(), skeleton.keep.end(), 0) != skeleton.keep.end();
    int largest = 0;
    const auto include_spins = [&](const ReducedIndex* index) {
        for (const auto& s : index->sectors())
            largest = std::max(largest, s.charge.spin_twice);
    };
    include_spins(&site.left_index());
    include_spins(&site.right_index());
    if (bra != nullptr) {
        include_spins(&bra->left_index());
        include_spins(&bra->right_index());
    }
    const int spins = largest + 4;
    w.section(1U, 8U);
    w.row({right ? 1U : 0U, site_index, scratch_cap, nfinals, algebra.operators().size(),
           static_cast<std::uint64_t>(spins), trimmed ? 1U : 0U,
           step.ownership_crossover ? 1U : 0U});
    w.out.insert(w.out.end(), symbolic.skeleton.begin(), symbolic.skeleton.end());
    // the source layout: classes (two rank, members, first block, blocks), blocks, slabs
    w.section(15U, 4U);
    std::uint64_t b0 = 0U;
    for (const auto& c : source.classes()) {
        w.row({static_cast<std::uint64_t>(c.quantum.two_rank), c.members.size(), b0,
               c.blocks.size()});
        b0 += c.blocks.size();
    }
    w.section(16U, 2U);
    for (const auto& c : source.classes())
        for (const auto& b : c.blocks)
            w.row({b.slab, b.run});
    w.section(17U, 6U);
    for (const auto& s : source.slabs())
        w.row({batched_charge_word(s.source), batched_charge_word(s.target), s.rows, s.cols,
               s.members, s.offset});
    const auto site_sections = [&](const MpsTensor& tensor, std::uint64_t tag) {
        w.section(tag, 4U);
        for (const auto& b : tensor.data().blocks())
            w.row({batched_charge_word(b.source), batched_charge_word(b.target), b.values.rows(),
                   b.values.cols()});
        w.section(tag + 1U, 5U);
        for (const auto& e : tensor.left_product_basis().entries())
            w.row({batched_charge_word(e.left), batched_charge_word(e.right),
                   batched_charge_word(e.result), e.offset, e.extent});
        for (std::uint64_t side = 0U; side < 2U; ++side) {
            w.section(tag + 2U + side, 2U);
            for (const auto& s :
                 (side == 0U ? tensor.left_index() : tensor.right_index()).sectors())
                w.row({batched_charge_word(s.charge), s.reduced_dimension});
        }
    };
    site_sections(site, 18U);
    if (bra != nullptr)
        site_sections(*bra, 25U);
    w.out.insert(w.out.end(), symbolic.algebra.begin(), symbolic.algebra.end());
    // one-site recoupling rows (recoupling_rows), dense over a <= spins
    w.section(24U, 1U);
    for (int a = 0; a <= spins; ++a)
        for (const auto x : recoupling_rows(a))
            w.row({x});
    const bool needs_complements =
        std::any_of(step.finals.begin(), step.finals.end(), [](const auto& final) {
            return final.first.identity.family == OperatorFamily::pair_complement;
        });
    if (step.ownership_crossover && needs_complements) {
        const auto bare = crossover_bare_step(step);
        const auto groups = [&] {
            if (bra == nullptr)
                return compile_batched_step_skeleton(
                    bare, source, right,
                    [](const OperatorIdentity& identity) { return adjoint_key(identity).stored; });
            return compile_batched_step_skeleton(bare, source, right);
        }();
        const auto recorded = symbolic_words(bare, groups, source, algebra);
        const auto words = planner_words(bare, groups, recorded, source, site, algebra, right,
                                         site_index, scratch_cap, bra);
        w.section(34U, 1U); // AB program shared by sweep and transition consumers
        for (const auto word : words)
            w.row({word});
    }
    return w.out;
}
} // namespace step_words

BatchedStepSymbolicWords batched_step_symbolic_words(const RecordedStep& step,
                                                     const BatchedStepSkeleton& skeleton,
                                                     const BatchedLayout& source,
                                                     const LocalAlgebra& algebra) {
    return step_words::symbolic_words(step, skeleton, source, algebra);
}

std::vector<std::uint64_t>
batched_step_planner_words(const RecordedStep& step, const BatchedStepSkeleton& skeleton,
                           const BatchedStepSymbolicWords& symbolic, const BatchedLayout& source,
                           const MpsTensor& site, const LocalAlgebra& algebra, bool right,
                           std::size_t site_index, std::size_t scratch_cap, const MpsTensor* bra) {
    if (bra != nullptr && (!detail::same_index(site.physical_index(), bra->physical_index()) ||
                           !detail::same_index(right ? site.right_index() : site.left_index(),
                                               right ? bra->right_index() : bra->left_index())))
        throw std::invalid_argument(
            "step ket and bra have different physical or outer indices: ket site " +
            vm::base::text(site_index) + " has " + vm::base::text(site.physical_index().size()) +
            " physical sectors, bra has " + vm::base::text(bra->physical_index().size()) + ", " +
            (right ? "right" : "left") + " outer bond sectors " +
            vm::base::text((right ? site.right_index() : site.left_index()).size()) + " vs " +
            vm::base::text((right ? bra->right_index() : bra->left_index()).size()));
    return step_words::planner_words(step, skeleton, symbolic, source, site, algebra, right,
                                     site_index, scratch_cap, bra);
}

BatchedSweep::SymbolicStep BatchedSweep::symbolic_step() {
    if (right_ ? cut_ == 0U : cut_ >= orbital_irreps_.size())
        throw std::out_of_range("batched sweep has no site to absorb: cut " + vm::base::text(cut_) +
                                ", " + (right_ ? "right" : "left") + " sweep, " +
                                vm::base::text(orbital_irreps_.size()) + " sites");
    SymbolicStep out;
    out.cut = cut_;
    out.right = right_;
    out.step = &records_->record(*plan_, right_, cut_, layout_.members());
    // Canonical output: members derived from an adjoint partner are rebuilt, not computed.
    out.skeleton = compile_batched_step_skeleton(
        *out.step, layout_, right_,
        [&](const OperatorIdentity& identity) { return plan_->stored_identity(identity); });
    out.words = batched_step_symbolic_words(*out.step, out.skeleton, layout_, algebra());
    return out;
}

BatchedSweep::PlannerStep BatchedSweep::planner_step(const MpsTensor& absorbed,
                                                     SymbolicStep symbolic) {
    if (symbolic.cut != cut_ || symbolic.right != right_)
        throw std::logic_error("batched sweep step planned for another cut: step cut " +
                               vm::base::text(symbolic.cut) + " (" +
                               (symbolic.right ? "right" : "left") + "), sweep cut " +
                               vm::base::text(cut_) + " (" + (right_ ? "right" : "left") + ")");
    PlannerStep out;
    out.step = symbolic.step;
    out.skeleton = std::move(symbolic.skeleton);
    out.words = batched_step_planner_words(*out.step, out.skeleton, symbolic.words, layout_,
                                           absorbed, algebra(), right_, right_ ? cut_ - 1U : cut_,
                                           default_step_scratch_cap);
    return out;
}

LocalAlgebra BatchedSweep::algebra() const {
    return LocalAlgebra(orbital_irreps_[right_ ? cut_ - 1U : cut_]);
}

void BatchedSweep::advance(BatchedLayout full) {
    layout_ = std::move(full);
    cut_ = right_ ? cut_ - 1U : cut_ + 1U;
}

std::vector<double> batched_site_values(const MpsTensor& site) {
    std::vector<double> out;
    for (const auto& block : site.data().blocks()) {
        const auto& values = block.values;
        for (std::size_t column = 0U; column < values.cols(); ++column)
            out.insert(out.end(), values.data() + column * values.ld(),
                       values.data() + column * values.ld() + values.rows());
    }
    return out;
}

BatchedLayout batched_step_members(const RecordedStep& step, const BatchedStepSkeleton& skeleton) {
    std::vector<BatchedLayout::ClassShape> shapes;
    for (const auto& [quantum, finals] : skeleton.classes) {
        BatchedLayout::ClassShape shape;
        shape.quantum = quantum;
        for (const auto f : finals)
            shape.members.push_back(step.finals[f].first.identity);
        shapes.push_back(std::move(shape));
    }
    return BatchedLayout(std::move(shapes));
}

BatchedLayout batched_step_destination(const RecordedStep& step,
                                       const BatchedStepSkeleton& skeleton,
                                       std::span<const std::uint64_t> classes,
                                       std::span<const std::uint64_t> blocks,
                                       std::span<const std::uint64_t> slabs) {
    if (classes.size() != 3U * skeleton.classes.size())
        throw std::logic_error("planned step destination classes differ from its skeleton: " +
                               vm::base::text(classes.size()) + " classes, expected " +
                               vm::base::text(3U * skeleton.classes.size()));
    std::vector<BatchedLayout::ClassShape> shapes;
    for (std::size_t c = 0U; c < skeleton.classes.size(); ++c) {
        BatchedLayout::ClassShape shape;
        shape.quantum = skeleton.classes[c].first;
        for (const auto f : skeleton.classes[c].second)
            shape.members.push_back(step.finals[f].first.identity);
        for (std::uint64_t b = classes[3U * c + 1U];
             b < classes[3U * c + 1U] + classes[3U * c + 2U]; ++b) {
            const auto* slab = slabs.data() + 6U * blocks[2U * b];
            shape.blocks.push_back({batched_charge_from_word(slab[0]),
                                    batched_charge_from_word(slab[1]), slab[2], slab[3]});
        }
        shapes.push_back(std::move(shape));
    }
    return BatchedLayout(std::move(shapes));
}

std::vector<OperatorIdentity> batched_step_kept(const RecordedStep& step,
                                                const BatchedStepSkeleton& skeleton) {
    std::vector<OperatorIdentity> kept;
    if (std::find(skeleton.keep.begin(), skeleton.keep.end(), 0) == skeleton.keep.end())
        return kept;
    for (std::size_t f = 0U; f < step.finals.size(); ++f)
        if (skeleton.keep[f] != 0)
            kept.push_back(step.finals[f].first.identity);
    std::sort(kept.begin(), kept.end());
    return kept;
}

BatchedAdjointExpansion compile_batched_adjoint_expansion(const BatchedLayout& produced,
                                                          const BatchedLayout& read,
                                                          const BoundaryCoefficientPlan& plan,
                                                          bool right, bool keep_produced,
                                                          vm::execution::TaskExecutor* executor) {
    BatchedAdjointExpansion result;
    result.full_elements = read.elements();
    // A member's source: itself when kept as produced, else its canonical partner.
    const auto source_of = [&](const OperatorIdentity& member) {
        return keep_produced && produced.find(member) ? member : plan.stored_identity(member);
    };
    std::vector<OperatorIdentity> canonical;
    for (const auto& cls : read.classes())
        for (const auto& member : cls.members)
            canonical.push_back(source_of(member));
    std::sort(canonical.begin(), canonical.end());
    canonical.erase(std::unique(canonical.begin(), canonical.end()), canonical.end());
    for (const auto& member : canonical)
        if (!produced.find(member))
            throw std::logic_error(
                "canonical boundary partner is absent from produced state: member " +
                identity_text(member));
    result.stored = keep_produced ? produced : trim_batched_layout(produced, canonical);
    const auto adjacent = [](const auto& last, const auto& block) {
        return last.transposed == block.transposed && last.scale == block.scale &&
               last.rows == block.rows && last.cols == block.cols &&
               last.source_ld == block.source_ld && last.destination_ld == block.destination_ld &&
               last.destination + last.rows * last.batch == block.destination &&
               last.source + (last.transposed ? last.cols : last.rows) * last.batch == block.source;
    };
    struct Member {
        std::size_t cls, member, group;
        bool transpose;
        double scale;
    };
    struct Group {
        std::size_t cls;
        bool transpose;
    };
    // Per read class its members' sources and their (stored class, transposed) groups.
    std::vector<std::vector<Member>> members(read.classes().size());
    std::vector<std::vector<Group>> groups(read.classes().size());
    std::vector<std::pair<std::size_t, std::size_t>> items; // (class, block)
    for (std::size_t c = 0U; c < read.classes().size(); ++c) {
        const auto& cls = read.classes()[c];
        for (const auto& identity : cls.members) {
            const auto key = source_of(identity);
            const auto from = *result.stored.find(key);
            const bool transpose = key != identity;
            auto& g = groups[c];
            const auto found = std::find_if(g.begin(), g.end(), [&](const auto& group) {
                return group.cls == from.first && group.transpose == transpose;
            });
            const auto group = static_cast<std::size_t>(found - g.begin());
            if (found == g.end())
                g.push_back({from.first, transpose});
            members[c].push_back({from.first, from.second, group, transpose,
                                  transpose ? adjoint_key(identity).scale : 1.0});
        }
        for (std::size_t b = 0U; b < cls.blocks.size(); ++b)
            items.emplace_back(c, b);
    }
    // Each (class, block)'s copies, adjacent ones merged; over the executor's lanes.
    std::vector<std::vector<BatchedAdjointExpansion::Block>> copies(items.size());
    std::vector<std::size_t> derived(items.size(), 0U);
    const auto compile = [&](std::size_t item) {
        const auto [c, b] = items[item];
        const auto& cls = read.classes()[c];
        auto& out = copies[item];
        const auto& slab = read.slab(c, b);
        std::vector<std::size_t> source_blocks;
        std::vector<double> factors;
        for (const auto& group : groups[c]) {
            const auto fb =
                result.stored.find_block(group.cls, group.transpose ? slab.target : slab.source,
                                         group.transpose ? slab.source : slab.target);
            source_blocks.push_back(fb);
            double factor = 1.0;
            if (fb != BatchedLayout::npos) {
                const auto& source = result.stored.slab(group.cls, fb);
                if (source.rows != (group.transpose ? slab.cols : slab.rows) ||
                    source.cols != (group.transpose ? slab.rows : slab.cols))
                    throw std::logic_error(
                        "adjoint boundary block shape differs: stored block is " +
                        vm::base::text(source.rows) + "x" + vm::base::text(source.cols) +
                        ", expected " + vm::base::text(group.transpose ? slab.cols : slab.rows) +
                        "x" + vm::base::text(group.transpose ? slab.rows : slab.cols) + ", class " +
                        vm::base::text(c));
                if (group.transpose)
                    factor =
                        adjoint_factor(cls.quantum.two_rank, source.source, source.target, right);
            }
            factors.push_back(factor);
        }
        for (std::size_t m = 0U; m < members[c].size(); ++m) {
            const auto& member = members[c][m];
            const auto fb = source_blocks[member.group];
            if (fb == BatchedLayout::npos)
                continue;
            const auto& source = result.stored.slab(member.cls, fb);
            const BatchedAdjointExpansion::Block block{
                result.stored.offset(member.cls, fb, member.member),
                read.offset(c, b, m),
                source.leading_dimension(),
                slab.leading_dimension(),
                slab.rows,
                slab.cols,
                member.transpose,
                member.scale * factors[member.group]};
            if (!out.empty() && adjacent(out.back(), block))
                out.back().batch += block.batch;
            else
                out.push_back(block);
            if (member.transpose)
                derived[item] += slab.rows * slab.cols;
        }
    };
    if (executor == nullptr || executor->nlanes() < 2U || items.size() < 2U) {
        for (std::size_t item = 0U; item < items.size(); ++item)
            compile(item);
    } else {
        // Lanes claim blocks of items: one shared counter per item contends.
        const auto grain = std::max<std::size_t>(1U, items.size() / (8U * executor->nlanes()));
        std::atomic<std::size_t> next{0U};
        executor->execute([&](std::size_t) {
            for (auto begin = next.fetch_add(grain); begin < items.size();
                 begin = next.fetch_add(grain))
                for (auto item = begin; item < std::min(items.size(), begin + grain); ++item)
                    compile(item);
        });
    }
    for (std::size_t item = 0U; item < items.size(); ++item) {
        result.blocks.insert(result.blocks.end(), copies[item].begin(), copies[item].end());
        result.derived_elements += derived[item];
    }
    std::sort(result.blocks.begin(), result.blocks.end(),
              [](const auto& a, const auto& b) { return a.destination < b.destination; });
    std::size_t kept = 0U;
    for (const auto& block : result.blocks) {
        if (kept != 0U && adjacent(result.blocks[kept - 1U], block)) {
            result.blocks[kept - 1U].batch += block.batch;
            continue;
        }
        result.blocks[kept++] = block;
    }
    result.blocks.resize(kept);
    return result;
}

BatchedAdjointExpansion whole_state_expansion(const BatchedLayout& layout) {
    BatchedAdjointExpansion out;
    out.stored = layout;
    out.full_elements = layout.elements();
    for (const auto& slab : layout.slabs())
        out.blocks.push_back({.source = slab.offset,
                              .destination = slab.offset,
                              .source_ld = slab.rows,
                              .destination_ld = slab.rows,
                              .rows = slab.rows,
                              .cols = slab.members * slab.cols});
    return out;
}

std::vector<double> expand_batched_adjoint(const BatchedAdjointExpansion& expansion,
                                           std::span<const double> stored) {
    if (stored.size() != expansion.stored.elements())
        throw std::invalid_argument(
            "canonical boundary payload has the wrong size: " + vm::base::text(stored.size()) +
            " values, expected " + vm::base::text(expansion.stored.elements()));
    return expand_blocks(expansion.blocks, expansion.full_elements, stored);
}

std::vector<double> expand_blocks(std::span<const BatchedAdjointExpansion::Block> blocks,
                                  std::size_t elements, std::span<const double> from) {
    std::vector<double> full(elements, 0.0);
    for (const auto& block : blocks)
        for (std::size_t member = 0U; member < block.batch; ++member)
            for (std::size_t c = 0U; c < block.cols; ++c)
                for (std::size_t r = 0U; r < block.rows; ++r)
                    full[block.destination + member * block.rows + r + c * block.destination_ld] =
                        block.scale *
                        from[block.source + member * (block.transposed ? block.cols : block.rows) +
                             (block.transposed ? c + r * block.source_ld
                                               : r + c * block.source_ld)];
    return full;
}

} // namespace vibemaquis

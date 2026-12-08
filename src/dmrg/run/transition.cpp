#include "dmrg/run/transition.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "dmrg/tensor/index_identity.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vibemaquis::dmrg_detail {

OperatorIdentity string_identity(std::uint32_t id, bool fock) {
    return {OperatorFamily::rdm_string, id, fock ? 1U : 0U, 0, 0};
}

StepBuilder::StepBuilder(const BatchedLayout& source) {
    const auto members = source.members();
    for (std::size_t i = 0; i < members.size(); ++i)
        source_.emplace(members[i].identity, std::pair{i, members[i].quantum});
}
std::optional<std::uint32_t> StepBuilder::state(const OperatorIdentity& id) {
    const auto where = source_.find(id);
    if (where == source_.end())
        return std::nullopt;
    if (const auto node = state_nodes_.find(id); node != state_nodes_.end())
        return node->second;
    SymbolicNode n;
    n.kind = SymbolicNode::Kind::state;
    n.quantum = where->second.second;
    n.state = static_cast<std::uint32_t>(where->second.first);
    return state_nodes_[id] = push(std::move(n));
}
std::uint32_t StepBuilder::apply(std::uint32_t source, LocalOperatorKind kind,
                                 const OperatorClass& quantum, bool occupation) {
    SymbolicNode n;
    n.kind = SymbolicNode::Kind::apply;
    n.quantum = quantum;
    n.source = source;
    n.local_kind = kind;
    n.occupation = occupation;
    return push(std::move(n));
}
std::uint32_t StepBuilder::combine(std::vector<std::pair<std::uint32_t, double>> terms,
                                   const OperatorClass& quantum) {
    SymbolicNode n;
    n.kind = SymbolicNode::Kind::combination;
    n.quantum = quantum;
    n.terms = std::move(terms);
    return push(std::move(n));
}
void StepBuilder::final(const OperatorIdentity& id, const OperatorClass& quantum,
                        std::uint32_t node) {
    step_.finals.push_back({{id, quantum}, node});
}
std::uint32_t StepBuilder::push(SymbolicNode n) {
    step_.nodes.push_back(std::move(n));
    return static_cast<std::uint32_t>(step_.nodes.size() - 1U);
}

BatchedState string_vacuum(const ReducedIndex& bond, std::size_t cut, bool right) {
    BatchedLayout::ClassShape shape;
    shape.quantum = {0, 0, PG{}};
    shape.members.push_back(string_identity(root_string));
    for (const auto& sector : bond.sectors())
        shape.blocks.push_back(
            {sector.charge, sector.charge, sector.reduced_dimension, sector.reduced_dimension});
    BatchedState state;
    state.cut = cut;
    state.right = right;
    state.layout = BatchedLayout({shape});
    state.values.assign(state.layout.elements(), 0.0);
    for (std::size_t b = 0; b < state.layout.classes()[0].blocks.size(); ++b) {
        const auto& slab = state.layout.slab(0U, b);
        const auto base = state.layout.offset(0U, b, 0U);
        for (std::size_t i = 0; i < slab.rows; ++i)
            state.values[base + i + slab.leading_dimension() * i] = 1.0;
    }
    return state;
}

ReducedIndex union_index(const ReducedIndex& a, const ReducedIndex& b) {
    std::map<ReducedCharge, std::size_t> dimensions;
    for (const auto* index : {&a, &b})
        for (const auto& sector : index->sectors()) {
            auto& d = dimensions[sector.charge];
            d = std::max(d, sector.reduced_dimension);
        }
    ReducedIndex out;
    for (const auto& [charge, dimension] : dimensions)
        out.insert(charge, dimension);
    return out;
}

MpsTensor pad(const MpsTensor& site, const ReducedIndex& left, const ReducedIndex& right) {
    auto out = MpsTensor::from_exact_bonds(site.physical_index(), left, right);
    for (const auto& block : site.data().blocks()) {
        auto* to = out.data().find_block(block.source, block.target);
        if (to == nullptr)
            throw std::logic_error("transition padding lost a block: the padded tensor has " +
                                   vm::base::text(out.data().blocks().size()) + " blocks for " +
                                   vm::base::text(site.data().blocks().size()) + " in the source");
        for (const auto& entry : site.left_product_basis().entries()) {
            if (entry.result != block.source)
                continue;
            const auto* into = out.left_product_basis().find(entry.left, entry.right, entry.result);
            const auto* from_sector = site.left_index().find(entry.right);
            const auto* to_sector = left.find(entry.right);
            if (into == nullptr || from_sector == nullptr || to_sector == nullptr)
                throw std::logic_error("transition padding lost a product slice: left index has " +
                                       vm::base::text(left.sectors().size()) +
                                       " sectors, source left index " +
                                       vm::base::text(site.left_index().sectors().size()));
            const auto depth = from_sector->reduced_dimension;
            const auto depth_to = to_sector->reduced_dimension;
            const auto physical = entry.extent / depth;
            for (std::size_t column = 0; column < block.values.cols(); ++column)
                for (std::size_t p = 0; p < physical; ++p)
                    for (std::size_t r = 0; r < depth; ++r)
                        (*to)(into->offset + p * depth_to + r, column) =
                            block.values(entry.offset + p * depth + r, column);
        }
    }
    return out;
}

std::pair<std::vector<MpsTensor>, std::vector<MpsTensor>>
common_shapes(std::span<const MpsTensor> bra, std::span<const MpsTensor> ket) {
    if (bra.size() != ket.size())
        throw std::invalid_argument("transition wavefunctions differ in length: bra " +
                                    vm::base::text(bra.size()) + " sites, ket " +
                                    vm::base::text(ket.size()) + " sites");
    std::vector<ReducedIndex> bonds;
    bonds.reserve(ket.size() + 1U);
    bonds.push_back(union_index(bra.front().left_index(), ket.front().left_index()));
    for (std::size_t i = 0; i < ket.size(); ++i)
        bonds.push_back(union_index(bra[i].right_index(), ket[i].right_index()));
    std::pair<std::vector<MpsTensor>, std::vector<MpsTensor>> out;
    for (std::size_t i = 0; i < ket.size(); ++i) {
        out.first.push_back(pad(bra[i], bonds[i], bonds[i + 1U]));
        out.second.push_back(pad(ket[i], bonds[i], bonds[i + 1U]));
    }
    return out;
}

PlannedState load_state(PlannedBackend& backend, BatchedState state, std::size_t orbitals) {
    auto layout = state.layout;
    return {backend.load(std::move(state), orbitals), std::move(layout)};
}

PlannedState step_state(PlannedBackend& backend, const RecordedStep& step, PlannedState source,
                        const MpsTensor& ket, const MpsTensor* bra, const LocalAlgebra& algebra,
                        std::size_t site, bool right) {
    OperationRegion planning(OperationDetail::checkpoint_norm_planning);
    const auto skeleton = compile_batched_step_skeleton(step, source.layout, right);
    const auto words = batched_step_planner_words(
        step, skeleton, batched_step_symbolic_words(step, skeleton, source.layout, algebra),
        source.layout, ket, algebra, right, site, default_step_scratch_cap);
    const auto bra_values = bra != nullptr ? batched_site_values(*bra) : std::vector<double>{};
    auto stepped = [&] {
        OperationRegion execution(OperationDetail::checkpoint_norm_execution);
        return backend.step(words, batched_site_values(ket), std::move(source.values), bra_values);
    }();
    return {std::move(stepped.values), batched_step_destination(step, skeleton, stepped.classes,
                                                                stepped.blocks, stepped.slabs)};
}

RecordedStep carry_root(const BatchedLayout& source) {
    StepBuilder builder(source);
    const auto root = builder.state(string_identity(root_string));
    if (!root)
        throw std::logic_error("transition state lacks the root string");
    const OperatorClass scalar{0, 0, PG{}};
    builder.final(string_identity(root_string), scalar,
                  builder.apply(*root, LocalOperatorKind::identity, scalar, false));
    return builder.take();
}

namespace {

void validate_overlap_layout(std::span<const MpsTensor> bra, std::span<const MpsTensor> ket,
                             std::span<const LocalAlgebra> algebra) {
    if (bra.size() != ket.size() || bra.size() != algebra.size() || bra.empty())
        throw std::invalid_argument(
            "MPS overlap dimensions mismatch: bra " + vm::base::text(bra.size()) + " sites, ket " +
            vm::base::text(ket.size()) + ", algebra " + vm::base::text(algebra.size()));
    for (std::size_t site = 0U; site < bra.size(); ++site) {
        if (!detail::same_index(bra[site].physical_index(), ket[site].physical_index()) ||
            !detail::same_index(bra[site].physical_index(), algebra[site].physical_index()))
            throw std::invalid_argument("MPS overlap physical layouts mismatch: site " +
                                        vm::base::text(site));
        if (site + 1U < bra.size() &&
            (!detail::same_index(bra[site].right_index(), bra[site + 1U].left_index()) ||
             !detail::same_index(ket[site].right_index(), ket[site + 1U].left_index())))
            throw std::invalid_argument("MPS overlap contains a broken MPS bond: between sites " +
                                        vm::base::text(site) + " and " + vm::base::text(site + 1U));
    }
    const auto scalar = [](const ReducedIndex& index) {
        const auto sectors = index.sectors();
        return sectors.size() == 1U && sectors.front().reduced_dimension == 1U;
    };
    if (!scalar(bra.front().left_index()) || !scalar(ket.front().left_index()) ||
        !scalar(bra.back().right_index()) || !scalar(ket.back().right_index()) ||
        bra.front().left_index().sectors().front().charge !=
            ket.front().left_index().sectors().front().charge ||
        bra.back().right_index().sectors().front().charge !=
            ket.back().right_index().sectors().front().charge)
        throw std::invalid_argument("MPS overlap terminal sectors mismatch: bra and ket over " +
                                    vm::base::text(bra.size()) + " sites");
}

} // namespace

double overlap(PlannedBackend& backend, std::span<const MpsTensor> bra,
               std::span<const MpsTensor> ket, std::span<const LocalAlgebra> algebra) {
    validate_overlap_layout(bra, ket, algebra);
    const bool norm = bra.data() == ket.data();
    std::pair<std::vector<MpsTensor>, std::vector<MpsTensor>> padded;
    if (!norm)
        padded = common_shapes(bra, ket);
    const std::span<const MpsTensor> b = norm ? bra : std::span<const MpsTensor>(padded.first);
    const std::span<const MpsTensor> k = norm ? ket : std::span<const MpsTensor>(padded.second);
    auto state = load_state(backend, string_vacuum(k.front().left_index(), 0U, false), k.size());
    for (std::size_t site = 0U; site < k.size(); ++site) {
        const auto step = carry_root(state.layout);
        state = step_state(backend, step, std::move(state), k[site], norm ? nullptr : &b[site],
                           algebra[site], site, false);
    }
    // Closed by the identity on the last bond (one sector of dimension one).
    const auto closing =
        load_state(backend, string_vacuum(k.back().right_index(), k.size(), false), k.size());
    const auto at = state.layout.find(string_identity(root_string));
    if (!at)
        throw std::logic_error("MPS overlap lost its root string: closing the " +
                               vm::base::text(k.size()) + "-site overlap");
    const std::array<MemberPair, 1U> pair{
        {{static_cast<std::uint32_t>(at->first), static_cast<std::uint32_t>(at->second), 0U, 0U}}};
    return backend
        .inner_products(*state.values, state.layout, *closing.values, closing.layout, pair)
        .front();
}

double absolute_normalized_overlap(double cross, double bra_norm_squared, double ket_norm_squared) {
    if (!std::isfinite(cross) || !std::isfinite(bra_norm_squared) ||
        !std::isfinite(ket_norm_squared) || !(bra_norm_squared > 0.0) || !(ket_norm_squared > 0.0))
        throw std::invalid_argument("normalized overlap inputs are invalid: cross " +
                                    vm::base::text(cross) + ", bra squared norm " +
                                    vm::base::text(bra_norm_squared) + ", ket squared norm " +
                                    vm::base::text(ket_norm_squared));
    const double result =
        std::abs(cross) / std::sqrt(bra_norm_squared) / std::sqrt(ket_norm_squared);
    if (!std::isfinite(result))
        throw std::runtime_error("normalized overlap is nonfinite: cross " + vm::base::text(cross) +
                                 ", bra squared norm " + vm::base::text(bra_norm_squared) +
                                 ", ket squared norm " + vm::base::text(ket_norm_squared));
    return result;
}

} // namespace vibemaquis::dmrg_detail

#include "dmrg/tensor/ci_deas.hpp"
#include "base/text.hpp"
#include "dmrg/tensor/two_site.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace vibemaquis::dmrg_detail {
namespace {

// All physical irreps have unit reduced multiplicity. SU(2) branches are complete, including
// frozen single occupations: freezing an occupation never freezes an intermediate spin.
std::vector<ReducedCharge> successors(const ReducedIndex& physical, ReducedCharge charge) {
    std::vector<ReducedCharge> out;
    for (const auto& p : physical.sectors()) {
        if (p.reduced_dimension != 1U)
            throw std::invalid_argument(
                "CI-DEAS needs spatial-orbital physical indices: sector reduced dimension " +
                vm::base::text(p.reduced_dimension) + " (expected 1)");
        for (int spin = std::abs(charge.spin_twice - p.charge.spin_twice);
             spin <= charge.spin_twice + p.charge.spin_twice; spin += 2)
            out.push_back(*fuse_charge(charge, p.charge, spin));
    }
    return out;
}

ReducedIndex with_dimension(const ReducedIndex& index, ReducedCharge q, std::size_t dimension) {
    ReducedIndex out;
    for (const auto& sector : index.sectors())
        if (sector.charge != q)
            out.insert(sector.charge, sector.reduced_dimension);
    out.insert(q, dimension);
    return out;
}

bool can_finish(ReducedCharge q, ReducedCharge target, std::size_t remaining) {
    const int electrons = target.particle_number - q.particle_number;
    return electrons >= 0 && electrons <= 2 * static_cast<int>(remaining) &&
           std::abs(target.spin_twice - q.spin_twice) <= static_cast<int>(remaining);
}

class Paths {
public:
    Paths(std::span<const ReducedIndex> physical, std::span<const int> reference,
          std::span<const unsigned char> active, ReducedCharge target, int level,
          std::size_t saturation)
        : physical_(physical), reference_(reference), active_(active), target_(target),
          level_(level), saturation_(saturation),
          unrestricted_(level >= 2 * static_cast<int>(physical.size()) &&
                        std::all_of(active.begin(), active.end(), [](auto a) { return a != 0; })) {}

    std::size_t count(std::size_t site, ReducedCharge q, int holes = 0, int particles = 0) {
        if (!can_finish(q, target_, physical_.size() - site) || holes > level_ ||
            particles > level_)
            return 0U;
        if (site == physical_.size())
            return q == target_ ? 1U : 0U;
        if (unrestricted_)
            holes = particles = 0;
        const auto key = std::tuple{site, q, holes, particles};
        if (const auto it = counts_.find(key); it != counts_.end())
            return it->second;
        std::size_t total = 0U;
        for (const auto next : branches(site, q)) {
            const int delta = next.particle_number - q.particle_number - reference_[site];
            const auto n = count(site + 1U, next, holes + (unrestricted_ ? 0 : std::max(-delta, 0)),
                                 particles + (unrestricted_ ? 0 : std::max(delta, 0)));
            total += std::min(n, saturation_ - total);
            if (total == saturation_)
                break;
        }
        counts_.emplace(key, total);
        return total;
    }

    CiDeasPath path(ReducedCharge q, std::size_t ordinal) {
        CiDeasPath out{q};
        int holes = 0, particles = 0;
        for (std::size_t site = 0U; site < physical_.size(); ++site) {
            bool found = false;
            for (const auto next : branches(site, q)) {
                const int delta = next.particle_number - q.particle_number - reference_[site];
                const int h = holes + (unrestricted_ ? 0 : std::max(-delta, 0));
                const int p = particles + (unrestricted_ ? 0 : std::max(delta, 0));
                const auto n = count(site + 1U, next, h, p);
                if (ordinal >= n) {
                    ordinal -= n;
                    continue;
                }
                out.push_back(next);
                q = next;
                holes = h;
                particles = p;
                found = true;
                break;
            }
            if (!found)
                throw std::logic_error("CI-DEAS path ordinal is out of range: site " +
                                       vm::base::text(site) + " of " +
                                       vm::base::text(physical_.size()) + ", remaining ordinal " +
                                       vm::base::text(ordinal));
        }
        return out;
    }

private:
    std::vector<ReducedCharge> branches(std::size_t site, ReducedCharge q) const {
        auto out = successors(physical_[site], q);
        std::erase_if(out, [&](auto next) {
            return active_[site] == 0 &&
                   next.particle_number - q.particle_number != reference_[site];
        });
        std::sort(out.begin(), out.end(), [&](auto a, auto b) {
            const auto key = [&](auto next) {
                const int n = next.particle_number - q.particle_number;
                return std::tuple{std::abs(n - reference_[site]), -n, next.spin_twice};
            };
            return key(a) < key(b);
        });
        return out;
    }
    std::span<const ReducedIndex> physical_;
    std::span<const int> reference_;
    std::span<const unsigned char> active_;
    ReducedCharge target_;
    int level_;
    std::size_t saturation_;
    bool unrestricted_;
    std::map<std::tuple<std::size_t, ReducedCharge, int, int>, std::size_t> counts_;
};

std::vector<MpsTensor> routing(std::span<const ReducedIndex> physical,
                               const std::vector<CiDeasPath>& paths, ReducedCharge target) {
    const auto length = physical.size();
    std::vector<ReducedIndex> bonds(length + 1U);
    bonds.back().insert(target, 1U);
    // A node is its incoming charge, physical charge, outgoing charge and outgoing tail ordinal.
    using Node = std::tuple<ReducedCharge, ReducedCharge, ReducedCharge, std::size_t>;
    std::vector<std::map<Node, std::size_t>> nodes(length);
    for (const auto& path : paths) {
        std::size_t tail = 0U;
        for (std::size_t site = length; site-- > 0U;) {
            const auto q = path[site], next = path[site + 1U];
            const int n = next.particle_number - q.particle_number;
            const auto p =
                std::find_if(physical[site].sectors().begin(), physical[site].sectors().end(),
                             [&](const auto& s) { return s.charge.particle_number == n; })
                    ->charge;
            const Node node{q, p, next, tail};
            const auto* sector = bonds[site].find(q);
            const auto size = sector == nullptr ? 0U : sector->reduced_dimension;
            const auto [it, added] = nodes[site].emplace(node, size);
            if (added)
                bonds[site] = with_dimension(bonds[site], q, size + 1U);
            tail = it->second;
        }
    }
    std::vector<MpsTensor> out;
    for (std::size_t site = 0U; site < length; ++site) {
        auto tensor = MpsTensor::from_exact_bonds(physical[site], bonds[site], bonds[site + 1U]);
        for (const auto& [node, ordinal] : nodes[site]) {
            const auto& [q, p, next, tail] = node;
            tensor.element(p, q, next, 0U, ordinal, tail) = 1.0;
        }
        // Each row routes to a distinct (physical,tail) column; preserve the basis exactly.
        tensor.certify_right_routing();
        out.push_back(std::move(tensor));
    }
    return out;
}

} // namespace

std::vector<int> ci_deas_reference(std::span<const ReducedIndex> physical,
                                   std::span<const double> diagonal,
                                   std::span<const std::size_t> original_order,
                                   ReducedCharge target) {
    if (physical.size() != diagonal.size() ||
        (!original_order.empty() && original_order.size() != physical.size()))
        throw std::invalid_argument("CI-DEAS reference input sizes differ: physical " +
                                    vm::base::text(physical.size()) + ", diagonal " +
                                    vm::base::text(diagonal.size()) + ", original order " +
                                    vm::base::text(original_order.size()));
    std::vector<std::size_t> order(physical.size());
    std::iota(order.begin(), order.end(), 0U);
    if (!original_order.empty())
        std::sort(order.begin(), order.end(),
                  [&](auto a, auto b) { return original_order[a] < original_order[b]; });
    struct Best {
        double energy = 0.0;
        std::vector<int> occupations; // negative occupations, in original orbital order
        std::vector<int> spins;
    };
    std::map<ReducedCharge, Best> current{{ReducedCharge{}, {}}};
    for (std::size_t step = 0U; step < order.size(); ++step) {
        const auto site = order[step];
        std::map<ReducedCharge, Best> next;
        for (const auto& [q, best] : current)
            for (const auto result : successors(physical[site], q)) {
                if (!can_finish(result, target, order.size() - step - 1U))
                    continue;
                auto candidate = best;
                const int n = result.particle_number - q.particle_number;
                candidate.energy += static_cast<double>(n) * diagonal[site];
                candidate.occupations.push_back(-n);
                candidate.spins.push_back(result.spin_twice);
                const auto it = next.find(result);
                if (it == next.end() ||
                    std::tie(candidate.energy, candidate.occupations, candidate.spins) <
                        std::tie(it->second.energy, it->second.occupations, it->second.spins))
                    next[result] = std::move(candidate);
            }
        current = std::move(next);
    }
    const auto it = current.find(target);
    if (it == current.end())
        throw std::invalid_argument("CI-DEAS reference has no legal N/spin/irrep path: target N " +
                                    vm::base::text(target.particle_number) + ", twice spin " +
                                    vm::base::text(target.spin_twice) + ", irrep " +
                                    vm::base::text(target.point_group.irrep) + ", orbitals " +
                                    vm::base::text(physical.size()));
    std::vector<int> occupation(order.size());
    for (std::size_t step = 0U; step < order.size(); ++step)
        occupation[order[step]] = -it->second.occupations[step];
    return occupation;
}

std::size_t ci_deas_capacity(const ReducedIndex& left, const ReducedIndex& first_physical,
                             const ReducedIndex& second_physical, const ReducedIndex& environment) {
    const ProductBasis rows(first_physical, left);
    const ProductBasis cols(second_physical, environment, ProductFusion::adjoint_left);
    std::size_t rank = 0U;
    for (const auto& sector : rows.index().sectors())
        rank += std::min(sector.reduced_dimension, cols.size(sector.charge));
    return rank;
}

CiDeasEnvironment ci_deas_environment(std::span<const ReducedIndex> physical, ReducedCharge target,
                                      const ReducedIndex& left, std::size_t first,
                                      std::span<const int> reference,
                                      std::span<const std::size_t> priority, int excitation_level,
                                      std::size_t bond_dimension) {
    if (first + 2U > physical.size() || reference.size() != physical.size() ||
        priority.size() != physical.size() || excitation_level < 0 || bond_dimension == 0U)
        throw std::invalid_argument(
            "invalid CI-DEAS environment request: first site " + vm::base::text(first) +
            ", orbitals " + vm::base::text(physical.size()) + ", reference " +
            vm::base::text(reference.size()) + ", priority " + vm::base::text(priority.size()) +
            ", excitation level " + vm::base::text(excitation_level) + ", bond dimension " +
            vm::base::text(bond_dimension));
    const auto start = first + 2U;
    const auto suffix = physical.subspan(start);
    const auto ref = reference.subspan(start);
    const ProductBasis rows(physical[first], left);
    const ProductBasis starts(physical[first + 1U], rows.index());
    const auto target_size = std::max(reduced_bond_dimension(left), bond_dimension);
    const auto saturation = std::max(target_size, reduced_bond_dimension(rows.index()));
    std::vector<unsigned char> active(suffix.size(), 1U);
    const int full_level = 2 * static_cast<int>(suffix.size());
    Paths full(suffix, ref, active, target, full_level, saturation);
    ReducedIndex unrestricted;
    for (const auto& sector : starts.index().sectors())
        if (const auto n = full.count(0U, sector.charge); n != 0U)
            unrestricted.insert(sector.charge, n);
    CiDeasEnvironment out;
    out.unrestricted_capacity =
        ci_deas_capacity(left, physical[first], physical[first + 1U], unrestricted);
    const auto goal = std::min(bond_dimension, out.unrestricted_capacity);
    std::fill(active.begin(), active.end(), 0U);
    out.excitation_level = std::min(excitation_level, full_level);
    for (;;) {
        Paths space(suffix, ref, active, target, out.excitation_level, saturation);
        std::map<ReducedCharge, std::size_t> counts, selected;
        for (const auto& sector : unrestricted.sectors())
            counts[sector.charge] = space.count(0U, sector.charge);
        ReducedIndex index;
        std::size_t size = 0U, rank = 0U;
        // Round-robin charge order meets the scalar target; then add only sectors that increase
        // the actual pair rank. No marginal-count estimate is substituted for that rank.
        bool changed = true;
        while (changed && (size < target_size || rank < goal)) {
            changed = false;
            for (const auto& [q, count] : counts) {
                if (selected[q] == count)
                    continue;
                auto candidate = with_dimension(index, q, selected[q] + 1U);
                const auto r =
                    ci_deas_capacity(left, physical[first], physical[first + 1U], candidate);
                if (size >= target_size && r <= rank)
                    continue;
                index = std::move(candidate);
                ++selected[q];
                ++size;
                rank = r;
                changed = true;
                if (size >= target_size && rank >= goal)
                    break;
            }
        }
        const bool fully_active = out.activated.size() == suffix.size();
        if ((size >= target_size && rank >= goal) ||
            (fully_active && out.excitation_level == full_level)) {
            out.index = std::move(index);
            out.capacity = rank;
            for (const auto& [q, n] : selected)
                for (std::size_t ordinal = 0U; ordinal < n; ++ordinal)
                    out.paths.push_back(space.path(q, ordinal));
            out.suffix = routing(suffix, out.paths, target);
            if (out.capacity < goal || out.paths.empty())
                throw std::logic_error(
                    "CI-DEAS failed to supply the unrestricted candidate rank: capacity " +
                    vm::base::text(out.capacity) + ", goal " + vm::base::text(goal) + ", paths " +
                    vm::base::text(out.paths.size()));
            return out;
        }
        if (!fully_active) {
            const auto it = std::find_if(priority.begin(), priority.end(), [&](auto site) {
                return site >= start && site < physical.size() && active[site - start] == 0;
            });
            if (it == priority.end())
                throw std::invalid_argument(
                    "CI-DEAS priority is not an orbital permutation: no unused orbital from site " +
                    vm::base::text(start) + " in a priority of " + vm::base::text(priority.size()) +
                    " entries");
            active[*it - start] = 1U;
            out.activated.push_back(*it);
        } else
            ++out.excitation_level;
    }
}

double install_ci_deas(std::span<MpsTensor> sites, std::size_t first,
                       CiDeasEnvironment& environment, std::uint64_t seed,
                       std::span<const CiDeasPath> previous_paths) {
    double projected_norm = 0.0;
    if (!previous_paths.empty()) {
        // Routing assigns ordinals in first-encounter order within each charge, merging tails.
        const auto ordinals = [](std::span<const CiDeasPath> paths, std::size_t skip) {
            std::map<CiDeasPath, std::size_t> out;
            std::map<ReducedCharge, std::size_t> counts;
            for (const auto& path : paths) {
                const auto view = std::span(path).subspan(skip);
                CiDeasPath tail(view.begin(), view.end());
                if (out.emplace(tail, counts[tail.front()]).second)
                    ++counts[tail.front()];
            }
            return out;
        };
        const auto old = ordinals(previous_paths, 1U);
        const auto next = ordinals(environment.paths, 0U);
        const auto& source = sites[first + 1U];
        auto projected = MpsTensor::from_exact_bonds(source.physical_index(), source.left_index(),
                                                     environment.index);
        for (const auto& [path, column] : next) {
            const auto it = old.find(path);
            if (it == old.end())
                continue;
            const auto q = path.front();
            const auto* from = source.data().find_block(q, q);
            auto* to = projected.data().find_block(q, q);
            if (from == nullptr || to == nullptr)
                continue;
            for (std::size_t row = 0U; row < from->rows(); ++row)
                (*to)(row, column) = (*from)(row, it->second);
        }
        const double incoming_norm = frobenius_norm(TwoSiteTensor(sites[first], source).data());
        const double norm = frobenius_norm(TwoSiteTensor(sites[first], projected).data());
        if (!std::isfinite(incoming_norm) || !std::isfinite(norm))
            throw std::runtime_error("CI-DEAS transferred guess has invalid norm: bond " +
                                     vm::base::text(first) + ", incoming norm " +
                                     vm::base::text(incoming_norm) + ", projected norm " +
                                     vm::base::text(norm));
        // Subnormal projections use the same fallback as zero; their reciprocal can overflow.
        if (norm >= std::numeric_limits<double>::min()) {
            projected_norm = norm / incoming_norm;
            sites[first].scale(1.0 / norm);
            sites[first + 1U] = std::move(projected);
        }
    }
    if (projected_norm == 0.0) {
        const auto left = sites[first].left_index();
        const auto p1 = sites[first].physical_index(), p2 = sites[first + 1U].physical_index();
        const ProductBasis rows(p1, left);
        const ProductBasis cols(p2, environment.index, ProductFusion::adjoint_left);
        ReducedIndex middle;
        for (const auto& sector : rows.index().sectors())
            if (const auto n = std::min(sector.reduced_dimension, cols.size(sector.charge));
                n != 0U)
                middle.insert(sector.charge, n);
        sites[first] = MpsTensor::from_exact_bonds(p1, left, middle);
        sites[first + 1U] = MpsTensor::from_exact_bonds(p2, middle, environment.index);
        sites[first].fill_random(seed);
        sites[first + 1U].fill_random(seed + 1U);
    }
    for (std::size_t j = 0U; j < environment.suffix.size(); ++j)
        sites[first + 2U + j] = std::move(environment.suffix[j]);
    return projected_norm;
}

} // namespace vibemaquis::dmrg_detail

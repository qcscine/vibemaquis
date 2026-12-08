// Initial SU(2) MPS bond topology and initialization. Behaviour is specified in
// docs/developer/theory.md §6.1–6.5.
#include "base/text.hpp"
#include "dmrg/tensor/mps.hpp"

#include "base/checked_arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {

namespace dmrg_detail {
#ifndef __SIZEOF_INT128__
#error "vibemaquis SU2 topology counts require a 128-bit unsigned integer type"
#endif
__extension__ using TopologyCount = unsigned __int128;
using CountTable = std::map<ReducedCharge, TopologyCount>;
struct ExactCut {
    std::vector<std::pair<ReducedCharge, TopologyCount>> sectors;
    TopologyCount total = 0U;
};
struct Su2Topology {
    ReducedCharge target;
    std::vector<CountTable> prefix, suffix;
    std::vector<ExactCut> cuts;
};
} // namespace dmrg_detail

namespace {
using dmrg_detail::CountTable;
using dmrg_detail::ExactCut;
using dmrg_detail::Su2Topology;
using dmrg_detail::TopologyCount;

dmrg_detail::WideCount to_wide_count(TopologyCount value) {
    return {static_cast<std::uint64_t>(value >> 64U), static_cast<std::uint64_t>(value)};
}

TopologyCount from_wide_count(dmrg_detail::WideCount value) {
    return (TopologyCount{value.high} << 64U) | value.low;
}

std::size_t checked_topology_narrow(TopologyCount value) {
    if (value > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("vibemaquis SU2 legal bond dimension exceeds size_t");
    return static_cast<std::size_t>(value);
}

// (high, low) = a * b from 32-bit halves.
void multiply_limbs(std::uint64_t a, std::uint64_t b, std::uint64_t& high, std::uint64_t& low) {
    constexpr std::uint64_t half_mask = 0xffffffffU;
    const std::uint64_t a_low = a & half_mask;
    const std::uint64_t a_high = a >> 32U;
    const std::uint64_t b_low = b & half_mask;
    const std::uint64_t b_high = b >> 32U;
    const std::uint64_t low_low = a_low * b_low;
    const std::uint64_t low_high = a_low * b_high;
    const std::uint64_t high_low = a_high * b_low;
    // Below 3 * 2^32, so it cannot overflow.
    const std::uint64_t middle = (low_low >> 32U) + (low_high & half_mask) + (high_low & half_mask);
    low = (middle << 32U) | (low_low & half_mask);
    high = a_high * b_high + (low_high >> 32U) + (high_low >> 32U) + (middle >> 32U);
}

// §2: counts clamp at the maximum of their type (size_t or TopologyCount).
template <typename Count>
Count saturating_add(Count lhs, Count rhs) {
    const Count maximum = ~Count{0U};
    return rhs > maximum - lhs ? maximum : lhs + rhs;
}

template <typename Count>
Count saturating_multiply(Count lhs, Count rhs) {
    const Count maximum = ~Count{0U};
    return lhs != Count{0U} && rhs > maximum / lhs ? maximum : lhs * rhs;
}

constexpr TopologyCount saturated_count = ~TopologyCount{0U};

// §5: checked size_t arithmetic of the fixed-point bounds and actual-bond sums.
constexpr const char* topology_overflow = "vibemaquis SU2 topology arithmetic overflow";

bool valid_charge(ReducedCharge charge) noexcept {
    return charge.spin_twice >= 0 && charge.particle_number >= 0;
}

// Sum of two nonnegative charge components (§1).
int checked_charge_sum(int lhs, int rhs) {
    if (rhs > std::numeric_limits<int>::max() - lhs)
        throw std::overflow_error(
            "vibemaquis SU2 charge arithmetic overflow: " + vm::base::text(lhs) + " + " +
            vm::base::text(rhs) + " exceeds " + vm::base::text(std::numeric_limits<int>::max()));
    return lhs + rhs;
}

// §1 fusion of two valid charges: visit(q) for every q in lhs ⊗ rhs, spin
// ascending. The loop stops at the top spin, so it never steps past it.
template <typename Visit>
void for_each_fused(ReducedCharge lhs, ReducedCharge rhs, const Visit& visit) {
    const int particles = checked_charge_sum(lhs.particle_number, rhs.particle_number);
    const int highest = checked_charge_sum(lhs.spin_twice, rhs.spin_twice);
    const PG group = lhs.point_group + rhs.point_group;
    for (int spin = std::abs(lhs.spin_twice - rhs.spin_twice);; spin += 2) {
        visit(ReducedCharge{spin, particles, group});
        if (spin == highest)
            break;
    }
}

// §1 triangle rule, widened so that huge spins cannot overflow.
bool spin_triangle(std::int64_t a, std::int64_t b, std::int64_t c) noexcept {
    return std::abs(a - b) <= c && c <= a + b && (a + b + c) % 2 == 0;
}

// §4 item 5.
void validate_site(const ReducedIndex& site) {
    if (site.size() == 0U)
        throw std::invalid_argument("vibemaquis malformed empty SU2 physical index");
    for (const auto& sector : site.sectors()) {
        if (!valid_charge(sector.charge))
            throw std::invalid_argument(
                "vibemaquis malformed SU2 physical charge: twice spin " +
                vm::base::text(sector.charge.spin_twice) + ", particle number " +
                vm::base::text(sector.charge.particle_number) + " (both must be nonnegative)");
        if (sector.reduced_dimension == 0U)
            throw std::invalid_argument(
                "vibemaquis malformed zero-dimensional SU2 sector: charge (twice spin " +
                vm::base::text(sector.charge.spin_twice) + ", particle number " +
                vm::base::text(sector.charge.particle_number) + ")");
    }
}

// §2: one block grown by one site, T(q') = Σ T(q) m_s over q' ∈ q ⊗ s. The
// prefix (P_k ⊗ site k) and suffix (S_{k+1} ⊗ site k) recursions share it.
CountTable extend_block(const CountTable& block, const ReducedIndex& site) {
    CountTable extended;
    for (const auto& [charge, count] : block)
        for (const auto& sector : site.sectors()) {
            const TopologyCount routes =
                saturating_multiply(count, TopologyCount{sector.reduced_dimension});
            for_each_fused(charge, sector.charge, [&](ReducedCharge fused) {
                const auto where = extended.try_emplace(fused, TopologyCount{0U}).first;
                where->second = saturating_add(where->second, routes);
            });
        }
    return extended;
}

// §3: count compatible suffix routes S before min(P, roots*S), or min(roots*P, S).
// Compatible routes have N_r = N_t - N_q and Γ_r = Γ_t - Γ_q; group by (N, Γ).
std::pair<ExactCut, ExactCut> exact_cut(const CountTable& prefix, const CountTable& suffix,
                                        ReducedCharge target, std::size_t roots) {
    std::map<std::pair<std::int64_t, unsigned>, std::vector<std::pair<int, TopologyCount>>> groups;
    for (const auto& [charge, count] : suffix)
        groups[{charge.particle_number, charge.point_group.irrep}].emplace_back(charge.spin_twice,
                                                                                count);
    ExactCut prefix_cut, suffix_cut;
    for (const auto& [charge, left] : prefix) {
        const auto group =
            groups.find({std::int64_t{target.particle_number} - charge.particle_number,
                         (target.point_group - charge.point_group).irrep});
        if (group == groups.end())
            continue;
        TopologyCount right = 0U;
        for (const auto& [spin, count] : group->second)
            if (spin_triangle(charge.spin_twice, spin, target.spin_twice))
                right = saturating_add(right, count);
        const TopologyCount prefix_bound =
            std::min(left, saturating_multiply(right, TopologyCount{roots}));
        if (prefix_bound == 0U)
            continue;
        prefix_cut.sectors.emplace_back(charge, prefix_bound);
        prefix_cut.total = saturating_add(prefix_cut.total, prefix_bound);
        if (roots > 1U) {
            const TopologyCount suffix_bound =
                std::min(saturating_multiply(left, TopologyCount{roots}), right);
            suffix_cut.sectors.emplace_back(charge, suffix_bound);
            suffix_cut.total = saturating_add(suffix_cut.total, suffix_bound);
        }
    }
    return {std::move(prefix_cut), std::move(suffix_cut)};
}

// §2–§4: validated exact tables of every cut.
Su2Topology build_exact_topology(std::span<const ReducedIndex> physical, ReducedCharge target) {
    if (physical.empty())
        throw std::invalid_argument("vibemaquis MPS requires at least one site");
    if (!valid_charge(target))
        throw std::invalid_argument("vibemaquis malformed SU2 target charge: twice spin " +
                                    vm::base::text(target.spin_twice) + ", particle number " +
                                    vm::base::text(target.particle_number) +
                                    " (both must be nonnegative)");
    const std::size_t sites = physical.size();
    if (sites == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("vibemaquis SU2 cut count overflow: " + vm::base::text(sites) +
                                  " sites");
    const CountTable vacuum{{ReducedCharge{}, TopologyCount{1U}}};
    std::vector<CountTable> prefix; // P_0 ... P_n
    prefix.reserve(sites + 1U);
    prefix.push_back(vacuum);
    for (const auto& site : physical) {
        validate_site(site);
        CountTable next = extend_block(prefix.back(), site);
        prefix.push_back(std::move(next));
    }
    std::vector<CountTable> suffix(sites + 1U); // S_0 ... S_n
    suffix[sites] = vacuum;
    for (std::size_t site = sites; site-- > 0U;)
        suffix[site] = extend_block(suffix[site + 1U], physical[site]);
    if (!prefix.back().contains(target))
        throw std::invalid_argument("vibemaquis target charge is unreachable: twice spin " +
                                    vm::base::text(target.spin_twice) + ", particle number " +
                                    vm::base::text(target.particle_number) + ", irrep " +
                                    vm::base::text(target.point_group.irrep) + ", " +
                                    vm::base::text(sites) + " sites");

    Su2Topology topology;
    topology.target = target;
    topology.cuts.reserve(sites + 1U);
    for (std::size_t cut = 0U; cut <= sites; ++cut) {
        auto bounds = exact_cut(prefix[cut], suffix[cut], target, 1U);
        topology.cuts.push_back(std::move(bounds.first));
        if (topology.cuts.back().sectors.empty())
            throw std::invalid_argument(
                "vibemaquis found an empty legal MPS bond (exact topology, cut " +
                vm::base::text(cut) + " of " + vm::base::text(sites) + ")");
    }
    topology.prefix = std::move(prefix);
    topology.suffix = std::move(suffix);
    return topology;
}

// Log weights retain positive support even for long chains or nearly integer occupations.
using WeightTable = std::map<ReducedCharge, long double>;
constexpr long double no_weight = -std::numeric_limits<long double>::infinity();

long double add_log_weights(long double a, long double b) {
    if (a == no_weight)
        return b;
    if (b == no_weight)
        return a;
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}

long double local_log_weight(double occupation, int particles) {
    if (occupation == 0)
        return particles == 0 ? 0 : no_weight;
    if (occupation == 2)
        return particles == 2 ? 0 : no_weight;
    // Log n - log 2 also works when n/2 would underflow on a double-width long double.
    const auto occupied =
        std::log(static_cast<long double>(occupation)) - std::log(static_cast<long double>(2));
    const auto empty = std::log1p(-static_cast<long double>(occupation) / 2);
    if (particles == 0)
        return 2 * empty;
    if (particles == 2)
        return 2 * occupied;
    return occupied + empty;
}

WeightTable extend_weights(const WeightTable& block, const ReducedIndex& site, double occupation) {
    WeightTable extended;
    for (const auto& [charge, weight] : block)
        for (const auto& sector : site.sectors()) {
            const auto local = local_log_weight(occupation, sector.charge.particle_number);
            if (local == no_weight)
                continue;
            for_each_fused(charge, sector.charge, [&](ReducedCharge fused) {
                auto& total = extended.try_emplace(fused, no_weight).first->second;
                total = add_log_weights(total, weight + local);
            });
        }
    return extended;
}

struct OccupationPrior {
    std::vector<WeightTable> prefix, suffix;
    std::vector<ReducedCharge> path;
};

OccupationPrior build_occupation_prior(std::span<const ReducedIndex> physical, ReducedCharge target,
                                       std::span<const double> occupations,
                                       const Su2Topology& topology) {
    dmrg_detail::validate_init_occ(occupations, physical.size(), target.particle_number);
    OccupationPrior prior;
    const auto n = physical.size();
    prior.prefix.resize(n + 1U);
    prior.suffix.resize(n + 1U);
    prior.prefix[0] = {{ReducedCharge{}, 0}};
    prior.suffix[n] = prior.prefix[0];
    for (std::size_t i = 0; i < n; ++i)
        prior.prefix[i + 1U] = extend_weights(prior.prefix[i], physical[i], occupations[i]);
    if (!prior.prefix[n].contains(target))
        throw std::invalid_argument("dmrg.init.occ target sector has zero weight: target N " +
                                    vm::base::text(target.particle_number) + ", twice spin " +
                                    vm::base::text(target.spin_twice) + ", irrep " +
                                    vm::base::text(target.point_group.irrep) + ", " +
                                    vm::base::text(n) + " orbitals");
    for (std::size_t i = n; i-- > 0U;)
        prior.suffix[i] = extend_weights(prior.suffix[i + 1U], physical[i], occupations[i]);

    // Viterbi recursion on prefix charges; equal products choose the first charge path.
    std::vector<std::map<ReducedCharge, std::pair<long double, ReducedCharge>>> best(n + 1U);
    best[n][target] = {0, target};
    for (std::size_t i = n; i-- > 0U;)
        for (const auto& [charge, bound] : topology.cuts[i].sectors) {
            long double score = no_weight;
            ReducedCharge next{};
            for (const auto& sector : physical[i].sectors()) {
                const auto local = local_log_weight(occupations[i], sector.charge.particle_number);
                if (local == no_weight)
                    continue;
                for_each_fused(charge, sector.charge, [&](ReducedCharge fused) {
                    const auto found = best[i + 1U].find(fused);
                    if (found == best[i + 1U].end())
                        return;
                    const auto candidate = local + found->second.first;
                    if (candidate > score || (candidate == score && fused < next)) {
                        score = candidate;
                        next = fused;
                    }
                });
            }
            if (score != no_weight)
                best[i][charge] = {score, next};
        }
    prior.path.push_back(ReducedCharge{});
    for (std::size_t i = 0; i < n; ++i)
        prior.path.push_back(best[i].at(prior.path.back()).second);
    return prior;
}

std::vector<long double> conditioned_log_weights(const ExactCut& cut, const WeightTable& prefix,
                                                 const WeightTable& suffix, ReducedCharge target) {
    std::map<std::pair<int, unsigned>, std::vector<std::pair<int, long double>>> groups;
    for (const auto& [charge, weight] : suffix)
        groups[{charge.particle_number, charge.point_group.irrep}].emplace_back(charge.spin_twice,
                                                                                weight);
    std::vector<long double> weights;
    for (const auto& [charge, bound] : cut.sectors) {
        auto weight = no_weight;
        const auto left = prefix.find(charge);
        const auto group = groups.find({target.particle_number - charge.particle_number,
                                        (target.point_group - charge.point_group).irrep});
        if (left != prefix.end() && group != groups.end())
            for (const auto& [spin, right] : group->second)
                if (spin_triangle(charge.spin_twice, spin, target.spin_twice))
                    weight = add_log_weights(weight, left->second + right);
        weights.push_back(weight);
    }
    return weights;
}

std::vector<std::size_t> allocate_occupation_cut(const ExactCut& cut,
                                                 std::span<const long double> log_weights,
                                                 ReducedCharge reserved, std::size_t cap) {
    const auto n = cut.sectors.size();
    std::vector<std::size_t> dimensions(n, 0U), room(n, 0U), active;
    TopologyCount total = 0U;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& [charge, capacity] = cut.sectors[i];
        dimensions[i] = charge == reserved ? 1U : 0U;
        if (log_weights[i] == no_weight && dimensions[i] == 0U)
            continue;
        total = saturating_add(total, capacity);
        room[i] = static_cast<std::size_t>(std::min(capacity, TopologyCount{cap})) - dimensions[i];
        if (room[i] > 0U)
            active.push_back(i);
    }
    const auto budget = static_cast<std::size_t>(std::min(total, TopologyCount{cap}));
    std::size_t remaining = budget - 1U;
    std::vector<long double> quotas(n, 0);
    // Capped proportional water filling; capacities and the remaining budget stay integers.
    while (remaining > 0U && !active.empty()) {
        auto maximum = no_weight;
        for (const auto i : active)
            maximum = std::max(maximum, log_weights[i]);
        long double sum = 0;
        for (const auto i : active)
            sum += std::exp(log_weights[i] - maximum);
        bool capped = false;
        for (const auto i : active) {
            quotas[i] =
                static_cast<long double>(remaining) * std::exp(log_weights[i] - maximum) / sum;
            if (quotas[i] >= static_cast<long double>(room[i]))
                capped = true;
        }
        if (!capped)
            break;
        std::erase_if(active, [&](std::size_t i) {
            if (quotas[i] < static_cast<long double>(room[i]))
                return false;
            dimensions[i] += room[i];
            remaining -= room[i];
            quotas[i] = 0;
            return true;
        });
    }
    std::vector<long double> remainders(n, 0);
    for (const auto i : active) {
        if (remaining == 0U)
            break;
        const auto integral = static_cast<std::size_t>(std::floor(quotas[i]));
        dimensions[i] += integral;
        remaining -= integral;
        remainders[i] = quotas[i] - static_cast<long double>(integral);
    }
    std::ranges::stable_sort(
        active, [&](std::size_t a, std::size_t b) { return remainders[a] > remainders[b]; });
    for (const auto i : active) {
        if (remaining == 0U)
            break;
        ++dimensions[i];
        --remaining;
    }
    if (remaining != 0U)
        throw std::logic_error(
            "vibemaquis occupation allocation exceeds exact sectors: " + vm::base::text(remaining) +
            " states left over among " + vm::base::text(n) + " sectors");
    return dimensions;
}

// A bond under the §5 fixed point: sectors in charge order, zero sectors erased.
using Bond = std::vector<ReducedSector>;

const ReducedSector* find_sector(const Bond& bond, ReducedCharge charge) noexcept {
    const auto where = std::ranges::lower_bound(bond, charge, std::less{}, &ReducedSector::charge);
    return where != bond.end() && where->charge == charge ? &*where : nullptr;
}

// Lowers every sector to its bound and erases zeros; true when anything changed.
bool lower_to(Bond& bond, std::span<const std::size_t> bounds) {
    bool changed = false;
    for (std::size_t sector = 0U; sector < bond.size(); ++sector)
        if (bounds[sector] < bond[sector].reduced_dimension) {
            bond[sector].reduced_dimension = bounds[sector];
            changed = true;
        }
    std::erase_if(bond, [](const ReducedSector& sector) { return sector.reduced_dimension == 0U; });
    return changed;
}

// §5 left-to-right: B_{k+1}(q) <= Σ_p Σ_s [q ∈ p ⊗ s] B_k(p) m_s.
bool lower_from_left(const Bond& left, const ReducedIndex& site, Bond& right) {
    std::vector<std::size_t> bounds(right.size(), 0U);
    for (const auto& from : left)
        for (const auto& local : site.sectors())
            for_each_fused(from.charge, local.charge, [&](ReducedCharge charge) {
                if (const auto* sector = find_sector(right, charge)) {
                    auto& bound = bounds[static_cast<std::size_t>(sector - right.data())];
                    bound = vm::base::checked_add(
                        bound,
                        vm::base::checked_multiply(from.reduced_dimension, local.reduced_dimension,
                                                   topology_overflow),
                        topology_overflow);
                }
            });
    return lower_to(right, bounds);
}

// §5 right-to-left: B_k(q) <= Σ_s Σ_{r ∈ q ⊗ s, r ∈ B_{k+1}} m_s B_{k+1}(r).
bool lower_from_right(Bond& left, const ReducedIndex& site, const Bond& right) {
    std::vector<std::size_t> bounds(left.size(), 0U);
    for (std::size_t sector = 0U; sector < left.size(); ++sector)
        for (const auto& local : site.sectors())
            for_each_fused(left[sector].charge, local.charge, [&](ReducedCharge charge) {
                if (const auto* to = find_sector(right, charge))
                    bounds[sector] = vm::base::checked_add(
                        bounds[sector],
                        vm::base::checked_multiply(local.reduced_dimension, to->reduced_dimension,
                                                   topology_overflow),
                        topology_overflow);
            });
    return lower_to(left, bounds);
}

// §5: distinct per-site random streams.
constexpr std::uint64_t site_seed_stride = 0x9e3779b97f4a7c15ULL;

} // namespace

namespace dmrg_detail {

WideQuotient wide_multiply_divide(std::uint64_t factor, WideCount value, WideCount divisor) {
    if (divisor == WideCount{} || value > divisor)
        throw std::invalid_argument(
            "vibemaquis wide division requires a nonzero divisor no smaller than the value: "
            "divisor high " +
            vm::base::text(divisor.high) + " low " + vm::base::text(divisor.low) + ", value high " +
            vm::base::text(value.high) + " low " + vm::base::text(value.low));
    // product = factor * value as three little-endian limbs.
    std::uint64_t low_high = 0U;
    std::uint64_t low_low = 0U;
    std::uint64_t high_high = 0U;
    std::uint64_t high_low = 0U;
    multiply_limbs(factor, value.low, low_high, low_low);
    multiply_limbs(factor, value.high, high_high, high_low);
    const std::uint64_t middle = low_high + high_low;
    const std::array<std::uint64_t, 3> product{
        low_low, middle, high_high + static_cast<std::uint64_t>(middle < low_high)};
    // Restoring long division, one bit at a time from the most significant.
    // The remainder stays below the divisor < 2^128 between steps; a shift
    // that carries out of bit 127 always exceeds the divisor, and the
    // subtraction modulo 2^128 then yields the exact remainder.
    WideQuotient result;
    WideCount& remainder = result.remainder;
    for (std::size_t bit = std::size_t{3} * 64U; bit-- > 0U;) {
        const bool carry = (remainder.high >> 63U) != 0U;
        remainder.high = (remainder.high << 1U) | (remainder.low >> 63U);
        remainder.low = (remainder.low << 1U) | ((product[bit / 64U] >> (bit % 64U)) & 1U);
        if (!carry && remainder < divisor)
            continue;
        const auto borrow = static_cast<std::uint64_t>(remainder.low < divisor.low);
        remainder.low -= divisor.low;
        remainder.high = remainder.high - divisor.high - borrow;
        if (bit >= 64U)
            throw std::logic_error("vibemaquis wide division quotient exceeds 64 bits: factor " +
                                   vm::base::text(factor) + ", divisor high " +
                                   vm::base::text(divisor.high) + " low " +
                                   vm::base::text(divisor.low));
        result.quotient |= std::uint64_t{1} << bit;
    }
    return result;
}

// Initial reduced dimensions D_q at one cut from the exact sector bounds d_q
// (charge order), their sum T, and the cap M. If T <= M, D_q = d_q. If the
// sector count S reaches M, every sector keeps one state (sum S). Otherwise
// every sector keeps one state and the other E = M - S states are apportioned
// to the excesses a_q = d_q - 1 over Z = T - S by largest remainders:
// D_q = 1 + floor(E a_q / Z), and the R = E - sum_q floor(E a_q / Z) states
// left over go one each to the R sectors of largest (E a_q) mod Z, ties in
// charge order. Then sum_q D_q = M and 1 <= D_q <= d_q. The arithmetic is exact
// for every T < 2^128 (E < 2^64, a_q <= Z < 2^128, see wide_multiply_divide),
// hence platform independent. Exactness bounds the leftover walk: R is below
// the number of sectors with a nonzero remainder, and each such sector has
// E a_q / Z < a_q (E < Z), so D_q < d_q before its extra state. One pass in
// remainder order places all R states; the d_q cap is a guard only.
std::vector<std::size_t> allocate_cut_dimensions(std::span<const WideCount> exact,
                                                 WideCount exact_total,
                                                 std::size_t maximum_reduced_dimension) {
    std::vector<std::size_t> allocated(exact.size(), 1U);
    if (from_wide_count(exact_total) <= maximum_reduced_dimension) {
        for (std::size_t sector = 0U; sector < exact.size(); ++sector)
            allocated[sector] = checked_topology_narrow(from_wide_count(exact[sector]));
        return allocated;
    }
    if (exact.size() >= maximum_reduced_dimension)
        return allocated;
    const std::uint64_t extra = maximum_reduced_dimension - exact.size();
    const WideCount excess_total = to_wide_count(from_wide_count(exact_total) - exact.size());
    std::vector<WideCount> remainders(exact.size());
    std::uint64_t apportioned = 0U;
    for (std::size_t sector = 0U; sector < exact.size(); ++sector) {
        const auto [quota, remainder] = wide_multiply_divide(
            extra, to_wide_count(from_wide_count(exact[sector]) - 1U), excess_total);
        allocated[sector] += static_cast<std::size_t>(quota);
        remainders[sector] = remainder;
        apportioned += quota;
    }
    std::vector<std::size_t> order(exact.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(
        order, [&](std::size_t lhs, std::size_t rhs) { return remainders[lhs] > remainders[rhs]; });
    std::uint64_t left_over = extra - apportioned;
    for (const auto sector : order) {
        if (left_over == 0U)
            break;
        if (allocated[sector] < from_wide_count(exact[sector])) {
            ++allocated[sector];
            --left_over;
        }
    }
    if (left_over != 0U)
        throw std::logic_error(
            "vibemaquis initial bond allocation exceeds exact sectors: " +
            vm::base::text(left_over) + " states left over among " + vm::base::text(exact.size()) +
            " sectors, maximum reduced dimension " + vm::base::text(maximum_reduced_dimension));
    return allocated;
}

void validate_init_occ(std::span<const double> occupations, std::size_t norb, int electrons) {
    if (occupations.size() != norb)
        throw std::invalid_argument(
            "dmrg.init.occ length must equal FCIDUMP NORB: " + vm::base::text(occupations.size()) +
            " values, NORB " + vm::base::text(norb));
    long double sum = 0;
    for (const auto value : occupations) {
        if (!std::isfinite(value) || value < 0 || value > 2)
            throw std::invalid_argument("dmrg.init.occ values must be finite and in [0,2]: got " +
                                        vm::base::text(value));
        sum += value;
    }
    // numeric-literal: floating-point consistency of the supplied electron count.
    if (std::abs(sum - electrons) > 1e-8L * std::max(1, electrons))
        throw std::invalid_argument("dmrg.init.occ sum must equal the electron count "
                                    "within 1e-8 * max(1,N): sum " +
                                    vm::base::text(static_cast<double>(sum)) + ", electrons " +
                                    vm::base::text(electrons));
}

// §5: allocate_cut_dimensions applied to the exact table of every cut.
std::vector<ReducedIndex>
allocate_initial_bond_sectors(std::span<const ReducedIndex> physical_indices, ReducedCharge target,
                              std::size_t maximum_reduced_dimension,
                              std::span<const double> occupations, const Su2Topology& topology) {
    if (maximum_reduced_dimension == 0U)
        throw std::invalid_argument(
            "vibemaquis MPS bond dimension must be positive: maximum reduced dimension 0");
    const auto prior = occupations.empty() ? std::optional<OccupationPrior>{}
                                           : build_occupation_prior(physical_indices, target,
                                                                    occupations, topology);
    std::vector<ReducedIndex> bonds;
    bonds.reserve(topology.cuts.size());
    for (std::size_t cut = 0U; cut < topology.cuts.size(); ++cut) {
        const auto& exact = topology.cuts[cut];
        if (exact.total == saturated_count)
            throw std::overflow_error("vibemaquis SU2 legal bond dimension at cut " +
                                      std::to_string(cut) + " of " +
                                      std::to_string(physical_indices.size()) +
                                      " sites reaches 2^128; exact initial bond allocation is "
                                      "unsupported");
        std::vector<WideCount> bounds;
        bounds.reserve(exact.sectors.size());
        for (const auto& [charge, bound] : exact.sectors)
            bounds.push_back(to_wide_count(bound));
        const auto dimensions =
            prior ? allocate_occupation_cut(exact,
                                            conditioned_log_weights(exact, prior->prefix[cut],
                                                                    prior->suffix[cut], target),
                                            prior->path[cut], maximum_reduced_dimension)
                  : allocate_cut_dimensions(bounds, to_wide_count(exact.total),
                                            maximum_reduced_dimension);
        ReducedIndex& bond = bonds.emplace_back();
        for (std::size_t sector = 0U; sector < dimensions.size(); ++sector)
            if (dimensions[sector] > 0U)
                bond.insert(exact.sectors[sector].first, dimensions[sector]);
    }
    return bonds;
}

std::vector<ReducedIndex> allocate_initial_bond_sectors(std::span<const ReducedIndex> physical,
                                                        ReducedCharge target, std::size_t maximum,
                                                        std::span<const double> occupations) {
    return allocate_initial_bond_sectors(physical, target, maximum, occupations,
                                         build_exact_topology(physical, target));
}

} // namespace dmrg_detail

std::size_t exact_su2_sector_dimension(std::span<const ReducedIndex> physical_indices,
                                       ReducedCharge target) {
    // §5: P_n(target) in saturating size_t through the public fusion, unvalidated.
    std::map<ReducedCharge, std::size_t> block{{ReducedCharge{}, 1U}};
    for (const auto& site : physical_indices) {
        std::map<ReducedCharge, std::size_t> extended;
        for (const auto& [charge, count] : block)
            for (const auto& sector : site.sectors()) {
                const std::size_t routes = saturating_multiply(count, sector.reduced_dimension);
                const int lowest = std::abs(charge.spin_twice - sector.charge.spin_twice);
                const int highest = charge.spin_twice + sector.charge.spin_twice;
                for (int spin = lowest; spin <= highest; spin += 2)
                    if (const auto fused = fuse_charge(charge, sector.charge, spin)) {
                        auto& total = extended[*fused];
                        total = saturating_add(total, routes);
                    }
            }
        block = std::move(extended);
    }
    const auto where = block.find(target);
    return where == block.end() ? 0U : where->second;
}

std::shared_ptr<const dmrg_detail::Su2Topology>
make_su2_topology(std::span<const ReducedIndex> physical, ReducedCharge target) {
    return std::make_shared<const dmrg_detail::Su2Topology>(build_exact_topology(physical, target));
}

std::size_t exact_su2_sector_dimension(const dmrg_detail::Su2Topology& topology) {
    return static_cast<std::size_t>(
        std::min(topology.prefix.back().at(topology.target),
                 TopologyCount{std::numeric_limits<std::size_t>::max()}));
}

Su2BondCapacities make_su2_legal_bond_capacities(const dmrg_detail::Su2Topology& topology,
                                                 std::size_t roots) {
    if (roots == 0U)
        throw std::invalid_argument("vibemaquis SU2 bond capacities require at least one root");
    const auto narrow = [](std::span<const ExactCut> cuts) {
        std::vector<ReducedIndex> capacities;
        capacities.reserve(cuts.size());
        for (const auto& exact : cuts) {
            ReducedIndex& capacity = capacities.emplace_back();
            for (const auto& [charge, bound] : exact.sectors)
                capacity.insert(
                    charge, static_cast<std::size_t>(std::min(
                                bound, TopologyCount{std::numeric_limits<std::size_t>::max()})));
        }
        return capacities;
    };
    if (roots == 1U)
        return {narrow(topology.cuts), {}};
    std::vector<ExactCut> prefix, suffix;
    for (std::size_t cut = 0U; cut < topology.cuts.size(); ++cut) {
        auto bounds = exact_cut(topology.prefix[cut], topology.suffix[cut], topology.target, roots);
        prefix.push_back(std::move(bounds.first));
        suffix.push_back(std::move(bounds.second));
    }
    return {narrow(prefix), narrow(suffix)};
}

Su2BondCapacities make_su2_legal_bond_capacities(std::span<const ReducedIndex> physical,
                                                 ReducedCharge target, std::size_t roots) {
    return make_su2_legal_bond_capacities(*make_su2_topology(physical, target), roots);
}

std::vector<ReducedIndex> make_charge_legal_bonds(std::span<const ReducedIndex> physical_indices,
                                                  ReducedCharge target,
                                                  std::size_t maximum_reduced_dimension,
                                                  std::span<const double> occupations,
                                                  const dmrg_detail::Su2Topology& topology) {
    // §5: descend from the initial allocation to the greatest fixed point of
    // both site-tensor rank bounds; the bounds are monotone, so sweeping until
    // nothing changes reaches it whatever the order.
    const auto initial = dmrg_detail::allocate_initial_bond_sectors(
        physical_indices, target, maximum_reduced_dimension, occupations, topology);
    std::vector<Bond> bonds;
    bonds.reserve(initial.size());
    for (const auto& index : initial)
        bonds.emplace_back(index.sectors().begin(), index.sectors().end());
    const std::size_t sites = physical_indices.size();
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t site = 0U; site < sites; ++site)
            changed =
                lower_from_left(bonds[site], physical_indices[site], bonds[site + 1U]) || changed;
        for (std::size_t site = sites; site-- > 0U;)
            changed =
                lower_from_right(bonds[site], physical_indices[site], bonds[site + 1U]) || changed;
    }
    std::vector<ReducedIndex> result(bonds.size());
    for (std::size_t cut = 0U; cut < bonds.size(); ++cut) {
        if (bonds[cut].empty())
            throw std::invalid_argument(
                "vibemaquis found an empty legal MPS bond (after rank lowering, cut " +
                vm::base::text(cut) + " of " + vm::base::text(bonds.size()) + ")");
        for (const auto& sector : bonds[cut])
            result[cut].insert(sector.charge, sector.reduced_dimension);
    }
    return result;
}

std::vector<ReducedIndex> make_charge_legal_bonds(std::span<const ReducedIndex> physical,
                                                  ReducedCharge target, std::size_t maximum,
                                                  std::span<const double> occupations) {
    return make_charge_legal_bonds(physical, target, maximum, occupations,
                                   *make_su2_topology(physical, target));
}

std::vector<MpsTensor> initialize_canonical_mps(std::span<const ReducedIndex> physical_indices,
                                                ReducedCharge target,
                                                std::size_t maximum_reduced_dimension,
                                                std::size_t center, std::uint64_t seed,
                                                std::span<const double> occupations,
                                                const dmrg_detail::Su2Topology& topology) {
    // §5: seeded sites, then mixed-canonical form about the unnormalized center.
    if (center >= physical_indices.size())
        throw std::out_of_range("vibemaquis canonical center is out of range: center " +
                                vm::base::text(center) + ", sites " +
                                vm::base::text(physical_indices.size()));
    const auto bonds = make_charge_legal_bonds(physical_indices, target, maximum_reduced_dimension,
                                               occupations, topology);
    std::vector<MpsTensor> sites;
    sites.reserve(physical_indices.size());
    for (std::size_t site = 0U; site < physical_indices.size(); ++site) {
        auto& tensor = sites.emplace_back(physical_indices[site], bonds[site], bonds[site + 1U]);
        tensor.fill_random(seed + site_seed_stride * (static_cast<std::uint64_t>(site) + 1U));
    }
    for (std::size_t site = 0U; site < center; ++site)
        static_cast<void>(sites[site].left_normalize());
    for (std::size_t site = sites.size() - 1U; site > center; --site)
        static_cast<void>(sites[site].right_normalize());
    return sites;
}

std::vector<MpsTensor> initialize_canonical_mps(std::span<const ReducedIndex> physical,
                                                ReducedCharge target, std::size_t maximum,
                                                std::size_t center, std::uint64_t seed,
                                                std::span<const double> occupations) {
    return initialize_canonical_mps(physical, target, maximum, center, seed, occupations,
                                    *make_su2_topology(physical, target));
}

} // namespace vibemaquis

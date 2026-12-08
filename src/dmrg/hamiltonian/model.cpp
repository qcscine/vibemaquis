#include "dmrg/hamiltonian/model.hpp"
#include "base/text.hpp"
#include "dmrg/runtime/timeline.hpp"

#include "base/invariant.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "execution/task_executor.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vibemaquis {

namespace {

constexpr std::array<std::string_view, 23> names = {"identity",
                                                    "identity_full",
                                                    "fill",
                                                    "create_fill",
                                                    "create",
                                                    "destroy_fill",
                                                    "destroy",
                                                    "create_fill_couple_down",
                                                    "destroy_fill_couple_down",
                                                    "create_couple_up",
                                                    "destroy_couple_up",
                                                    "create_fill_count",
                                                    "create_count",
                                                    "destroy_fill_count",
                                                    "destroy_count",
                                                    "count",
                                                    "double_occupancy",
                                                    "empty_to_double",
                                                    "double_to_empty",
                                                    "count_fill",
                                                    "flip_flat",
                                                    "flip_up",
                                                    "flip_down"};

enum class LocalSector : std::uint8_t { vacuum, single, pair };

struct LocalKindSpec {
    LocalOperatorKind kind;
    int two_rank;
    int action;
    int particle_delta;
};

struct LocalTableEntry {
    LocalOperatorKind kind;
    LocalSector source;
    LocalSector target;
    double value;
};

// Defines local_kind_specs and local_operator_table, derived from the adopted one-orbital
// definitions (docs/developer/theory.md §2.2) by
// tools/su2_local_oracle/generate_local_operator_table.py.
#include "dmrg/hamiltonian/local_operator_table.inc"

static_assert(local_kind_specs.size() == names.size());
static_assert(std::ranges::all_of(std::views::iota(std::size_t{0}, local_kind_specs.size()),
                                  [](std::size_t index) {
                                      return static_cast<std::size_t>(
                                                 local_kind_specs[index].kind) == index;
                                  }));

SpinDescriptor spin_of(LocalOperatorKind kind) noexcept {
    const auto& spec = local_kind_specs[static_cast<std::size_t>(kind)];
    return {spec.two_rank, spec.action};
}

} // namespace

std::size_t local_operator_index(LocalOperatorKind kind) noexcept {
    return static_cast<std::size_t>(kind);
}

std::string_view to_string(LocalOperatorKind kind) noexcept {
    const auto index = local_operator_index(kind);
    return index < names.size() ? names[index] : "unknown";
}

bool is_fermionic(LocalOperatorKind kind) noexcept {
    const auto index = local_operator_index(kind);
    return index < local_kind_specs.size() && (local_kind_specs[index].particle_delta & 1) != 0;
}

const LocalAlgebra& shared_local_algebra(PG orbital_irrep) {
    static const std::array<LocalAlgebra, 8U> algebras = [] {
        return std::array<LocalAlgebra, 8U>{
            LocalAlgebra(PG{0U}), LocalAlgebra(PG{1U}), LocalAlgebra(PG{2U}), LocalAlgebra(PG{3U}),
            LocalAlgebra(PG{4U}), LocalAlgebra(PG{5U}), LocalAlgebra(PG{6U}), LocalAlgebra(PG{7U})};
    }();
    return algebras[orbital_irrep.irrep];
}

LocalAlgebra::LocalAlgebra(PG orbital_irrep) : orbital_irrep_(orbital_irrep) {
    const std::array<ReducedCharge, 3U> sectors{ReducedCharge{0, 0, PG{0}},
                                                ReducedCharge{1, 1, orbital_irrep},
                                                ReducedCharge{0, 2, orbital_irrep + orbital_irrep}};
    for (const auto& sector : sectors)
        physical_index_.insert(sector, 1U);

    operators_.reserve(local_kind_specs.size());
    for (const auto& spec : local_kind_specs)
        operators_.push_back({std::string(names[local_operator_index(spec.kind)]),
                              spin_of(spec.kind),
                              spec.particle_delta,
                              (spec.particle_delta & 1) != 0 ? orbital_irrep : PG{0},
                              {}});
    for (const auto& entry : local_operator_table) {
        auto& op = operators_[local_operator_index(entry.kind)];
        const auto source = sectors[static_cast<std::size_t>(entry.source)];
        const auto target = sectors[static_cast<std::size_t>(entry.target)];
        VM_INVARIANT(target.particle_number - source.particle_number == op.particle_delta,
                     "vibemaquis local operator has inconsistent particle delta");
        VM_INVARIANT(target.point_group == source.point_group + op.point_group_delta,
                     "vibemaquis local operator has inconsistent point-group delta");
        VM_INVARIANT(triangle(source.spin_twice, op.spin.two_rank, target.spin_twice),
                     "vibemaquis local operator violates the SU(2) triangle rule");
        op.blocks.insert_block(source, target, 1U, 1U)(0U, 0U) = entry.value;
    }
}

const SiteOperator& LocalAlgebra::operator[](LocalOperatorKind kind) const {
    const auto index = local_operator_index(kind);
    VM_INVARIANT(index < operators_.size(), "vibemaquis local operator kind out of range");
    return operators_[index];
}

namespace {

using Kind = LocalOperatorKind;
using Terms = std::vector<TaggedTerm>;

struct LoweringFactor {
    int slot;
    LocalOperatorKind kind;
};

// One emitted term of an aligned source pattern.  The pattern writes each aligned source
// index as its rank among the distinct source sites (-1 for an absent leg); slots are those
// ranks.  Rows of one pattern are contiguous and in emission order.
struct LoweringRow {
    std::array<int, 4> pattern;
    IntegralTopology topology;
    double coefficient;
    std::size_t size;
    std::array<LoweringFactor, 4> factors;
};

// Templates adopted from QCMaquis (docs/developer/theory.md §2.4); every
// coefficient derived by tools/su2_local_oracle/generate_lowering_table.py.
constexpr auto lowering_table = std::to_array<LoweringRow>({
#include "dmrg/hamiltonian/lowering_table.inc"
});

static_assert(std::ranges::is_sorted(lowering_table, std::less{}, &LoweringRow::pattern));
static_assert(std::ranges::all_of(lowering_table, [](const auto& row) { return row.size <= 4U; }));

std::array<int, 4> align_real_integral(std::array<int, 4> index) noexcept {
    auto& [i, j, k, l] = index;
    if (i < j)
        std::swap(i, j);
    if (k < l)
        std::swap(k, l);
    if (i < k) {
        std::swap(i, k);
        std::swap(j, l);
    }
    if (i == k && j < l)
        std::swap(j, l);
    return index;
}

TaggedTerm finish_term(double coefficient, IntegralTopology topology,
                       std::array<int, 4> source_indices, std::span<std::pair<int, Kind>> active) {
    std::sort(active.begin(), active.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    for (std::size_t p = 1; p < active.size(); ++p)
        if (active[p - 1].first == active[p].first)
            throw std::logic_error(
                "vibemaquis lowering left two reduced factors on one site: site " +
                vm::base::text(active[p].first));

    TaggedTerm term;
    term.coefficient = coefficient;
    term.topology = topology;
    term.source_indices = source_indices;
    if (active.size() > term.factors.size())
        throw std::logic_error(
            "lowering exceeds four active factors: " + vm::base::text(active.size()) + " factors");
    term.factor_count = active.size();
    SpinDescriptor running{0, 0};
    for (std::size_t p = 0; p < active.size(); ++p) {
        const auto [site, kind] = active[p];
        term.factors[p] = {static_cast<std::size_t>(site), kind, false};
        running = couple(running, spin_of(kind));
        term.bond_spins[p + 1U] = running;
    }
    if (running.two_rank != 0)
        throw std::logic_error("vibemaquis lowering produced a non-scalar term: net spin rank " +
                               vm::base::text(running.two_rank) + " (twice) from " +
                               vm::base::text(active.size()) + " factors");
    return term;
}

void append(Terms& destination, Terms source) {
    destination.insert(destination.end(), std::make_move_iterator(source.begin()),
                       std::make_move_iterator(source.end()));
}

// Terms of equal factor keys summed: a sum within rounding error of its terms' magnitude
// cancels by symmetry, and is dropped like an exact zero.
bool cancelled(double sum, double magnitude) {
    constexpr double ulps = 64.0; // numeric-literal: rounding bound in units of epsilon
    return std::abs(sum) <= ulps * std::numeric_limits<double>::epsilon() * magnitude;
}

// Calls f(index) for every index below count, over the executor's lanes when there is one.
template <class Function>
void for_each_index(vm::execution::TaskExecutor* executor, std::size_t count, Function&& f) {
    if (executor == nullptr || executor->nlanes() < 2U || count < 2U) {
        for (std::size_t index = 0U; index < count; ++index)
            f(index);
        return;
    }
    std::atomic<std::size_t> next{0U};
    executor->execute([&](std::size_t) {
        for (auto index = next++; index < count; index = next++)
            f(index);
    });
}

// aggregate_terms over the executor's lanes, with its result: terms of equal factor keys
// summed into the first in input order, ordered by key, zero sums dropped. Equal keys share
// a bucket of the key prefix (first factor, then the second's site), and buckets are in key
// order, so each bucket is sorted and summed on its own.
Terms aggregate_terms(Terms&& terms, vm::execution::TaskExecutor* executor = nullptr) {
    const auto key_less = [&](std::size_t lhs, std::size_t rhs) {
        // A term is its active factors and running spins; topology/source labels are provenance.
        // The spins break ties so terms of different intermediate couplings never merge.
        const auto& a = terms[lhs];
        const auto& b = terms[rhs];
        if (active_factors_less(a.active_factors(), b.active_factors()))
            return true;
        if (active_factors_less(b.active_factors(), a.active_factors()))
            return false;
        const auto spins = [](const TaggedTerm& term) {
            return std::span(term.bond_spins).first(term.factor_count + 1U);
        };
        return std::ranges::lexicographical_compare(
            spins(a), spins(b), [](SpinDescriptor x, SpinDescriptor y) {
                return std::pair{x.two_rank, x.action} < std::pair{y.two_rank, y.action};
            });
    };
    std::vector<std::size_t> start;
    std::vector<std::size_t> order(terms.size());
    if (executor == nullptr || executor->nlanes() < 2U) {
        start = {0U, terms.size()};
        std::iota(order.begin(), order.end(), std::size_t{0U});
    } else {
        std::size_t sites = 0U, kinds = 0U;
        for (const auto& term : terms)
            for (const auto& factor : term.active_factors()) {
                sites = std::max(sites, factor.site + 1U);
                kinds = std::max(kinds, static_cast<std::size_t>(factor.kind) + 1U);
            }
        const auto prefix = [&](const TaggedTerm& term) -> std::size_t {
            const auto f = term.active_factors();
            if (f.empty())
                return 0U;
            return 1U + (f[0].site * kinds + static_cast<std::size_t>(f[0].kind)) * (sites + 1U) +
                   (f.size() > 1U ? f[1].site + 1U : 0U);
        };
        start.assign(2U + sites * kinds * (sites + 1U), 0U);
        std::vector<std::size_t> bucket_of(terms.size());
        for (std::size_t index = 0U; index < terms.size(); ++index) {
            bucket_of[index] = prefix(terms[index]);
            ++start[bucket_of[index] + 1U];
        }
        std::partial_sum(start.begin(), start.end(), start.begin());
        {
            auto next = start;
            for (std::size_t index = 0U; index < terms.size(); ++index)
                order[next[bucket_of[index]]++] = index;
        }
    }
    std::vector<std::size_t> buckets;
    for (std::size_t bucket = 0U; bucket + 1U < start.size(); ++bucket)
        if (start[bucket + 1U] != start[bucket])
            buckets.push_back(bucket);
    std::vector<Terms> pieces(buckets.size());
    for_each_index(executor, buckets.size(), [&](std::size_t piece) {
        const auto low = static_cast<std::ptrdiff_t>(start[buckets[piece]]);
        const auto high = static_cast<std::ptrdiff_t>(start[buckets[piece] + 1U]);
        std::stable_sort(order.begin() + low, order.begin() + high, key_less);
        auto& out = pieces[piece];
        for (auto first = low; first < high;) {
            auto last = first + 1;
            auto& term = terms[order[first]];
            double magnitude = std::abs(term.coefficient);
            while (last < high && !key_less(order[first], order[last])) {
                term.coefficient += terms[order[last]].coefficient;
                magnitude += std::abs(terms[order[last]].coefficient);
                terms[order[last]] = {};
                ++last;
            }
            if (!cancelled(term.coefficient, magnitude))
                out.push_back(term);
            else
                term = {};
            first = last;
        }
    });
    std::size_t total = 0U;
    for (const auto& piece : pieces)
        total += piece.size();
    Terms out;
    out.reserve(total);
    for (auto& piece : pieces)
        std::move(piece.begin(), piece.end(), std::back_inserter(out));
    return out;
}

void validate_layout(std::size_t nsites, std::span<const PG> irreps) {
    if (nsites == 0 || irreps.size() != nsites)
        throw std::invalid_argument("vibemaquis lowering requires one irrep per nonempty site: " +
                                    vm::base::text(irreps.size()) + " irreps for " +
                                    vm::base::text(nsites) + " sites");
}

void validate_site(int site, std::size_t nsites) {
    if (site < 0 || static_cast<std::size_t>(site) >= nsites)
        throw std::out_of_range("vibemaquis integral site is out of range: site " +
                                vm::base::text(site) + " with " + vm::base::text(nsites) +
                                " sites");
}

// Lowers one canonical source row: classify its pattern, then emit the table terms of that
// pattern (coefficient times source value) through finish_term and aggregate them.  A core
// row has no source site; its scalar identity sits on site 0.
Terms lower_source_row(std::array<int, 4> source, double value) {
    auto sorted = source;
    std::ranges::sort(sorted);
    const auto last = std::unique(sorted.begin(), sorted.end());
    const auto first = std::lower_bound(sorted.begin(), last, 0);
    std::array<int, 4> sites{};
    std::copy(first, last, sites.begin());
    std::array<int, 4> pattern{-1, -1, -1, -1};
    for (std::size_t leg = 0U; leg < source.size(); ++leg)
        if (source[leg] >= 0)
            pattern[leg] = static_cast<int>(std::lower_bound(first, last, source[leg]) - first);

    const auto rows =
        std::ranges::equal_range(lowering_table, pattern, std::less{}, &LoweringRow::pattern);
    if (rows.empty())
        throw std::invalid_argument(
            "vibemaquis unsupported integral source pattern: source orbitals (" +
            vm::base::text(source[0]) + "," + vm::base::text(source[1]) + "," +
            vm::base::text(source[2]) + "," + vm::base::text(source[3]) + "), value " +
            vm::base::text(value) + ", site pattern (" + vm::base::text(pattern[0]) + "," +
            vm::base::text(pattern[1]) + "," + vm::base::text(pattern[2]) + "," +
            vm::base::text(pattern[3]) + ")");
    Terms out;
    out.reserve(rows.size());
    for (const auto& row : rows) {
        std::array<std::pair<int, Kind>, 4U> active{};
        for (std::size_t factor = 0U; factor < row.size; ++factor)
            active[factor] = {sites[static_cast<std::size_t>(row.factors[factor].slot)],
                              row.factors[factor].kind};
        out.push_back(finish_term(row.coefficient * value, row.topology, source,
                                  std::span(active).first(row.size)));
    }
    return aggregate_terms(std::move(out));
}

} // namespace

std::vector<TaggedTerm> lower_core(std::size_t nsites, std::span<const PG> orbital_irreps,
                                   double coefficient) {
    validate_layout(nsites, orbital_irreps);
    if (coefficient == 0.0)
        return {};
    return lower_source_row({-1, -1, -1, -1}, coefficient);
}

std::vector<TaggedTerm> lower_one_body(std::size_t nsites, std::span<const PG> orbital_irreps,
                                       int i, int j, double coefficient) {
    validate_layout(nsites, orbital_irreps);
    validate_site(i, nsites);
    validate_site(j, nsites);
    if (coefficient == 0.0 || !(orbital_irreps[static_cast<std::size_t>(i)] +
                                    orbital_irreps[static_cast<std::size_t>(j)] ==
                                PG{0}))
        return {};
    if (i < j)
        std::swap(i, j);
    return lower_source_row({i, j, -1, -1}, coefficient);
}

std::vector<TaggedTerm> lower_two_body(std::size_t nsites, std::span<const PG> orbital_irreps,
                                       int i, int j, int k, int l, double coefficient) {
    validate_layout(nsites, orbital_irreps);
    validate_site(i, nsites);
    validate_site(j, nsites);
    validate_site(k, nsites);
    validate_site(l, nsites);
    if (coefficient == 0.0)
        return {};
    if (!((orbital_irreps[static_cast<std::size_t>(i)] +
           orbital_irreps[static_cast<std::size_t>(j)] +
           orbital_irreps[static_cast<std::size_t>(k)] +
           orbital_irreps[static_cast<std::size_t>(l)]) == PG{0}))
        return {};
    return lower_source_row(align_real_integral({i, j, k, l}), coefficient);
}

std::vector<TaggedTerm> lower_integrals(std::size_t nsites, std::span<const PG> orbital_irreps,
                                        std::span<const IntegralRecord> records,
                                        vm::execution::TaskExecutor* executor) {
    std::optional<dmrg_detail::Timeline::Scope> timing(std::in_place,
                                                       dmrg_detail::Segment::source_rows);
    validate_layout(nsites, orbital_irreps);
    // Records are summed onto their canonical source row (docs/developer/theory.md §2.1)
    // before lowering, so each row is lowered once.
    std::map<std::array<int, 4>, double> source_rows;
    for (const auto& record : records) {
        auto index = record.indices;
        const bool core = index == std::array<int, 4>{-1, -1, -1, -1};
        const bool one = index[0] >= 0 && index[1] >= 0 && index[2] == -1 && index[3] == -1;
        const bool two =
            std::all_of(index.begin(), index.end(), [](int site) { return site >= 0; });
        if (!core && !one && !two)
            throw std::invalid_argument(
                "vibemaquis malformed integral sentinel layout: indices (" +
                vm::base::text(index[0]) + "," + vm::base::text(index[1]) + "," +
                vm::base::text(index[2]) + "," + vm::base::text(index[3]) +
                "), expected all -1 (core), two orbitals then -1 -1, or four orbitals");
        if (one && index[0] < index[1])
            std::swap(index[0], index[1]);
        if (two)
            index = align_real_integral(index);
        source_rows[index] += record.coefficient;
    }

    // Rows lowered in pieces over the lanes, concatenated in row order.
    const std::vector<std::pair<std::array<int, 4>, double>> rows(source_rows.begin(),
                                                                  source_rows.end());
    source_rows.clear();
    constexpr std::size_t piece_rows = 4096U;
    std::vector<Terms> pieces((rows.size() + piece_rows - 1U) / piece_rows);
    timing.emplace(dmrg_detail::Segment::lower_rows);
    for_each_index(executor, pieces.size(), [&](std::size_t piece) {
        auto& out = pieces[piece];
        const auto end = std::min(rows.size(), (piece + 1U) * piece_rows);
        for (auto row = piece * piece_rows; row < end; ++row) {
            const auto& [index, coefficient] = rows[row];
            auto lowered =
                index == std::array<int, 4>{-1, -1, -1, -1}
                    ? lower_core(nsites, orbital_irreps, coefficient)
                : index[2] == -1
                    ? lower_one_body(nsites, orbital_irreps, index[0], index[1], coefficient)
                    : lower_two_body(nsites, orbital_irreps, index[0], index[1], index[2], index[3],
                                     coefficient);
            append(out, std::move(lowered));
        }
    });
    timing.emplace(dmrg_detail::Segment::aggregate_terms);
    Terms out;
    std::size_t total = 0U;
    for (const auto& piece : pieces)
        total += piece.size();
    out.reserve(total);
    for (auto& piece : pieces)
        std::move(piece.begin(), piece.end(), std::back_inserter(out));
    pieces.clear();
    return aggregate_terms(std::move(out), executor);
}

std::vector<TaggedTerm> lower_integrals(const FcidumpData& integrals,
                                        std::span<const PG> orbital_irreps,
                                        vm::execution::TaskExecutor* executor) {
    std::optional<dmrg_detail::Timeline::Scope> timing(std::in_place,
                                                       dmrg_detail::Segment::integral_records);
    validate_layout(integrals.norb, orbital_irreps);
    if (integrals.one_body.rows() != integrals.norb ||
        integrals.one_body.cols() != integrals.norb || integrals.two_body.norb != integrals.norb ||
        integrals.two_body.data.size() !=
            integrals.norb * integrals.norb * integrals.norb * integrals.norb)
        throw std::invalid_argument(
            "vibemaquis FCIDUMP storage dimensions are inconsistent: norb " +
            vm::base::text(integrals.norb) + ", one-body " +
            vm::base::text(integrals.one_body.rows()) + "x" +
            vm::base::text(integrals.one_body.cols()) + ", two-body norb " +
            vm::base::text(integrals.two_body.norb) + ", two-body size " +
            vm::base::text(integrals.two_body.data.size()) + " (expected " +
            vm::base::text(integrals.norb * integrals.norb * integrals.norb * integrals.norb) +
            ")");

    std::vector<IntegralRecord> records;
    if (integrals.core_energy != 0.0)
        records.push_back({{-1, -1, -1, -1}, integrals.core_energy});
    for (std::size_t i = 0; i < integrals.norb; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double value = integrals.one_body(i, j);
            if (value != 0.0)
                records.push_back({{static_cast<int>(i), static_cast<int>(j), -1, -1}, value});
        }
    }
    // FcidumpData materializes all eight real-orbital symmetries.  Consume
    // exactly the aligned representative of each orbit: its lowering already
    // covers the whole orbit, so the other seven must not be added again.
    for (std::size_t i = 0; i < integrals.norb; ++i) {
        for (std::size_t j = 0; j < integrals.norb; ++j) {
            for (std::size_t k = 0; k < integrals.norb; ++k) {
                for (std::size_t l = 0; l < integrals.norb; ++l) {
                    const std::array<int, 4> index{static_cast<int>(i), static_cast<int>(j),
                                                   static_cast<int>(k), static_cast<int>(l)};
                    if (align_real_integral(index) != index)
                        continue;
                    const double value = integrals.two_body(i, j, k, l);
                    if (value != 0.0)
                        records.push_back({index, value});
                }
            }
        }
    }
    timing.reset();
    return lower_integrals(integrals.norb, orbital_irreps, records, executor);
}

} // namespace vibemaquis

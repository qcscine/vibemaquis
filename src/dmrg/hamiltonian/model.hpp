#pragma once

#include "base/text.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vm::execution {
class TaskExecutor;
}

namespace vibemaquis {

enum class LocalOperatorKind {
    identity,
    identity_full,
    fill,
    create_fill,
    create,
    destroy_fill,
    destroy,
    create_fill_couple_down,
    destroy_fill_couple_down,
    create_couple_up,
    destroy_couple_up,
    create_fill_count,
    create_count,
    destroy_fill_count,
    destroy_count,
    count,
    double_occupancy,
    empty_to_double,
    double_to_empty,
    count_fill,
    flip_flat,
    flip_up,
    flip_down,
};

class LocalAlgebra {
public:
    explicit LocalAlgebra(PG orbital_irrep);

    [[nodiscard]] PG orbital_irrep() const noexcept { return orbital_irrep_; }
    [[nodiscard]] const ReducedIndex& physical_index() const noexcept { return physical_index_; }
    [[nodiscard]] const SiteOperator& operator[](LocalOperatorKind kind) const;
    [[nodiscard]] std::span<const SiteOperator> operators() const noexcept { return operators_; }

private:
    PG orbital_irrep_{};
    ReducedIndex physical_index_;
    std::vector<SiteOperator> operators_;
};

// The immutable algebra of one orbital irrep, built once per process.
[[nodiscard]] const LocalAlgebra& shared_local_algebra(PG orbital_irrep);

[[nodiscard]] std::string_view to_string(LocalOperatorKind kind) noexcept;
[[nodiscard]] std::size_t local_operator_index(LocalOperatorKind kind) noexcept;
[[nodiscard]] bool is_fermionic(LocalOperatorKind kind) noexcept;

// Semantic tagged terms keep the reduced local operator kind (the adopted
// definitions of docs/developer/theory.md §2.2, taken from QCMaquis)
// rather than opaque registration IDs.  Factors are in increasing site order.
// Only active sites are stored. Intermediate Jordan-Wigner/identity transport is
// queried through factor_at; no consumer needs a stored carrier span.
struct TaggedFactor {
    std::size_t site = 0;
    LocalOperatorKind kind = LocalOperatorKind::identity;
    bool explicit_carrier = false;

    friend constexpr bool operator==(TaggedFactor, TaggedFactor) = default;
};

enum class IntegralTopology {
    core,
    one_body_diagonal,
    one_body_hopping,
    two_body_iiii,
    two_body_three_same,
    two_body_density,
    two_body_pair_hopping,
    two_body_exchange,
    two_body_three_index_pair,
    two_body_three_index_mixed,
    two_body_four_distinct,
};

struct TaggedTerm {
    double coefficient = 0.0;
    IntegralTopology topology = IntegralTopology::core;
    std::array<int, 4> source_indices{-1, -1, -1, -1};
    std::array<TaggedFactor, 4U> factors{};
    // Running ordered ranks before/between/after the active factors.
    std::array<SpinDescriptor, 5U> bond_spins{};
    std::size_t factor_count = 0U;

    [[nodiscard]] std::span<const TaggedFactor> active_factors() const {
        if (factor_count > factors.size())
            throw std::out_of_range("term support exceeds four active factors: " +
                                    vm::base::text(factor_count) + " factors");
        return std::span(factors).first(factor_count);
    }
};

// Adopted carrier rule: odd fermionic support to the right selects fill;
// otherwise a running rank above one selects identity_full.
[[nodiscard]] inline TaggedFactor factor_at(const TaggedTerm& term, std::size_t site) {
    const auto factors = term.active_factors();
    if (factors.empty() || site < factors.front().site || site > factors.back().site)
        return {site, LocalOperatorKind::identity, false};
    std::size_t next = 0U;
    while (next < factors.size() && factors[next].site < site)
        ++next;
    if (factors[next].site == site)
        return factors[next];
    bool odd = false;
    for (std::size_t p = next; p < factors.size(); ++p)
        odd ^= is_fermionic(factors[p].kind);
    return {site,
            odd                                  ? LocalOperatorKind::fill
            : term.bond_spins[next].two_rank > 1 ? LocalOperatorKind::identity_full
                                                 : LocalOperatorKind::identity,
            true};
}

[[nodiscard]] inline bool active_factors_less(std::span<const TaggedFactor> lhs,
                                              std::span<const TaggedFactor> rhs) {
    return std::lexicographical_compare(
        lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), [](const auto& a, const auto& b) {
            return std::pair{a.site, a.kind} < std::pair{b.site, b.kind};
        });
}

[[nodiscard]] inline double core_energy_of_terms(std::span<const TaggedTerm> terms) noexcept {
    double energy = 0.0;
    for (const auto& term : terms)
        if (term.topology == IntegralTopology::core)
            energy += term.coefficient;
    return energy;
}

// A source-owned FCIDUMP-style record.  Core is (-1,-1,-1,-1), one-body
// records use (i,j,-1,-1), and two-body records use chemist order (i,j,k,l).
struct IntegralRecord {
    std::array<int, 4> indices{-1, -1, -1, -1};
    double coefficient = 0.0;
};

// Lowers H = E_core + Σ h_ij E_ij + ½ Σ (ij|kl) e_ij,kl (docs/developer/theory.md §2.1).
// Records are summed onto their aligned real-orbital source row; each row's pattern selects
// term templates adopted from QCMaquis 59635575 (§6) whose coefficients are derived exactly
// in generated lowering_table.inc.  The direct hopping branch is used; QCMaquis' optional
// N>1 spectator rewrite is deliberately absent.  With an executor, the records are lowered
// and their terms combined over its lanes: the same terms, bit for bit.
[[nodiscard]] std::vector<TaggedTerm>
lower_integrals(std::size_t nsites, std::span<const PG> orbital_irreps,
                std::span<const IntegralRecord> records,
                vm::execution::TaskExecutor* executor = nullptr);
[[nodiscard]] std::vector<TaggedTerm>
lower_integrals(const FcidumpData& integrals, std::span<const PG> orbital_irreps,
                vm::execution::TaskExecutor* executor = nullptr);
[[nodiscard]] std::vector<TaggedTerm>
lower_core(std::size_t nsites, std::span<const PG> orbital_irreps, double coefficient);
[[nodiscard]] std::vector<TaggedTerm> lower_one_body(std::size_t nsites,
                                                     std::span<const PG> orbital_irreps, int i,
                                                     int j, double coefficient);
[[nodiscard]] std::vector<TaggedTerm> lower_two_body(std::size_t nsites,
                                                     std::span<const PG> orbital_irreps, int i,
                                                     int j, int k, int l, double coefficient);

} // namespace vibemaquis

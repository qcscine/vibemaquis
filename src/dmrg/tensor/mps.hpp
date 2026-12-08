#pragma once

#include "dmrg/support/defaults.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "vibemaquis/dmrg.hpp"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace vm::execution {
class TaskExecutor;
} // namespace vm::execution

namespace vibemaquis {

class DenseFactorizationProvider;

enum class ProductFusion { forward, adjoint_left };

struct ProductBasisEntry {
    ReducedCharge left;
    ReducedCharge right;
    ReducedCharge result;
    std::size_t offset = 0;
    std::size_t extent = 0;
};

// Multiplicity-free SU(2) product map. Entries sharing a result charge occupy
// disjoint, deterministic slices in the corresponding reduced matrix block.
class ProductBasis {
public:
    ProductBasis() = default;
    ProductBasis(const ReducedIndex& left, const ReducedIndex& right,
                 ProductFusion fusion = ProductFusion::forward);

    [[nodiscard]] const ReducedIndex& index() const noexcept { return index_; }
    [[nodiscard]] std::span<const ProductBasisEntry> entries() const noexcept { return entries_; }
    [[nodiscard]] const ProductBasisEntry* find(ReducedCharge left, ReducedCharge right,
                                                ReducedCharge result) const noexcept;
    [[nodiscard]] std::size_t size(ReducedCharge result) const noexcept;

private:
    using LookupKey = std::array<int, 9>;
    struct LookupHash {
        [[nodiscard]] std::size_t operator()(const LookupKey& key) const noexcept;
    };

    [[nodiscard]] static LookupKey lookup_key(ReducedCharge left, ReducedCharge right,
                                              ReducedCharge result) noexcept;

    ReducedIndex index_;
    std::vector<ProductBasisEntry> entries_;
    std::unordered_map<LookupKey, std::size_t, LookupHash> lookup_;
};

enum class CanonicalForm { unnormalized, left, right };

[[nodiscard]] inline std::size_t reduced_bond_dimension(const ReducedIndex& index) noexcept {
    std::size_t total = 0U;
    for (const auto& sector : index.sectors())
        total += sector.reduced_dimension;
    return total;
}

[[nodiscard]] inline std::size_t full_bond_dimension(const ReducedIndex& index) noexcept {
    std::size_t total = 0U;
    for (const auto& sector : index.sectors())
        total += sector.reduced_dimension * static_cast<std::size_t>(sector.charge.spin_twice + 1);
    return total;
}

// A one-site reduced tensor in QCMaquis left-paired layout:
// [(physical,left),right]. Every data block is diagonal in the total charge;
// ProductBasis supplies the physical/left slices within its rows.
namespace dmrg_detail {}

class MpsTensor {
public:
    MpsTensor() = default;
    MpsTensor(ReducedIndex physical, const ReducedIndex& left, const ReducedIndex& right);

    [[nodiscard]] const ReducedIndex& physical_index() const noexcept { return physical_; }
    [[nodiscard]] const ReducedIndex& left_index() const noexcept { return left_; }
    [[nodiscard]] const ReducedIndex& right_index() const noexcept { return right_; }
    [[nodiscard]] const ProductBasis& left_product_basis() const noexcept { return left_product_; }
    [[nodiscard]] const ReducedBlockMatrix& data() const noexcept { return data_; }
    [[nodiscard]] ReducedBlockMatrix& data() noexcept {
        canonical_ = CanonicalForm::unnormalized;
        return data_;
    }
    [[nodiscard]] CanonicalForm canonical_form() const noexcept { return canonical_; }

    [[nodiscard]] double& element(ReducedCharge physical, ReducedCharge left, ReducedCharge right,
                                  std::size_t physical_offset, std::size_t left_offset,
                                  std::size_t right_offset);
    [[nodiscard]] double element(ReducedCharge physical, ReducedCharge left, ReducedCharge right,
                                 std::size_t physical_offset, std::size_t left_offset,
                                 std::size_t right_offset) const noexcept;

    // Validate an exact routing basis and record its right-canonical form, without QR rotations.
    void certify_right_routing();
    [[nodiscard]] MpsTensor clone() const;
    [[nodiscard]] MpsTensor zero_like() const;
    void fill_random(std::uint64_t seed);
    void scale(double alpha) noexcept {
        data_.scale(alpha);
        if (alpha != 1.0 && alpha != -1.0)
            canonical_ = CanonicalForm::unnormalized;
    }
    void axpy(double alpha, const MpsTensor& rhs);
    [[nodiscard]] double norm() const { return frobenius_norm(data_); }

    // Reduced QR/LQ. Returned gauges are respectively (new,old) on the right
    // bond and (old,new) on the left bond.
    // Blocks the device providers accept are factorized on them, shared by cost; the rest,
    // and the gauge GEMMs, spread over the executor's lanes.
    [[nodiscard]] ReducedBlockMatrix
    left_normalize(vm::execution::TaskExecutor* executor = nullptr,
                   std::span<const DenseFactorizationProvider* const> providers = {});
    [[nodiscard]] ReducedBlockMatrix
    right_normalize(vm::execution::TaskExecutor* executor = nullptr,
                    std::span<const DenseFactorizationProvider* const> providers = {});
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>>
    qr_shapes(bool left_normalization) const;
    void absorb_left_gauge(const ReducedBlockMatrix& gauge,
                           vm::execution::TaskExecutor* executor = nullptr);
    void absorb_right_gauge(const ReducedBlockMatrix& gauge,
                            vm::execution::TaskExecutor* executor = nullptr);
    [[nodiscard]] double left_isometry_error() const;
    [[nodiscard]] double right_isometry_error() const;

    // Restore checkpoint bond geometry exactly, including retained sectors that
    // the ordinary candidate-bond constructor would prune locally.
    [[nodiscard]] static MpsTensor from_exact_bonds(ReducedIndex physical, ReducedIndex left,
                                                    ReducedIndex right);

private:
    friend class TwoSiteTensor;

    [[nodiscard]] ReducedBlockMatrix right_paired() const;
    void replace_from_right_paired(ReducedBlockMatrix paired, ReducedIndex new_left);
    void set_canonical_form(CanonicalForm form) noexcept { canonical_ = form; }
    void initialize(const ReducedIndex& left, const ReducedIndex& right);
    void initialize_exact_bonds(ReducedIndex left, ReducedIndex right);

    ReducedIndex physical_;
    ReducedIndex left_;
    ReducedIndex right_;
    ProductBasis left_product_;
    ReducedBlockMatrix data_;
    CanonicalForm canonical_ = CanonicalForm::unnormalized;
};

struct MpsTensorOps {
    [[nodiscard]] MpsTensor zero_like(const MpsTensor& value) const { return value.zero_like(); }
    [[nodiscard]] MpsTensor clone(const MpsTensor& value) const { return value.clone(); }
    [[nodiscard]] double dot(const MpsTensor& lhs, const MpsTensor& rhs) const;
    void axpy(double alpha, const MpsTensor& x, MpsTensor& y) const { y.axpy(alpha, x); }
    void scale(double alpha, MpsTensor& value) const { value.scale(alpha); }
};

namespace dmrg_detail {
struct Su2Topology;
}
[[nodiscard]] std::shared_ptr<const dmrg_detail::Su2Topology>
make_su2_topology(std::span<const ReducedIndex> physical, ReducedCharge target);
[[nodiscard]] std::size_t exact_su2_sector_dimension(const dmrg_detail::Su2Topology& topology);

// The exact dimension of the target sector, saturated at the size_t maximum (from 36
// identical spatial orbitals on): a smaller result is exact.
[[nodiscard]] std::size_t exact_su2_sector_dimension(std::span<const ReducedIndex> physical_indices,
                                                     ReducedCharge target);

// Both exact directional bounds from one topology build; roots share one target.
struct Su2BondCapacities {
    std::vector<ReducedIndex> prefix; // min(P, roots*S)
    std::vector<ReducedIndex> suffix; // min(roots*P, S), empty for roots=1 (same as prefix)
    [[nodiscard]] const std::vector<ReducedIndex>& directional(bool rightward) const noexcept {
        return rightward || suffix.empty() ? prefix : suffix;
    }
};
[[nodiscard]] Su2BondCapacities
make_su2_legal_bond_capacities(std::span<const ReducedIndex> physical_indices, ReducedCharge target,
                               std::size_t roots);
[[nodiscard]] Su2BondCapacities
make_su2_legal_bond_capacities(const dmrg_detail::Su2Topology& topology, std::size_t roots);

namespace dmrg_detail {
// An unsigned 128-bit count as two 64-bit limbs; ordered by value.
struct WideCount {
    std::uint64_t high = 0;
    std::uint64_t low = 0;
    friend auto operator<=>(const WideCount&, const WideCount&) = default;
};

struct WideQuotient {
    std::uint64_t quotient = 0;
    WideCount remainder;
    friend bool operator==(const WideQuotient&, const WideQuotient&) = default;
};

// Exact floor(factor * value / divisor) and (factor * value) mod divisor for
// 0 < divisor and value <= divisor, so the quotient is at most factor. The
// 192-bit product and its division use 64-bit limbs only.
[[nodiscard]] WideQuotient wide_multiply_divide(std::uint64_t factor, WideCount value,
                                                WideCount divisor);

// Initial reduced dimensions D_q of one cut from its exact sector bounds d_q
// (charge order), their sum, and the cap M; the rule is stated in initial_bonds.cpp.
[[nodiscard]] std::vector<std::size_t>
allocate_cut_dimensions(std::span<const WideCount> exact, WideCount exact_total,
                        std::size_t maximum_reduced_dimension);

void validate_init_occ(std::span<const double> occupations, std::size_t norb, int electrons);

// Initial per-sector reduced dimensions at every cut before neighbour
// consistency: exact bounds d_q when their sum fits M, otherwise one state per
// sector plus a largest-remainder apportionment of the rest (sum M, or the
// sector count when that exceeds M). With occupations, use the conditioned
// prior and reserve one connected positive-weight path instead. Exposed for tests.
[[nodiscard]] std::vector<ReducedIndex>
allocate_initial_bond_sectors(std::span<const ReducedIndex> physical_indices, ReducedCharge target,
                              std::size_t maximum_reduced_dimension,
                              std::span<const double> occupations = {});
} // namespace dmrg_detail

// Initial MPS bonds: allocate_initial_bond_sectors, then every sector lowered to
// what its neighbouring bonds and site can generate, to a fixed point.
[[nodiscard]] std::vector<ReducedIndex>
make_charge_legal_bonds(std::span<const ReducedIndex> physical_indices, ReducedCharge target,
                        std::size_t maximum_reduced_dimension,
                        std::span<const double> occupations = {});

[[nodiscard]] std::vector<MpsTensor>
initialize_canonical_mps(std::span<const ReducedIndex> physical_indices, ReducedCharge target,
                         std::size_t maximum_reduced_dimension, std::size_t center,
                         std::uint64_t seed = dmrg_detail::deterministic_seed,
                         std::span<const double> occupations = {});

// Prepared problems reuse their topology for initial legal bonds and every root seed.
[[nodiscard]] std::vector<ReducedIndex>
make_charge_legal_bonds(std::span<const ReducedIndex> physical, ReducedCharge target,
                        std::size_t maximum, std::span<const double> occupations,
                        const dmrg_detail::Su2Topology& topology);
[[nodiscard]] std::vector<MpsTensor>
initialize_canonical_mps(std::span<const ReducedIndex> physical, ReducedCharge target,
                         std::size_t maximum, std::size_t center, std::uint64_t seed,
                         std::span<const double> occupations,
                         const dmrg_detail::Su2Topology& topology);

} // namespace vibemaquis

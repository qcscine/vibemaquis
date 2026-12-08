#pragma once

#include "dmrg/tensor/two_site.hpp"
#include "linalg/dense_matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vibemaquis {

struct Su2TwoSiteTileKey {
    ReducedCharge left_bond{};
    ReducedCharge physical_left{};
    ReducedCharge sequential_middle{};
    ReducedCharge physical_right{};
    ReducedCharge right_bond{};
    std::uint32_t physical_left_ordinal = 0U;
    std::uint32_t physical_right_ordinal = 0U;

    friend constexpr bool operator==(const Su2TwoSiteTileKey&, const Su2TwoSiteTileKey&) = default;
    friend constexpr bool operator<(const Su2TwoSiteTileKey& left,
                                    const Su2TwoSiteTileKey& right) noexcept {
        if (left.left_bond != right.left_bond)
            return left.left_bond < right.left_bond;
        if (left.physical_left != right.physical_left)
            return left.physical_left < right.physical_left;
        if (left.sequential_middle != right.sequential_middle)
            return left.sequential_middle < right.sequential_middle;
        if (left.physical_right != right.physical_right)
            return left.physical_right < right.physical_right;
        if (left.right_bond != right.right_bond)
            return left.right_bond < right.right_bond;
        if (left.physical_left_ordinal != right.physical_left_ordinal)
            return left.physical_left_ordinal < right.physical_left_ordinal;
        return left.physical_right_ordinal < right.physical_right_ordinal;
    }
};

// Pointer-free logical view of one explicit SU(2) physical/bond sector within its fused
// block.
struct Su2TwoSiteTile {
    Su2TwoSiteTileKey key;
    std::uint32_t block_ordinal = 0U;
    std::uint32_t row_offset = 0U;
    std::uint32_t column_offset = 0U;
    std::uint32_t rows = 0U;
    std::uint32_t columns = 0U;

    friend constexpr bool operator==(const Su2TwoSiteTile&, const Su2TwoSiteTile&) = default;
};

class Su2TwoSiteTileCatalog {
public:
    explicit Su2TwoSiteTileCatalog(const TwoSiteTensor& tensor);

    [[nodiscard]] std::span<const Su2TwoSiteTile> tiles() const noexcept { return tiles_; }
    [[nodiscard]] std::size_t scalar_size() const noexcept { return scalars_; }

private:
    std::vector<Su2TwoSiteTile> tiles_;
    std::size_t scalars_ = 0U;
};

// The alternative scalar coupling tree pairs the two physical spins and the
// two outside-bond spins to the same J.  Each tile has the same reduced
// degeneracy shape as its sequential-M partners; only the small spin-channel
// index is recoupled.  The arena is resident storage for a local solver vector.
struct Su2PairCoupledTileKey {
    ReducedCharge left_bond{};
    ReducedCharge physical_left{};
    ReducedCharge physical_right{};
    ReducedCharge right_bond{};
    std::uint32_t physical_left_ordinal = 0U;
    std::uint32_t physical_right_ordinal = 0U;
    int pair_spin_twice = 0;

    friend constexpr bool operator==(const Su2PairCoupledTileKey&,
                                     const Su2PairCoupledTileKey&) = default;
};

struct Su2PairCoupledTile {
    Su2PairCoupledTileKey key;
    std::size_t arena_offset = 0U;
    std::uint32_t rows = 0U;
    std::uint32_t columns = 0U;
    std::uint32_t group_ordinal = 0U;
};

// Overlap <((L,pL)M,(pR,R)M)0 | ((pL,pR)J,(L,R)J)0> of the sequential and pair-coupled
// two-site bases: (-1)^(L+pL-M) d_M d_J {pL L M; pR R M; J J 0} (docs/developer/theory.md
// §4). Doubled spins.
[[nodiscard]] double su2_pair_recoupling_coefficient(int physical_left, int left,
                                                     int physical_right, int right, int middle,
                                                     int pair);

class Su2PairCoupledBasis {
public:
    explicit Su2PairCoupledBasis(const TwoSiteTensor& shape);

    [[nodiscard]] std::span<const Su2PairCoupledTile> tiles() const noexcept { return tiles_; }
    [[nodiscard]] std::size_t scalar_size() const noexcept { return scalar_size_; }
    [[nodiscard]] bool matches_shape(const TwoSiteTensor& shape) const noexcept;
    [[nodiscard]] double overlap(std::size_t pair_tile_ordinal,
                                 int sequential_middle_spin_twice) const;

    // Both directions overwrite their destination and allocate no scratch.
    // Join adjacent one-site MPS tensors directly into the resident pair-J
    // arena; no sequential two-site amplitudes are materialized.
    void join(const MpsTensor& left, const MpsTensor& right, std::span<double> destination) const;
    void from_sequential(const TwoSiteTensor& source, std::span<double> destination) const;
    void to_sequential(std::span<const double> source, TwoSiteTensor& destination) const;
    // Recouple one centre-bond sector for its SVD, without a complete
    // sequential-M two-site tensor.
    void fill_sequential_block(std::span<const double> source, std::size_t block_ordinal,
                               DenseMatrix<double>& destination) const;

private:
    struct BlockShape {
        ReducedCharge charge{};
        std::size_t rows = 0U;
        std::size_t columns = 0U;
    };

    struct RecouplingGroup {
        std::vector<std::size_t> sequential_tiles;
        std::size_t pair_tile_begin = 0U;
        std::vector<double> coefficients; // pair-J major, sequential-M minor
    };

    Su2TwoSiteTileCatalog sequential_;
    std::vector<BlockShape> block_shapes_;
    std::vector<Su2PairCoupledTile> tiles_;
    std::vector<RecouplingGroup> groups_;
    std::size_t scalar_size_ = 0U;
    ReducedIndex physical_left_;
    ReducedIndex physical_right_;
    ReducedIndex left_bond_;
    ReducedIndex right_bond_;
};

// Davidson operations on the resident pair-coupled scalar arena. The basis
// transform is performed only at the entrance and exit of a local solve.
struct Su2PairVectorOps {
    [[nodiscard]] std::vector<double> clone(const std::vector<double>& value) const;
    [[nodiscard]] std::vector<double> zero_like(const std::vector<double>& value) const;
    [[nodiscard]] double dot(const std::vector<double>& lhs, const std::vector<double>& rhs) const;
    // out[i] = dot(*vectors[i], x).
    void dots(std::span<const std::vector<double>* const> vectors, const std::vector<double>& x,
              std::span<double> out) const;
    [[nodiscard]] std::size_t storage_bytes(const std::vector<double>& value) const noexcept;
    [[nodiscard]] std::vector<double> jacobi_correction(const std::vector<double>& residual,
                                                        const std::vector<double>& diagonal,
                                                        double eigenvalue, double absolute_floor,
                                                        double relative_floor) const;
    void scale(double alpha, std::vector<double>& value) const;
    void axpy(double alpha, const std::vector<double>& x, std::vector<double>& y) const;
};

} // namespace vibemaquis

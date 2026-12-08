#pragma once

#include "dmrg/symmetry/point_group.hpp"
#include "linalg/dense_matrix.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vibemaquis {

// VibeMaquis component order is deliberately (twoS, N, PG). QCMaquis source
// fixtures translate from its (N, twoS, PG) order at the test boundary.
struct ReducedCharge {
    int spin_twice = 0;
    int particle_number = 0;
    PG point_group{};

    friend constexpr bool operator==(ReducedCharge, ReducedCharge) = default;
    friend constexpr bool operator<(ReducedCharge lhs, ReducedCharge rhs) noexcept {
        return std::tuple{lhs.spin_twice, lhs.particle_number, lhs.point_group.irrep} <
               std::tuple{rhs.spin_twice, rhs.particle_number, rhs.point_group.irrep};
    }
};

[[nodiscard]] bool triangle(int two_a, int two_b, int two_c) noexcept;
[[nodiscard]] std::optional<ReducedCharge> fuse_charge(ReducedCharge lhs, ReducedCharge rhs,
                                                       int result_two_spin) noexcept;

// Pinned authority: QCMaquis 59635575, spin_descriptor.h:47-103. Coupling is
// ordered: rhs.action changes the running rank while lhs.action is retained.
struct SpinDescriptor {
    int two_rank = 0;
    int action = 0;

    friend constexpr bool operator==(SpinDescriptor, SpinDescriptor) = default;
};

[[nodiscard]] SpinDescriptor couple(SpinDescriptor lhs, SpinDescriptor rhs) noexcept;

struct ReducedSector {
    ReducedCharge charge;
    std::size_t reduced_dimension = 0;
};

class ReducedIndex {
public:
    void insert(ReducedCharge charge, std::size_t reduced_dimension);
    [[nodiscard]] const ReducedSector* find(ReducedCharge charge) const noexcept;
    [[nodiscard]] std::span<const ReducedSector> sectors() const noexcept { return sectors_; }
    [[nodiscard]] std::size_t size() const noexcept { return sectors_.size(); }

private:
    std::vector<ReducedSector> sectors_;
};

// QCMaquis block orientation is deliberately preserved: a block key is
// (source,target), and data acts left-to-right from the source local charge to
// the target local charge.  It is not a conventional (bra,ket) row/column key.
// Dense rows/columns describe reduced degeneracy spaces within those charges.
struct ReducedBlock {
    ReducedCharge source;
    ReducedCharge target;
    DenseMatrix<double> values;
};

class ReducedBlockMatrix {
public:
    DenseMatrix<double>& insert_block(ReducedCharge source, ReducedCharge target, std::size_t rows,
                                      std::size_t cols);
    [[nodiscard]] DenseMatrix<double>* find_block(ReducedCharge source,
                                                  ReducedCharge target) noexcept;
    [[nodiscard]] const DenseMatrix<double>* find_block(ReducedCharge source,
                                                        ReducedCharge target) const noexcept;
    [[nodiscard]] std::span<ReducedBlock> blocks() noexcept { return blocks_; }
    [[nodiscard]] std::span<const ReducedBlock> blocks() const noexcept { return blocks_; }
    [[nodiscard]] std::size_t size() const noexcept { return blocks_.size(); }
    [[nodiscard]] ReducedBlockMatrix clone() const;
    void scale(double alpha);
    void axpy(double alpha, const ReducedBlockMatrix& rhs);

private:
    std::vector<ReducedBlock> blocks_;
};

// Ordinary reduced-coordinate Frobenius product. Missing blocks are exact zero;
// there is no magnetic Gram matrix or pseudoinverse in this representation.
[[nodiscard]] double frobenius_inner_product(const ReducedBlockMatrix& lhs,
                                             const ReducedBlockMatrix& rhs);
[[nodiscard]] double frobenius_norm(const ReducedBlockMatrix& value);

struct SiteOperator {
    std::string name;
    SpinDescriptor spin;
    // Deltas are target minus source under the left-to-right block contract.
    int particle_delta = 0;
    PG point_group_delta{};
    ReducedBlockMatrix blocks;

    [[nodiscard]] double element(ReducedCharge source, ReducedCharge target) const noexcept;
};

// Pinned authority: QCMaquis 59635575, gsl_coupling.h:169-207:
// mod_coupling = sqrt(d_g d_h d_c d_f) 9j, d = 2S+1, compared with unit_recoupling
// over the keys of the generated oracle recoupling_table.inc
// (test_recoupling.cpp).
[[nodiscard]] double mod_coupling(int a, int b, int c, int d, int e, int f, int g, int h, int i);

} // namespace vibemaquis

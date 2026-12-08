#include "su2_coupling_reference.hpp"

#include "base/invariant.hpp"
#include "dmrg/symmetry/wigner.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vibemaquis {
namespace {

constexpr int maximum_local_two_rank = 2;

struct TreeKey {
    int a = 0;
    int b = 0;
    int c = 0;
    int ab = 0;
    int bc = 0;
    int total = 0;

    friend constexpr bool operator==(TreeKey, TreeKey) = default;
    friend constexpr auto operator<=>(TreeKey, TreeKey) = default;
};

struct TreeEntry {
    TreeKey key;
    double value = 0.0;
};

#define VM_TREE_ROWS
constexpr auto tree_table = std::to_array<TreeEntry>({
#include "dmrg/contraction/projection_table.inc"
});
#undef VM_TREE_ROWS

static_assert(std::is_sorted(tree_table.begin(), tree_table.end(),
                             [](const auto& lhs, const auto& rhs) { return lhs.key < rhs.key; }));

} // namespace

SpinDescriptor adjoint(SpinDescriptor descriptor) noexcept {
    descriptor.action = -descriptor.action;
    return descriptor;
}

std::array<double, 4> set_coupling(int a, int b, int c, int d, int e, int f, int g, int h, int i,
                                   double initial) {
    VM_INVARIANT(a >= 0 && c >= 0 && g >= 0 && i >= 0,
                 "vibemaquis::set_coupling: negative dimension label");
    const long double numerator =
        (static_cast<long double>(i) + 1.0L) * (static_cast<long double>(a) + 1.0L);
    const long double denominator =
        (static_cast<long double>(g) + 1.0L) * (static_cast<long double>(c) + 1.0L);
    const double prefactor = static_cast<double>(std::sqrt(numerator / denominator)) * initial;
    std::array<double, 4> result{};
    if (triangle(a, b, c)) {
        result[0] = prefactor * mod_coupling(a, b, c, d, e, f, g, h, i);
        result[2] = prefactor * mod_coupling(a, b, c, d, e, f, g, 2, i);
    }
    if (triangle(a, 2, c)) {
        result[1] = prefactor * mod_coupling(a, 2, c, d, e, f, g, h, i);
        result[3] = prefactor * mod_coupling(a, 2, c, d, e, f, g, 2, i);
    }
    return result;
}

double ordered_mpo_coupling_factor(int left_bond_spin, int middle_bond_spin, int right_bond_spin,
                                   int left_operator_rank, int right_operator_rank,
                                   int target_rank) {
    if (!triangle(left_bond_spin, right_bond_spin, target_rank) ||
        !triangle(right_operator_rank, left_operator_rank, target_rank) ||
        !triangle(left_bond_spin, left_operator_rank, middle_bond_spin) ||
        !triangle(right_bond_spin, right_operator_rank, middle_bond_spin))
        return 0.0;
    long double factor = std::sqrt((static_cast<long double>(middle_bond_spin) + 1.0L) *
                                   (static_cast<long double>(target_rank) + 1.0L)) *
                         wigner_6j(left_bond_spin, right_bond_spin, target_rank,
                                   right_operator_rank, left_operator_rank, middle_bond_spin);
    const int exponent_twice =
        left_bond_spin + right_bond_spin + left_operator_rank + right_operator_rank;
    VM_INVARIANT(exponent_twice % 2 == 0,
                 "vibemaquis ordered coupling: non-integral phase exponent");
    if ((exponent_twice / 2) % 2 != 0)
        factor = -factor;
    return static_cast<double>(factor);
}

double three_factor_recoupling(int a, int b, int c, int ab, int bc, int total) {
    const TreeKey key{a, b, c, ab, bc, total};
    if (std::min({a, b, c, ab, bc, total}) < 0)
        throw std::invalid_argument("tree recoupling has a negative spin label");
    if (a > maximum_local_two_rank || b > maximum_local_two_rank || c > maximum_local_two_rank)
        throw std::out_of_range("tree recoupling factor rank exceeds the proven domain");
    if (!triangle(a, b, ab) || !triangle(ab, c, total) || !triangle(b, c, bc) ||
        !triangle(a, bc, total))
        return 0.0;
    const auto where = std::lower_bound(
        tree_table.begin(), tree_table.end(), key,
        [](const TreeEntry& entry, TreeKey candidate) { return entry.key < candidate; });
    if (where == tree_table.end() || !(where->key == key))
        throw std::logic_error("admissible tree recoupling is absent from the table");
    return where->value;
}

} // namespace vibemaquis

#include "dmrg/contraction/recoupling.hpp"
#include "base/fnv.hpp"
#include "base/invariant.hpp"
#include "base/text.hpp"

#include "dmrg/symmetry/wigner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace vibemaquis {
namespace {

bool admissible(RecouplingKey key) noexcept {
    const auto [a, c, d, e, f, g, i] = key.values;
    const int b = std::abs(a - c);
    const int h = std::abs(g - i);
    return b <= 1 && h <= 1 && triangle(a, b, c) && triangle(d, e, f) && triangle(g, h, i) &&
           triangle(a, d, g) && triangle(b, e, h) && triangle(c, f, i);
}

// sqrt(d_a d_f d_h d_i) {a b c; d e f; g h i}, d_j = j + 1 in doubled notation.
// The 9j is libwignernj's exact value rounded once to long double; the
// dimension product is exact, so with a wider long double the single final
// rounding to double reproduces the correctly rounded generated table.
double evaluate(RecouplingKey key) {
    const auto [a, c, d, e, f, g, i] = key.values;
    const int b = std::abs(a - c);
    const int h = std::abs(g - i);
    const long double dimensions =
        static_cast<long double>(a + 1) * static_cast<long double>(f + 1) *
        static_cast<long double>(h + 1) * static_cast<long double>(i + 1);
    return static_cast<double>(std::sqrt(dimensions) * wigner_9j(a, b, c, d, e, f, g, h, i));
}

struct RecouplingKeyHash {
    std::size_t operator()(const RecouplingKey& key) const noexcept {
        auto hash = vm::base::fnv_legacy_offset;
        for (const int value : key.values)
            vm::base::fnv1a(hash, static_cast<std::uint32_t>(value));
        return static_cast<std::size_t>(hash);
    }
};

} // namespace

double unit_recoupling(RecouplingKey key) {
    if (std::any_of(key.values.begin(), key.values.end(), [](int value) { return value < 0; }))
        throw std::invalid_argument(
            "recoupling key has a negative spin label: (" + vm::base::text(key.values[0]) + ", " +
            vm::base::text(key.values[1]) + ", " + vm::base::text(key.values[2]) + ", " +
            vm::base::text(key.values[3]) + ", " + vm::base::text(key.values[4]) + ", " +
            vm::base::text(key.values[5]) + ", " + vm::base::text(key.values[6]) + ")");
    const auto [ket_left, ket_right, incoming, local, outgoing, bra_left, bra_right] = key.values;
    if (incoming > 2 || local > 2 || outgoing > 2)
        throw std::out_of_range("recoupling operator rank exceeds two: incoming " +
                                vm::base::text(incoming) + ", local " + vm::base::text(local) +
                                ", outgoing " + vm::base::text(outgoing));
    if (!admissible(key))
        return 0.0;
    // Per-thread memo: action and boundary compilers repeat a few keys many times, and
    // a thread-local map needs no synchronization on that hot path.
    thread_local std::unordered_map<RecouplingKey, double, RecouplingKeyHash> cache;
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    return cache.emplace(key, evaluate(key)).first->second;
}

namespace detail {

double task_recoupling(SpinDescriptor left_rank, SpinDescriptor right_rank, double coefficient,
                       const SiteOperator& op, ReducedCharge ket_left, ReducedCharge ket_right,
                       ReducedCharge bra_left, ReducedCharge bra_right) {
    VM_INVARIANT(ket_left.spin_twice >= 0 && ket_right.spin_twice >= 0 &&
                     bra_left.spin_twice >= 0 && bra_right.spin_twice >= 0,
                 "vibemaquis one-site recoupling has a negative spin label");
    const long double numerator = (static_cast<long double>(bra_right.spin_twice) + 1.0L) *
                                  (static_cast<long double>(ket_left.spin_twice) + 1.0L);
    const long double denominator = (static_cast<long double>(bra_left.spin_twice) + 1.0L) *
                                    (static_cast<long double>(ket_right.spin_twice) + 1.0L);
    const double prefactor = static_cast<double>(std::sqrt(numerator / denominator)) * coefficient;
    return prefactor *
           mod_coupling(ket_left.spin_twice, std::abs(ket_left.spin_twice - ket_right.spin_twice),
                        ket_right.spin_twice, left_rank.two_rank, op.spin.two_rank,
                        right_rank.two_rank, bra_left.spin_twice,
                        std::abs(bra_left.spin_twice - bra_right.spin_twice), bra_right.spin_twice);
}

} // namespace detail
} // namespace vibemaquis

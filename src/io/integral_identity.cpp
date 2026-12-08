#include "io/integral_identity.hpp"
#include "base/fnv.hpp"

#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/support/checked_size.hpp"
#include "dmrg/support/errors.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vibemaquis::dmrg_detail {
namespace {

constexpr std::array<std::uint64_t, 4> fnv_seeds{vm::base::fnv_offset, 0x84222325cbf29ce4ULL,
                                                 0x9e3779b97f4a7c15ULL, 0xd6e8feb86659fd93ULL};
using vm::base::fnv_prime;

// Every pair (a, b), b <= a, in packed order: a ascending, then b ascending.
std::vector<std::pair<std::size_t, std::size_t>> packed_pairs(std::size_t n) {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(checked_npairs(n, "identity pair"));
    for (std::size_t a = 0U; a < n; ++a)
        for (std::size_t b = 0U; b <= a; ++b)
            pairs.emplace_back(a, b);
    return pairs;
}

class IdentityHash {
public:
    IdentityHash() : state_(fnv_seeds) {}

    void bytes(std::span<const std::byte> value) {
        for (const auto byte : value)
            for (auto& hash : state_) {
                hash ^= std::to_integer<std::uint8_t>(byte);
                hash *= fnv_prime;
            }
    }
    void u64(std::uint64_t value) {
        std::array<std::byte, 8> bytes{};
        for (unsigned shift = 0; shift < 64U; shift += 8U)
            bytes[shift / 8U] = static_cast<std::byte>((value >> shift) & 0xffU);
        this->bytes(bytes);
    }
    void i64(std::int64_t value) { u64(static_cast<std::uint64_t>(value)); }
    void f64(double value) {
        value = normalized_zero(value);
        u64(std::bit_cast<std::uint64_t>(value));
    }
    void string(std::string_view value) {
        u64(value.size());
        bytes(std::as_bytes(std::span(value.data(), value.size())));
    }
    std::string text() const {
        std::ostringstream out;
        out << std::hex << std::setfill('0');
        for (const auto value : state_)
            out << std::setw(16) << value;
        return out.str();
    }

private:
    std::array<std::uint64_t, 4> state_;
};

} // namespace

std::string integral_identity(const FcidumpData& integrals, std::string_view group_name,
                              int target_spin_twice, int target_irrep) {
    IdentityHash hash;
    hash.string(integral_identity_abi);
    hash.u64(integrals.norb);
    hash.i64(integrals.nelec);
    hash.i64(integrals.ms2);
    hash.i64(target_spin_twice);
    hash.string(group_name);
    hash.i64(target_irrep);
    hash.u64(integrals.orbsym.size());
    for (const auto irrep : integrals.orbsym)
        hash.u64(static_cast<std::uint64_t>(irrep));
    hash.f64(integrals.core_energy);
    // Pairs, then pairs of pairs, each in packed order.
    const auto pairs = packed_pairs(integrals.norb);
    for (const auto& [a, b] : pairs)
        hash.f64(integrals.one_body(b, a));
    (void)checked_npairs(pairs.size(), "identity pair-of-pair");
    for (std::size_t high = 0U; high < pairs.size(); ++high) {
        const auto [i, j] = pairs[high];
        for (std::size_t low = 0U; low <= high; ++low) {
            const auto [k, l] = pairs[low];
            hash.f64(integrals.two_body(i, j, k, l));
        }
    }
    return hash.text();
}

} // namespace vibemaquis::dmrg_detail

#include "dmrg/measurement/packed_rdm3_access.hpp"
#include "vibemaquis/dmrg.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using vibemaquis::PackedRDM3;

std::size_t brute_triples(std::size_t n) {
    std::size_t count = 0U;
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b <= a; ++b)
            count += b + 1U;
    return count;
}
} // namespace

TEST_CASE("packed 3-RDM size counts pair-sorted triples", "[packed_rdm3]") {
    for (std::size_t k = 0; k <= 6; ++k)
        REQUIRE(PackedRDM3::packed_size(k) == brute_triples(k * k));
    REQUIRE(PackedRDM3::packed_size(30) == std::size_t{900} * 901U * 902U / 6U);
}

TEST_CASE("packed 3-RDM offsets are pair-permutation invariant and dense", "[packed_rdm3]") {
    constexpr std::size_t k = 3;
    std::set<std::size_t> seen;
    for (std::size_t t = 0; t < k; ++t)
        for (std::size_t u = 0; u < k; ++u)
            for (std::size_t v = 0; v < k; ++v)
                for (std::size_t x = 0; x < k; ++x)
                    for (std::size_t y = 0; y < k; ++y)
                        for (std::size_t z = 0; z < k; ++z) {
                            const auto o = PackedRDM3::packed_offset(k, t, u, v, x, y, z);
                            REQUIRE(o < PackedRDM3::packed_size(k));
                            REQUIRE(o == PackedRDM3::packed_offset(k, v, x, t, u, y, z));
                            REQUIRE(o == PackedRDM3::packed_offset(k, y, z, v, x, t, u));
                            REQUIRE(o == PackedRDM3::packed_offset(k, t, u, y, z, v, x));
                            seen.insert(o);
                        }
    REQUIRE(seen.size() == PackedRDM3::packed_size(k));
    REQUIRE_THROWS_AS(PackedRDM3::packed_offset(k, 0, 0, 0, 0, 0, k), std::out_of_range);
}

TEST_CASE("packed 3-RDM element access and dense expansion agree", "[packed_rdm3]") {
    constexpr std::size_t k = 2;
    std::vector<double> values(PackedRDM3::packed_size(k));
    std::iota(values.begin(), values.end(), 1.0);
    const auto packed = vibemaquis::detail::PackedRDM3Access::make(std::move(values), k);
    REQUIRE(packed.valid());
    REQUIRE(packed.norbitals() == k);
    const auto tensor = packed.to_dense();
    REQUIRE(tensor.particle_rank() == 3U);
    REQUIRE(tensor.shape().size() == 6U);
    const auto dense = tensor.values();
    REQUIRE(dense.size() == std::size_t{64});
    std::size_t o = 0;
    for (std::size_t t = 0; t < k; ++t)
        for (std::size_t u = 0; u < k; ++u)
            for (std::size_t v = 0; v < k; ++v)
                for (std::size_t x = 0; x < k; ++x)
                    for (std::size_t y = 0; y < k; ++y)
                        for (std::size_t z = 0; z < k; ++z, ++o)
                            REQUIRE(dense[o] == packed(t, u, v, x, y, z));
    REQUIRE_THROWS_AS(vibemaquis::detail::PackedRDM3Access::make(std::vector<double>(3), k),
                      std::invalid_argument);
}

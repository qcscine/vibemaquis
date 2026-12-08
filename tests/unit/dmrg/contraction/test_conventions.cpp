#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/contraction/conventions.hpp"
#include "dmrg/hamiltonian/model.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cstddef>
#include <stdexcept>

namespace {

using namespace vibemaquis;
using Catch::Matchers::WithinULP;

struct AdjointFactorReference {
    int two_rank = 0;
    int source = 0;
    int target = 0;
    double left = 0.0;
    double right = 0.0;
};

// Exact (2.6') values derived from the storage maps (L) and (R) by
// tools/su2_local_oracle/generate_conventions.py.
constexpr auto adjoint_factor_reference = std::to_array<AdjointFactorReference>({
#include "adjoint_factor_reference.inc"
});

TEST_CASE("adjoint factor matches the derived reference on both sides",
          "[su2][boundary-route][adjoint-storage]") {
    std::size_t admissible = 0U;
    for (int two_rank = 0; two_rank <= 2; ++two_rank)
        for (int source = 0; source <= 32; ++source)
            for (int target = 0; target <= 32; ++target)
                admissible += triangle(source, two_rank, target) ? 1U : 0U;
    REQUIRE(adjoint_factor_reference.size() == admissible);
    for (const auto& entry : adjoint_factor_reference) {
        CAPTURE(entry.two_rank, entry.source, entry.target);
        const ReducedCharge source{entry.source, 0, PG{}};
        const ReducedCharge target{entry.target, 0, PG{}};
        REQUIRE_THAT(adjoint_factor(entry.two_rank, source, target, false),
                     WithinULP(entry.left, 1));
        REQUIRE_THAT(adjoint_factor(entry.two_rank, source, target, true),
                     WithinULP(entry.right, 1));
    }
}

TEST_CASE("adjoint keys carry the derived family scales",
          "[su2][boundary-route][adjoint-storage]") {
    using Family = OperatorFamily;
    for (const auto& entry : adjoint_scales)
        REQUIRE((entry.scale == 1.0 || entry.scale == -1.0));
    REQUIRE(adjoint_key({Family::annihilation, 3U}).scale == 1.0);
    for (const int rank : {0, 2}) {
        REQUIRE(adjoint_key({Family::annihilation_pair, 1U, 4U, rank}).scale == 1.0);
        REQUIRE(adjoint_key({Family::neutral_pair, 4U, 1U, rank}).scale == -1.0);
        REQUIRE_FALSE(adjoint_key({Family::neutral_pair, 1U, 4U, rank}).transposed);
        REQUIRE(adjoint_key({Family::pair_complement, 1U, 4U, rank, 2}).scale == 1.0);
        REQUIRE(adjoint_key({Family::pair_complement, 4U, 1U, rank, 0}).scale == -1.0);
    }
    // Coincident neutral members: the scalar is self-adjoint, the vector anti-self-adjoint.
    REQUIRE(adjoint_scale(0, true, 0) == 1.0);
    REQUIRE(adjoint_scale(0, true, 2) == -1.0);
    REQUIRE_THROWS_AS(adjoint_scale(2, true, 2), std::logic_error);
}

TEST_CASE("coincident pair members use generated local kinds", "[su2][boundary-route]") {
    const LocalAlgebra algebra(PG{});
    REQUIRE(onsite_pairs.size() == 4U);
    for (const auto& entry : onsite_pairs) {
        CAPTURE(entry.particle_delta, entry.two_rank);
        for (const bool right : {false, true}) {
            const auto& local = algebra[entry.kind(right)];
            REQUIRE(local.spin.two_rank == entry.two_rank);
            REQUIRE(local.spin.action == (right ? -entry.two_rank : entry.two_rank));
            REQUIRE(local.particle_delta == entry.particle_delta);
        }
        REQUIRE_THAT(entry.factor * entry.reciprocal, WithinULP(1.0, 1));
    }
    // A^1_pp vanishes: there is no coincident rank-one charge pair.
    REQUIRE_THROWS_AS(onsite_pair_member(2, 2), std::logic_error);
    REQUIRE(onsite_pair_member(0, 0).reciprocal == 0x1.6a09e667f3bcdp+0);
}

} // namespace

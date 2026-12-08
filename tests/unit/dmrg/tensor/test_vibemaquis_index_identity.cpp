#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/index_identity.hpp"

#include "dmrg/tensor/reduced_tensor.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <initializer_list>
#include <utility>

namespace {

using vibemaquis::PG;
using vibemaquis::ReducedIndex;
using vibemaquis::detail::same_index;

ReducedIndex
make_index(std::initializer_list<std::pair<vibemaquis::ReducedCharge, std::size_t>> sectors) {
    ReducedIndex result;
    for (const auto& [charge, dimension] : sectors)
        result.insert(charge, dimension);
    return result;
}

} // namespace

TEST_CASE("vibemaquis internal index identity is exact and ordered",
          "[vibemaquis][index-identity]") {
    SECTION("reduced indices compare every ordered charge and dimension") {
        const ReducedIndex empty;
        REQUIRE(same_index(empty, ReducedIndex{}));

        const auto single = make_index({{{1, 3, PG{5}}, 2U}});
        REQUIRE(same_index(single, make_index({{{1, 3, PG{5}}, 2U}})));
        REQUIRE_FALSE(same_index(single, ReducedIndex{}));
        REQUIRE_FALSE(same_index(single, make_index({{{1, 3, PG{5}}, 3U}})));
        REQUIRE_FALSE(same_index(single, make_index({{{2, 3, PG{5}}, 2U}})));
        REQUIRE_FALSE(same_index(single, make_index({{{1, 4, PG{5}}, 2U}})));
        REQUIRE_FALSE(same_index(single, make_index({{{1, 3, PG{6}}, 2U}})));

        const auto ordered =
            make_index({{{0, 2, PG{0}}, 4U}, {{1, 1, PG{3}}, 2U}, {{2, 2, PG{5}}, 7U}});
        const auto reverse_history =
            make_index({{{2, 2, PG{5}}, 7U}, {{1, 1, PG{3}}, 2U}, {{0, 2, PG{0}}, 4U}});
        REQUIRE(same_index(ordered, reverse_history));
        REQUIRE_FALSE(same_index(ordered, make_index({{{0, 2, PG{0}}, 4U}, {{1, 1, PG{3}}, 2U}})));
    }
}

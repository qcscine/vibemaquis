#include "dmrg/backend/member_products.hpp"
#include "dmrg/contraction/batched_boundary.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace vibemaquis;

TEST_CASE("plain member GEMM plans split oversized member extents and retain output stride",
          "[backend][gemm]") {
    for (const bool wide : {false, true}) {
        const std::uint64_t large = plan::max_gemm_extent + 1U;
        const std::uint64_t na = wide ? 1U : large, nb = wide ? large : 1U;
        const auto layout = [](std::uint64_t count) {
            BatchedLayout::ClassShape shape;
            for (std::uint64_t m = 0; m < count; ++m)
                shape.members.push_back({OperatorFamily::normal_scalar, 0U, m});
            shape.blocks.push_back({{}, {}, 1U, 1U});
            return BatchedLayout({shape});
        };
        const auto left = layout(na), right = layout(nb);
        std::vector<MemberPair> pairs;
        for (std::uint64_t m = 0; m < large; ++m)
            pairs.push_back({0U, std::uint32_t(wide ? 0U : m), 0U, std::uint32_t(wide ? m : 0U)});
        const std::array<std::uint64_t, 2> cuts{0U, right.elements()};
        const auto gram = plan_member_gram(left, pairs, right, cuts);
        REQUIRE(gram.products[0].size() == 2U);
        std::uint64_t area = 0U;
        for (const auto& p : gram.products[0]) {
            CHECK(p.na <= plan::max_gemm_extent);
            CHECK(p.nb <= plan::max_gemm_extent);
            CHECK(p.ldc == na);
            CHECK(p.e == 1U);
            CHECK(p.a + p.na <= na);
            CHECK(p.b + p.nb <= nb);
            CHECK(p.gram == p.a + p.b * na);
            area += p.na * p.nb;
        }
        CHECK(area == gram.gram_elements);
    }
}

namespace {

// Random classes over blocks keyed 0..8, each key's block the same shape in every layout.
BatchedLayout random_layout(std::mt19937& random,
                            const std::vector<std::array<std::size_t, 2>>& extent,
                            std::uint32_t family) {
    std::vector<BatchedLayout::ClassShape> shapes(1U + random() % 4U);
    for (std::size_t c = 0; c < shapes.size(); ++c) {
        for (std::size_t m = 0, n = 1U + random() % 4U; m < n; ++m)
            shapes[c].members.push_back({OperatorFamily::normal_scalar, family * 16U + c, m});
        for (std::size_t key = 0; key < extent.size(); ++key)
            if (random() % 2U == 0U)
                shapes[c].blocks.push_back(
                    {{static_cast<int>(key % 3U), static_cast<int>(key / 3U), {}},
                     {static_cast<int>(key / 3U), static_cast<int>(key % 3U), {}},
                     extent[key][0],
                     extent[key][1]});
    }
    return BatchedLayout(shapes);
}

std::vector<double> random_values(std::mt19937& random, const BatchedLayout& layout) {
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    std::vector<double> v(layout.elements());
    for (auto& x : v)
        x = value(random);
    return v;
}

// Cuts at random slab-column starts over `ranks`.
std::vector<std::uint64_t> random_cuts(std::mt19937& random, const BatchedLayout& layout,
                                       std::size_t ranks) {
    std::vector<std::uint64_t> starts;
    for (const auto& s : layout.slabs())
        for (std::size_t c = 0; c < s.cols; ++c)
            starts.push_back(s.offset + s.leading_dimension() * c);
    std::vector<std::uint64_t> cuts{0U};
    for (std::size_t r = 1; r < ranks; ++r)
        cuts.push_back(starts.empty() ? 0U : starts[random() % starts.size()]);
    cuts.push_back(layout.elements());
    std::sort(cuts.begin(), cuts.end());
    return cuts;
}

} // namespace

TEST_CASE("member inner products over column ranges on several ranks match direct sums",
          "[backend][rdm]") {
    std::mt19937 random(11U);
    for (int trial = 0; trial < 100; ++trial) {
        std::vector<std::array<std::size_t, 2>> extent(9);
        for (auto& e : extent)
            e = {random() % 4U, random() % 4U};
        const auto right = random_layout(random, extent, 0U);
        const std::array lefts{random_layout(random, extent, 1U),
                               random_layout(random, extent, 2U)};
        const auto right_values = random_values(random, right);
        const std::array left_values{random_values(random, lefts[0]),
                                     random_values(random, lefts[1])};
        std::array<std::vector<MemberPair>, 2> pairs;
        for (std::size_t l = 0; l < lefts.size(); ++l)
            for (int i = 0; i < 12; ++i) {
                const auto ca = std::uint32_t(random() % lefts[l].classes().size());
                const auto cb = std::uint32_t(random() % right.classes().size());
                pairs[l].push_back(
                    {ca, std::uint32_t(random() % lefts[l].classes()[ca].members.size()), cb,
                     std::uint32_t(random() % right.classes()[cb].members.size())});
            }
        for (const std::size_t ranks : {1U, 3U}) {
            const auto cuts = random_cuts(random, right, ranks);
            const auto copy = [](const std::vector<double>& from, const MemberGram::Part& part) {
                std::vector<double> to(part.elements);
                for (const auto& c : part.copies)
                    for (std::uint64_t col = 0; col < c.cols; ++col)
                        for (std::uint64_t i = 0; i < c.rows; ++i)
                            to[c.to + c.rows * col + i] = from[c.from + c.ld * col + i];
                return to;
            };
            for (std::size_t l = 0; l < lefts.size(); ++l) {
                const auto gram = plan_member_gram(lefts[l], pairs[l], right, cuts);
                std::vector<double> sums(gram.gram_elements, 0.0);
                for (std::size_t r = 0; r < ranks; ++r) {
                    const auto x = copy(left_values[l], gram.left[r]);
                    const auto y = copy(right_values, gram.right[r]);
                    for (const auto& p : gram.products[r])
                        for (std::uint64_t i = 0; i < p.na; ++i)
                            for (std::uint64_t j = 0; j < p.nb; ++j)
                                for (std::uint64_t e = 0; e < p.e; ++e)
                                    sums[p.gram + i + p.ldc * j] +=
                                        x[p.a + p.e * i + e] * y[p.b + p.e * j + e];
                }
                for (std::size_t i = 0; i < pairs[l].size(); ++i) {
                    const auto& p = pairs[l][i];
                    double expected = 0.0;
                    const auto& cls = lefts[l].classes()[p.a_class];
                    for (std::size_t q = 0; q < cls.blocks.size(); ++q) {
                        const auto& s = lefts[l].slab(p.a_class, q);
                        const auto other = right.find_block(p.b_class, s.source, s.target);
                        if (other == BatchedLayout::npos)
                            continue;
                        const auto a = lefts[l].offset(p.a_class, q, p.a_member);
                        const auto b = right.offset(p.b_class, other, p.b_member);
                        const auto lda = s.leading_dimension();
                        const auto ldb = right.slab(p.b_class, other).leading_dimension();
                        for (std::size_t col = 0; col < s.cols; ++col)
                            for (std::size_t row = 0; row < s.rows; ++row)
                                expected += left_values[l][a + lda * col + row] *
                                            right_values[b + ldb * col + row];
                    }
                    REQUIRE(std::abs(sums[gram.pair_entry[i]] - expected) <= 1e-12);
                }
            }
        }
    }
}

#include "catch2/catch_message.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/input_policy.hpp"
#include "generic_mpo_oracle.hpp"
#include "mpo.hpp"

#include "dmrg/tensor/reduced_tensor.hpp"
#include "io/fcidump.hpp"
#include "vibemaquis_dense_test_utils.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace api = vibemaquis;
namespace dense = vibemaquis_test;
namespace graph = vibemaquis::mpo_detail;

namespace {

constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
using String = std::vector<int>;
using Sop = std::map<String, double>;

std::size_t brute_matching(std::size_t left_nvertices, std::size_t right_nvertices,
                           std::span<const graph::SymbolicGraphEdge> edges) {
    std::vector<std::vector<std::size_t>> adjacency(left_nvertices);
    for (const auto edge : edges)
        adjacency.at(edge.left).push_back(edge.right);
    std::vector<bool> used(right_nvertices, false);
    const auto search = [&](auto&& self, std::size_t left) -> std::size_t {
        if (left == left_nvertices)
            return 0;
        std::size_t best = self(self, left + 1U);
        for (const auto right : adjacency[left]) {
            if (!used[right]) {
                used[right] = true;
                best = std::max(best, 1U + self(self, left + 1U));
                used[right] = false;
            }
        }
        return best;
    };
    return search(search, 0U);
}

std::size_t brute_cover(std::size_t left_nvertices, std::size_t right_nvertices,
                        std::span<const graph::SymbolicGraphEdge> edges) {
    const std::size_t vertices = left_nvertices + right_nvertices;
    std::size_t best = vertices + 1U;
    for (std::size_t mask = 0; mask < (std::size_t{1} << vertices); ++mask) {
        const auto count = static_cast<std::size_t>(std::popcount(mask));
        if (count >= best)
            continue;
        const bool covers = std::all_of(edges.begin(), edges.end(), [&](const auto edge) {
            return (mask & (std::size_t{1} << edge.left)) != 0U ||
                   (mask & (std::size_t{1} << (left_nvertices + edge.right))) != 0U;
        });
        if (covers)
            best = count;
    }
    return best;
}

void require_valid_graph_result(std::size_t left_nvertices, std::size_t right_nvertices,
                                std::span<const graph::SymbolicGraphEdge> edges) {
    const auto result = graph::minimum_vertex_cover(left_nvertices, right_nvertices, edges);
    REQUIRE(result.left_match.size() == left_nvertices);
    REQUIRE(result.right_match.size() == right_nvertices);
    std::size_t matching = 0;
    for (std::size_t left = 0; left < left_nvertices; ++left) {
        const auto right = result.left_match[left];
        if (right == none)
            continue;
        ++matching;
        REQUIRE(right < right_nvertices);
        REQUIRE(result.right_match[right] == left);
        REQUIRE(std::find(edges.begin(), edges.end(), graph::SymbolicGraphEdge{left, right}) !=
                edges.end());
    }
    for (std::size_t right = 0; right < right_nvertices; ++right) {
        const auto left = result.right_match[right];
        if (left == none)
            continue;
        REQUIRE(left < left_nvertices);
        REQUIRE(result.left_match[left] == right);
        REQUIRE(std::find(edges.begin(), edges.end(), graph::SymbolicGraphEdge{left, right}) !=
                edges.end());
    }
    for (const auto edge : edges)
        REQUIRE(
            (std::binary_search(result.left_cover.begin(), result.left_cover.end(), edge.left) ||
             std::binary_search(result.right_cover.begin(), result.right_cover.end(), edge.right)));
    REQUIRE(matching == brute_matching(left_nvertices, right_nvertices, edges));
    REQUIRE(matching == brute_cover(left_nvertices, right_nvertices, edges));
    REQUIRE(result.left_cover.size() + result.right_cover.size() == matching);
}

api::TaggedTerm term(double coefficient, std::initializer_list<api::LocalOperatorKind> kinds) {
    api::TaggedTerm result;
    result.coefficient = coefficient;
    std::size_t site = 0;
    for (const auto kind : kinds)
        result.factors[result.factor_count++] = {site++, kind, false};
    api::SpinDescriptor running{};
    for (std::size_t p = 0; p < result.factor_count; ++p) {
        running =
            api::couple(running, api::shared_local_algebra(api::PG{})[result.factors[p].kind].spin);
        result.bond_spins[p + 1U] = running;
    }
    return result;
}

std::uint64_t coefficient_order(double value) noexcept {
    constexpr std::uint64_t sign = std::uint64_t{1} << 63U;
    const auto bits = std::bit_cast<std::uint64_t>(value);
    return (bits & sign) != 0U ? ~bits : (bits ^ sign);
}

Sop canonical_sop(std::size_t nsites, std::span<const api::TaggedTerm> terms) {
    std::map<String, std::vector<double>> grouped;
    for (const auto& value : terms) {
        String key(nsites, static_cast<int>(api::LocalOperatorKind::identity));
        for (std::size_t site = 0; site < nsites; ++site)
            key.at(site) = static_cast<int>(api::factor_at(value, site).kind);
        grouped[key].push_back(value.coefficient);
    }
    Sop result;
    for (auto& [key, coefficients] : grouped) {
        std::sort(coefficients.begin(), coefficients.end(), [](double lhs, double rhs) {
            return coefficient_order(lhs) < coefficient_order(rhs);
        });
        double coefficient = 0.0;
        for (const double contribution : coefficients)
            coefficient += contribution;
        if (coefficient != 0.0)
            result.emplace(key, coefficient);
    }
    return result;
}

Sop expand_mpo(const api::TaggedMpo& mpo) {
    using PathKey = std::pair<std::size_t, String>;
    std::map<PathKey, double> paths{{{0U, {}}, 1.0}};
    for (const auto& tensor : mpo.tensors) {
        std::map<PathKey, double> next;
        for (const auto& [path, amplitude] : paths) {
            for (const auto& entry : tensor.entries) {
                if (entry.left != path.first)
                    continue;
                auto string = path.second;
                string.push_back(static_cast<int>(entry.kind));
                next[{entry.right, std::move(string)}] += amplitude * entry.coefficient;
            }
        }
        paths = std::move(next);
    }
    Sop result;
    for (const auto& [path, amplitude] : paths) {
        REQUIRE(path.first == 0U);
        result[path.second] += amplitude;
    }
    for (auto it = result.begin(); it != result.end();) {
        if (it->second == 0.0)
            it = result.erase(it);
        else
            ++it;
    }
    return result;
}

std::vector<std::size_t> bond_dimensions(const api::TaggedMpo& mpo) {
    REQUIRE_FALSE(mpo.tensors.empty());
    for (std::size_t site = 1U; site < mpo.tensors.size(); ++site) {
        REQUIRE(mpo.tensors[site - 1U].right_dimension() == mpo.tensors[site].left_dimension());
        REQUIRE(mpo.tensors[site - 1U].right_spins == mpo.tensors[site].left_spins);
    }
    const auto result = mpo.bond_dimensions();
    REQUIRE(result.size() == mpo.nsites + 1U);
    REQUIRE(result.front() == 1U);
    REQUIRE(result.back() == 1U);
    return result;
}

void require_same_mpo(const api::TaggedMpo& lhs, const api::TaggedMpo& rhs) {
    REQUIRE(lhs.nsites == rhs.nsites);
    REQUIRE(lhs.tensors.size() == rhs.tensors.size());
    for (std::size_t site = 0; site < lhs.tensors.size(); ++site) {
        const auto& a = lhs.tensors[site];
        const auto& b = rhs.tensors[site];
        REQUIRE(a.left_spins == b.left_spins);
        REQUIRE(a.right_spins == b.right_spins);
        REQUIRE(a.entries.size() == b.entries.size());
        for (std::size_t edge = 0; edge < a.entries.size(); ++edge)
            REQUIRE(std::tie(a.entries[edge].left, a.entries[edge].right, a.entries[edge].kind,
                             a.entries[edge].coefficient) ==
                    std::tie(b.entries[edge].left, b.entries[edge].right, b.entries[edge].kind,
                             b.entries[edge].coefficient));
    }
}

void require_spin_invariants(const api::TaggedMpo& mpo) {
    const api::LocalAlgebra algebra{api::PG{0}};
    for (const auto& tensor : mpo.tensors) {
        for (const auto& entry : tensor.entries) {
            REQUIRE(entry.left < tensor.left_dimension());
            REQUIRE(entry.right < tensor.right_dimension());
            REQUIRE(api::couple(tensor.left_spins[entry.left], algebra[entry.kind].spin) ==
                    tensor.right_spins[entry.right]);
        }
    }
}

struct QualifiedSuffix {
    api::SpinDescriptor spin;
    String suffix;

    friend bool operator<(const QualifiedSuffix& lhs, const QualifiedSuffix& rhs) {
        return std::tie(lhs.spin.two_rank, lhs.spin.action, lhs.suffix) <
               std::tie(rhs.spin.two_rank, rhs.spin.action, rhs.suffix);
    }
};

std::vector<std::size_t> independent_cover_dimensions(std::size_t nsites,
                                                      std::span<const api::TaggedTerm> terms) {
    const auto sop = canonical_sop(nsites, terms);
    std::vector<std::size_t> dimensions{1U};
    const api::LocalAlgebra algebra{vibemaquis::PG{0}};
    for (std::size_t cut = 1; cut < nsites; ++cut) {
        std::map<String, std::size_t> rows;
        std::map<QualifiedSuffix, std::size_t> columns;
        std::vector<graph::SymbolicGraphEdge> edges;
        for (const auto& [string, coefficient] : sop) {
            (void)coefficient;
            String prefix(string.begin(), string.begin() + static_cast<std::ptrdiff_t>(cut));
            String suffix(string.begin() + static_cast<std::ptrdiff_t>(cut), string.end());
            api::SpinDescriptor spin{0, 0};
            for (const auto kind : prefix)
                spin = api::couple(spin, algebra[static_cast<api::LocalOperatorKind>(kind)].spin);
            const auto [row, row_new] = rows.try_emplace(prefix, rows.size());
            const auto [column, column_new] =
                columns.try_emplace(QualifiedSuffix{spin, suffix}, columns.size());
            (void)row_new;
            (void)column_new;
            edges.push_back({row->second, column->second});
        }
        std::sort(edges.begin(), edges.end(), [](auto lhs, auto rhs) {
            return std::tie(lhs.left, lhs.right) < std::tie(rhs.left, rhs.right);
        });
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        const auto cover = graph::minimum_vertex_cover(rows.size(), columns.size(), edges);
        dimensions.push_back(cover.left_cover.size() + cover.right_cover.size());
    }
    dimensions.push_back(1U);
    return dimensions;
}

void require_vector_not_larger(std::span<const std::size_t> candidate,
                               std::span<const std::size_t> baseline) {
    REQUIRE(candidate.size() == baseline.size());
    for (std::size_t cut = 0; cut < candidate.size(); ++cut) {
        CAPTURE(cut, candidate[cut], baseline[cut]);
        REQUIRE(candidate[cut] <= baseline[cut]);
    }
}

} // namespace

TEST_CASE("vibemaquis Hopcroft-Karp and Konig cover exhaust small bipartite graphs",
          "[vibemaquis][mpo][graph]") {
    for (std::size_t left = 0; left <= 3U; ++left) {
        for (std::size_t right = 0; right <= 3U; ++right) {
            const std::size_t possible = left * right;
            for (std::size_t mask = 0; mask < (std::size_t{1} << possible); ++mask) {
                std::vector<graph::SymbolicGraphEdge> edges;
                for (std::size_t edge = 0; edge < possible; ++edge)
                    if ((mask & (std::size_t{1} << edge)) != 0U)
                        edges.push_back({edge / right, edge % right});
                CAPTURE(left, right, mask);
                require_valid_graph_result(left, right, edges);
            }
        }
    }
}

TEST_CASE("vibemaquis graph cover handles disconnected degeneracy and shuffled input",
          "[vibemaquis][mpo][graph][determinism]") {
    std::vector<graph::SymbolicGraphEdge> edges{
        {0, 0}, {0, 1}, {1, 0}, {1, 1}, // multiple maximum matchings/covers
        {2, 3}, {3, 2}, {4, 2},         // disconnected path; vertex 5 isolated
        {0, 0},                         // duplicate insertion is immaterial
    };
    const auto expected = graph::minimum_vertex_cover(6, 5, edges);
    std::mt19937 random(2020084118U);
    for (int repeat = 0; repeat < 20; ++repeat) {
        std::shuffle(edges.begin(), edges.end(), random);
        const auto actual = graph::minimum_vertex_cover(6, 5, edges);
        REQUIRE(actual.left_match == expected.left_match);
        REQUIRE(actual.right_match == expected.right_match);
        REQUIRE(actual.left_cover == expected.left_cover);
        REQUIRE(actual.right_cover == expected.right_cover);
        require_valid_graph_result(6, 5, edges);
    }
    for (int sample = 0; sample < 24; ++sample) {
        std::vector<graph::SymbolicGraphEdge> varied;
        for (std::size_t left = 0; left < 6U; ++left)
            for (std::size_t right = 0; right < 6U; ++right)
                if ((random() & 3U) == 0U)
                    varied.push_back({left, right});
        CAPTURE(sample, varied.size());
        require_valid_graph_result(6, 6, varied);
    }
    REQUIRE_THROWS_AS(graph::minimum_vertex_cover(1, 1, std::array{graph::SymbolicGraphEdge{1, 0}}),
                      std::out_of_range);
    REQUIRE_THROWS_AS(graph::minimum_vertex_cover(1, 1, std::array{graph::SymbolicGraphEdge{0, 1}}),
                      std::out_of_range);
}

TEST_CASE("vibemaquis symbolic residual factorization reconstructs complementary sums",
          "[vibemaquis][mpo][symbolic][bond-dimensions]") {
    using K = api::LocalOperatorKind;
    std::vector<api::TaggedTerm> terms{
        term(2.0, {K::count, K::identity, K::fill}),
        term(-3.0, {K::double_occupancy, K::identity, K::fill}),
        term(4.0, {K::identity_full, K::count, K::fill}),
        term(0.75, {K::count, K::identity, K::identity}),
        term(-1.25, {K::count, K::count_fill, K::identity}),
        term(5.0, {K::flip_flat, K::identity, K::identity}),
        term(-5.0, {K::flip_flat, K::identity, K::identity}), // exact cancellation
    };
    const auto expected = canonical_sop(3, terms);
    const auto mpo = api::build_mpo(3, terms);
    REQUIRE(expand_mpo(mpo) == expected);
    REQUIRE(bond_dimensions(mpo) == independent_cover_dimensions(3, terms));

    const auto& reference = mpo;
    std::reverse(terms.begin(), terms.end());
    const auto shuffled = api::build_mpo(3, terms);
    REQUIRE(expand_mpo(shuffled) == expected);
    REQUIRE(bond_dimensions(shuffled) == bond_dimensions(reference));
    require_same_mpo(shuffled, reference);
}

TEST_CASE("vibemaquis duplicate coefficient aggregation is permutation stable under cancellation",
          "[vibemaquis][mpo][symbolic][determinism][cancellation]") {
    using K = api::LocalOperatorKind;
    std::vector<api::TaggedTerm> terms{
        term(1.0e16, {K::count, K::identity, K::count}),
        term(-1.0e16, {K::count, K::identity, K::count}),
        term(1.0, {K::count, K::identity, K::count}),
        term(0.5, {K::double_occupancy, K::identity, K::double_occupancy}),
    };
    const auto expected = canonical_sop(3, terms);
    const auto reference = api::build_mpo(3, terms);
    const auto dimensions = bond_dimensions(reference);
    REQUIRE(expand_mpo(reference) == expected);

    std::array<std::size_t, 3> order{0U, 1U, 2U};
    do {
        std::vector<api::TaggedTerm> permuted{terms[order[0]], terms[order[1]], terms[order[2]],
                                              terms[3]};
        const auto actual = api::build_mpo(3, permuted);
        REQUIRE(canonical_sop(3, permuted) == expected);
        REQUIRE(expand_mpo(actual) == expected);
        REQUIRE(bond_dimensions(actual) == dimensions);
        require_same_mpo(actual, reference);
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("vibemaquis seeded varied-length lowered corpus is exact stable and cover minimal",
          "[vibemaquis][mpo][symbolic][corpus][point-group]") {
    std::mt19937 random(153084118U);
    const auto verify = [&](std::span<const api::PG> irreps,
                            std::span<const api::IntegralRecord> records, int sample) {
        auto terms = api::lower_integrals(irreps.size(), irreps, records);
        auto cancellation =
            api::lower_one_body(irreps.size(), irreps, static_cast<int>(irreps.size() - 1U),
                                static_cast<int>(irreps.size() - 1U), 0.375);
        REQUIRE(cancellation.size() == 1U);
        terms.push_back(cancellation.front());
        cancellation.front().coefficient = -cancellation.front().coefficient;
        terms.push_back(cancellation.front());

        const auto expected_sop = canonical_sop(irreps.size(), terms);
        const auto reference = api::build_mpo(irreps.size(), terms);
        const auto dimensions = bond_dimensions(reference);
        CAPTURE(sample, irreps.size(), records.size(), terms.size(), expected_sop.size(),
                dimensions);
        REQUIRE(expand_mpo(reference) == expected_sop);
        REQUIRE(dimensions == independent_cover_dimensions(irreps.size(), terms));
        require_spin_invariants(reference);
        REQUIRE(dense::max_difference(dense::dense_mpo(irreps, reference),
                                      dense::dense_second_quantized(irreps.size(), records)) <=
                1.0e-12);

        for (int permutation = 0; permutation < 4; ++permutation) {
            std::shuffle(terms.begin(), terms.end(), random);
            const auto actual = api::build_mpo(irreps.size(), terms);
            REQUIRE(canonical_sop(irreps.size(), terms) == expected_sop);
            REQUIRE(expand_mpo(actual) == expected_sop);
            REQUIRE(bond_dimensions(actual) == dimensions);
            REQUIRE(dimensions == independent_cover_dimensions(irreps.size(), terms));
            require_spin_invariants(actual);
            require_same_mpo(actual, reference);
        }
    };

    std::uniform_real_distribution<double> coefficient(-0.8, 0.8);
    for (std::size_t nsites = 2U; nsites <= 5U; ++nsites) {
        const std::vector<api::PG> irreps(nsites, api::PG{0});
        const int last = static_cast<int>(nsites - 1U);
        const int middle = static_cast<int>(nsites / 2U);
        std::vector<api::IntegralRecord> records{
            {{-1, -1, -1, -1}, coefficient(random)},
            {{0, 0, -1, -1}, coefficient(random)},
            {{last, 0, -1, -1}, coefficient(random)},
            {{last, middle, middle, 0}, coefficient(random)},
            {{last, 0, last, 0}, coefficient(random)},
        };
        if (nsites >= 3U)
            records.push_back({{last, last - 1, 1, 0}, coefficient(random)});
        verify(irreps, records, static_cast<int>(nsites));
    }

    // Mixed D2h labels retain only symmetry-allowed lowered strings. This case
    // checks their dense action and every graph-derived cut dimension together.
    const std::array<api::PG, 4> mixed_irreps{api::PG{0}, api::PG{1}, api::PG{2}, api::PG{3}};
    const std::array<api::IntegralRecord, 7> mixed_records{
        api::IntegralRecord{{-1, -1, -1, -1}, 0.13}, api::IntegralRecord{{0, 0, -1, -1}, -0.29},
        api::IntegralRecord{{3, 3, -1, -1}, 0.17},   api::IntegralRecord{{3, 2, 1, 0}, 0.37},
        api::IntegralRecord{{2, 1, 2, 1}, -0.23},    api::IntegralRecord{{3, 0, 3, 0}, 0.19},
        api::IntegralRecord{{2, 0, 2, 0}, -0.31},
    };
    verify(mixed_irreps, mixed_records, 100);
}

TEST_CASE("vibemaquis symbolic MPO has conventional zero and one-site boundaries",
          "[vibemaquis][mpo][symbolic][bond-dimensions][zero]") {
    const auto zero = api::build_mpo(3, {});
    REQUIRE(bond_dimensions(zero) == std::vector<std::size_t>{1, 1, 1, 1});
    REQUIRE(std::all_of(zero.tensors.begin(), zero.tensors.end(),
                        [](const auto& tensor) { return tensor.entries.empty(); }));

    using K = api::LocalOperatorKind;
    const std::array one_term{term(-2.5, {K::count})};
    const auto one = api::build_mpo(1, one_term);
    REQUIRE(bond_dimensions(one) == std::vector<std::size_t>{1, 1});
    REQUIRE(expand_mpo(one) == canonical_sop(1, one_term));
}

TEST_CASE("vibemaquis retained CAS symbolic vectors equal covers and improve baseline",
          "[vibemaquis][mpo][symbolic][bond-dimensions][cas-vectors]") {
    struct Case {
        const char* file;
        std::vector<std::size_t> order;
        std::vector<std::size_t> expected;
        std::vector<std::size_t> old;
    };
    const std::array cases{
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas44.fcidump",
             {},
             {1, 6, 10, 6, 1},
             {1, 8, 23, 8, 1}},
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas44.fcidump",
             {0, 2, 1, 3},
             {1, 6, 10, 6, 1},
             {1, 8, 23, 8, 1}},
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas66.fcidump",
             {},
             {1, 8, 22, 38, 22, 8, 1},
             {1, 8, 27, 52, 27, 8, 1}},
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas88.fcidump",
             {},
             {1, 10, 26, 50, 82, 46, 24, 10, 1},
             {1, 10, 43, 98, 165, 72, 35, 10, 1}},
    };
    for (const auto& test : cases) {
        auto parsed = api::dmrg_detail::parse_fcidump_file(test.file);
        REQUIRE(std::all_of(parsed.integrals.orbsym.begin(), parsed.integrals.orbsym.end(),
                            [](int irrep) { return irrep == 1; }));
        if (!test.order.empty())
            parsed.integrals =
                api::dmrg_detail::permute_integrals(std::move(parsed.integrals), test.order);
        REQUIRE(std::all_of(parsed.integrals.orbsym.begin(), parsed.integrals.orbsym.end(),
                            [](int irrep) { return irrep == 1; }));
        // These retained inputs declare ORBSYM=1 throughout. This is the exact
        // post-parser C1 support used by lowering; no magnitude cutoff is applied.
        const std::vector<vibemaquis::PG> irreps(parsed.integrals.norb, vibemaquis::PG{0});
        const auto terms = api::lower_integrals(parsed.integrals, irreps);
        const auto support = canonical_sop(irreps.size(), terms).size();
        const auto actual = bond_dimensions(api::build_mpo(irreps.size(), terms));
        CAPTURE(test.file, test.order, terms.size(), support, actual);
        REQUIRE(actual == test.expected);
        REQUIRE(actual == independent_cover_dimensions(irreps.size(), terms));
        require_vector_not_larger(actual, test.old);
    }
}

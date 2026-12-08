#include "catch2/catch_message.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/su2/fusion.hpp"
#include "dmrg/measurement/su2_rdm_operator.hpp"

#include "vibemaquis_dense_test_utils.hpp"
#include "vibemaquis_su2_test_oracles.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace api = vibemaquis;
namespace sr = vibemaquis::su2_rdm;
namespace oracle = vibemaquis::su2_test;

namespace {

struct ActionResult {
    std::size_t state;
    int sign;
};

bool ladder(std::size_t state, std::size_t mode, bool create, ActionResult& out) {
    const bool occupied = ((state >> mode) & 1U) != 0U;
    if (occupied == create)
        return false;
    const int sign = (std::popcount(state & ((std::size_t{1} << mode) - 1U)) & 1U) ? -1 : 1;
    out = {create ? state | (std::size_t{1} << mode) : state & ~(std::size_t{1} << mode), sign};
    return true;
}

bool apply_state(std::span<const sr::OperatorLeaf> leaves, std::span<const int> raw_spin,
                 std::size_t source, ActionResult& result) {
    std::size_t state = source;
    int sign = 1;
    for (std::size_t reverse = leaves.size(); reverse != 0U; --reverse) {
        const auto& leaf = leaves[reverse - 1U];
        const std::size_t mode = 2U * leaf.site + (raw_spin[reverse - 1U] < 0 ? 1U : 0U);
        ActionResult next{};
        if (!ladder(state, mode, leaf.action == sr::LeafAction::create, next))
            return false;
        state = next.state;
        sign *= next.sign;
    }
    result = {state, sign};
    return true;
}

std::vector<double> direct_action(const sr::BoundedOperator& word, std::size_t source,
                                  std::size_t dimension) {
    const std::size_t assignments = std::size_t{1} << word.particle_rank;
    std::vector<double> value(dimension);
    std::array<int, sr::max_leaves> spin{};
    for (std::size_t assignment = 0; assignment < assignments; ++assignment) {
        for (std::size_t pair = 0; pair < word.particle_rank; ++pair)
            spin[pair] = ((assignment >> pair) & 1U) ? -1 : +1;
        for (std::size_t reverse = 0; reverse < word.particle_rank; ++reverse) {
            const auto pair = word.particle_rank - 1U - reverse;
            spin[word.particle_rank + reverse] = spin[pair];
        }
        ActionResult result{};
        if (apply_state(std::span(word.leaves.data(), word.nleaves),
                        std::span(spin.data(), word.nleaves), source, result))
            value[result.state] += result.sign;
    }
    return value;
}

std::map<std::size_t, double> direct_action_sparse(const sr::BoundedOperator& word,
                                                   std::size_t source) {
    std::map<std::size_t, double> result;
    const std::size_t assignments = std::size_t{1} << word.particle_rank;
    std::array<int, sr::max_leaves> spin{};
    for (std::size_t assignment = 0; assignment < assignments; ++assignment) {
        for (std::size_t pair = 0; pair < word.particle_rank; ++pair)
            spin[pair] = ((assignment >> pair) & 1U) ? -1 : +1;
        for (std::size_t reverse = 0; reverse < word.particle_rank; ++reverse) {
            const auto pair = word.particle_rank - 1U - reverse;
            spin[word.particle_rank + reverse] = spin[pair];
        }
        ActionResult action{};
        if (apply_state(std::span(word.leaves.data(), word.nleaves),
                        std::span(spin.data(), word.nleaves), source, action))
            result[action.state] += action.sign;
    }
    for (auto it = result.begin(); it != result.end();)
        if (it->second == 0.0)
            it = result.erase(it);
        else
            ++it;
    return result;
}

std::vector<std::size_t> capable_sources(const sr::BoundedOperator& word) {
    std::vector<std::size_t> result;
    const std::size_t assignments = std::size_t{1} << word.particle_rank;
    for (std::size_t assignment = 0; assignment < assignments; ++assignment) {
        std::array<int, sr::max_leaves> spin{};
        for (std::size_t pair = 0; pair < word.particle_rank; ++pair)
            spin[pair] = ((assignment >> pair) & 1U) ? -1 : +1;
        for (std::size_t reverse = 0; reverse < word.particle_rank; ++reverse) {
            const auto pair = word.particle_rank - 1U - reverse;
            spin[word.particle_rank + reverse] = spin[pair];
        }
        const auto maximum_site =
            std::max_element(word.leaves.begin(), word.leaves.begin() + word.nleaves,
                             [](const auto& lhs, const auto& rhs) { return lhs.site < rhs.site; })
                ->site;
        std::vector<int> occupation(2U * (maximum_site + 1U), -1);
        std::vector<int> initial(occupation.size(), 0);
        bool possible = true;
        for (std::size_t reverse = word.nleaves; reverse != 0U; --reverse) {
            const auto position = reverse - 1U;
            const auto& leaf = word.leaves[position];
            const auto mode = 2U * leaf.site + (spin[position] < 0 ? 1U : 0U);
            const int required = leaf.action == sr::LeafAction::create ? 0 : 1;
            if (occupation[mode] == -1) {
                occupation[mode] = required;
                initial[mode] = required;
            } else if (occupation[mode] != required) {
                possible = false;
                break;
            }
            occupation[mode] = 1 - required;
        }
        if (!possible)
            continue;
        std::size_t source = 0U;
        for (std::size_t mode = 0; mode < initial.size(); ++mode)
            if (initial[mode] == 1)
                source |= std::size_t{1} << mode;
        result.push_back(source);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    if (result.empty())
        result.push_back(0U);
    return result;
}

double direct_element(const sr::BoundedOperator& word, std::size_t source, std::size_t target) {
    const auto dimension =
        std::size_t{1} << (2U *
                           (1U + std::max_element(
                                     word.leaves.begin(), word.leaves.begin() + word.nleaves,
                                     [](const auto& a, const auto& b) { return a.site < b.site; })
                                     ->site));
    return direct_action(word, source, dimension)[target];
}

std::map<std::size_t, double> execute_compiled_factors_sparse(const sr::CompiledOperator& compiled,
                                                              std::size_t source) {
    std::map<std::size_t, double> result;
    for (std::size_t term_index = 0; term_index < compiled.nterms; ++term_index) {
        const auto& term = compiled.terms[term_index];
        std::map<std::pair<std::size_t, int>, double> states;
        states[{source, 0}] = term.coefficient;
        for (std::size_t factor_index = 0; factor_index < term.nfactors; ++factor_index) {
            const auto& factor = term.factors[factor_index];
            std::map<std::pair<std::size_t, int>, double> next;
            if (factor.local_word < 0) {
                REQUIRE(factor.explicit_carrier);
                REQUIRE(factor.particle_delta == 0);
                REQUIRE(factor.point_group_delta == api::PG{});
                REQUIRE(factor.grade == 0U);
                REQUIRE(factor.incoming_spin_twice == factor.outgoing_spin_twice);
                for (const auto& [key, coefficient] : states) {
                    double carrier = 1.0;
                    if (factor.carrier == api::LocalOperatorKind::fill) {
                        for (std::size_t run = 0; run < factor.run_length; ++run) {
                            const auto occupation = (key.first >> (2U * (factor.site + run))) & 3U;
                            if (occupation == 1U || occupation == 2U)
                                carrier = -carrier;
                        }
                    } else {
                        REQUIRE((factor.carrier == api::LocalOperatorKind::identity ||
                                 factor.carrier == api::LocalOperatorKind::identity_full));
                    }
                    next[key] += coefficient * carrier;
                }
            } else {
                REQUIRE_FALSE(factor.explicit_carrier);
                REQUIRE(factor.run_length == 1U);
                REQUIRE(factor.carrier == api::LocalOperatorKind::identity);
                const auto& local = term.local_words[static_cast<std::size_t>(factor.local_word)];
                REQUIRE(local.site == factor.site);
                REQUIRE(local.incoming_spin_twice == factor.incoming_spin_twice);
                REQUIRE(local.outgoing_spin_twice == factor.outgoing_spin_twice);
                REQUIRE(local.point_group_delta == factor.point_group_delta);
                REQUIRE(local.particle_delta == factor.particle_delta);
                REQUIRE(local.grade == factor.grade);
                for (const auto& [key, coefficient] : states) {
                    if (key.second < -local.incoming_spin_twice ||
                        key.second > local.incoming_spin_twice)
                        continue;
                    const auto local_source = (key.first >> (2U * local.site)) & 3U;
                    for (std::size_t reduced = 0; reduced < local.nreductions; ++reduced) {
                        const auto& reduction = local.reductions[reduced];
                        for (std::size_t component_index = 0;
                             component_index < oracle::generated_local_ncomponents();
                             ++component_index) {
                            const auto component =
                                oracle::generated_local_component(component_index);
                            if (component.family != reduction.family)
                                continue;
                            const int outgoing_m = key.second + component.two_q;
                            const double coupling = vibemaquis_test::clebsch_gordan(
                                local.incoming_spin_twice, key.second, component.two_rank,
                                component.two_q, local.outgoing_spin_twice, outgoing_m);
                            if (coupling == 0.0)
                                continue;
                            for (std::size_t local_target = 0; local_target < 4U; ++local_target) {
                                const double matrix =
                                    component.matrix[4U * local_target + local_source];
                                if (matrix == 0.0)
                                    continue;
                                const auto target =
                                    (key.first & ~(std::size_t{3} << (2U * local.site))) |
                                    (local_target << (2U * local.site));
                                next[{target, outgoing_m}] +=
                                    coefficient * reduction.coefficient * coupling * matrix;
                            }
                        }
                    }
                }
            }
            states = std::move(next);
        }
        for (const auto& [key, coefficient] : states)
            if (key.second == 0)
                result[key.first] += coefficient;
    }
    for (auto it = result.begin(); it != result.end();)
        if (std::abs(it->second) < 1e-14)
            it = result.erase(it);
        else
            ++it;
    return result;
}

std::vector<double> execute_compiled_factors(const sr::CompiledOperator& compiled,
                                             std::size_t source, std::size_t dimension) {
    std::vector<double> result(dimension);
    for (const auto& [target, coefficient] : execute_compiled_factors_sparse(compiled, source))
        result[target] = coefficient;
    return result;
}

double compiled_element(const sr::BoundedOperator& word, const sr::CompiledOperator& compiled,
                        std::size_t source, std::size_t target) {
    const auto dimension =
        std::size_t{1} << (2U *
                           (1U + std::max_element(
                                     word.leaves.begin(), word.leaves.begin() + word.nleaves,
                                     [](const auto& a, const auto& b) { return a.site < b.site; })
                                     ->site));
    return execute_compiled_factors(compiled, source, dimension)[target];
}

int prefix_spin(const sr::FusionTree& tree, std::size_t count) {
    if (count == 0U)
        return 0;
    if (count == 1U)
        return 1;
    return tree.internal[count - 2U];
}

bool compiled_metadata_matches_word(const sr::CompiledOperator& compiled,
                                    const sr::BoundedOperator& word) {
    std::array<std::uint8_t, sr::max_leaves> order{};
    std::iota(order.begin(), order.begin() + word.nleaves, std::uint8_t{0});
    std::stable_sort(order.begin(), order.begin() + word.nleaves, [&](auto lhs, auto rhs) {
        return word.leaves[lhs].site < word.leaves[rhs].site;
    });
    for (std::size_t term_index = 0; term_index < compiled.nterms; ++term_index) {
        const auto& term = compiled.terms[term_index];
        const auto tree = sr::scalar_tree(word.particle_rank, term.scalar_channel);
        std::size_t position = 0U;
        for (std::size_t local_index = 0; local_index < term.nlocal_words; ++local_index) {
            const auto& local = term.local_words[local_index];
            const auto begin = position;
            api::PG pg{};
            int particle_delta = 0;
            unsigned grade = 0U;
            while (position < word.nleaves && word.leaves[order[position]].site == local.site) {
                const auto& leaf = word.leaves[order[position++]];
                pg = pg + leaf.orbital_irrep;
                particle_delta += leaf.action == sr::LeafAction::create ? 1 : -1;
                grade ^= 1U;
            }
            if (local.point_group_delta != pg || local.particle_delta != particle_delta ||
                local.grade != grade || local.incoming_spin_twice != prefix_spin(tree, begin) ||
                local.outgoing_spin_twice != prefix_spin(tree, position))
                return false;
            bool factor_found = false;
            for (std::size_t factor_index = 0; factor_index < term.nfactors; ++factor_index) {
                const auto& factor = term.factors[factor_index];
                if (factor.local_word != static_cast<std::int8_t>(local_index))
                    continue;
                factor_found = factor.point_group_delta == pg &&
                               factor.particle_delta == particle_delta && factor.grade == grade &&
                               factor.incoming_spin_twice == prefix_spin(tree, begin) &&
                               factor.outgoing_spin_twice == prefix_spin(tree, position);
            }
            if (!factor_found)
                return false;
        }
        if (position != word.nleaves)
            return false;
    }
    return true;
}

void validate_factor_flow(const sr::CompiledOperator& compiled, const sr::BoundedOperator& word) {
    REQUIRE(compiled.particle_rank == word.particle_rank);
    REQUIRE(compiled_metadata_matches_word(compiled, word));
    std::array<std::uint8_t, sr::max_leaves> order{};
    std::iota(order.begin(), order.begin() + word.nleaves, std::uint8_t{0});
    std::stable_sort(order.begin(), order.begin() + word.nleaves, [&](auto lhs, auto rhs) {
        return word.leaves[lhs].site < word.leaves[rhs].site;
    });
    for (std::size_t term_index = 0; term_index < compiled.nterms; ++term_index) {
        const auto& term = compiled.terms[term_index];
        const auto tree = sr::scalar_tree(word.particle_rank, term.scalar_channel);
        std::size_t position = 0U;
        unsigned processed_grade = word.nleaves & 1U;
        for (std::size_t local_index = 0; local_index < term.nlocal_words; ++local_index) {
            const auto& local = term.local_words[local_index];
            REQUIRE(position < word.nleaves);
            REQUIRE(local.site == word.leaves[order[position]].site);
            const auto begin = position;
            api::PG expected_pg{};
            int expected_particle_delta = 0;
            while (position < word.nleaves && word.leaves[order[position]].site == local.site) {
                const auto& leaf = word.leaves[order[position]];
                const auto offset = position - begin;
                expected_pg = expected_pg + leaf.orbital_irrep;
                expected_particle_delta += leaf.action == sr::LeafAction::create ? 1 : -1;
                REQUIRE(local.written_ordinals[offset] == leaf.written_ordinal);
                REQUIRE(local.actions[offset] == leaf.action);
                REQUIRE(local.internal_path[offset] == prefix_spin(tree, position + 1U));
                ++position;
            }
            REQUIRE(local.nleaves == position - begin);
            REQUIRE(local.point_group_delta == expected_pg);
            REQUIRE(local.particle_delta == expected_particle_delta);
            REQUIRE(local.grade == (local.nleaves & 1U));
            REQUIRE(local.incoming_spin_twice == prefix_spin(tree, begin));
            REQUIRE(local.outgoing_spin_twice == prefix_spin(tree, position));
            processed_grade ^= local.grade;
            REQUIRE(local.source_parity == (processed_grade != 0U));
        }
        REQUIRE(position == word.nleaves);

        std::size_t factor_index = 0U;
        unsigned remaining_grade = word.nleaves & 1U;
        for (std::size_t local_index = 0; local_index < term.nlocal_words; ++local_index) {
            const auto& local = term.local_words[local_index];
            remaining_grade ^= local.grade;
            REQUIRE(factor_index < term.nfactors);
            const auto& factor = term.factors[factor_index++];
            REQUIRE_FALSE(factor.explicit_carrier);
            REQUIRE(factor.local_word == static_cast<std::int8_t>(local_index));
            REQUIRE(factor.site == local.site);
            REQUIRE(factor.run_length == 1U);
            REQUIRE(factor.incoming_spin_twice == local.incoming_spin_twice);
            REQUIRE(factor.outgoing_spin_twice == local.outgoing_spin_twice);
            REQUIRE(factor.point_group_delta == local.point_group_delta);
            REQUIRE(factor.particle_delta == local.particle_delta);
            REQUIRE(factor.grade == local.grade);
            if (local_index + 1U == term.nlocal_words)
                continue;
            const auto& next = term.local_words[local_index + 1U];
            if (next.site == local.site + 1U)
                continue;
            REQUIRE(factor_index < term.nfactors);
            const auto& carrier = term.factors[factor_index++];
            const auto expected_kind =
                remaining_grade
                    ? api::LocalOperatorKind::fill
                    : (local.outgoing_spin_twice > 1 ? api::LocalOperatorKind::identity_full
                                                     : api::LocalOperatorKind::identity);
            REQUIRE(carrier.explicit_carrier);
            REQUIRE(carrier.local_word == -1);
            REQUIRE(carrier.site == local.site + 1U);
            REQUIRE(carrier.run_length == next.site - local.site - 1U);
            REQUIRE(carrier.carrier == expected_kind);
            REQUIRE(carrier.incoming_spin_twice == local.outgoing_spin_twice);
            REQUIRE(carrier.outgoing_spin_twice == local.outgoing_spin_twice);
            REQUIRE(carrier.point_group_delta == api::PG{});
            REQUIRE(carrier.particle_delta == 0);
            REQUIRE(carrier.grade == 0U);
        }
        REQUIRE(factor_index == term.nfactors);
    }
}

void require_sparse_equal(const std::map<std::size_t, double>& actual,
                          const std::map<std::size_t, double>& expected, double tolerance = 2e-12) {
    REQUIRE(actual.size() == expected.size());
    auto left = actual.begin();
    auto right = expected.begin();
    while (left != actual.end()) {
        REQUIRE(left->first == right->first);
        REQUIRE(left->second == Catch::Approx(right->second).margin(tolerance));
        ++left;
        ++right;
    }
}

void rgs_partitions(std::size_t position, int maximum, std::array<std::size_t, 8>& value,
                    const auto& callback) {
    if (position == value.size()) {
        callback(value);
        return;
    }
    for (int next = 0; next <= maximum + 1; ++next) {
        value[position] = static_cast<std::size_t>(next);
        rgs_partitions(position + 1U, std::max(maximum, next), value, callback);
    }
}

} // namespace

TEST_CASE("generic SU2 compiler matches every rank-one and rank-two Fock matrix",
          "[vibemaquis][generic-su2][operator][.exhaustive]") {
    for (std::uint8_t rank = 1; rank <= 2; ++rank) {
        for (std::size_t nsites = 1; nsites <= 4; ++nsites) {
            const std::size_t ntuples = [&] {
                std::size_t n = 1;
                for (int i = 0; i < 2 * rank; ++i)
                    n *= nsites;
                return n;
            }();
            const std::vector<api::PG> irreps(nsites, api::PG{});
            for (std::size_t encoded = 0; encoded < ntuples; ++encoded) {
                std::array<std::size_t, 4> axes{};
                auto work = encoded;
                for (std::size_t axis = 0; axis < std::size_t{2} * rank; ++axis) {
                    axes[axis] = work % nsites;
                    work /= nsites;
                }
                const auto word = sr::make_particle_rdm_operator(
                    rank, std::span(axes.data(), std::size_t{2} * rank), irreps);
                const auto compiled = sr::compile_operator(word, nsites);
                validate_factor_flow(compiled, word);
                const std::size_t dimension = std::size_t{1} << (2U * nsites);
                for (std::size_t source = 0; source < dimension; ++source) {
                    const auto actual = execute_compiled_factors(compiled, source, dimension);
                    const auto expected = direct_action(word, source, dimension);
                    for (std::size_t target = 0; target < dimension; ++target) {
                        CAPTURE(rank, nsites, encoded, source, target);
                        REQUIRE(actual[target] == Catch::Approx(expected[target]).margin(2e-13));
                    }
                }
            }
        }
    }
}

TEST_CASE("generic SU2 compiler retains the live ordered three-site channel",
          "[vibemaquis][generic-su2][operator]") {
    const std::array<std::size_t, 4> axes{0, 1, 1, 2};
    const std::array<api::PG, 3> irreps{};
    const auto word = sr::make_particle_rdm_operator(2, axes, irreps);
    const auto compiled = sr::compile_operator(word, 3);
    REQUIRE(compiled_element(word, compiled, 20, 5) == Catch::Approx(1.0).margin(2e-13));
    REQUIRE(direct_element(word, 20, 5) == 1.0);
}

TEST_CASE("generic SU2 compiler matches bounded rank-three and rank-four actions",
          "[vibemaquis][generic-su2][operator][higher-rank]") {
    for (std::uint8_t rank : {std::uint8_t{3}, std::uint8_t{4}}) {
        std::array<std::size_t, 8> axes{};
        for (std::size_t pair = 0; pair < rank; ++pair) {
            axes[2U * pair] = pair;
            axes[2U * pair + 1U] = pair;
        }
        std::vector<api::PG> irreps(rank, api::PG{});
        const auto word = sr::make_particle_rdm_operator(
            rank, std::span(axes.data(), std::size_t{2} * rank), irreps);
        const auto compiled = sr::compile_operator(word, rank);
        validate_factor_flow(compiled, word);
        const std::size_t dimension = std::size_t{1} << (2U * rank);
        for (std::size_t source = 0; source < dimension; ++source) {
            const auto actual = execute_compiled_factors(compiled, source, dimension);
            const auto expected = direct_action(word, source, dimension);
            for (std::size_t target = 0; target < dimension; ++target)
                REQUIRE(actual[target] == Catch::Approx(expected[target]).margin(8e-13));
        }
    }
}

TEST_CASE("generic SU2 compiler covers every rank-four equality partition deterministically",
          "[vibemaquis][generic-su2][operator][.exhaustive]") {
    std::array<std::size_t, 8> partition{};
    std::size_t count = 0;
    std::size_t nonzero = 0;
    rgs_partitions(1, 0, partition, [&](const auto& axes) {
        const auto support = *std::max_element(axes.begin(), axes.end()) + 1U;
        std::vector<api::PG> irreps(support, api::PG{});
        const auto word = sr::make_particle_rdm_operator(4, axes, irreps);
        const auto first = sr::compile_operator(word, support);
        const auto second = sr::compile_operator(word, support);
        REQUIRE(first == second);
        REQUIRE(first.particle_rank == 4);
        validate_factor_flow(first, word);
        if (support <= 4U) {
            const std::size_t dimension = std::size_t{1} << (2U * support);
            for (std::size_t source = 0; source < dimension; ++source)
                require_sparse_equal(execute_compiled_factors_sparse(first, source),
                                     direct_action_sparse(word, source), 8e-12);
        } else {
            for (const auto source : capable_sources(word))
                require_sparse_equal(execute_compiled_factors_sparse(first, source),
                                     direct_action_sparse(word, source), 8e-12);
        }
        nonzero += !first.structural_zero;
        ++count;
    });
    REQUIRE(count == 4140U);
    REQUIRE(nonzero > 0U);
}

TEST_CASE("generic SU2 compiler handles every all-distinct rank-four permutation",
          "[vibemaquis][generic-su2][operator][.slow]") {
    std::array<std::size_t, 8> axes{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array<api::PG, 8> irreps{};
    std::size_t count = 0;
    do {
        const auto word = sr::make_particle_rdm_operator(4, axes, irreps);
        const auto compiled = sr::compile_operator(word, 8);
        REQUIRE_FALSE(compiled.structural_zero);
        REQUIRE(compiled.nterms != 0U);
        validate_factor_flow(compiled, word);
        const auto sources = capable_sources(word);
        for (std::size_t sample = 0; sample < std::min<std::size_t>(2U, sources.size()); ++sample)
            require_sparse_equal(execute_compiled_factors_sparse(compiled, sources[sample]),
                                 direct_action_sparse(word, sources[sample]), 8e-12);
        ++count;
    } while (std::next_permutation(axes.begin(), axes.end()));
    REQUIRE(count == 40320U);
}

TEST_CASE("generic SU2 compiler executes higher-rank long gaps carriers and PG flows",
          "[vibemaquis][generic-su2][operator][higher-rank]") {
    struct Fixture {
        std::uint8_t rank;
        std::array<std::size_t, 8> axes;
        std::size_t nsites;
        std::vector<api::PG> irreps;
    };
    const std::array fixtures{
        Fixture{3, {0, 12, 3, 9, 6, 6, 0, 0}, 13, std::vector<api::PG>(13)},
        Fixture{3,
                {0, 3, 1, 4, 2, 5, 0, 0},
                6,
                std::vector<api::PG>{api::PG{1}, api::PG{2}, api::PG{4}, api::PG{1}, api::PG{2},
                                     api::PG{4}}},
        Fixture{4, {0, 14, 2, 12, 4, 10, 6, 8}, 15, std::vector<api::PG>(15)},
        Fixture{4, {0, 6, 0, 4, 2, 6, 4, 2}, 7, std::vector<api::PG>(7)},
    };
    bool saw_fill = false;
    bool saw_identity = false;
    bool saw_identity_full = false;
    bool saw_long_run = false;
    bool saw_nonzero_local_pg = false;
    for (const auto& fixture : fixtures) {
        const auto word = sr::make_particle_rdm_operator(
            fixture.rank, std::span(fixture.axes.data(), std::size_t{2} * fixture.rank),
            fixture.irreps);
        const auto compiled = sr::compile_operator(word, fixture.nsites);
        validate_factor_flow(compiled, word);
        const auto sources = capable_sources(word);
        for (const auto source : sources)
            require_sparse_equal(execute_compiled_factors_sparse(compiled, source),
                                 direct_action_sparse(word, source), 1e-11);
        for (std::size_t term_index = 0; term_index < compiled.nterms; ++term_index) {
            const auto& term = compiled.terms[term_index];
            for (std::size_t local = 0; local < term.nlocal_words; ++local)
                saw_nonzero_local_pg =
                    saw_nonzero_local_pg || term.local_words[local].point_group_delta != api::PG{};
            for (std::size_t factor_index = 0; factor_index < term.nfactors; ++factor_index) {
                const auto& factor = term.factors[factor_index];
                if (!factor.explicit_carrier)
                    continue;
                saw_fill = saw_fill || factor.carrier == api::LocalOperatorKind::fill;
                saw_identity = saw_identity || factor.carrier == api::LocalOperatorKind::identity;
                saw_identity_full =
                    saw_identity_full || factor.carrier == api::LocalOperatorKind::identity_full;
                saw_long_run = saw_long_run || factor.run_length > 1U;
                // A deliberately occupied spectator makes every fill run's parity live.
                const auto spectator_source =
                    sources.front() | (std::size_t{1} << (2U * factor.site));
                require_sparse_equal(execute_compiled_factors_sparse(compiled, spectator_source),
                                     direct_action_sparse(word, spectator_source), 1e-11);
            }
        }
    }
    REQUIRE(saw_fill);
    REQUIRE(saw_identity);
    REQUIRE(saw_identity_full);
    REQUIRE(saw_long_run);
    REQUIRE(saw_nonzero_local_pg);

    const std::array<std::size_t, 6> pg_axes{0, 3, 1, 4, 2, 5};
    const std::array<api::PG, 6> pg_irreps{api::PG{1}, api::PG{2}, api::PG{4},
                                           api::PG{1}, api::PG{2}, api::PG{4}};
    const auto pg_word = sr::make_particle_rdm_operator(3, pg_axes, pg_irreps);
    const auto pg_original = sr::compile_operator(pg_word, 6);
    REQUIRE(compiled_metadata_matches_word(pg_original, pg_word));
    for (int mutation_kind = 0; mutation_kind < 4; ++mutation_kind) {
        auto mutation = pg_original;
        auto& local = mutation.terms[0].local_words[0];
        auto& factor = mutation.terms[0].factors[0];
        if (mutation_kind == 0) {
            local.point_group_delta = factor.point_group_delta = api::PG{};
        } else if (mutation_kind == 1) {
            local.particle_delta = factor.particle_delta = 0;
        } else if (mutation_kind == 2) {
            local.grade = factor.grade = 0U;
        } else {
            local.incoming_spin_twice = factor.incoming_spin_twice = 1;
        }
        REQUIRE_FALSE(compiled_metadata_matches_word(mutation, pg_word));
    }
}

TEST_CASE("generic SU2 operator public validation covers constructible malformed descriptors",
          "[vibemaquis][generic-su2][operator]") {
    const std::array<std::size_t, 2> axes{0, 2};
    const std::array<api::PG, 3> irreps{};
    const auto word = sr::make_particle_rdm_operator(1, axes, irreps);
    const auto reject_word = [&](sr::BoundedOperator malformed, std::size_t nsites = 3U) {
        REQUIRE_FALSE(sr::valid(malformed, nsites));
        REQUIRE_THROWS_AS(sr::compile_operator(malformed, nsites), std::invalid_argument);
    };

    using Check = std::pair<std::string_view, std::function<void()>>;
    const std::vector<Check> checks{
        {"zero particle rank predicate",
         [&] {
             auto malformed = word;
             malformed.particle_rank = 0U;
             reject_word(malformed);
         }},
        {"leaf count predicate",
         [&] {
             auto malformed = word;
             --malformed.nleaves;
             reject_word(malformed);
         }},
        {"zero sites predicate", [&] { reject_word(word, 0U); }},
        {"site range predicate",
         [&] {
             auto malformed = word;
             malformed.leaves[0].site = 3U;
             reject_word(malformed);
         }},
        {"written ordinal predicate",
         [&] {
             auto malformed = word;
             malformed.leaves[0].written_ordinal = 1U;
             reject_word(malformed);
         }},
        {"leaf action predicate",
         [&] {
             auto malformed = word;
             malformed.leaves[0].action = sr::LeafAction::destroy;
             reject_word(malformed);
         }},
        {"annihilator orbital range",
         [&] {
             const std::array<std::size_t, 2> malformed_axes{0, irreps.size()};
             REQUIRE_THROWS_AS(sr::make_particle_rdm_operator(1, malformed_axes, irreps),
                               std::out_of_range);
         }},
    };
    for (const auto& [name, check] : checks) {
        CAPTURE(name);
        check();
    }
}

TEST_CASE("generic SU2 compiler transports PG flux and rejects malformed words",
          "[vibemaquis][generic-su2][operator]") {
    const std::array<std::size_t, 2> axes{0, 1};
    const std::array<api::PG, 2> irreps{api::PG{1}, api::PG{2}};
    const auto word = sr::make_particle_rdm_operator(1, axes, irreps);
    REQUIRE(sr::compile_operator(word, 2).structural_zero);
    REQUIRE_THROWS(sr::make_particle_rdm_operator(0, {}, irreps));
    REQUIRE_THROWS(sr::make_particle_rdm_operator(1, axes, std::span<const api::PG>{}));
    auto malformed = word;
    malformed.leaves[1].written_ordinal = 0;
    REQUIRE_FALSE(sr::valid(malformed, 2));
    REQUIRE_THROWS(sr::compile_operator(malformed, 2));
    malformed = word;
    std::swap(malformed.leaves[0], malformed.leaves[1]);
    REQUIRE_FALSE(sr::valid(malformed, 2));
    malformed = word;
    malformed.leaves[0].action = sr::LeafAction::destroy;
    malformed.leaves[1].action = sr::LeafAction::create;
    REQUIRE_FALSE(sr::valid(malformed, 2));

    const std::array<std::size_t, 2> gap_axes{2, 0};
    const std::array<api::PG, 3> gap_irreps{};
    const auto gap_word = sr::make_particle_rdm_operator(1, gap_axes, gap_irreps);
    const auto gap = sr::compile_operator(gap_word, 3);
    REQUIRE(gap.nterms == 1U);
    const auto& term = gap.terms[0];
    REQUIRE(term.nfactors == 3U);
    REQUIRE(term.factors[1].explicit_carrier);
    REQUIRE(term.factors[1].carrier == api::LocalOperatorKind::fill);
    REQUIRE(term.factors[1].site == 1U);
    REQUIRE(term.factors[1].run_length == 1U);
    REQUIRE(term.factors[1].incoming_spin_twice == term.factors[1].outgoing_spin_twice);
    require_sparse_equal(execute_compiled_factors_sparse(gap, 1U),
                         direct_action_sparse(gap_word, 1U));
}

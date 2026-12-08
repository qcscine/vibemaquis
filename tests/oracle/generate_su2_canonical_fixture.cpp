#include "dmrg/hamiltonian/model.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using vibemaquis::IntegralRecord;
using vibemaquis::LocalAlgebra;
using vibemaquis::PG;
using vibemaquis::TaggedTerm;

struct FixtureCase {
    std::string name;
    IntegralRecord record;
};

std::string topology_name(vibemaquis::IntegralTopology topology) {
    using T = vibemaquis::IntegralTopology;
    switch (topology) {
    case T::core:
        return "core";
    case T::one_body_diagonal:
        return "one_body_diagonal";
    case T::one_body_hopping:
        return "one_body_hopping";
    case T::two_body_iiii:
        return "two_body_iiii";
    case T::two_body_three_same:
        return "two_body_three_same";
    case T::two_body_density:
        return "two_body_density";
    case T::two_body_pair_hopping:
        return "two_body_pair_hopping";
    case T::two_body_exchange:
        return "two_body_exchange";
    case T::two_body_three_index_pair:
        return "two_body_three_index_pair";
    case T::two_body_three_index_mixed:
        return "two_body_three_index_mixed";
    case T::two_body_four_distinct:
        return "two_body_four_distinct";
    }
    throw std::logic_error("unknown integral topology");
}

template <class T, std::size_t N>
void emit_array(std::ostream& out, const std::array<T, N>& values) {
    out << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0)
            out << ',';
        out << values[index];
    }
    out << ']';
}

std::string fixture_json() {
    constexpr std::size_t nsites = 4U;
    const std::vector<PG> irreps(nsites, PG{});
    std::vector<LocalAlgebra> algebra;
    for (const auto irrep : irreps)
        algebra.emplace_back(irrep);
    const std::array<std::array<int, 4>, 8> eri_orbit{{
        {{3, 2, 1, 0}},
        {{2, 3, 1, 0}},
        {{3, 2, 0, 1}},
        {{2, 3, 0, 1}},
        {{1, 0, 3, 2}},
        {{0, 1, 3, 2}},
        {{1, 0, 2, 3}},
        {{0, 1, 2, 3}},
    }};
    std::vector<FixtureCase> cases{
        {"core", {{-1, -1, -1, -1}, 1.0}},
        {"one_body_diagonal", {{2, 2, -1, -1}, 1.0}},
        {"one_body_hopping", {{3, 0, -1, -1}, 1.0}},
        {"two_body_iiii", {{0, 0, 0, 0}, 1.0}},
        {"two_body_three_same", {{1, 0, 0, 0}, 1.0}},
        {"two_body_density", {{1, 1, 0, 0}, 1.0}},
        {"two_body_pair_exchange", {{1, 0, 1, 0}, 1.0}},
        {"two_body_three_index_pair", {{2, 1, 0, 0}, 1.0}},
        {"two_body_three_index_mixed", {{2, 1, 1, 0}, 1.0}},
    };
    for (std::size_t permutation = 0; permutation < eri_orbit.size(); ++permutation)
        cases.push_back({"two_body_four_distinct_perm_" + std::to_string(permutation),
                         {eri_orbit[permutation], 1.0}});

    std::ostringstream out;
    out << "{\"schema\":1,\"nsites\":" << nsites << ",\"cases\":[";
    for (std::size_t case_index = 0; case_index < cases.size(); ++case_index) {
        if (case_index != 0)
            out << ',';
        const auto& fixture = cases[case_index];
        const std::array records{fixture.record};
        const auto terms = vibemaquis::lower_integrals(nsites, irreps, records);
        out << "{\"name\":\"" << fixture.name << "\",\"input\":";
        emit_array(out, fixture.record.indices);
        out << ",\"terms\":[";
        for (std::size_t term_index = 0; term_index < terms.size(); ++term_index) {
            if (term_index != 0)
                out << ',';
            const TaggedTerm& term = terms[term_index];
            out << "{\"term\":" << term_index << ",\"topology\":\"" << topology_name(term.topology)
                << "\",\"source_indices\":";
            emit_array(out, term.source_indices);
            out << ",\"coefficient\":\"" << std::hexfloat << term.coefficient << std::defaultfloat
                << "\",\"factors\":[";
            const auto factors = term.active_factors();
            for (auto site = factors.front().site; site <= factors.back().site; ++site) {
                if (site != factors.front().site)
                    out << ',';
                const auto factor = vibemaquis::factor_at(term, site);
                const auto& op = algebra[factor.site][factor.kind];
                out << "{\"site\":" << factor.site
                    << ",\"kind\":" << vibemaquis::local_operator_index(factor.kind)
                    << ",\"carrier\":" << (factor.explicit_carrier ? "true" : "false")
                    << ",\"rank\":" << op.spin.two_rank << ",\"action\":" << op.spin.action
                    << ",\"particle_delta\":" << op.particle_delta << '}';
            }
            out << "],\"bond_path\":[";
            for (auto site = factors.front().site; site <= factors.back().site + 1U; ++site) {
                if (site != factors.front().site)
                    out << ',';
                const auto spin = static_cast<std::size_t>(
                    std::lower_bound(
                        factors.begin(), factors.end(), site,
                        [](const auto& factor, std::size_t cut) { return factor.site < cut; }) -
                    factors.begin());
                out << '[' << term.bond_spins[spin].two_rank << ',' << term.bond_spins[spin].action
                    << ']';
            }
            out << "]}";
        }
        out << "]}";
    }
    out << "]}\n";
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    const std::string generated = fixture_json();
    if (argc == 1) {
        std::cout << generated;
        return 0;
    }
    if (argc != 3 || std::string_view(argv[1]) != "--check") {
        std::cerr << "usage: generate_su2_canonical_fixture [--check FILE]\n";
        return 2;
    }
    std::ifstream input(argv[2], std::ios::binary);
    const std::string expected{std::istreambuf_iterator<char>(input),
                               std::istreambuf_iterator<char>()};
    if (!input && expected.empty()) {
        std::cerr << "cannot read fixture: " << argv[2] << '\n';
        return 2;
    }
    if (generated != expected) {
        std::cerr << "stale SU2 canonical fixture; regenerate with " << argv[0] << " > " << argv[2]
                  << '\n';
        return 1;
    }
    return 0;
}

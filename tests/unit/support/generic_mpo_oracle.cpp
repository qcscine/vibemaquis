#include "generic_mpo_oracle.hpp"
#include "dense_contraction.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/tensor/mps_mpo_operations.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <queue>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace vibemaquis {

namespace {

using OperatorString = std::vector<LocalOperatorKind>;
constexpr std::size_t unmatched = std::numeric_limits<std::size_t>::max();

struct StringRecord {
    OperatorString operators;
    double coefficient = 0.0;
};

struct ResidualKey {
    std::size_t state = 0;
    OperatorString suffix;
};

struct ResidualLess {
    bool operator()(const ResidualKey& lhs, const ResidualKey& rhs) const {
        return std::tie(lhs.state, lhs.suffix) < std::tie(rhs.state, rhs.suffix);
    }
};

struct RowKey {
    std::size_t state = 0;
    LocalOperatorKind kind = LocalOperatorKind::identity;

    friend bool operator<(RowKey lhs, RowKey rhs) {
        return std::tuple{lhs.state, static_cast<int>(lhs.kind)} <
               std::tuple{rhs.state, static_cast<int>(rhs.kind)};
    }
};

struct SpinLess {
    bool operator()(SpinDescriptor lhs, SpinDescriptor rhs) const noexcept {
        return std::tie(lhs.two_rank, lhs.action) < std::tie(rhs.two_rank, rhs.action);
    }
};

struct CutSector {
    std::map<RowKey, std::size_t> row_indices;
    std::map<OperatorString, std::size_t> column_indices;
    std::map<std::pair<std::size_t, std::size_t>, double> weights;
};

SpinDescriptor descriptor(LocalOperatorKind kind) {
    static const LocalAlgebra algebra{PG{0}};
    return algebra[kind].spin;
}

std::vector<SpinDescriptor> running_spins(const OperatorString& operators) {
    std::vector<SpinDescriptor> out;
    out.reserve(operators.size() + 1U);
    SpinDescriptor running{0, 0};
    out.push_back(running);
    for (const auto kind : operators) {
        running = couple(running, descriptor(kind));
        out.push_back(running);
    }
    if (running.two_rank != 0)
        throw std::invalid_argument("vibemaquis MPO received a non-scalar operator string");
    return out;
}

std::uint64_t coefficient_order(double value) noexcept {
    constexpr std::uint64_t sign = std::uint64_t{1} << 63U;
    const auto bits = std::bit_cast<std::uint64_t>(value);
    return (bits & sign) != 0U ? ~bits : (bits ^ sign);
}

std::vector<StringRecord> canonical_strings(std::size_t nsites, std::span<const TaggedTerm> terms) {
    struct Contribution {
        double coefficient = 0.0;
        std::size_t term_ordinal = 0U;
    };
    std::map<OperatorString, std::vector<Contribution>> grouped;
    for (std::size_t term_index = 0U; term_index < terms.size(); ++term_index) {
        const auto& term = terms[term_index];
        if (term.coefficient == 0.0)
            continue;
        OperatorString operators(nsites, LocalOperatorKind::identity);
        std::size_t previous = 0;
        bool first = true;
        for (const auto& factor : term.active_factors()) {
            if (factor.site >= nsites)
                throw std::out_of_range("vibemaquis tagged factor site is out of range");
            if (!first && factor.site <= previous)
                throw std::invalid_argument("vibemaquis tagged factors are not strictly ordered");
            operators[factor.site] = factor.kind;
            previous = factor.site;
            first = false;
        }
        if (term.active_factors().empty())
            throw std::invalid_argument("vibemaquis tagged term has no local factor");

        {
            SpinDescriptor running{0, 0};
            if (!(term.bond_spins.front() == running))
                throw std::invalid_argument(
                    "vibemaquis tagged term has a non-scalar left boundary");
            for (std::size_t p = 0; p < term.active_factors().size(); ++p) {
                running = couple(running, descriptor(term.active_factors()[p].kind));
                if (!(term.bond_spins[p + 1U] == running))
                    throw std::invalid_argument("vibemaquis tagged term rank descriptor mismatch");
            }
        }
        for (std::size_t site = 0U; site < nsites; ++site)
            operators[site] = factor_at(term, site).kind;
        (void)running_spins(operators);
        grouped[std::move(operators)].push_back({term.coefficient, term_index});
    }

    std::vector<StringRecord> result;
    result.reserve(grouped.size());
    for (auto& [operators, contributions] : grouped) {
        std::sort(contributions.begin(), contributions.end(), [](const auto& lhs, const auto& rhs) {
            return std::tuple{coefficient_order(lhs.coefficient), lhs.term_ordinal} <
                   std::tuple{coefficient_order(rhs.coefficient), rhs.term_ordinal};
        });
        double coefficient = 0.0;
        for (const auto contribution : contributions)
            coefficient += contribution.coefficient;
        if (coefficient != 0.0)
            result.push_back({operators, coefficient});
    }
    return result;
}

void remove_zeroes(auto& values) {
    for (auto it = values.begin(); it != values.end();) {
        if (it->second == 0.0)
            it = values.erase(it);
        else
            ++it;
    }
}

TaggedMpo zero_mpo(std::size_t nsites) {
    TaggedMpo result{nsites, std::vector<MpoTensor>(nsites)};
    for (auto& tensor : result.tensors) {
        tensor.left_spins.push_back({0, 0});
        tensor.right_spins.push_back({0, 0});
    }
    return result;
}

} // namespace

namespace mpo_detail {

SymbolicGraphCover minimum_vertex_cover(std::size_t left_nvertices, std::size_t right_nvertices,
                                        std::span<const SymbolicGraphEdge> edges) {
    std::vector<std::vector<std::size_t>> adjacency(left_nvertices);
    for (const auto edge : edges) {
        if (edge.left >= left_nvertices || edge.right >= right_nvertices)
            throw std::out_of_range("symbolic graph edge endpoint is out of range");
        adjacency[edge.left].push_back(edge.right);
    }
    for (auto& neighbors : adjacency) {
        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }

    SymbolicGraphCover result;
    result.left_match.assign(left_nvertices, unmatched);
    result.right_match.assign(right_nvertices, unmatched);
    std::vector<std::size_t> distance(left_nvertices);

    for (;;) {
        std::queue<std::size_t> queue;
        std::fill(distance.begin(), distance.end(), unmatched);
        for (std::size_t left = 0; left < left_nvertices; ++left) {
            if (result.left_match[left] == unmatched) {
                distance[left] = 0;
                queue.push(left);
            }
        }
        std::size_t shortest = unmatched;
        while (!queue.empty()) {
            const auto left = queue.front();
            queue.pop();
            if (distance[left] >= shortest)
                continue;
            for (const auto right : adjacency[left]) {
                const auto next = result.right_match[right];
                if (next == unmatched) {
                    shortest = distance[left] + 1U;
                } else if (distance[next] == unmatched) {
                    distance[next] = distance[left] + 1U;
                    queue.push(next);
                }
            }
        }
        if (shortest == unmatched)
            break;

        const auto augment = [&](auto&& self, std::size_t left) -> bool {
            for (const auto right : adjacency[left]) {
                const auto next = result.right_match[right];
                if ((next == unmatched && distance[left] + 1U == shortest) ||
                    (next != unmatched && distance[next] == distance[left] + 1U &&
                     self(self, next))) {
                    result.left_match[left] = right;
                    result.right_match[right] = left;
                    return true;
                }
            }
            distance[left] = unmatched;
            return false;
        };
        for (std::size_t left = 0; left < left_nvertices; ++left)
            if (result.left_match[left] == unmatched && distance[left] == 0)
                (void)augment(augment, left);
    }

    std::vector<bool> reached_left(left_nvertices, false);
    std::vector<bool> reached_right(right_nvertices, false);
    std::queue<std::size_t> queue;
    for (std::size_t left = 0; left < left_nvertices; ++left) {
        if (result.left_match[left] == unmatched) {
            reached_left[left] = true;
            queue.push(left);
        }
    }
    while (!queue.empty()) {
        const auto left = queue.front();
        queue.pop();
        for (const auto right : adjacency[left]) {
            if (result.left_match[left] == right || reached_right[right])
                continue;
            reached_right[right] = true;
            const auto next = result.right_match[right];
            if (next != unmatched && !reached_left[next]) {
                reached_left[next] = true;
                queue.push(next);
            }
        }
    }
    for (std::size_t left = 0; left < left_nvertices; ++left)
        if (!reached_left[left])
            result.left_cover.push_back(left);
    for (std::size_t right = 0; right < right_nvertices; ++right)
        if (reached_right[right])
            result.right_cover.push_back(right);

    const auto matching_size = static_cast<std::size_t>(
        std::count_if(result.left_match.begin(), result.left_match.end(),
                      [](std::size_t right) { return right != unmatched; }));
    if (result.left_cover.size() + result.right_cover.size() != matching_size)
        throw std::logic_error("symbolic graph matching/cover cardinalities disagree");
    for (std::size_t left = 0; left < left_nvertices; ++left)
        for (const auto right : adjacency[left])
            if (!std::binary_search(result.left_cover.begin(), result.left_cover.end(), left) &&
                !std::binary_search(result.right_cover.begin(), result.right_cover.end(), right))
                throw std::logic_error("symbolic graph result does not cover every edge");
    return result;
}

} // namespace mpo_detail

TaggedMpo build_mpo(std::size_t nsites, std::span<const TaggedTerm> terms) {
    if (nsites == 0)
        throw std::invalid_argument("vibemaquis MPO requires a nonempty lattice");
    const auto strings = canonical_strings(nsites, terms);
    if (strings.empty())
        return zero_mpo(nsites);

    std::map<ResidualKey, double, ResidualLess> residual;
    for (const auto& string : strings)
        residual[{0U, string.operators}] += string.coefficient;
    std::vector<SpinDescriptor> incoming_spins{{0, 0}};

    TaggedMpo result{nsites, {}};
    result.tensors.reserve(nsites);
    for (std::size_t site = 0; site < nsites; ++site) {
        std::map<SpinDescriptor, CutSector, SpinLess> sectors;
        for (const auto& [key, coefficient] : residual) {
            if (key.suffix.empty())
                throw std::logic_error("symbolic MPO residual ended before the lattice");
            const RowKey row{key.state, key.suffix.front()};
            const OperatorString suffix(key.suffix.begin() + 1, key.suffix.end());
            const auto spin = couple(incoming_spins.at(key.state), descriptor(row.kind));
            auto& sector = sectors[spin];
            const auto [row_it, row_new] =
                sector.row_indices.try_emplace(row, sector.row_indices.size());
            const auto [column_it, column_new] =
                sector.column_indices.try_emplace(suffix, sector.column_indices.size());
            (void)row_new;
            (void)column_new;
            sector.weights[{row_it->second, column_it->second}] += coefficient;
        }
        for (auto& [spin, sector] : sectors) {
            (void)spin;
            remove_zeroes(sector.weights);
        }

        MpoTensor tensor;
        tensor.left_spins = incoming_spins;
        std::map<std::tuple<std::size_t, std::size_t, int>, double> local_entries;
        std::map<ResidualKey, double, ResidualLess> next_residual;

        for (const auto& [spin, sector] : sectors) {
            std::vector<RowKey> rows(sector.row_indices.size());
            for (const auto& [key, number] : sector.row_indices)
                rows[number] = key;
            std::vector<OperatorString> columns(sector.column_indices.size());
            for (const auto& [key, number] : sector.column_indices)
                columns[number] = key;

            std::vector<mpo_detail::SymbolicGraphEdge> graph_edges;
            graph_edges.reserve(sector.weights.size());
            for (const auto& [edge, coefficient] : sector.weights)
                if (coefficient != 0.0)
                    graph_edges.push_back({edge.first, edge.second});
            if (graph_edges.empty())
                continue;
            const auto cover =
                mpo_detail::minimum_vertex_cover(rows.size(), columns.size(), graph_edges);
            std::vector<std::size_t> row_state(rows.size(), unmatched);
            std::vector<std::size_t> column_state(columns.size(), unmatched);
            for (const auto row : cover.left_cover) {
                row_state[row] = tensor.right_spins.size();
                tensor.right_spins.push_back(spin);
            }
            for (const auto column : cover.right_cover) {
                column_state[column] = tensor.right_spins.size();
                tensor.right_spins.push_back(spin);
            }

            for (const auto row : cover.left_cover) {
                const auto& key = rows[row];
                local_entries[{key.state, row_state[row], static_cast<int>(key.kind)}] += 1.0;
            }
            for (const auto& [edge, coefficient] : sector.weights) {
                const auto [row, column] = edge;
                if (coefficient == 0.0)
                    continue;
                if (row_state[row] != unmatched) {
                    next_residual[{row_state[row], columns[column]}] += coefficient;
                } else {
                    if (column_state[column] == unmatched)
                        throw std::logic_error("symbolic MPO edge has no cover owner");
                    const auto& key = rows[row];
                    local_entries[{key.state, column_state[column], static_cast<int>(key.kind)}] +=
                        coefficient;
                }
            }
            for (const auto column : cover.right_cover)
                next_residual[{column_state[column], columns[column]}] += 1.0;
        }
        remove_zeroes(local_entries);
        remove_zeroes(next_residual);
        if (site + 1U == nsites) {
            if (next_residual.size() != 1U || !next_residual.begin()->first.suffix.empty() ||
                next_residual.begin()->first.state != 0U)
                throw std::logic_error("symbolic MPO did not produce a scalar right boundary");
            const double boundary_coefficient = next_residual.begin()->second;
            for (auto& [key, coefficient] : local_entries) {
                (void)key;
                coefficient *= boundary_coefficient;
            }
            next_residual.begin()->second = 1.0;
            remove_zeroes(local_entries);
        }
        if (tensor.right_spins.empty())
            throw std::logic_error("symbolic MPO produced an empty nonzero bond");
        tensor.entries.reserve(local_entries.size());
        for (const auto& [key, coefficient] : local_entries) {
            const auto [left, right, kind] = key;
            const auto local_kind = static_cast<LocalOperatorKind>(kind);
            if (!(couple(tensor.left_spins.at(left), descriptor(local_kind)) ==
                  tensor.right_spins.at(right)))
                throw std::logic_error("symbolic MPO state is not spin homogeneous");
            tensor.entries.push_back({left, right, local_kind, coefficient});
        }
        result.tensors.push_back(std::move(tensor));
        incoming_spins = result.tensors.back().right_spins;
        residual = std::move(next_residual);
    }

    if (incoming_spins.size() != 1U || !(incoming_spins.front() == SpinDescriptor{0, 0}) ||
        residual.size() != 1U || !residual.begin()->first.suffix.empty() ||
        residual.begin()->first.state != 0U || residual.begin()->second != 1.0)
        throw std::logic_error("symbolic MPO did not produce a unit scalar right boundary");
    return result;
}

} // namespace vibemaquis

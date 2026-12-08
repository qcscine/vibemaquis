#include "dmrg/measurement/su2_rdm_candidates.hpp"
#include "base/text.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/su2/fusion.hpp"
#include "dmrg/measurement/su2/su2_rdm_tables.inc"
#include "dmrg/measurement/su2_rdm_operator.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
namespace vibemaquis::su2_rdm {
namespace {
int widen_signed_byte(std::int8_t value) noexcept {
    const auto bits = static_cast<std::uint8_t>(value);
    constexpr auto sign_boundary = std::uint8_t{0x80U};
    return bits < sign_boundary ? static_cast<int>(bits) : static_cast<int>(bits) - 0x100;
}
std::size_t add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::length_error("generic SU2 RDM candidate size overflow: " + vm::base::text(a) +
                                " plus " + vm::base::text(b) + " exceeds size_t");
    return a + b;
}
int add_int(int a, int b) {
    if ((b > 0 && a > std::numeric_limits<std::int8_t>::max() - b) ||
        (b < 0 && a < std::numeric_limits<std::int8_t>::min() - b))
        throw std::overflow_error("generic SU2 RDM candidate flux overflow: " + vm::base::text(a) +
                                  " plus " + vm::base::text(b) + " leaves the int8 range");
    return a + b;
}
PlanStep edge_identity(std::size_t site, std::size_t run) {
    PlanStep s;
    s.site = site;
    s.run_length = run;
    s.explicit_carrier = true;
    return s;
}
PlanLocalIdentity local_identity(const ReducedLocalWord& l, std::size_t selected) noexcept {
    PlanLocalIdentity o;
    o.nleaves = l.nleaves;
    o.reduction_ordinal = static_cast<std::uint8_t>(selected);
    o.source_parity = l.source_parity;
    for (std::size_t i = 0; i < l.nleaves; ++i) {
        o.internal_path[i] = l.internal_path[i];
        o.written_ordinals[i] = l.written_ordinals[i];
        o.actions[i] = l.actions[i];
    }
    return o;
}
void annotate(std::vector<PlanStep>& steps) {
    int particle = 0, spin_twice = 0;
    PG pg{};
    for (auto& s : steps) {
        s.incoming_particle = static_cast<std::int8_t>(particle);
        s.incoming_point_group = pg;
        if (s.explicit_carrier && s.family.empty() && s.local_identity.nleaves == 0) {
            s.incoming_spin_twice = static_cast<std::int8_t>(spin_twice);
            s.outgoing_spin_twice = static_cast<std::int8_t>(spin_twice);
        } else if (s.incoming_spin_twice != spin_twice)
            throw std::logic_error("generic SU2 RDM discontinuous spin flow: step " +
                                   vm::base::text(&s - steps.data()) + " at site " +
                                   vm::base::text(s.site) + " starts at twice-spin " +
                                   vm::base::text(widen_signed_byte(s.incoming_spin_twice)) +
                                   ", previous step ends at " + vm::base::text(spin_twice));
        particle = add_int(particle, s.particle_delta);
        pg = pg + s.point_group_delta;
        spin_twice = widen_signed_byte(s.outgoing_spin_twice);
        s.outgoing_particle = static_cast<std::int8_t>(particle);
        s.outgoing_point_group = pg;
    }
    if (particle || spin_twice || pg != PG{})
        throw std::logic_error("generic SU2 RDM nonscalar candidate: net particle change " +
                               vm::base::text(particle) + ", twice-spin " +
                               vm::base::text(spin_twice) + ", point group " +
                               (pg != PG{} ? "nontrivial" : "trivial"));
}
struct Candidate {
    std::uint8_t channel = 0;
    double coefficient = 0;
    std::vector<PlanStep> steps;
};
bool candidate_less(const Candidate& a, const Candidate& b) {
    auto x = std::tuple{a.channel, a.steps.size()} <=> std::tuple{b.channel, b.steps.size()};
    return x != std::strong_ordering::equal
               ? x == std::strong_ordering::less
               : std::lexicographical_compare(a.steps.begin(), a.steps.end(), b.steps.begin(),
                                              b.steps.end());
}
void finish_candidate(std::vector<Candidate>& out, std::size_t nsites,
                      const CompiledOperatorTerm& t, std::span<const std::size_t> selected) {
    Candidate c{t.scalar_channel, t.coefficient, {}};
    if (t.factors.front().site)
        c.steps.push_back(edge_identity(0, t.factors.front().site));
    for (std::size_t f = 0; f < t.nfactors; ++f) {
        const auto& x = t.factors[f];
        PlanStep s;
        s.site = x.site;
        s.run_length = x.run_length;
        s.carrier = x.carrier;
        s.explicit_carrier = x.explicit_carrier;
        s.incoming_spin_twice = x.incoming_spin_twice;
        s.outgoing_spin_twice = x.outgoing_spin_twice;
        s.point_group_delta = x.point_group_delta;
        s.particle_delta = x.particle_delta;
        s.grade = x.grade;
        if (!x.explicit_carrier) {
            const auto local_word =
                static_cast<std::size_t>(static_cast<std::uint8_t>(x.local_word));
            const auto& l = t.local_words[local_word];
            const auto& d = l.reductions[selected[local_word]];
            s.family = d.family;
            s.local_identity = local_identity(l, selected[local_word]);
            c.coefficient *= d.coefficient;
            if (!std::isfinite(c.coefficient))
                throw std::overflow_error(
                    "generic SU2 RDM candidate coefficient overflow: factor " + vm::base::text(f) +
                    " at site " + vm::base::text(x.site) + " gives " +
                    vm::base::text(c.coefficient));
        }
        c.steps.push_back(s);
    }
    const auto end = add(c.steps.back().site, c.steps.back().run_length);
    if (end < nsites)
        c.steps.push_back(edge_identity(end, nsites - end));
    annotate(c.steps);
    if (c.coefficient != 0.0)
        out.push_back(std::move(c));
}
void expand_term(std::vector<Candidate>& out, std::size_t nsites, const CompiledOperatorTerm& t,
                 std::array<std::size_t, max_leaves>& selected, std::size_t local) {
    if (local == t.nlocal_words) {
        finish_candidate(out, nsites, t, selected);
        return;
    }
    for (std::size_t n = 0; n < t.local_words[local].nreductions; ++n) {
        selected[local] = n;
        expand_term(out, nsites, t, selected, local + 1U);
    }
}
} // namespace
std::vector<PlanCandidate> element_candidates(std::span<const PG> irreps,
                                              const SelectedProbe& probe) {
    const auto nsites = irreps.size();
    const auto rank = probe.particle_rank;
    if (!rank || rank > max_particle_rank || probe.naxes != 2U * rank)
        throw std::invalid_argument("malformed SU2 RDM element: particle rank " +
                                    vm::base::text(rank) + " with " + vm::base::text(probe.naxes) +
                                    " axes (expected 1 to " + vm::base::text(max_particle_rank) +
                                    " and 2 * rank axes)");
    PG total{};
    for (std::size_t a = 0; a < probe.naxes; ++a) {
        if (probe.paired_axes[a] >= nsites)
            throw std::out_of_range("SU2 RDM element axis: axis " + vm::base::text(a) +
                                    " is site " + vm::base::text(probe.paired_axes[a]) + " of " +
                                    vm::base::text(nsites) + " sites");
        total = total + irreps[probe.paired_axes[a]];
    }
    std::vector<PlanCandidate> out;
    if (total != PG{})
        return out;
    auto compiled = compile_operator(
        make_particle_rdm_operator(rank, std::span(probe.paired_axes.data(), probe.naxes), irreps),
        nsites);
    if (compiled.structural_zero)
        return out;
    std::vector<Candidate> candidates;
    std::array<std::size_t, max_leaves> selected{};
    for (std::size_t t = 0; t < compiled.nterms; ++t)
        expand_term(candidates, nsites, compiled.terms[t], selected, 0);
    std::sort(candidates.begin(), candidates.end(), candidate_less);
    for (auto& c : candidates) {
        if (!out.empty() && out.back().channel == c.channel && out.back().steps == c.steps) {
            const auto sum = out.back().coefficient + c.coefficient;
            if (!std::isfinite(sum))
                throw std::overflow_error(
                    "SU2 RDM element merge overflow: " + vm::base::text(out.back().coefficient) +
                    " plus " + vm::base::text(c.coefficient));
            out.back().coefficient = sum;
            if (sum == 0.0)
                out.pop_back();
            continue;
        }
        out.push_back({c.channel, c.coefficient, std::move(c.steps)});
    }
    return out;
}
// Generated family -> runtime-kind map: tools/su2_rdm_codegen/runtime_local.py solves
// family = scale * LocalAlgebra[kind] exactly on every reduced block for each running-spin
// action; this only looks the solution up.
LocalStepKind local_step_kind(const PlanStep& s) {
    if (s.explicit_carrier)
        return {s.carrier, 1.0};
    const auto action = s.outgoing_spin_twice - s.incoming_spin_twice;
    for (const auto& row : generated_su2_rdm::local_family_adapters)
        if (row.action == action && generated_su2_rdm::local_family_names[row.family] == s.family)
            return {static_cast<LocalOperatorKind>(row.kind), row.scale};
    throw std::invalid_argument(std::string("SU2 RDM local family/action is unknown: ") +
                                std::string(s.family) + " " + std::to_string(action));
}
} // namespace vibemaquis::su2_rdm

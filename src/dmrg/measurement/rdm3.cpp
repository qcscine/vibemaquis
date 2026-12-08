#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"
#include "dmrg/measurement/dense_rdm_tensor_access.hpp"
#include "dmrg/measurement/packed_rdm3_access.hpp"
#include "dmrg/measurement/rdm_measurement.hpp"
#include "dmrg/measurement/rdm_sweep.hpp"
#include "dmrg/measurement/rdm_symmetry.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {
namespace {

struct Slots {
    std::vector<measurement_detail::SweepElement> elements;
    // partner[slot]: the slot holding the transposed element.
    std::vector<std::size_t> partner;
};

// One rank-3 element per packed slot. A diagonal 3-RDM measures a slot only when its
// transposition partner does not come first (the partner equals it); a transition measures
// every slot (the partner is the reversed transition), so with `transitions` the other slots
// are transition-only elements.
Slots slots(std::size_t k, bool transitions) {
    Slots out;
    out.partner.resize(PackedRDM3::packed_size(k));
    const auto npairs = k * k;
    std::size_t slot = 0U;
    for (std::size_t a = 0; a < npairs; ++a)
        for (std::size_t b = 0; b <= a; ++b)
            for (std::size_t c = 0; c <= b; ++c, ++slot) {
                const std::array<std::size_t, 6> axes{a / k, a % k, b / k, b % k, c / k, c % k};
                const auto transposed = PackedRDM3::packed_offset(k, axes[1], axes[0], axes[3],
                                                                  axes[2], axes[5], axes[4]);
                out.partner[slot] = transposed;
                if (!transitions && transposed < slot)
                    continue;
                measurement_detail::SweepElement e;
                e.rank = 3U;
                std::copy(axes.begin(), axes.end(), e.axes.begin());
                e.slot = slot;
                e.transition_only = transposed < slot;
                out.elements.push_back(e);
            }
    return out;
}

// A diagonal pair's transposition partners: copies of the slots it measured.
void fill_partners(const Slots& s, std::vector<double>& values) {
    for (const auto& e : s.elements)
        if (e.rank == 3U && !e.transition_only)
            values[s.partner[e.slot]] = values[e.slot];
}

// Row-major offset of the representative of a G1 (rank 1) or G2 (rank 2) element: the pair swap
// G2[p,q,r,s] = G2[r,s,p,q] always keeps the value, and for bra == ket so does reversing every
// pair (real wavefunctions).
std::size_t representative(std::size_t flat, std::size_t k, unsigned rank, bool transition) {
    if (rank == 1U) {
        const std::array axes{flat / k, flat % k};
        const auto r = transition ? axes : measurement_detail::rdm_rank_one_representative(axes);
        return r[0] * k + r[1];
    }
    const std::array axes{flat / (k * k * k), flat / (k * k) % k, flat / k % k, flat % k};
    const auto r = transition ? std::min(axes, std::array{axes[2], axes[3], axes[0], axes[1]})
                              : measurement_detail::rdm_rank_two_representative(axes);
    return ((r[0] * k + r[1]) * k + r[2]) * k + r[3];
}

std::size_t orbitals(const WF& wf) {
    if (!wf.valid())
        throw std::runtime_error(
            "measurement requires a valid retained wavefunction: the handle is "
            "empty or its retained state was released");
    return wf.norbitals();
}

void check_fock(std::span<const double> fock_diagonal, std::size_t k) {
    if (fock_diagonal.size() != k)
        throw std::invalid_argument("fock_diagonal must hold one energy per orbital: got " +
                                    vm::base::text(fock_diagonal.size()) + " energies for " +
                                    vm::base::text(k) + " orbitals");
    for (std::size_t i = 0; i < fock_diagonal.size(); ++i)
        if (!std::isfinite(fock_diagonal[i]))
            throw std::invalid_argument("fock_diagonal must be finite: orbital " +
                                        vm::base::text(i) + " has " +
                                        vm::base::text(fock_diagonal[i]));
}

using Measured = measurement_detail::RDMValues;

RDM12 tensors(Measured& m, std::size_t k) {
    return {detail::DenseRDMTensorAccess::make(std::move(m.rdm1), k, 1U),
            detail::DenseRDMTensorAccess::make(std::move(m.rdm2), k, 2U)};
}

// The requested densities of every pair in one sweep call (one plan, one engine): every element
// of G1 (`dense` bit 0) and G2 (bit 1), with `rank3` the packed G3 and, given a Fock diagonal,
// F3 = sum_w e_w <t+ v+ y+ w+ w z x u>. Diagonal pairs (bra == ket) measure the
// symmetry-unique elements; transition pairs also the transition-only ones.
std::vector<Measured> measure_set(std::span<const measurement_detail::SweepPair> pairs,
                                  std::span<const double> fock_diagonal, const Execution& engine,
                                  unsigned dense, bool rank3, bool leased = false,
                                  measurement_detail::SweepTiming* timing = nullptr,
                                  PlannedBackend* supplied = nullptr) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    measurement_detail::SweepTiming owned_timing;
    if (timing == nullptr)
        timing = &owned_timing;
    *timing = {};
    measurement_detail::MeasurementWall call_wall(*timing);
    using Clock = std::chrono::steady_clock;
    const auto elements_started = Clock::now();
    const auto k = orbitals(*pairs.front().ket);
    if (!fock_diagonal.empty())
        check_fock(fock_diagonal, k);
    const bool transitions = std::ranges::any_of(
        pairs, [](const measurement_detail::SweepPair& p) { return p.bra != p.ket; });
    auto s = rank3 ? slots(k, transitions) : Slots{};
    const auto packed = rank3 ? PackedRDM3::packed_size(k) : std::size_t{0U};
    auto nslots = packed;
    // The representatives of G1 then G2, row-major over [p1, q1(, p2, q2)].
    for (const std::uint8_t rank : {1U, 2U}) {
        if (((dense >> (rank - 1U)) & 1U) == 0U)
            continue;
        std::size_t count = 1U;
        for (unsigned i = 0; i < 2U * rank; ++i)
            count *= k;
        for (std::size_t flat = 0; flat < count; ++flat) {
            if (representative(flat, k, rank, transitions) != flat)
                continue;
            measurement_detail::SweepElement e;
            e.rank = rank;
            e.transition_only = representative(flat, k, rank, false) != flat;
            auto q = flat;
            for (std::size_t i = std::size_t{2U} * rank; i-- > 0U;) {
                e.axes[i] = q % k;
                q /= k;
            }
            e.slot = nslots + flat;
            s.elements.push_back(e);
        }
        nslots += count;
    }
    const auto elements_seconds =
        std::chrono::duration<double>(Clock::now() - elements_started).count();
    const auto engine_started = Clock::now();
    auto owned = supplied ? std::unique_ptr<PlannedBackend>{} : make_engine(engine);
    const auto created = std::chrono::duration<double>(Clock::now() - engine_started).count();
    auto swept = measurement_detail::measure_rdm_sweeps(pairs,
                                                        {.elements = s.elements,
                                                         .nslots = nslots,
                                                         .fock_diagonal = fock_diagonal,
                                                         .leased = leased,
                                                         .engine = engine,
                                                         .timing = timing},
                                                        supplied ? *supplied : *owned);
    if (owned) {
        const auto destroying = Clock::now();
        owned.reset();
        timing->sweep_seconds.emplace_back("engine_create", created);
        timing->sweep_seconds.emplace_back(
            "engine_destroy", std::chrono::duration<double>(Clock::now() - destroying).count());
    }
    timing->sweep_seconds.emplace_back("elements", elements_seconds);
    const auto assembly_started = Clock::now();
    std::vector<Measured> out(pairs.size());
    for (std::size_t p = 0; p < pairs.size(); ++p) {
        auto& measured = swept[p];
        const bool transition = pairs[p].bra != pairs[p].ket;
        auto first = measured.values.begin() + static_cast<std::ptrdiff_t>(packed);
        for (const unsigned rank : {1U, 2U}) {
            if (((dense >> (rank - 1U)) & 1U) == 0U)
                continue;
            auto& values = rank == 1U ? out[p].rdm1 : out[p].rdm2;
            const auto count = rank == 1U ? k * k : k * k * k * k;
            values.assign(first, first + static_cast<std::ptrdiff_t>(count));
            first += static_cast<std::ptrdiff_t>(count);
            for (std::size_t flat = 0; flat < count; ++flat)
                values[flat] = values[representative(flat, k, rank, transition)];
        }
        // Every dense density leaves checked: finite, no negative zeros, zero outside its
        // point-group blocks, and paired-contraction consistent (for transitions as well).
        for (auto* values : {&out[p].rdm1, &out[p].rdm2})
            for (double& x : *values)
                if (x == 0.0)
                    x = 0.0;
        measurement_detail::validate_rdm12(*pairs[p].ket, out[p].rdm1, out[p].rdm2);
        if (!rank3)
            continue;
        measured.values.resize(packed);
        if (!transition)
            fill_partners(s, measured.values);
        const auto require_finite = [](const std::vector<double>& values) {
            const auto bad =
                std::ranges::find_if_not(values, [](double x) { return std::isfinite(x); });
            if (bad != values.end())
                throw measurement_detail::SweepNumericalError(
                    "SU2 3-RDM output is nonfinite: element " +
                    vm::base::text(bad - values.begin()) + " of " + vm::base::text(values.size()) +
                    " is " + vm::base::text(*bad));
        };
        require_finite(measured.values);
        if (!fock_diagonal.empty()) {
            // <O F> = sum_w e_w <a+t a+v a+y a+w aw az ax au> + (e_u + e_x + e_z) <O>.
            auto& f3 = measured.fock_values;
            f3.resize(packed);
            for (const auto& e : s.elements) {
                if (e.rank != 3U || (e.transition_only && !transition))
                    continue;
                f3[e.slot] -= (fock_diagonal[e.axes[1]] + fock_diagonal[e.axes[3]] +
                               fock_diagonal[e.axes[5]]) *
                              measured.values[e.slot];
            }
            if (!transition)
                fill_partners(s, f3);
            require_finite(f3);
            out[p].fock_contracted_rdm4 = detail::PackedRDM3Access::make(std::move(f3), k);
        }
        out[p].rdm3 = detail::PackedRDM3Access::make(std::move(measured.values), k);
    }
    timing->sweep_seconds.emplace_back(
        "assembly_validate",
        std::chrono::duration<double>(Clock::now() - assembly_started).count());
    return out;
}

std::array<measurement_detail::SweepPair, 1> pair_of(const WF& bra, const WF& ket) {
    return {measurement_detail::SweepPair{&bra, &ket}};
}

} // namespace

PackedRDM3 rdm3(const WF& wf, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    return std::move(*measure_set(pair_of(wf, wf), {}, execution, 0U, true).front().rdm3);
}

RDM3Fock rdm3_fock(const WF& wf, std::span<const double> fock_diagonal,
                   const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    check_fock(fock_diagonal, orbitals(wf));
    auto m = std::move(measure_set(pair_of(wf, wf), fock_diagonal, execution, 0U, true).front());
    return {std::move(*m.rdm3), std::move(*m.fock_contracted_rdm4)};
}

RDM12 transition_rdm12(const WF& bra, const WF& ket, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    return tensors(measure_set(pair_of(bra, ket), {}, execution, 3U, false).front(), orbitals(ket));
}

PackedRDM3 transition_rdm3(const WF& bra, const WF& ket, const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    return std::move(*measure_set(pair_of(bra, ket), {}, execution, 0U, true).front().rdm3);
}

RDM3Fock transition_rdm3_fock(const WF& bra, const WF& ket, std::span<const double> fock_diagonal,
                              const Execution& execution) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    check_fock(fock_diagonal, orbitals(ket));
    auto m = std::move(measure_set(pair_of(bra, ket), fock_diagonal, execution, 0U, true).front());
    return {std::move(*m.rdm3), std::move(*m.fock_contracted_rdm4)};
}

std::vector<measurement_detail::RDMValues>
measurement_detail::rdm_densities(std::span<const SweepPair> pairs, unsigned dense_ranks,
                                  bool rank3, std::span<const double> fock_diagonal,
                                  const Execution& execution, bool leased, SweepTiming* timing,
                                  PlannedBackend* backend) {
    dmrg_detail::OperationScope operation(OperationPhase::measurements);
    SweepTiming owned_timing;
    if (timing == nullptr)
        timing = &owned_timing;
    *timing = {};
    MeasurementWall call_wall(*timing);
    if (pairs.empty())
        return {};
    if (dense_ranks > 3U || (dense_ranks == 0U && !rank3) || (!rank3 && !fock_diagonal.empty()))
        throw std::invalid_argument("invalid RDM rank selection: dense_ranks " +
                                    vm::base::text(dense_ranks) + ", rank3 " +
                                    (rank3 ? "true" : "false") + ", fock_diagonal size " +
                                    vm::base::text(fock_diagonal.size()));
    return measure_set(pairs, fock_diagonal, execution, dense_ranks, rank3, leased, timing,
                       backend);
}

} // namespace vibemaquis

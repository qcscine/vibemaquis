#pragma once

#include "dmrg/backend/engine.hpp"
#include "vibemaquis/dmrg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis::measurement_detail {

// One spin-traced particle-RDM element
// `Σ ⟨a†(p1) … a†(pn) a(qn) … a(q1)⟩` with axes [p1, q1, …, pn, qn] in original orbital
// order, accumulated into output `slot`.
struct SweepElement {
    std::uint8_t rank = 0U;
    std::array<std::size_t, 8> axes{};
    std::size_t slot = 0U;
    // Measured only for transition pairs (bra != ket); a diagonal pair derives it from another
    // element by symmetry.
    bool transition_only = false;
};

// What one sweep call cost: its wall time (planning included), the planned steps' FLOPs and the
// engine's per-device report (time by phase, FLOPs, memory).
struct SweepTiming {
    double wall_seconds = 0.0;
    double step_flops = 0.0;
    PlannedReport report;
    std::vector<std::pair<std::string, double>> sweep_seconds; // the sweep thread's, by phase
    std::vector<std::pair<std::string, double>> counts;        // steps, inner products, ...
};

class MeasurementWall {
public:
    explicit MeasurementWall(SweepTiming& timing) : timing_(timing) {}
    ~MeasurementWall() {
        timing_.wall_seconds = std::chrono::duration<double>(Clock::now() - started_).count();
        double named = 0.0;
        for (const auto& [name, seconds] : timing_.sweep_seconds)
            named += seconds;
        // Driver includes planning glue and destruction of host plans, tensors and leases.
        const auto remainder = std::max(0.0, timing_.wall_seconds - named);
        const auto driver = std::ranges::find(timing_.sweep_seconds, "driver",
                                              &std::pair<std::string, double>::first);
        if (driver == timing_.sweep_seconds.end())
            timing_.sweep_seconds.emplace_back("driver", remainder);
        else
            driver->second += remainder;
    }
    MeasurementWall(const MeasurementWall&) = delete;
    MeasurementWall& operator=(const MeasurementWall&) = delete;

private:
    using Clock = std::chrono::steady_clock;
    SweepTiming& timing_;
    Clock::time_point started_ = Clock::now();
};

struct SweepRequest {
    std::span<const SweepElement> elements{};
    std::size_t nslots = 0U;
    // Empty: plain elements only. Otherwise one orbital energy per original orbital, and
    // each element is also measured as ⟨Ψ| O F̂ |Ψ⟩ with F̂ = Σ_w e_w n̂_w.
    std::span<const double> fock_diagonal{};
    // The caller already holds the wavefunction's measurement lease.
    bool leased = false;
    // Where the sweep runs; its threads also plan the sweep.
    Execution engine{};
    // Filled with the call's cost when given.
    SweepTiming* timing = nullptr;
};

// A nonfinite state or measured value.
class SweepNumericalError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct SweepResult {
    std::vector<double> values;      // ⟨O⟩ per slot
    std::vector<double> fock_values; // ⟨O F̂⟩ per slot; empty without a Fock diagonal
};

// Measures the elements of a retained SU(2) wavefunction in one non-optimizing sweep built
// on the batched boundary machinery: each element is split at the site of its
// (n+1)-th operator into a left operator string (at most n operators, built while the sweep
// advances), the operator(s) on that site, and a right string (at most n-1 operators, built
// in a preceding right pass); its value is the block inner product of the left string with
// the right string carried through the centre tensor. Throws std::runtime_error (contention,
// invalid state) and std::invalid_argument (malformed request).
[[nodiscard]] SweepResult measure_rdm_sweep(const WF& wavefunction, const SweepRequest& request);

// One bra and one ket; the same object for a diagonal measurement.
struct SweepPair {
    const WF* bra = nullptr;
    const WF* ket = nullptr;
};
// The elements as <bra| O |ket> / sqrt(<bra|bra><ket|ket>) for every pair, sharing the plan and
// the engine. The wavefunctions must share orbitals, orbital order, irreps and target; a
// transition pads bra and ket to common bond shapes (zero rows and columns). The lease of every
// distinct wavefunction is taken unless `request.leased`.
[[nodiscard]] std::vector<SweepResult>
measure_rdm_sweeps(std::span<const SweepPair> pairs, const SweepRequest& request,
                   PlannedBackend& backend, std::span<const std::size_t> planning_capacity = {});

// Every RDM measurement's one entry: per pair, <bra| O |ket> / sqrt(<bra|bra><ket|ket>) for the
// selected ranks in one sweep call (one plan, one engine) on `execution`. Dense ranks use bit 0
// for G1 and bit 1 for G2; rank3 adds packed G3. A nonempty Fock diagonal requires rank3 and adds
// its contracted G4. Unrequested ranks stay empty. Pairs with bra == ket are diagonal, the others
// transitions. With `leased` the caller holds every wavefunction's lease.
struct RDMValues {
    std::vector<double> rdm1, rdm2;
    std::optional<PackedRDM3> rdm3, fock_contracted_rdm4;
};
[[nodiscard]] std::vector<RDMValues> rdm_densities(std::span<const SweepPair> pairs,
                                                   unsigned dense_ranks, bool rank3,
                                                   std::span<const double> fock_diagonal,
                                                   const Execution& execution, bool leased = false,
                                                   SweepTiming* timing = nullptr,
                                                   PlannedBackend* backend = nullptr);

} // namespace vibemaquis::measurement_detail

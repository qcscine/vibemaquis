#pragma once

#include "dmrg/tensor/mps.hpp"
#include "vibemaquis/dmrg.hpp"

#include <mutex>
#include <optional>
#include <string_view>
#include <variant>

namespace vibemaquis::dmrg_detail {

struct Su2RetainedState {
    std::vector<MpsTensor> sites;
    std::vector<PG> irreps;
    ReducedCharge target{};
};
using RetainedBackendState = std::variant<std::monostate, Su2RetainedState>;

struct WFMetadata {
    Sym symmetry = Sym::su2;
    std::size_t norbitals = 0U;
    std::vector<std::size_t> internal_to_original;
    std::vector<std::size_t> original_to_internal;
    std::vector<PG> internal_irreps;
    // Normalization denominator <psi|psi>, not its square root.
    double norm_squared = 0.0;
    // The run's (or checkpoint's) energy and convergence for this root, and the root.
    std::optional<double> energy;
    std::optional<bool> converged;
    std::size_t root = 0U;
};

[[nodiscard]] inline bool same_wavefunction_layout(const WFMetadata& lhs,
                                                   const WFMetadata& rhs) noexcept {
    return lhs.symmetry == rhs.symmetry && lhs.norbitals == rhs.norbitals &&
           lhs.internal_to_original == rhs.internal_to_original &&
           lhs.original_to_internal == rhs.original_to_internal &&
           lhs.internal_irreps == rhs.internal_irreps;
}

[[nodiscard]] WFMetadata
make_wavefunction_metadata(Sym symmetry, std::span<const std::size_t> internal_to_original,
                           std::span<const PG> irreps, double norm_squared);

struct StateCapture {
    WFMetadata metadata;
    RetainedBackendState state;
};

// The first way `capture` is not a retained SU(2) state (metadata, orbital permutations, local
// bases, bond and block layout, boundary charges, a feasible target), or nullopt.
[[nodiscard]] std::optional<std::string_view> state_capture_defect(const StateCapture&) noexcept;
[[nodiscard]] inline bool valid_state_capture(const StateCapture& capture) noexcept {
    return !state_capture_defect(capture);
}

} // namespace vibemaquis::dmrg_detail

namespace vibemaquis::detail {

class WFAccess {
public:
    class Snapshot {
    public:
        Snapshot() noexcept = default;
        [[nodiscard]] explicit operator bool() const noexcept { return metadata_ != nullptr; }
        [[nodiscard]] const dmrg_detail::WFMetadata& metadata() const noexcept {
            return *metadata_;
        }
        [[nodiscard]] const dmrg_detail::RetainedBackendState& state() const noexcept {
            return *state_;
        }
        [[nodiscard]] std::mutex& measurement_mutex() const noexcept { return *mutex_; }
        [[nodiscard]] const WF& owner() const noexcept { return gpu_home_; }

    private:
        friend class WFAccess;
        WF gpu_home_;
        const dmrg_detail::WFMetadata* metadata_ = nullptr;
        const dmrg_detail::RetainedBackendState* state_ = nullptr;
        std::mutex* mutex_ = nullptr;
    };

    [[nodiscard]] static WF make(dmrg_detail::StateCapture capture);
    [[nodiscard]] static Snapshot snapshot(const WF&) noexcept;
};

} // namespace vibemaquis::detail

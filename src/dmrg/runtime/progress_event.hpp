#pragma once

#include "vibemaquis/progress.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace vibemaquis::dmrg_detail {

using BoundaryProgressFields = BoundaryStepProgress;
using EffectiveHamiltonianProgressFields = EffectiveHamiltonianFlopsProgress;
using UpdateProgressFields = UpdateCompleteProgress;
using SweepProgressFields = SweepCompleteProgress;

[[nodiscard]] ProgressEvent
progress_preflight_complete(std::size_t nsites, std::vector<std::size_t> mpo_bond_dimensions);
[[nodiscard]] ProgressEvent progress_boundary_step(ProgressStage stage,
                                                   const BoundaryProgressFields& fields);
[[nodiscard]] ProgressEvent progress_matvec(ProgressStage stage,
                                            std::optional<std::size_t> root_index,
                                            std::size_t sweep_index, std::size_t bond_index,
                                            std::size_t nmatvecs);
[[nodiscard]] ProgressEvent
progress_effective_hamiltonian_flops(const EffectiveHamiltonianProgressFields& fields);
[[nodiscard]] ProgressEvent progress_local_nonconvergence(std::size_t sweep_index,
                                                          std::size_t bond_index);
[[nodiscard]] ProgressEvent progress_update_complete(const UpdateProgressFields& fields);
[[nodiscard]] ProgressEvent progress_sweep_complete(const SweepProgressFields& fields);
[[nodiscard]] ProgressEvent progress_dmrg_end(Status status);
[[nodiscard]] ProgressEvent progress_root_transition(ProgressStage stage, std::size_t root_index);
[[nodiscard]] ProgressEvent progress_final_gram_begin();

} // namespace vibemaquis::dmrg_detail

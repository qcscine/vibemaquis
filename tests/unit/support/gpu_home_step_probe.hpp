#pragma once
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/gpu_home_action_schedule.hpp"
#include "dmrg/plan/gpu_home_step_dispatch.hpp"
#include "dmrg/plan/gpu_home_tables.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace vibemaquis::plan {
struct GpuHomeAliasMember;
}
namespace vibemaquis_test {

std::vector<vibemaquis::plan::MemberView>
gpu_home_sparse_alias_probe(const vibemaquis::BatchedLayout& stored,
                            const vibemaquis::BatchedLayout& logical,
                            std::span<const vibemaquis::plan::GpuHomeAliasMember> aliases);
vibemaquis::plan::GpuHomeLayout
gpu_home_layout_probe(const vibemaquis::BatchedLayout& stored,
                      const vibemaquis::BatchedLayout& logical, bool right, std::size_t orbitals,
                      vibemaquis::plan::Word devices,
                      std::span<const vibemaquis::plan::Word> prepared);
std::vector<vibemaquis::plan::GpuHomeMixBatchView>
gpu_home_mix_batch_probe(const vibemaquis::plan::ActionPlan& action,
                         vibemaquis::plan::GpuHomeMixPlanView mixes,
                         const vibemaquis::plan::GpuHomeLayout& left,
                         const vibemaquis::plan::GpuHomeLayout& right, vibemaquis::plan::Word begin,
                         vibemaquis::plan::Word batch_bytes, vibemaquis::plan::HostArena& result);
vibemaquis::plan::GpuHomeMixPlanView gpu_home_mixes_probe(
    const vibemaquis::plan::ActionPlan& action, const vibemaquis::plan::ActionParts& parts,
    const vibemaquis::plan::GpuHomeLayout& left, const vibemaquis::plan::GpuHomeLayout& right,
    std::span<const vibemaquis::plan::Word> nodes, vibemaquis::plan::HostArena& result);
vibemaquis::plan::GpuHomeActionScheduleView
gpu_home_cache_probe(vibemaquis::plan::NativeActionView native,
                     std::span<const vibemaquis::plan::GpuHomeGemm> calls,
                     const vibemaquis::plan::ActionArenas& arenas, vibemaquis::plan::Word rank,
                     vibemaquis::plan::HostArena& result);
struct GpuHomeTablesSnapshot {
    std::vector<vibemaquis::plan::Word> owners, order, block_order, gpu_home_block_begin, elements,
        slab_begin, block_members;
    std::vector<vibemaquis::plan::GpuHomeMemberGroup> groups;
    std::vector<vibemaquis::plan::GpuHomeBlockLocation> locations;
    std::vector<vibemaquis::plan::GpuHomeBlockView> blocks;
    std::vector<vibemaquis::plan::GpuHomeCopy> copies;
    std::vector<vibemaquis::plan::MemberView> members;
};
GpuHomeTablesSnapshot gpu_home_tables_probe(const vibemaquis::BatchedLayout& stored,
                                            const vibemaquis::plan::GpuHomeLayout& layout,
                                            std::span<const vibemaquis::plan::Word> identities,
                                            std::span<const vibemaquis::plan::Word> class_begin,
                                            std::size_t orbitals);
std::vector<vibemaquis::plan::Word>
gpu_home_dispatch_probe(std::span<const vibemaquis::plan::Word> words,
                        const vibemaquis::plan::GpuHomeLayout& left,
                        const vibemaquis::plan::GpuHomeLayout& right);
std::vector<vibemaquis::plan::Word> gpu_home_action_input_probe(
    std::span<const vibemaquis::plan::Word> words, const vibemaquis::plan::GpuHomeLayout& left,
    const vibemaquis::plan::GpuHomeLayout& right, vibemaquis::plan::Word rank);
struct GpuHomeStepDispatchSnapshot {
    std::vector<vibemaquis::plan::GpuHomeStepMixRow> mixtures;
    std::vector<vibemaquis::plan::GpuHomeStepMixTerm> terms;
    std::vector<vibemaquis::plan::GpuHomeStepDispatchRow> rows;
    std::vector<vibemaquis::plan::GpuHomeStepSingleRead> reads;
    std::vector<vibemaquis::plan::GpuHomeStepSingleBatch> batches;
    std::vector<vibemaquis::plan::GpuHomeStepConversionTerm> conversion;
    std::vector<vibemaquis::plan::Word> conversion_first;
    std::vector<vibemaquis::plan::GpuHomeStepMixRow> completion_rows;
    std::vector<vibemaquis::plan::GpuHomeStepMixTerm> completion_terms;
    std::vector<vibemaquis::plan::Word> completion_targets, local;
};
GpuHomeStepDispatchSnapshot gpu_home_step_dispatch_probe(
    std::span<const std::uint64_t> words, const vibemaquis::plan::GpuHomeLayout& source,
    const vibemaquis::plan::GpuHomeLayout& destination, std::size_t orbitals);
std::vector<double> gpu_home_step_probe(std::span<const std::uint64_t> words,
                                        std::span<const double> site, std::span<const double> bra,
                                        const vibemaquis::BatchedState& source,
                                        std::size_t orbitals);
} // namespace vibemaquis_test

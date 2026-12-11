#include "dmrg/plan/gpu_home_tables.hpp"

namespace vibemaquis::plan {
template GpuHomeLayoutView copy_gpu_home_layout(const HostExecution&, const GpuHomeLayout&,
                                                HostArena&);
template GpuHomeMemberPlan gpu_home_member_plan(const HostExecution&, Table, const Word*, Word,
                                                Word, Word, HostArena&);
template ActionParts gpu_home_action_parts(const HostExecution&, const ActionPlan&,
                                           GpuHomeLayoutView, GpuHomeLayoutView, HostArena&);
} // namespace vibemaquis::plan

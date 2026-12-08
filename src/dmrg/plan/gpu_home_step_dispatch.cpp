#include "dmrg/plan/gpu_home_step_dispatch.hpp"

namespace vibemaquis::plan {
template GpuHomeStepCompletionMembers
gpu_home_step_completion_members(const HostExecution&, const step_detail::StepInputs&, Table, Word,
                                 Word, HostArena&);
template GpuHomeStepConversionMembers
gpu_home_step_conversion_members(const HostExecution&, Table, Table, Table, Word, Word, HostArena&);
template GpuHomeStepMembers gpu_home_step_members(const HostExecution&,
                                                  const step_detail::StepInputs&, Table, Word, Word,
                                                  HostArena&);
template GpuHomeStepDispatch gpu_home_step_dispatch(const HostExecution&, const StepPlan&,
                                                    GpuHomeStepMembers, GpuHomeLayoutView,
                                                    GpuHomeLayoutView, Word, HostArena&);
} // namespace vibemaquis::plan

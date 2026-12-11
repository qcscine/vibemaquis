#include "dmrg/plan/gpu_home_action_bind.hpp"
namespace vibemaquis::plan {
template Calls gpu_home_bind_calls(const HostExecution&, const NativeActionView&,
                                   const ActionShare&, const ActionArenas&, GpuHomeActionCalls,
                                   const GpuHomeCallBinding&, HostArena&);
} // namespace vibemaquis::plan

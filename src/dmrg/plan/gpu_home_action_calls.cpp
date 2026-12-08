#include "dmrg/plan/gpu_home_action_calls.hpp"
namespace vibemaquis::plan {
template GpuHomeActionCalls gpu_home_action_calls(const HostExecution&, const NativeActionView&,
                                                  const ActionShare&, const ActionArenas&,
                                                  HostArena&);
} // namespace vibemaquis::plan

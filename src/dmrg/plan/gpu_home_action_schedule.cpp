#include "dmrg/plan/gpu_home_action_schedule.hpp"

namespace vibemaquis::plan {
template Word* gpu_home_mix_active(const HostExecution&, GpuHomeMixBatchView, Word, HostArena&);
template GpuHomeMixBatchView retain_gpu_home_mix_work(const HostExecution&, GpuHomeMixBatchView,
                                                      HostArena&);
template GpuHomeMixBatchView gpu_home_mix_batch(const HostExecution&, const ActionPlan&,
                                                GpuHomeMixPlanView, GpuHomeLayoutView,
                                                GpuHomeLayoutView, Word, Word, HostArena&, Word,
                                                const GpuHomeActionRemote*, Word);

template GpuHomeActionScheduleView gpu_home_action_schedule(const HostExecution&, NativeActionView,
                                                            GpuHomeActionCalls, const ActionArenas&,
                                                            Word, HostArena&, GpuHomeMixInputs);

} // namespace vibemaquis::plan

#include "dmrg/plan/gpu_home_mixes.hpp"

namespace vibemaquis::plan {
template GpuHomeMixPlanView gpu_home_mixes(const HostExecution&, const ActionPlan&,
                                           const ActionParts&, GpuHomeLayoutView, GpuHomeLayoutView,
                                           const Word*, Word, HostArena&);
} // namespace vibemaquis::plan

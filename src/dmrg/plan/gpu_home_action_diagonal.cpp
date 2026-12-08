#include "dmrg/plan/gpu_home_action_diagonal.hpp"
namespace vibemaquis::plan {
template GpuHomeDiagonalPlan gpu_home_diagonal_plan(const HostExecution&, const NativeActionView&,
                                                    const ActionShare&, const ActionArenas&,
                                                    GpuHomeCallBinding, const GpuHomeActionRemote*,
                                                    Word, HostArena&);
} // namespace vibemaquis::plan

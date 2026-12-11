#include "dmrg/plan/gpu_home_geometry.hpp"

namespace vibemaquis::plan {
template GpuHomeShapeView copy_gpu_home_shape(const HostExecution&, const BatchedLayout&,
                                              HostArena&);
template GpuHomeStoragePlan gpu_home_storage_plan(const HostExecution&, GpuHomeShapeView,
                                                  GpuHomeMemberPlan, Word, HostArena&);
} // namespace vibemaquis::plan

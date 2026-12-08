#include "dmrg/plan/gpu_home_aliases.hpp"

namespace vibemaquis::plan {
template GpuHomeStoragePlan gpu_home_layout(const HostExecution&, const BatchedLayout&,
                                            const BatchedLayout&, bool, Word, Word,
                                            std::span<const Word>, HostArena&);
template Table copy_gpu_home_alias_keys(const HostExecution&, const BatchedLayout&, HostArena&);
template const GpuHomeAliasMember* gpu_home_alias_members(const HostExecution&, GpuHomeShapeView,
                                                          GpuHomeShapeView, Table, HostArena&);
template GpuHomeLayoutView gpu_home_logical_layout(const HostExecution&, GpuHomeShapeView,
                                                   GpuHomeShapeView, GpuHomeLayoutView,
                                                   const GpuHomeAliasMember*, bool, Word,
                                                   HostArena&);
} // namespace vibemaquis::plan

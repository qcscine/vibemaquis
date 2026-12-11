#include "dmrg/plan/gpu_home_action_layout.hpp"
namespace vibemaquis::plan {
template ActionPlan gpu_home_action_members(const HostExecution&, const ActionPlan&, ActionParts&,
                                            HostArena&);

template gpu_home_native_detail::Selection
gpu_home_native_selection(const HostExecution&, const ActionPlan&, const ActionParts&,
                          GpuHomeLayoutView, GpuHomeLayoutView, Word, Table, HostArena&);
template gpu_home_native_detail::Structure
gpu_home_native_spans(const HostExecution&, const ActionPlan&, const ActionParts&,
                      GpuHomeLayoutView, GpuHomeLayoutView, Word, Table,
                      gpu_home_native_detail::Selection, HostArena&);
template gpu_home_native_detail::Structure
gpu_home_native_structure(const HostExecution&, const ActionPlan&, const ActionParts&,
                          GpuHomeLayoutView, GpuHomeLayoutView, Word, Table, HostArena&);
template NativeActionView gpu_home_native_resolve(const HostExecution&, const ActionPlan&,
                                                  const ActionParts&, GpuHomeLayoutView,
                                                  GpuHomeLayoutView, Word, Table,
                                                  gpu_home_native_detail::Structure, HostArena&);
template NativeActionView native_action(const HostExecution&, const ActionPlan&, const ActionParts&,
                                        GpuHomeLayoutView, GpuHomeLayoutView, Word, Table,
                                        HostArena&);
} // namespace vibemaquis::plan

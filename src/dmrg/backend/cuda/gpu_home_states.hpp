#pragma once

#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/backend/storage_telemetry.hpp"
#include "dmrg/plan/gpu_home_plan.hpp"
#include "dmrg/plan/gpu_home_tables.hpp"

#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace vibemaquis::gpu_run {
struct Node;
class Workers;
struct GpuHomeBacking;
struct GpuHomeLayoutTables;
struct GpuHomeLayoutPlan {
    plan::GpuHomeLayout host;
    std::shared_ptr<GpuHomeLayoutTables> tables;
};

struct GpuHomeValues final : PlannedValues {
    plan::Word orbitals = 0, cut = 0;
    bool right = false;
    BatchedLayout logical;
    plan::GpuHomeLayout layout;
    mutable std::shared_ptr<GpuHomeLayoutTables> tables;
    std::shared_ptr<GpuHomeBacking> backing;
};

// Canonical home arrays, kept in their physical order through the existing host/file tiers.
// Logical expansions share these arrays; no device adjoints or placement copies are created.
class GpuHomeStates {
public:
    GpuHomeStates(Node& node, Workers& workers, std::size_t host_budget,
                  const std::filesystem::path& scratch_dir);
    ~GpuHomeStates();
    GpuHomeStates(const GpuHomeStates&) = delete;
    GpuHomeStates& operator=(const GpuHomeStates&) = delete;

    [[nodiscard]] PlannedHandle load(BatchedState state, std::size_t orbitals);
    [[nodiscard]] GpuHomeLayoutPlan layout(const BatchedLayout& stored,
                                           const BatchedLayout& logical, bool right,
                                           std::size_t orbitals,
                                           std::span<const plan::Word> prepared);
    // Zeroed final arrays. At a switch this is called only after old-source release.
    [[nodiscard]] PlannedHandle allocate(BatchedLayout canonical, const GpuHomeLayoutPlan& layout,
                                         std::size_t orbitals, std::size_t cut, bool right);
    [[nodiscard]] PlannedHandle keep(const PlannedValues& source, const BatchedLayout& canonical);
    [[nodiscard]] PlannedHandle expand(const PlannedValues& source, const BatchedLayout& logical);
    // Returns global-home bases; remote-process entries are null. Ensures kept arrays are read.
    [[nodiscard]] std::vector<double*> values(const PlannedValues& state);
    [[nodiscard]] std::vector<plan::GpuHomeLayoutView> views(const PlannedValues& state);
    [[nodiscard]] std::vector<plan::GpuHomeLayoutView> canonical_views(const PlannedValues& state);
    [[nodiscard]] std::vector<plan::GpuHomeLayoutView> views(const GpuHomeLayoutPlan& layout) const;
    [[nodiscard]] const BatchedLayout& canonical(const PlannedValues& state) const;
    [[nodiscard]] const plan::GpuHomeLayout& physical_layout(const PlannedValues& state) const;
    void release(const PlannedValues& state);
    [[nodiscard]] std::pair<std::size_t, std::size_t> disk_totals(std::size_t local) const;
    [[nodiscard]] StorageTelemetry take_telemetry(std::size_t local);
    [[nodiscard]] std::size_t kept_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace vibemaquis::gpu_run

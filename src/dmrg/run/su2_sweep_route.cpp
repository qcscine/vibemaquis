#include "dmrg/run/su2_sweep_route.hpp"
#include "base/text.hpp"
#include "dmrg/api/operation_timing.hpp"

#include "base/timing.hpp"
#include "dmrg/runtime/progress_event.hpp"
#include "dmrg/runtime/timeline.hpp"
#include "dmrg/tensor/su2_two_site_tiles.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vibemaquis::dmrg_detail {
namespace {

using Clock = std::chrono::steady_clock;

using vm::base::seconds_since;

} // namespace

TimedCoefficientPlan
make_coefficient_plan(std::span<const PG> irreps, std::span<const TaggedTerm> terms,
                      const std::shared_ptr<vm::execution::TaskExecutor>& executor) {
    const auto started = Clock::now();
    auto plan = std::make_shared<BoundaryCoefficientPlan>(irreps, terms, executor);
    return {std::move(plan), seconds_since(started)};
}

Su2SweepRoute::Su2SweepRoute(std::span<MpsTensor> sites,
                             std::shared_ptr<const BoundaryCoefficientPlan> plan,
                             std::span<const PG> irreps, std::span<const TaggedTerm> terms,
                             std::shared_ptr<vm::execution::TaskExecutor> executor,
                             const DMRGOpts& opts, const RunContext& execution,
                             bool first_rightward, const InitialProgress& progress)
    : sites_(sites), plan_(std::move(plan)), irreps_(irreps), terms_(terms),
      executor_(std::move(executor)), timing_(execution.phase_timing),
      earlier_(timing_ != nullptr ? timing_->batched_gpu : std::nullopt),
      rightward_(first_rightward) {
    const auto started = Clock::now();
    (void)Timeline::current().take(); // the construction's own segments from here
    Timeline::current().begin();
    PlannedBackend* engine = nullptr;
    {
        // The run's first route builds its engine.
        std::optional<Timeline::Scope> constructing;
        if (opts.execution.backend == Backend::CUDA)
            constructing.emplace(Segment::device);
        engine = &execution.engine->get();
    }
    const auto device_finished = Clock::now();
    device_seconds_ = std::chrono::duration<double>(device_finished - started).count();
    // The run's routes share its engine: this route's work is what it adds.
    baseline_ = reported_ = engine->statistics();
    auto step_started = started;
    std::size_t input_blocks = 0U, input_scalars = 0U;
    const auto report = [&](std::size_t site, bool begin, const BatchedLayout& layout) {
        if (!progress.emit || (opts.execution.backend == Backend::CUDA))
            return;
        std::size_t blocks = 0U, scalars = 0U;
        for (const auto& cls : layout.classes())
            for (const auto& block : cls.blocks) {
                const auto& slab = layout.slabs()[block.slab];
                blocks += cls.members.size();
                scalars += cls.members.size() * slab.rows * slab.cols;
            }
        if (begin) {
            step_started = Clock::now();
            input_blocks = blocks;
            input_scalars = scalars;
        }
        progress.emit(progress_boundary_step(begin ? ProgressStage::right_boundary_step_begin
                                                   : ProgressStage::right_boundary_step_complete,
                                             {.site_index = site,
                                              .elapsed_seconds = seconds_since(progress.started),
                                              .step_elapsed_seconds = seconds_since(step_started),
                                              .input_boundary_nblocks = input_blocks,
                                              .input_boundary_nscalars = input_scalars,
                                              .output_boundary_nblocks = begin ? 0U : blocks,
                                              .output_boundary_nscalars = begin ? 0U : scalars}));
    };
    sweep_ =
        std::make_unique<PlannedSweep>(plan_, irreps_, terms_, sites_, *engine, first_rightward,
                                       executor_, report, opts.init_method == InitMethod::ci_deas);
    setup_segments_ = Timeline::current().take();
    setup_report_ = finish_update(); // the first update's record starts after the construction
    initial_boundary_seconds_ = seconds_since(device_finished);
}

Su2SweepRoute::~Su2SweepRoute() {
    release();
}

void Su2SweepRoute::begin_sweep(bool rightward) {
    endpoint_.reset();
    rightward_ = rightward;
    sweep_->start_sweep(sites_, rightward);
}
bool Su2SweepRoute::overlap_gauge(std::size_t first) const {
    return !end_bond(first);
}

std::span<const DenseFactorizationProvider* const> Su2SweepRoute::factorizations() {
    return sweep_->engine().factorization_providers();
}
double Su2SweepRoute::advance(std::size_t first, SplitCommit* commit) {
    // The step absorbs the placed isometry; an overlapped gauge writes only the sites past it.
    sweep_->advance(sites_, first, rightward_);
    const Timeline::Scope timed(Segment::gauge_wait);
    return commit != nullptr ? commit->finish() : 0.0;
}
std::optional<ScalarGpuActionUpdateRecord> Su2SweepRoute::finish_update() {
    // First: the report adds the busiest device's apply phases to the statistics.
    auto report = sweep_->take_report();
    const auto now = sweep_->engine().statistics();
    ScalarGpuActionUpdateRecord update;
    update.applies = now.applies - reported_.applies;
    update.action_flops = now.action_flops - reported_.action_flops;
    update.step_flops = now.step_flops - reported_.step_flops;
    update.stream_seconds = std::move(report.stream_seconds);
    update.host_seconds = std::move(report.host_seconds);
    update.flops = std::move(report.flops);
    update.bytes = std::move(report.bytes);
    update.devices = std::move(report.devices);
    update.transfer_bytes = std::move(report.transfer_bytes);
    update.transfer_counts = std::move(report.transfer_counts);
    update.exchange_stream_seconds = std::move(report.exchange_stream_seconds);
    update.spill_seconds = std::move(report.spill_seconds);
    update.spill_bytes = std::move(report.spill_bytes);
    update.spill_counts = std::move(report.spill_counts);
    update.graph_counts = std::move(report.graph_counts);
    update.matrix_work = std::move(report.matrix_work);
    reported_ = now;
    publish();
    return update;
}
void Su2SweepRoute::publish() {
    if (timing_ == nullptr || !sweep_)
        return;
    const auto& engine = sweep_->engine();
    const auto work = engine.statistics();
    ScalarBatchedGpuTimingRecord record;
    record.devices = engine.devices();
    record.solves = work.solves - baseline_.solves;
    record.applies = work.applies - baseline_.applies;
    record.steps = work.steps - baseline_.steps;
    record.action_flops = work.action_flops - baseline_.action_flops;
    record.step_flops = work.step_flops - baseline_.step_flops;
    record.spilled_bytes = work.host_spilled_bytes - baseline_.host_spilled_bytes;
    record.disk_spilled_bytes = work.disk_spilled_bytes - baseline_.disk_spilled_bytes;
    record.disk_read_bytes = work.disk_read_bytes - baseline_.disk_read_bytes;
    record.adjoint_stored_bytes = sweep_->stored_bytes();
    record.adjoint_full_equivalent_bytes = sweep_->read_bytes();
    record.apply_gather_seconds = work.apply_gather_seconds - baseline_.apply_gather_seconds;
    record.apply_graph_seconds = work.apply_graph_seconds - baseline_.apply_graph_seconds;
    record.apply_reduce_seconds = work.apply_reduce_seconds - baseline_.apply_reduce_seconds;
    timing_->batched_gpu = earlier_ ? combine_batched_gpu(*earlier_, record) : record;
}
Su2SweepRoute::PairExpectation Su2SweepRoute::pair_expectation(const MpsTensor& left,
                                                               const MpsTensor& right,
                                                               const Su2PairCoupledBasis& basis) {
    const auto value = sweep_->pair_expectation(left, right, basis);
    return {value.expectation, value.norm_squared};
}
void Su2SweepRoute::record_endpoint(std::size_t first, const Su2PairCoupledBasis& basis) {
    endpoint_ = pair_expectation(sites_[first], sites_[first + 1U], basis).expectation;
}
double Su2SweepRoute::endpoint_expectation() const {
    if (!endpoint_)
        throw std::logic_error("SU2 sweep has no endpoint expectation: " +
                               vm::base::text(sites_.size()) + " sites, none recorded");
    return *endpoint_;
}
void Su2SweepRoute::synchronize() {
    sweep_->synchronize();
    publish();
}

void Su2SweepRoute::release() {
    OperationRegion cleanup_region(OperationPhase::cleanup);
    dmrg_detail::OperationRegion detail(OperationDetail::cleanup_route);
    sweep_.reset();
}

} // namespace vibemaquis::dmrg_detail

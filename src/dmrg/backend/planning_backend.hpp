#pragma once
#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/backend/planning_memory.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/batched_cut_plan.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/action_plan.hpp"
#include "dmrg/plan/execution.hpp"
#include "dmrg/plan/gpu_home_action_census.hpp"
#include "dmrg/plan/gpu_home_ahead.hpp"
#include "dmrg/plan/gpu_home_step_census.hpp"
#include "dmrg/plan/memory.hpp"
#include "dmrg/plan/step_calls.hpp"
#include "dmrg/plan/step_plan.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/planned_sweep.hpp"
#include "dmrg/tensor/mps.hpp"
#include "dmrg/tensor/two_site.hpp"
#include "execution/task_executor.hpp"
#include "io/fcidump.hpp"
#include "linalg/dense_factorization.hpp"
#include "linalg/shared_factorization.hpp"
#include "solver/eigensolver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <source_location>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vibemaquis::planning {
using plan::Index;
using plan::Word;

constexpr double gb = 1.0e-9; // numeric-literal: bytes to GB

inline void write_words(const std::string& path, std::span<const std::uint64_t> words) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()),
              static_cast<std::streamsize>(words.size() * sizeof(std::uint64_t)));
}

inline std::vector<double> sum_flops(const std::vector<std::vector<double>>& parts) {
    std::vector<double> out;
    for (const auto& part : parts) {
        out.resize(std::max(out.size(), part.size()), 0.0);
        for (std::size_t i = 0U; i < part.size(); ++i)
            out[i] += part[i];
    }
    return out;
}
template <class T>
inline std::string json_list(const std::vector<T>& v) {
    std::ostringstream o;
    o << "[";
    for (std::size_t i = 0U; i < v.size(); ++i)
        o << (i == 0U ? "" : ",") << v[i];
    return o.str() + "]";
}

// Logical views share the one canonical home backing, including after a kept-state fetch.
struct PlanningBacking {
    BatchedLayout canonical;
    plan::GpuHomeLayout physical;
    std::vector<std::size_t> resident;
    bool read = false;
};
struct PlanningValues final : PlannedValues {
    Word elements = 0, orbitals = 0, cut = 0;
    bool right = false;
    BatchedLayout logical;
    plan::GpuHomeLayout layout;
    std::shared_ptr<PlanningBacking> backing;
    mutable std::size_t tables = 0;
};
inline Word elements_of(const PlannedValues& v) {
    return static_cast<const PlanningValues&>(v).elements;
}

// Plans steps and actions on the host as the GPU backend plans them on its devices, and keeps
// each bond's per-device needs; values are element counts.
// The GPU QR's workspace (doubles) for a shape, as GpuFactorization queries it from cuSOLVER.
std::size_t qr_workspace(std::size_t rows, std::size_t cols);
// A GPU factorization's device footprint: records its largest QR (matrix, tau,
// status and workspace, as GpuFactorization allocates them). A provider runs its QRs one after
// another, so a device's gauge peak is the sum over its providers.
class PlanningFactorization final : public DenseFactorizationProvider {
public:
    explicit PlanningFactorization(std::size_t on) : device(on) {}
    [[nodiscard]] bool accepts(std::size_t rows, std::size_t cols) const override {
        return device_factorization_accepts(rows, cols);
    }
    [[nodiscard]] DenseSvd svd(const DenseMatrix<double>& input) const override {
        throw std::logic_error("dry run: the measurement makes no SVD: requested for a " +
                               vm::base::text(input.rows()) + "x" + vm::base::text(input.cols()) +
                               " matrix");
    }
    [[nodiscard]] DenseQr qr(DenseMatrix<double> input) const override {
        const auto rows = input.rows(), cols = input.cols();
        record(rows, cols);
        const auto rank = std::min(rows, cols);
        return {DenseMatrix<double>(rows, rank), DenseMatrix<double>(rank, cols)};
    }
    void record(std::size_t rows, std::size_t cols) const {
        const auto bytes = dry_memory::doubles(rows * cols) +
                           dry_memory::doubles(std::min(rows, cols)) + (2U * sizeof(int)) +
                           dry_memory::doubles(qr_workspace(rows, cols));
        {
            const std::lock_guard<std::mutex> hold(m);
            largest = std::max(largest, bytes);
        }
    }
    std::size_t device;
    mutable std::size_t largest = 0U;
    mutable std::mutex m;
};

class PlanningBackend final : public PlannedBackend {
public:
    [[nodiscard]] bool gpu_homes() const override { return true; }
    PlanningBackend(Word devices, Word chunk, std::size_t host,
                    std::size_t qr_devices = std::numeric_limits<std::size_t>::max())
        : devices_(devices), chunk_(chunk), host_(host),
          qr_devices_(qr_devices == std::numeric_limits<std::size_t>::max() ? devices : qr_devices),
          action_resident_(devices, 0) {
        if (!devices || !chunk)
            throw std::invalid_argument("home dry run needs positive device and chunk counts");
        for (std::size_t lane = 0; lane < device_factorizations_per_gpu; ++lane)
            for (Word d = 0; d < qr_devices_; ++d) {
                factorizations_.push_back(std::make_unique<PlanningFactorization>(d));
                providers_.push_back(factorizations_.back().get());
            }
    }
    std::vector<std::size_t> step_need, step_peak, action_need, action_peak, action_states,
        packed_left, packed_right, mix, scratch;
    Word step_source = 0, step_destination = 0, left = 0, right = 0;
    std::size_t stored = 0;
    std::string dump;
    std::size_t bond = 0;
    std::ostringstream fields;
    std::size_t stored_now = 0, expanded_from = 0, expanded_to = 0;
    bool skip = false;
    struct Stored {
        std::size_t live = 0, memory = 0, files = 0;
    };
    [[nodiscard]] Stored stored_bytes() {
        std::erase_if(held_, [](const Held& h) {
            const auto s = h.state.lock();
            return !s || s->read;
        });
        Stored result;
        for (const auto& h : held_)
            for (Word d = 0; d < devices_; ++d) {
                result.live += h.slice[d];
                (h.in_file[d] ? result.files : result.memory) += h.slice[d];
            }
        return result;
    }
    PlannedHandle load(BatchedState state, std::size_t orbitals) override {
        if (!orbitals || state.cut > orbitals || state.values.size() != state.layout.elements())
            throw std::invalid_argument("home dry load has inconsistent boundary metadata");
        begin("load");
        auto result = make(state.layout, state.layout, orbitals, state.cut, state.right);
        result->backing->resident = slices(result->layout);
        sample("load");
        return result;
    }
    PlannedStepResult step(std::span<const std::uint64_t> words, std::span<const double>,
                           PlannedHandle source, std::span<const double> bra) override {
        end_action();
        step_peak.assign(devices_, 0);
        begin("step");
        const auto& input = static_cast<const PlanningValues&>(*source);
        fetch(input);
        views(input);
        const bool handed_over = source.use_count() == 1;
        const auto counted = plan::gpu_home_step_census(
            words, input.backing->canonical, input.backing->physical, input.orbitals, !bra.empty());
        step_source = input.elements;
        step_destination = counted.canonical.elements();
        auto destination =
            make(counted.canonical, counted.canonical, input.orbitals, counted.cut, counted.right,
                 {}, plan::gpu_home_member_section(words), counted.destination_plan_bytes);
        PlannedStepResult result{destination, counted.classes, counted.blocks, counted.slabs};
        step_need.assign(devices_, 0);
        std::vector<std::vector<double>> flops(devices_, std::vector<double>(3));
        for (const auto& phase : counted.phases) {
            if (!phase.source_live && handed_over)
                input.backing->resident.assign(devices_, 0);
            std::vector<std::size_t> extra(devices_);
            for (Word d = 0; d < devices_; ++d) {
                extra[d] = phase.devices[d].payload_bytes;
                step_need[d] = std::max(step_need[d], extra[d]);
                step_peak[d] = std::max(step_peak[d], extra[d] + input.backing->resident[d] +
                                                          input.tables + destination->tables);
                for (std::size_t stage = 0; stage < 3; ++stage)
                    flops[d][stage] += phase.devices[d].flops[stage];
            }
            sample("compute", extra);
        }
        if (handed_over)
            input.backing->resident.assign(devices_, 0);
        destination->backing->resident = slices(destination->layout);
        sample("destination");
        if (!dump.empty()) {
            write_words(dump + "/s" + std::to_string(bond) + ".bin", words);
            fields << ",\"step\":{\"source\":" << step_source
                   << ",\"destination\":" << step_destination
                   << ",\"call_flops\":" << json_list(sum_flops(flops))
                   << ",\"need_per_device\":" << json_list(step_need) << '}';
        }
        return result;
    }
    PlannedHandle keep(const PlannedValues& values, const BatchedLayout&,
                       const BatchedLayout& canonical) override {
        end_action();
        begin("keep");
        const auto& source = static_cast<const PlanningValues&>(values);
        fetch(source);
        auto result = make(canonical, canonical, source.orbitals, source.cut, source.right);
        sample("download");
        result->tables = 0;
        stored_now = canonical.elements() * sizeof(double);
        stored += stored_now;
        (void)stored_bytes();
        Held kept{result->backing, slices(result->layout), {}};
        for (Word d = 0; d < devices_; ++d) {
            std::size_t used = 0;
            for (const auto& h : held_)
                used += h.in_file[d] ? 0 : h.slice[d];
            kept.in_file.push_back(used + kept.slice[d] > host_);
        }
        held_.push_back(std::move(kept));
        return result;
    }
    PlannedHandle expand(const PlannedValues& values, const BatchedAdjointExpansion& expansion,
                         const BatchedLayout& logical) override {
        if (logical.elements() != expansion.full_elements)
            throw std::invalid_argument("home dry expansion has inconsistent logical geometry");
        begin("expand");
        const auto& source = static_cast<const PlanningValues&>(values);
        fetch(source);
        expanded_from = source.backing->canonical.elements() * sizeof(double);
        expanded_to = logical.elements() * sizeof(double);
        return make(source.backing->canonical, logical, source.orbitals, source.cut, source.right,
                    source.backing);
    }
    std::vector<double> inner_products(const PlannedValues& left, const BatchedLayout& ll,
                                       const PlannedValues& right, const BatchedLayout& rl,
                                       std::span<const MemberPair> pairs) override {
        begin("inner_products");
        if (pairs.empty()) {
            sample("empty");
            return {};
        }
        const auto& l = static_cast<const PlanningValues&>(left);
        const auto& r = static_cast<const PlanningValues&>(right);
        auto a = make(l.backing->canonical, ll, l.orbitals, l.cut, l.right, l.backing);
        auto b = make(r.backing->canonical, rl, r.orbitals, r.cut, r.right, r.backing);
        fetch(l);
        fetch(r);
        std::vector<std::size_t> receive(devices_);
        for (const auto& pair : pairs) {
            if (pair.a_class >= ll.classes().size() || pair.b_class >= rl.classes().size())
                throw std::out_of_range("home dry member product class is absent");
            const auto& id = ll.classes()[pair.a_class].members.at(pair.a_member);
            const auto& partner = rl.classes()[pair.b_class].members.at(pair.b_member);
            const Word owner = plan::operator_home(id, l.orbitals, devices_);
            const Word reader = plan::operator_home(partner, r.orbitals, devices_);
            if (owner != reader) {
                if (plan::pair_operator(id.family))
                    throw std::logic_error("home dry member product would communicate a raw pair");
                receive[reader] = plan::single_batch_bytes;
            }
        }
        for (auto& bytes : receive)
            bytes += dry_memory::doubles(pairs.size() + 1);
        sample("gram", receive);
        return std::vector<double>(pairs.size());
    }
    void prepare(std::span<const std::uint64_t> words, PlannedHandle l, PlannedHandle r,
                 const Su2PairCoupledBasis& basis, int /*moving_side*/ = 0) override {
        end_action();
        action_peak.assign(devices_, 0);
        begin("prepare");
        left = elements_of(*l);
        right = elements_of(*r);
        const auto& lv = static_cast<const PlanningValues&>(*l);
        const auto& rv = static_cast<const PlanningValues&>(*r);
        fetch(lv);
        fetch(rv);
        views(lv);
        views(rv);
        action_states.resize(devices_);
        for (Word d = 0; d < devices_; ++d)
            action_states[d] =
                lv.backing->resident[d] + (lv.backing == rv.backing ? 0 : rv.backing->resident[d]);
        for (auto* v : {&action_need, &packed_left, &packed_right, &mix, &scratch})
            v->assign(devices_, 0);
        held_action_[0] = std::move(l);
        held_action_[1] = std::move(r);
        if (skip)
            return;
        const std::vector<Word> nodes(devices_, 0);
        const auto counted = plan::gpu_home_action_census(words, lv.backing->physical,
                                                          rv.backing->physical, nodes, chunk_);
        const Word vector = BatchedPairVector(basis).size();
        if (vector != counted.vector_elements)
            throw std::logic_error("home dry vector geometry differs from action words");
        const Word segment = counted.segment_elements;
        const DavidsonArena davidson({1U, 0U}, vector);
        const auto slots = davidson.capacity(solver::EigensolverConfiguration{});
        const auto vectors = davidson.fixed() + davidson.slots(slots);
        const auto solve_bytes = dry_memory::doubles(vectors * segment) +
                                 dry_memory::doubles(vectors) + dry_memory::doubles(segment);
        std::vector<std::size_t> calls(devices_), mixes(devices_), diagonals(devices_);
        std::vector<std::vector<double>> flops(devices_);
        for (Word d = 0; d < devices_; ++d) {
            const auto& c = counted.devices[d];
            action_resident_[d] = c.resident_bytes;
            const auto component = [&](const char* name, Word bytes) {
                auto [it, inserted] = action_components_.try_emplace(name, devices_, 0);
                (void)inserted;
                it->second[d] = bytes;
            };
            component("action_mix", c.mix_bytes);
            component("action_stage", c.stage_bytes);
            component("action_partial", c.partial_bytes);
            component("action_weights", c.weights_bytes);
            component("action_single_cache", c.single_cache_bytes);
            component("action_scalar_cache", c.scalar_cache_bytes);
            component("action_zero", c.zero_bytes);
            component("action_vectors", c.vector_bytes);
            component("action_pointer_tables", c.pointer_bytes);
            calls[d] = c.call_prepare_bytes;
            mixes[d] = c.mix_prepare_bytes;
            diagonals[d] = c.diagonal_prepare_bytes;
            action_need[d] = c.resident_bytes +
                             std::max({calls[d], mixes[d], diagonals[d], std::size_t(solve_bytes)});
            mix[d] = c.mix_bytes;
            scratch[d] = std::max({calls[d], mixes[d], diagonals[d]});
            flops[d].assign(c.flops.begin(), c.flops.end());
        }
        sample("calls", calls);
        sample("mixes", mixes);
        sample("diagonal", diagonals);
        sample("solve", std::vector<std::size_t>(devices_, solve_bytes));
        if (!dump.empty()) {
            Word mix_transfer_bytes = 0;
            for (const auto& t : counted.transfers)
                if (t.kind == plan::GpuHomeActionTraffic::mix)
                    mix_transfer_bytes += t.elements * sizeof(double);
            fields << ",\"mix_transfer_bytes\":" << mix_transfer_bytes;
            write_words(dump + "/a" + std::to_string(bond) + ".bin", words);
            fields << ",\"vector\":" << vector << ",\"left\":" << left << ",\"right\":" << right
                   << ",\"action\":{\"flops_per_device\":[";
            for (Word d = 0; d < devices_; ++d)
                fields << (d ? "," : "") << json_list(flops[d]);
            fields << "],\"need_per_device\":" << json_list(action_need)
                   << ",\"pool_peak_per_device\":" << json_list(action_peak)
                   << ",\"stored_per_device\":" << json_list(action_states)
                   << ",\"mix\":" << json_list(mix) << ",\"scratch\":" << json_list(scratch) << '}';
        }
    }
    BatchedSolve solve(std::span<const std::vector<double>>, std::span<const std::vector<double>>,
                       const solver::EigensolverConfiguration&,
                       const std::function<void(const std::function<void()>&)>&) override {
        throw std::logic_error("dry run: no solve");
    }
    void apply(std::span<const double>, std::span<double> output) override {
        std::fill(output.begin(), output.end(), 0.0);
    }
    PlannedActionCounts counts() const override { return {}; }
    PlannedStatistics statistics() const override { return {}; }
    // The solve census splits on the host; measurement planning records device QRs.
    std::span<const DenseFactorizationProvider* const> factorization_providers() const override {
        if (!replay)
            return {};
        return providers_;
    }
    std::size_t devices() const override { return devices_; }
    std::size_t chunk_elements() const override { return chunk_; }
    std::vector<std::size_t> capacities() const override {
        return std::vector<std::size_t>(devices_, capacity);
    }

    bool replay = false;
    bool verbose = false;
    std::size_t capacity = 0U;
    std::vector<std::size_t> peak;
    std::vector<std::string> peak_at;
    struct PeakSnapshot {
        std::size_t bond = 0;
        std::string phase;
        std::map<std::string, std::vector<std::size_t>> components;
    };
    std::vector<PeakSnapshot> peak_snapshots;
    std::vector<std::pair<std::string, std::vector<std::size_t>>> trace;
    // The engine explicitly allocates these outside the stream-ordered pool.
    static constexpr std::size_t lane_residents = std::size_t{33U} * (32U << 20U);
    // Each operation the measurement asks for, in order: a gauge since the last one first.
    void begin(std::string_view kind) {
        if (replay)
            flush_gauge();
        ++operation_number_;
        operation_ = kind;
        sample("begin");
    }
    void flush_gauge() {
        std::vector<std::size_t> extra(devices_, 0U);
        bool any = false;
        for (const auto& f : factorizations_) {
            for (std::size_t d = f->device; d < devices_; d += qr_devices_)
                extra[d] += f->largest;
            any = any || f->largest != 0U;
            f->largest = 0U;
        }
        if (any) {
            operation_ = "gauge";
            sample("qr", extra);
        }
    }
    bool report() {
        flush_gauge();
        bool fits = true;
        for (Word d = 0; d < devices_; ++d) {
            std::cout << "PEAK device " << d << " bytes " << peak[d] << '\n'
                      << "PEAK_AT device " << d << " " << peak_at[d] << " capacity " << capacity
                      << '\n';
            fits = fits && peak[d] <= capacity;
        }
        return fits;
    }

private:
    std::size_t operation_number_ = 0;
    std::string operation_ = "setup";
    std::vector<std::unique_ptr<PlanningFactorization>> factorizations_;
    std::vector<const DenseFactorizationProvider*> providers_;
    std::vector<std::weak_ptr<PlanningValues>> states_;
    std::array<PlannedHandle, 2> held_action_;
    Word devices_, chunk_;
    std::size_t host_, qr_devices_;
    std::vector<std::size_t> action_resident_;
    std::map<std::string, std::vector<std::size_t>> action_components_;
    struct Held {
        std::weak_ptr<PlanningBacking> state;
        std::vector<std::size_t> slice;
        std::vector<bool> in_file;
    };
    std::vector<Held> held_;
    void end_action() {
        held_action_ = {};
        action_resident_.assign(devices_, 0);
        action_components_.clear();
    }
    std::vector<std::size_t> slices(const plan::GpuHomeLayout& layout) const {
        std::vector<std::size_t> result;
        result.reserve(layout.elements.size());
        for (Word n : layout.elements)
            result.push_back(dry_memory::doubles(n));
        return result;
    }
    std::shared_ptr<PlanningValues> make(const BatchedLayout& canonical,
                                         const BatchedLayout& logical, Word orbitals, Word cut,
                                         bool right, std::shared_ptr<PlanningBacking> backing = {},
                                         std::span<const Word> prepared = {}, Word alongside = 0) {
        plan::HostArena geometry, retained;
        const auto planned = plan::gpu_home_layout(plan::HostExecution{}, canonical, logical, right,
                                                   orbitals, devices_, prepared, geometry);
        const auto layout = plan::read_gpu_home_layout(plan::HostExecution{}, planned);
        const auto physical =
            plan::retain_gpu_home_layout(plan::HostExecution{}, planned.canonical, retained);
        (void)plan::retain_gpu_home_aliases(plan::HostExecution{}, planned.layout,
                                            planned.canonical, physical, retained);
        sample("layout",
               std::vector<std::size_t>(devices_, geometry.bytes + retained.bytes + alongside));
        auto result = std::make_shared<PlanningValues>();
        result->elements = canonical.elements();
        result->orbitals = orbitals;
        result->cut = cut;
        result->right = right;
        result->logical = logical;
        result->layout = layout;
        result->tables = retained.bytes;
        if (!backing) {
            backing = std::make_shared<PlanningBacking>();
            backing->canonical = canonical;
            backing->physical = layout;
            backing->resident.assign(devices_, 0);
        }
        result->backing = std::move(backing);
        states_.push_back(result);
        return result;
    }
    void fetch(const PlanningValues& state) {
        if (state.backing->resident.empty() ||
            std::ranges::all_of(state.backing->resident, [](std::size_t n) { return n == 0; })) {
            state.backing->resident = slices(state.backing->physical);
            state.backing->read = true;
            sample("fetch");
        }
    }
    void views(const PlanningValues& state) {
        if (state.tables)
            return;
        auto planned = make(state.backing->canonical, state.logical, state.orbitals, state.cut,
                            state.right, state.backing);
        state.tables = std::exchange(planned->tables, 0);
    }
    void sample(std::string_view phase, std::vector<std::size_t> extra = {}) {
        if (extra.empty())
            extra.assign(devices_, 0);
        auto components = action_components_;
        components["phase_transient"] = extra;
        auto& boundary_payload = components["boundary_payload"];
        auto& boundary_metadata = components["boundary_metadata"];
        boundary_payload.assign(devices_, 0);
        boundary_metadata.assign(devices_, 0);
        std::erase_if(states_, [](const auto& w) { return w.expired(); });
        std::set<const PlanningBacking*> seen;
        for (const auto& weak : states_)
            if (const auto v = weak.lock()) {
                for (Word d = 0; d < devices_; ++d) {
                    extra[d] += v->tables;
                    boundary_metadata[d] += v->tables;
                }
                if (seen.insert(v->backing.get()).second)
                    for (Word d = 0; d < devices_; ++d) {
                        extra[d] += v->backing->resident[d];
                        boundary_payload[d] += v->backing->resident[d];
                    }
            }
        for (Word d = 0; d < devices_; ++d)
            extra[d] += action_resident_[d];
        if (operation_ == "step" && !step_peak.empty())
            for (Word d = 0; d < devices_; ++d)
                step_peak[d] = std::max(step_peak[d], extra[d]);
        if (operation_ == "prepare" && !action_peak.empty())
            for (Word d = 0; d < devices_; ++d)
                action_peak[d] = std::max(action_peak[d], extra[d]);
        if (!replay)
            return;
        const auto where = "operation " + std::to_string(operation_number_) + " " + operation_ +
                           " phase " + std::string(phase);
        if (peak.empty()) {
            peak.assign(devices_, 0);
            peak_at.resize(devices_);
            peak_snapshots.resize(devices_);
        }
        trace.emplace_back(where, extra);
        for (Word d = 0; d < devices_; ++d) {
            if (extra[d] > peak[d]) {
                peak[d] = extra[d];
                peak_at[d] = where;
                peak_snapshots[d] = {bond, where, components};
            }
            if (verbose)
                std::cout << "LIVE " << where << " device " << d << " bytes " << extra[d]
                          << " capacity " << capacity << '\n';
        }
    }
};

// Thin QR changes only the normalized bond; providers record the same assigned QR shapes.
void normalize_shapes(MpsTensor& site, MpsTensor& adjacent, bool left,
                      vm::execution::TaskExecutor* executor,
                      std::span<const DenseFactorizationProvider* const> providers);

} // namespace vibemaquis::planning

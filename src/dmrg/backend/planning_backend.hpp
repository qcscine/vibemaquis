#pragma once
#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/backend/member_products.hpp"
#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/backend/planning_memory.hpp"
#include "dmrg/backend/slab_rows.hpp"
#include "dmrg/backend/step_density.hpp"
#include "dmrg/contraction/batched_action.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/contraction/batched_cut_plan.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/plan/action_calls.hpp"
#include "dmrg/plan/action_plan.hpp"
#include "dmrg/plan/execution.hpp"
#include "dmrg/plan/home_routes.hpp"
#include "dmrg/plan/memory.hpp"
#include "dmrg/plan/mix_plan.hpp"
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
#include <thread>
#include <tuple>
#include <vector>

namespace vibemaquis::planning {
using plan::Index;
using plan::Word;

constexpr double gb = 1.0e-9; // numeric-literal: bytes to GB

// Call pointers are never followed: the census reads only the listed keys and counts.
// NOLINTNEXTLINE(performance-no-int-to-ptr)
inline double* const fake = reinterpret_cast<double*>(std::uintptr_t{1} << 32U);

inline void write_words(const std::string& path, std::span<const std::uint64_t> words) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()),
              static_cast<std::streamsize>(words.size() * sizeof(std::uint64_t)));
}

// body(d) for every device on its own thread.
inline void each_device(Word devices, const std::function<void(Word)>& body) {
    std::vector<std::thread> threads;
    for (Word d = 0U; d < devices; ++d)
        threads.emplace_back(body, d);
    for (auto& t : threads)
        t.join();
}

// GEMM shape classes (phase, m, n, k) -> (entries, flops).
using Classes = std::map<std::tuple<Word, Word, Word, Word>, std::pair<double, double>>;
inline void add_calls(const plan::Calls& calls, Word phase_word, Word m_word, Classes& classes,
                      std::vector<double>& phase_flops) {
    for (std::size_t r = 0U; r < calls.keys.size(); ++r) {
        const Word* k = calls.keys[r].w;
        const auto phase = phase_word == ~Word{0} ? Word{0} : k[phase_word];
        const double flops = plan::flops_per_multiply_add * double(k[m_word]) *
                             double(k[m_word + 1U]) * double(k[m_word + 2U]) *
                             double(calls.count[r]);
        auto& c = classes[{phase, k[m_word], k[m_word + 1U], k[m_word + 2U]}];
        c.first += double(calls.count[r]);
        c.second += flops;
        if (phase >= phase_flops.size())
            phase_flops.resize(phase + 1U, 0.0);
        phase_flops[phase] += flops;
    }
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
inline std::string json_classes(const Classes& classes) {
    std::ostringstream o;
    o << "[";
    bool first = true;
    for (const auto& [key, v] : classes) {
        o << (first ? "" : ",") << "[" << std::get<0>(key) << "," << std::get<1>(key) << ","
          << std::get<2>(key) << "," << std::get<3>(key) << "," << v.first << "]";
        first = false;
    }
    return o.str() + "]";
}
inline std::string json_device_classes(const std::vector<Classes>& per_device) {
    std::string out = "[";
    for (std::size_t d = 0U; d < per_device.size(); ++d) {
        // Appends, not `+`: GCC 12 reports a false -Wrestrict on the concatenation.
        if (d > 0U)
            out += ',';
        out += json_classes(per_device[d]);
    }
    return out + "]";
}
template <class T>
inline std::string json_list(const std::vector<T>& v) {
    std::ostringstream o;
    o << "[";
    for (std::size_t i = 0U; i < v.size(); ++i)
        o << (i == 0U ? "" : ",") << v[i];
    return o.str() + "]";
}

// The action's work graph: positions (left members, then right ones) with their work, and the
// resources they read or write with their bytes: left slab rows, right slab rows, mix columns,
// input sectors, output sectors (kinds 0..4); a position reading a mix column also reads the rows
// that column combines. Binary, all u64: P, R, I; work[P]; stage-1 work[P] and its output elements
// [P] (once per group and stage row); kind[R]; bytes[R]; first[P + 1] (each
// position's first interval); I intervals [first resource, end) per position, sorted and merged.
inline void write_graph(const std::string& path, const plan::ActionPlan& P,
                        const plan::ActionParts& parts) {
    using namespace plan::action_detail;
    const auto positions = static_cast<std::size_t>(P.members);
    const Index left_slabs = P.slabs[0].count, slabs = left_slabs + P.slabs[1].count;
    const Word* slab_position = parts.slab_position;
    const Word rows_total = slab_position[slabs];
    const auto slab = [&](Word side, Word q) {
        return (side == 0U ? P.slabs[0].rows : P.slabs[1].rows) + q * slab_words;
    };
    std::vector<std::uint64_t> kind, bytes;
    for (Index q = 0; q < slabs; ++q) {
        const Word side = q < left_slabs ? 0U : 1U;
        const Word* d = slab(side, Word(side == 0U ? q : q - left_slabs));
        for (Word r = slab_position[q]; r < slab_position[q + 1]; ++r) {
            kind.push_back(side);
            bytes.push_back(d[2] * d[3] * sizeof(double));
        }
    }
    std::vector<std::uint64_t> column_base(static_cast<std::size_t>(P.mix_blocks_count) + 1U,
                                           rows_total);
    std::vector<std::pair<Word, Word>> mix_rows; // per mix column, the slab rows it combines
    for (Index b = 0; b < P.mix_blocks_count; ++b) {
        const Word* mb = P.mix_blocks + b * mix_block_words;
        column_base[b + 1] = column_base[b] + mb[3];
        const Word side = mb[0] != 0U ? 0U : 1U;
        const Word* d = slab(side, mb[1]);
        const Word base = slab_position[side == 0U ? mb[1] : Word(left_slabs) + mb[1]] + mb[4];
        for (Word c = 0; c < mb[3]; ++c) {
            kind.push_back(2U);
            bytes.push_back(d[2] * d[3] * sizeof(double));
            const Word* column = P.columns + (mb[7] + c) * column_words;
            mix_rows.emplace_back(base + column[1], base + column[2] + 1U);
        }
    }
    const auto supers = static_cast<std::uint64_t>(P.supers.count);
    const auto sector_base = kind.size();
    for (Word io = 0U; io < 2U; ++io)
        for (std::uint64_t q = 0U; q < supers; ++q) {
            kind.push_back(3U + io);
            bytes.push_back(super_dims(P, q).elements() * sizeof(double));
        }
    std::vector<std::array<std::uint64_t, 3>> visits; // position, first resource, end
    std::set<std::pair<Word, Word>> staged;
    std::vector<std::uint64_t> stage_work(positions, 0U), stage_out(positions, 0U);
    for (Index q = 0; q < P.runs_count; ++q) {
        const RecordView v = record_view(P, parts.run_record[q]);
        if (!v.valid())
            continue;
        const Word* run = P.runs + q * run_words;
        const Word side = v.right_first != 0U ? 1U : 0U, other = 1U - side;
        const Word low = stage_row(v.right_first, run);
        // Stage 1 once per (group, stage row): its work and output elements.
        const Word inner = v.right_first != 0U ? v.in.cols : v.in.rows;
        const Word stage_cols = slab_dims(P, v.right_first, v.stage_slab()).cols;
        const bool mixed = (run[3] & (other == 0U ? 2U : 1U)) != 0U;
        const auto slab_row = [&](Word sd, Word sl) {
            return slab_position[sd == 0U ? sl : Word(left_slabs) + sl];
        };
        for (Word m = 0U; m < run[1]; ++m) {
            const Word stage = slab_row(side, v.stage_slab()) + low + m;
            const Word operand =
                mixed ? column_base[run[4]] + run[5] + m
                      : slab_row(other, v.record[2 + other]) + (other == 0U ? run[0] : run[2]) + m;
            const Word position = P.positions[stage];
            if (staged.insert({v.group, stage}).second) {
                stage_work[position] += 2U * v.in.tiles * v.in.rows * v.in.cols * stage_cols;
                stage_out[position] += v.in.tiles * v.in.rows * v.in.cols * stage_cols / inner;
            }
            for (const std::uint64_t r :
                 {std::uint64_t{stage}, std::uint64_t{operand}, sector_base + v.record[0],
                  sector_base + supers + v.record[1]})
                visits.push_back({position, r, r + 1U});
            if (mixed) // a mix column combines a range of its slab's rows
                visits.push_back({position, mix_rows[operand - rows_total].first,
                                  mix_rows[operand - rows_total].second});
        }
    }
    // Per position its resources as sorted, merged intervals.
    std::sort(visits.begin(), visits.end());
    std::vector<std::uint64_t> first(positions + 1U, 0U), intervals;
    for (std::size_t i = 0U; i < visits.size();) {
        const auto p = visits[i][0];
        auto lo = visits[i][1], hi = visits[i][2];
        for (++i; i < visits.size() && visits[i][0] == p; ++i) {
            if (visits[i][1] > hi) {
                intervals.insert(intervals.end(), {lo, hi});
                ++first[p + 1U];
                lo = visits[i][1];
            }
            hi = std::max(hi, visits[i][2]);
        }
        intervals.insert(intervals.end(), {lo, hi});
        ++first[p + 1U];
    }
    for (std::size_t p = 0U; p < positions; ++p)
        first[p + 1U] += first[p];
    std::ofstream out(path, std::ios::binary);
    const auto put = [&](const std::vector<std::uint64_t>& v) {
        out.write(reinterpret_cast<const char*>(v.data()),
                  static_cast<std::streamsize>(v.size() * sizeof(std::uint64_t)));
    };
    put({positions, kind.size(), intervals.size() / 2U});
    put(std::vector<std::uint64_t>(parts.work, parts.work + positions));
    put(stage_work);
    put(stage_out);
    put(kind);
    put(bytes);
    put(first);
    put(intervals);
}

// A state's size and, as the GPU backend keeps them, its cuts over the devices and the full layout
// whose ownership it inherits (none: a loaded state, cut at plan::column_cuts).
struct PlanningValues final : PlannedValues, std::enable_shared_from_this<PlanningValues> {
    explicit PlanningValues(Word e, std::vector<Word> c = {}, std::vector<Word> rows = {},
                            std::vector<Word> full = {})
        : elements(e), cuts(std::move(c)), full_rows(std::move(rows)), full_cuts(std::move(full)) {}
    Word elements;
    mutable std::vector<std::size_t> resident;
    mutable std::shared_ptr<const PlanningValues> pending;
    mutable std::vector<Word> blocks;
    mutable std::vector<Word> cuts;
    mutable plan::OperandHomes homes;
    std::vector<Word> full_rows, full_cuts;
    mutable bool read = false; // a kept state read back: its store holds it no more
};
inline Word elements_of(const PlannedValues& v) {
    return static_cast<const PlanningValues&>(v).elements;
}

// Plans steps and actions on the host as the GPU backend plans them on its devices, and keeps
// each bond's per-device needs; values are element counts.
// The GPU QR's workspace (doubles) for a shape, as GpuFactorization queries it from cuSOLVER.
std::size_t qr_workspace(std::size_t rows, std::size_t cols);
std::size_t eigen_workspace(std::size_t n);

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
    [[nodiscard]] DenseEigen eigen(DenseMatrix<double> input) const override {
        const auto n = input.rows();
        if (n == 0U || input.cols() != n)
            throw std::invalid_argument("dry density eigensolve requires a square matrix: got " +
                                        vm::base::text(n) + "x" + vm::base::text(input.cols()));
        const auto bytes = dry_memory::doubles(n * n) + dry_memory::doubles(n) + sizeof(int) +
                           dry_memory::doubles(eigen_workspace(n));
        const std::lock_guard<std::mutex> hold(m);
        largest = std::max(largest, bytes);
        return {std::move(input), std::vector<double>(n)};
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
    // `host`: bytes of stored states each GPU's store keeps in memory (the node's share).
    PlanningBackend(Word devices, Word chunk, std::size_t host,
                    std::size_t qr_devices = std::numeric_limits<std::size_t>::max())
        : devices_(devices), chunk_(chunk), host_(host),
          qr_devices_(qr_devices == std::numeric_limits<std::size_t>::max() ? devices
                                                                            : qr_devices) {
        for (std::size_t lane = 0; lane < device_factorizations_per_gpu; ++lane)
            for (Word d = 0; d < qr_devices_; ++d) {
                factorizations_.push_back(std::make_unique<PlanningFactorization>(d));
                providers_.push_back(factorizations_.back().get());
            }
    }

    std::vector<std::size_t> step_need, step_peak, action_need, packed_left, packed_right, mix,
        scratch;
    std::vector<std::size_t> action_bytes;
    std::size_t solve_bytes = 0U;
    Word step_source = 0U, step_destination = 0U, left = 0U, right = 0U;
    std::size_t stored = 0U; // bytes kept so far
    // The census (with --dump): the directory, the bond being replayed and its JSON fields.
    std::string dump;
    std::size_t bond = 0U;
    std::ostringstream fields;
    std::size_t stored_now = 0U, expanded_from = 0U, expanded_to = 0U;
    bool skip = false; // a bond outside --census-bonds: replayed, not sized
    // One file per device: action shares are listed concurrently.
    void dump_calls(const char* source, Word device, const plan::Calls& calls) const {
        if (dump.empty())
            return;
        std::ofstream out(dump + "/calls" + std::to_string(bond) + "-" + std::to_string(device) +
                              ".jsonl",
                          std::ios::app);
        for (std::size_t r = 0; r < calls.keys.size(); ++r)
            for (Index at = 0; at < calls.count[r]; at += 65535) {
                out << "{\"source\":\"" << source << "\",\"key\":[";
                for (std::size_t j = 0; j < 10; ++j)
                    out << (j == 0 ? "" : ",") << calls.keys[r].w[j];
                out << "],\"batch\":" << std::min<Index>(65535, calls.count[r] - at) << "}\n";
            }
    }
    void dump_dense(const char* source, Word device, const Word* dense, Index count) const {
        if (dump.empty())
            return;
        std::ofstream out(dump + "/calls" + std::to_string(bond) + "-" + std::to_string(device) +
                              ".jsonl",
                          std::ios::app);
        for (Index e = 0; e < count; ++e) {
            plan::list_dense_gemms(dense + e * plan::step_detail::dense_words, [&](const Word* d) {
                if (d[3] == 0)
                    return;
                out << "{\"source\":\"" << source << "\",\"key\":[0,0,0," << d[9] << ',' << d[2]
                    << ',' << d[6] << ',' << d[5] << ',' << d[11] << ',' << d[5] << ',' << d[10]
                    << "],\"batch\":" << d[3] << ",\"strides\":[" << d[8] << ",0," << d[4]
                    << "]}\n";
            });
        }
    }
    // The stored states still held (the sweep drops one once its reader has read it): in all, in
    // host memory and in files, over every GPU's store.
    struct Stored {
        std::size_t live = 0U, memory = 0U, files = 0U;
    };
    [[nodiscard]] Stored stored_bytes() {
        std::erase_if(held_, [](const Held& h) {
            const auto s = h.state.lock();
            return !s || s->read;
        });
        Stored out;
        for (const auto& h : held_)
            for (Word d = 0U; d < devices_; ++d) {
                out.live += h.slice[d];
                (h.in_file[d] ? out.files : out.memory) += h.slice[d];
            }
        return out;
    }

    PlannedHandle load(std::vector<double> values) override {
        begin("load");
        auto out = make(values.size());
        sample("load");
        return out;
    }
    PlannedStepResult step(std::span<const std::uint64_t> words, std::span<const double>,
                           PlannedHandle source, std::span<const double> bra) override {
        action_states_ = {};
        action_resident_.clear();
        begin("step");
        dry_memory::Arena arena;
        const plan::HostExecution x;
        const auto p = plan::plan_step(x, words.data(), static_cast<Index>(words.size()), devices_,
                                       plan::step_round_cap, arena);
        step_need.assign(devices_, 0U);
        step_source = elements_of(*source);
        step_destination = p.destination.elements;
        const auto& full = p.in.trimmed != 0U ? p.full : p.destination;
        PlannedStepResult result;
        result.classes.assign(full.classes, full.classes + full.class_count * 3);
        result.blocks.assign(full.blocks, full.blocks + full.block_count * 2);
        result.slabs.assign(full.slabs, full.slabs + full.slab_count * 6);
        // Its ownership as the GPU backend gives it: the full layout's column cuts, inherited.
        const std::vector<Word> full_rows(full.slabs, full.slabs + full.slab_count * 6);
        auto full_cuts = plan::column_cuts(full_rows, full.elements, devices_);
        const auto kept =
            p.in.trimmed != 0U
                ? plan::derived_cuts(
                      std::vector<Word>(p.destination.slabs,
                                        p.destination.slabs + p.destination.slab_count * 6),
                      p.destination.elements, full_rows, full_cuts)
                : full_cuts;
        auto destination = make(p.destination.elements, kept, full_rows, std::move(full_cuts));
        result.values = destination;
        if (skip)
            return result;
        const auto& v = static_cast<const PlanningValues&>(*source);
        const std::vector<Word> source_rows(p.in.source_slabs.rows,
                                            p.in.source_slabs.rows + p.in.source_slabs.count * 6);
        const auto source_cuts = cuts_for(v, source_rows, step_source);
        const bool handed_over = source.use_count() == 1;
        std::vector<std::vector<std::vector<Word>>> needs(devices_);
        std::vector<std::size_t> gathered(devices_), computed(devices_), route_plan(devices_);
        std::vector<dry_memory::Arena> shares_arena(devices_);
        std::vector<plan::StepShare> shares(devices_);
        for (Word d = 0; d < devices_; ++d) {
            shares[d] = plan::step_share(x, p, d, shares_arena[d]);
            auto& mine = needs[d];
            mine.resize(devices_);
            const auto& share = shares[d];
            Word segments = 0, columns = 0;
            for (Index q = 0; q < p.in.source_slabs.count; ++q) {
                const auto* sl = source_rows.data() + q * 6;
                const auto* sub = share.source_sub + q * 3;
                const Word height = sl[2] * sub[2];
                for (Word c = 0; height != 0 && c < sl[3]; ++c)
                    copy_plan::split_source(source_cuts, v.homes,
                                            sl[5] + sl[2] * (sub[1] + sl[4] * c), height,
                                            sub[0] + height * c, mine);
                for (Word e = 0; e < devices_; ++e) {
                    segments += p.source_range_count[e * Word(p.in.source_slabs.count) + Word(q)];
                    columns +=
                        sl[3] * p.source_range_count[e * Word(p.in.source_slabs.count) + Word(q)];
                }
            }
            if (!v.homes.empty()) {
                const auto& h = v.homes;
                route_plan[d] =
                    (h.slabs.size() + h.block_first.size() + h.first.size() + h.run_end.size()) *
                        sizeof(Word) +
                    h.blocks.size() * sizeof(plan::OperandHomes::Block) +
                    dry_memory::route_generation(segments, columns,
                                                 devices_ * Word(p.in.source_slabs.count));
            }
        }

        std::vector<Classes> classes(devices_);
        std::vector<std::vector<double>> phase_flops(devices_);
        std::vector<Word> source_elements(devices_), temporary_elements(devices_);
        for (Word d = 0U; d < devices_; ++d) {
            auto& a = shares_arena[d];
            const auto& share = shares[d];
            // As the GPU allocates it: gathered and prepared buffers, its destination slice, and
            // its tables (the plan, its share and two call lists, one per round buffer).
            const auto sizes = plan::step_buffers(p, share, devices_, !bra.empty());
            std::vector<std::vector<Word>> send(devices_);
            for (Word e = 0; e < devices_; ++e)
                if (e != d)
                    send[e] = needs[e][d];
            const auto exchange =
                dry_memory::exchange(d, devices_, send, needs[d], !v.homes.empty());
            if (!v.homes.empty())
                route_plan[d] +=
                    arena.pool_bytes + a.pool_bytes + exchange +
                    dry_memory::exchange_plan_scratch(devices_, step_source, send, needs[d], false);
            gathered[d] =
                arena.pool_bytes + a.pool_bytes + dry_memory::doubles(sizes.gathered) + exchange;
            const auto before_calls = a.pool_bytes;
            const auto calls =
                plan::step_calls(x, share, fake, fake, fake, fake, fake, plan::step_batch_cap, a);
            dump_calls("step", d, calls);
            dump_dense("step-dense-a", d, share.phase_a.dense, share.phase_a.dense_count);
            dump_dense("step-dense-c", d, p.phase_c.dense, p.phase_c.dense_count);
            // The second round buffer's list is the same list.
            computed[d] = gathered[d] + dry_memory::doubles(sizes.prepared) +
                          dry_memory::doubles(kept[d + 1U] - kept[d]) +
                          2U * (a.pool_bytes - before_calls);
            step_need[d] = computed[d];
            source_elements[d] = share.source_elements;
            temporary_elements[d] = share.temporary_elements;
            if (!dump.empty())
                add_calls(calls, 2U, 4U, classes[d], phase_flops[d]);
        }
        step_peak.resize(devices_);
        const auto source_slices = v.homes.empty() ? slices(source_cuts) : v.resident;
        for (Word d = 0; d < devices_; ++d) {
            step_peak[d] = std::max(gathered[d] + source_slices[d],
                                    computed[d] + (handed_over ? 0U : source_slices[d]));
            if (v.pending)
                step_peak[d] =
                    std::max(step_peak[d],
                             gathered[d] + source_slices[d] + v.pending->resident[d] +
                                 dry_memory::copy_work(v.blocks, v.pending->cuts, source_cuts, d));
        }
        if (v.homes.empty())
            at_cuts(v, source_cuts, gathered);
        else
            sample("source_route_plan", route_plan);
        sample("gather", gathered);
        if (handed_over)
            v.resident.assign(devices_, 0U);
        sample("compute", computed);
        destination->resident = slices(kept);
        sample("destination");
        if (!dump.empty()) {
            write_words(dump + "/s" + std::to_string(bond) + ".bin", words);
            double products = 0.0;
            for (Index q = 0; q < p.products_count; ++q)
                products += p.product_flops[q];
            fields << ",\"step\":{\"source\":" << elements_of(*source)
                   << ",\"destination\":" << p.destination.elements
                   << ",\"product_flops\":" << products
                   << ",\"call_flops\":" << json_list(sum_flops(phase_flops))
                   << ",\"source_per_device\":" << json_list(source_elements)
                   << ",\"temporaries_per_device\":" << json_list(temporary_elements)
                   << ",\"need_per_device\":" << json_list(step_need)
                   << ",\"classes_per_device\":" << json_device_classes(classes) << "}";
        }
        return result;
    }
    // As the GPU backend keeps a state: its members of `to`, owned as `from`'s columns are; each
    // Replays complete-member steps, density Grams and the existing eigensolver providers.
    [[nodiscard]] ReducedBlockMatrix step_density(std::span<const std::vector<std::uint64_t>> words,
                                                  std::span<const std::vector<double>> sites,
                                                  std::span<const double> weights,
                                                  std::span<const double> bra, PlannedHandle source,
                                                  ReducedBlockMatrix density,
                                                  double noise) override {
        action_states_ = {};
        action_resident_.clear();
        begin("white");
        if (words.size() != devices_ || sites.size() != weights.size() ||
            elements_of(*source) == 0U || !std::isfinite(noise) || noise <= 0.0)
            throw std::invalid_argument(
                "dry step density input counts differ: " + vm::base::text(words.size()) +
                " word lists for " + vm::base::text(devices_) + " devices, " +
                vm::base::text(sites.size()) + " sites, " + vm::base::text(weights.size()) +
                " weights, source elements " + vm::base::text(elements_of(*source)) + ", noise " +
                vm::base::text(noise));
        std::size_t density_bytes = 0U;
        for (const auto& b : density.blocks())
            density_bytes += dry_memory::doubles(b.values.size());
        std::vector<std::size_t> need(devices_);
        const StepDensity packed(density);
        std::vector<double> flops(devices_, 0.0);
        std::vector<std::size_t> gram_calls(devices_);
        std::vector<std::vector<std::vector<Word>>> needs(devices_);
        each_device(devices_, [&](Word d) {
            plan::HostArena arena;
            const plan::HostExecution x;
            const auto p = plan::plan_step(x, words[d].data(), Index(words[d].size()), 1U,
                                           plan::step_round_cap, arena);
            const auto share = plan::step_share(x, p, 0U, arena);
            flops[d] = std::accumulate(p.product_flops, p.product_flops + p.products_count, 0.0);
            auto grams = step_grams(x, p, packed);
            if (d == 0U) {
                const auto base = base_grams(x, p, packed);
                grams.insert(grams.end(), base.begin(), base.end());
            }
            gram_calls[d] = grams.size() * sites.size();
            for (const auto& gram : grams)
                flops[d] += 2.0 * double(gram.n) * double(gram.n) * double(gram.k);
            flops[d] *= double(sites.size());
            const auto before_calls = arena.bytes;
            (void)plan::step_calls(x, share, fake, fake, fake, fake, fake, plan::step_batch_cap,
                                   arena);
            const auto call_bytes = arena.bytes - before_calls;
            const std::vector<Word> rows(p.in.source_slabs.rows,
                                         p.in.source_slabs.rows + p.in.source_slabs.count * 6);
            const auto cuts =
                cuts_for(static_cast<const PlanningValues&>(*source), rows, p.source_elements);
            auto& mine = needs[d];
            mine.resize(devices_);
            for (Index q = 0; q < p.in.source_slabs.count; ++q) {
                const auto* sl = rows.data() + q * 6;
                const auto* sub = share.source_sub + q * 3;
                const auto height = sl[2] * sub[2];
                if (height != 0U)
                    for (Word c = 0; c < sl[3]; ++c)
                        copy_plan::split_source(cuts,
                                                static_cast<const PlanningValues&>(*source).homes,
                                                sl[5] + sl[2] * (sub[1] + sl[4] * c), height,
                                                sub[0] + height * c, mine);
            }
            const auto bytes = plan::step_buffers(p, share, devices_, !bra.empty());
            need[d] = arena.bytes + call_bytes + dry_memory::doubles(bytes.gathered) +
                      dry_memory::doubles(bytes.prepared) + density_bytes;
        });
        for (Word d = 0; d < devices_; ++d) {
            std::vector<std::vector<Word>> send(devices_);
            for (Word e = 0; e < devices_; ++e)
                if (e != d)
                    send[e] = needs[e][d];
            need[d] +=
                dry_memory::exchange(d, devices_, send, needs[d],
                                     !static_cast<const PlanningValues&>(*source).homes.empty());
            action_need[d] = std::max(action_need[d], need[d]);
        }
        sample("density", need);
        std::vector<std::size_t> blocks(density.size());
        std::iota(blocks.begin(), blocks.end(), std::size_t{0});
        const auto providers = factorizations_on_device(providers_, 0U);
        for (const auto* on : providers)
            static_cast<const PlanningFactorization*>(on)->largest = 0U;
        (void)factorize_shared(
            blocks, providers, nullptr,
            [&](std::size_t b) {
                const auto n = density.blocks()[b].values.rows();
                return std::pair{n, n};
            },
            [&](std::size_t b, const DenseFactorizationProvider* on) {
                if (on != nullptr) {
                    const auto n = density.blocks()[b].values.rows();
                    (void)on->eigen(DenseMatrix<double>(n, n));
                }
            });
        std::size_t eigen_bytes = 0U;
        for (const auto* on : providers)
            eigen_bytes += static_cast<const PlanningFactorization*>(on)->largest;
        action_need[0] = std::max(action_need[0], eigen_bytes);
        std::vector<std::size_t> eigen_need(devices_, 0U);
        eigen_need[0] = eigen_bytes;
        sample("eigen", eigen_need);
        if (!dump.empty())
            fields << ",\"white\":{\"need_per_device\":" << json_list(need)
                   << ",\"flops_per_device\":" << json_list(flops)
                   << ",\"gram_calls_per_device\":" << json_list(gram_calls)
                   << ",\"density_bytes\":" << density_bytes << ",\"eigen_bytes\":" << eigen_bytes
                   << "}";
        return density;
    }
    // GPU's slice in memory while its share of the budget allows, else in a file, for good.
    PlannedHandle keep(const PlannedValues& values, const BatchedLayout& from,
                       const BatchedLayout& to) override {
        begin("keep");
        auto full = slab_rows(from);
        auto full_cuts = plan::column_cuts(full, from.elements(), devices_);
        auto cuts = plan::derived_cuts(slab_rows(to), to.elements(), full, full_cuts);
        const auto& source = static_cast<const PlanningValues&>(values);
        if (source.homes.empty())
            at_cuts(source, full_cuts);
        std::vector<Word> blocks;
        for (std::size_t c = 0; c < to.classes().size(); ++c) {
            const auto& cls = to.classes()[c];
            for (std::size_t b = 0; b < cls.blocks.size(); ++b) {
                const auto& slab = to.slab(c, b);
                for (std::size_t member = 0; member < cls.members.size(); ++member) {
                    const auto found = from.find(cls.members[member]);
                    if (!found)
                        throw std::logic_error(
                            "trim source lacks a member: class " + vm::base::text(c) + " member " +
                            vm::base::text(member) +
                            vm::base::call_site(std::source_location::current()));
                    const auto fb = from.find_block(found->first, slab.source, slab.target);
                    if (fb == BatchedLayout::npos)
                        continue;
                    blocks.insert(blocks.end(), {from.offset(found->first, fb, found->second),
                                                 to.offset(c, b, member),
                                                 from.leading_dimension(found->first, fb),
                                                 slab.leading_dimension(), slab.rows, slab.cols, 0U,
                                                 plan::as_word(1.0), 1U});
                }
            }
        }
        auto stored_state = make(to.elements(), cuts, full, full_cuts);
        const auto trimmed = copy_part(source, blocks, cuts, {}, "trim");
        stored_state->resident = trimmed;
        sample("download");
        stored_state->resident.assign(devices_, 0U);
        const auto& v = *stored_state;
        stored += v.elements * sizeof(double);
        stored_now = v.elements * sizeof(double);
        // shortcut: production frees the state it reads ahead one read early; counting it until
        // its own read predicts slightly more files.
        std::erase_if(held_, [](const Held& h) {
            const auto s = h.state.lock();
            return !s || s->read;
        });
        Held kept{stored_state, {}, {}};
        for (Word d = 0U; d < devices_; ++d) {
            const Word size = v.cuts[d + 1U] - v.cuts[d];
            std::size_t used = 0U;
            for (const auto& h : held_)
                used += h.in_file[d] ? 0U : h.slice[d];
            kept.slice.push_back(size * sizeof(double));
            kept.in_file.push_back(used + size * sizeof(double) > host_);
        }
        held_.push_back(std::move(kept));
        return stored_state;
    }
    PlannedHandle expand(const PlannedValues& from, const BatchedAdjointExpansion& e) override {
        begin("expand");
        expanded_from = elements_of(from) * sizeof(double);
        expanded_to = e.full_elements * sizeof(double);
        const auto& v = static_cast<const PlanningValues&>(from);
        v.read = true;
        v.resident = slices(v.cuts);
        sample("fetch");
        auto out = make(e.full_elements, {}, v.full_rows, v.full_cuts);
        out->pending = v.shared_from_this();
        for (const auto& b : e.blocks)
            out->blocks.insert(out->blocks.end(),
                               {b.source, b.destination, b.source_ld, b.destination_ld, b.rows,
                                b.cols, b.transposed ? 1U : 0U, plan::as_word(b.scale), b.batch});
        return out;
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
        if (l.cuts.empty() || l.pending)
            at_cuts(l, plan::column_cuts(slab_rows(ll), ll.elements(), devices_));
        if (r.cuts.empty() || r.pending)
            at_cuts(r, plan::column_cuts(slab_rows(rl), rl.elements(), devices_));
        const auto gram = plan_member_gram(ll, pairs, rl, r.cuts);
        const auto words = [&](const std::vector<MemberGram::Part>& parts) {
            std::vector<Word> cuts(devices_ + 1U), blocks;
            Word at = 0;
            for (Word d = 0; d < devices_; ++d) {
                cuts[d] = at;
                for (const auto& c : parts[d].copies)
                    blocks.insert(blocks.end(), {c.from, at + c.to, c.ld, c.rows, c.rows, c.cols,
                                                 0U, plan::as_word(1.0), 1U});
                at += parts[d].elements;
            }
            cuts.back() = at;
            return std::pair{cuts, blocks};
        };
        const auto [lcuts, lblocks] = words(gram.left);
        const auto [rcuts, rblocks] = words(gram.right);
        const auto x = copy_part(l, lblocks, lcuts, {}, "pack_left");
        const auto y = copy_part(r, rblocks, rcuts, x, "pack_right");
        auto products = x;
        for (Word d = 0; d < devices_; ++d)
            products[d] += y[d] + dry_memory::doubles(gram.gram_elements);
        sample("gram", products);
        return std::vector<double>(pairs.size(), 0.0);
    }
    void prepare(std::span<const std::uint64_t> words, PlannedHandle l, PlannedHandle r,
                 const Su2PairCoupledBasis& basis, int moving_side = 0) override {
        action_states_ = {};
        action_resident_.clear();
        begin("prepare");
        left = elements_of(*l);
        right = elements_of(*r);
        if (skip) { // a bond outside --census-bonds: nothing to size
            for (auto* v : {&action_need, &packed_left, &packed_right, &mix, &scratch})
                v->assign(devices_, 0U);
            return;
        }
        plan::HostArena arena;
        const plan::HostExecution x;
        const auto planned =
            plan::plan_action(x, words.data(), static_cast<Index>(words.size()), arena);
        const Word vector = BatchedPairVector(basis).size();
        const auto parts = plan::action_parts(x, planned, devices_, arena);
        if (!dump.empty()) {
            write_words(dump + "/a" + std::to_string(bond) + ".bin", words);
            write_graph(dump + "/g" + std::to_string(bond) + ".bin", planned, parts);
        }
        std::vector<Classes> classes(devices_);
        std::vector<std::vector<double>> device_flops(devices_);
        for (auto* v : {&action_need, &packed_left, &packed_right, &mix, &scratch})
            v->assign(devices_, 0U);
        // Every device's share (distributed mixes, as the GPUs run them), then the mix groups the
        // GPUs exchange, from the same mix plan.
        std::vector<plan::HostArena> share_arenas(devices_);
        std::vector<plan::ActionShare> shares(devices_);
        each_device(devices_, [&](Word d) {
            shares[d] = plan::action_share(x, planned, parts, d, chunk_, devices_ > 1U,
                                           share_arenas[d], devices_ > 1U);
        });
        std::vector<std::vector<plan::MixGroup>> groups(devices_);
        std::vector<Word> group_out(devices_, 0U);
        auto tables = plan::mix_tables(x, planned);
        std::vector<Word> cuts[2];
        { // The same ownership rule as ActionBond, including inherited column cuts.
            for (const auto& share : shares) {
                tables.regions.emplace_back(share.mix_regions,
                                            share.mix_regions + share.mix_region_count * 3);
                tables.region_at.emplace_back(share.mix_region_at,
                                              share.mix_region_at + share.mix_region_count + 1);
            }
            // Each state cut as the GPU backend cuts it: as it lies, else inherited from its full
            // layout, else at column cuts.
            const auto cut = [&](const PlannedHandle& h, const std::vector<Word>& slabs) {
                const auto& v = static_cast<const PlanningValues&>(*h);
                Word extent = 0U; // the state's end, as its slabs give it
                for (std::size_t q = 0U; q + 6U <= slabs.size(); q += 6U)
                    extent =
                        std::max(extent, slabs[q + 5] + slabs[q + 2] * slabs[q + 3] * slabs[q + 4]);
                if (!v.cuts.empty() && v.cuts.back() == extent)
                    return v.cuts;
                return v.full_rows.empty()
                           ? plan::column_cuts(slabs, extent, devices_)
                           : plan::derived_cuts(slabs, extent, v.full_rows, v.full_cuts);
            };
            cuts[0] = cut(l, tables.slabs[0]);
            cuts[1] = cut(r, tables.slabs[1]);
            for (Word d = 0U; devices_ > 1U && d < devices_; ++d) {
                groups[d] = plan::mix_plan(tables, cuts, d, plan::mix_group_cap);
                for (const auto& group : groups[d])
                    group_out[d] = std::max(group_out[d], group.out_elements);
            }
        }
        // The solve beside the action: one root's Davidson arena of whole segments.
        const Word segment = (vector + devices_ - 1U) / devices_, extent = segment * devices_;
        const DavidsonArena davidson({1U, 0U}, vector);
        const auto capacity = davidson.capacity(solver::EigensolverConfiguration{});
        const auto slots = davidson.fixed() + davidson.slots(capacity);
        solve_bytes = (slots * segment + slots + segment) * sizeof(double);
        std::vector<std::vector<std::vector<Word>>> needs[2];
        for (auto& side : needs)
            side.resize(devices_, std::vector<std::vector<Word>>(devices_));
        for (Word d = 0U; d < devices_; ++d)
            for (Index q = 0; q < shares[d].pack_count; ++q) {
                const auto* p = shares[d].packs + q * 5;
                const auto* sl = tables.slabs[p[0]].data() + p[1] * 6;
                const Word length = sl[2] * p[3];
                for (Word c = 0U; c < sl[3]; ++c)
                    copy_plan::split_by_owner(cuts[p[0]], sl[5] + sl[2] * (p[2] + sl[4] * c),
                                              length, p[4] + length * c, needs[p[0]][d]);
            }

        const bool homed = devices_ > 1U;
        std::array<plan::OperandHomes, 2> homes;
        std::size_t home_scratch_bytes = 0U;
        if (homed) {
            plan::HostArena home_scratch;
            std::array<plan::HomeDeviceView, 2> device_homes;
            homes = plan::work_homes(x, words, planned, parts, devices_, moving_side, home_scratch,
                                     &device_homes);
            for (int s = 0; s < 2; ++s)
                for (Word d = 0; d < devices_; ++d)
                    copy_plan::unread_needs(homes[s], cuts[s], d, needs[s][d]);
            for (auto& h : homes) {
                h.blocks.resize(std::size_t(h.block_first.back()));
                h.run_end.resize(h.blocks.size());
            }
            home_scratch_bytes = home_scratch.bytes;
            std::vector<std::size_t> home_plan_bytes(devices_);
            for (Word d = 0; d < devices_; ++d)
                home_plan_bytes[d] = arena.bytes + share_arenas[d].bytes + home_scratch.bytes;
            sample("home_plan", home_plan_bytes);
        }
        action_bytes.assign(devices_, 0U);
        std::vector<std::size_t> placement_tables(devices_);
        std::vector<std::size_t> premix_bytes(devices_), move_plan_bytes(devices_),
            move_bytes(devices_);
        each_device(devices_, [&](Word d) {
            const auto& share = shares[d];
            // Device home views remain in this arena until plan_moves has emitted both routes.
            placement_tables[d] = arena.bytes + share_arenas[d].bytes + home_scratch_bytes;
            const auto sizes = plan::action_buffers(share, extent);
            plan::ActionArenas arenas{};
            for (auto*& b : arenas.base)
                b = fake;
            // Its tables: the plan, its share and its call lists (apply, diagonal, mix groups).
            const auto calls = plan::action_calls(x, share, arenas, share_arenas[d]);
            dump_calls("action", d, calls);
            const auto diagonal = plan::diagonal_calls(x, share, fake, fake, fake, share_arenas[d]);
            dump_calls("diagonal", d, diagonal);
            const auto before_mix_calls = share_arenas[d].bytes;
            std::size_t group_rows = 0U, pack_exchange = 0U, mix_exchange = 0U,
                        move_plan_scratch = 0U;
            for (auto& group : groups[d]) {
                const auto mix_calls = plan::mix_group_calls(
                    x, group.gemms.data(),
                    Index(group.gemms.size() / plan::action_detail::gemm_words), fake, fake, fake,
                    fake, share_arenas[d]);
                dump_calls("mix", d, mix_calls);
                group_rows += group.gemms.size() * sizeof(Word);
            }
            for (int s = 0; s < 2; ++s) {
                const auto& side = needs[s];
                std::vector<std::vector<Word>> send(devices_);
                for (Word e = 0U; e < devices_; ++e)
                    send[e] = side[e][d];
                pack_exchange += dry_memory::exchange(d, devices_, send, side[d], homed);
                if (homed) {
                    Word columns = 0;
                    for (std::size_t q = 0; q < homes[s].slabs.size(); q += 6)
                        columns += homes[s].slabs[q + 3] * homes[s].slabs[q + 4];
                    const auto routing =
                        dry_memory::route_generation(Word(homes[s].blocks.size()), columns) +
                        cuts[s].size() * sizeof(Word);
                    const auto scratch =
                        routing + dry_memory::exchange_plan_scratch(devices_, s == 0 ? left : right,
                                                                    send, side[d], true);
                    move_plan_scratch = std::max(move_plan_scratch, scratch);
                }
            }
            for (const auto& group : groups[d]) {
                mix_exchange += dry_memory::exchange(d, devices_, group.send, group.receive, true);
                if (homed &&
                    dry_memory::exchange_plan_scratch(
                        devices_, std::max(group.out_elements, share.mix_elements), group.send,
                        group.receive, true) >
                        dry_memory::doubles(group_out[d] + plan::exchange_staging(devices_, 2U)))
                    throw std::logic_error("mix exchange planner scratch exceeds replaced staging");
            }
            const auto values_bytes = dry_memory::doubles(sizes.values);
            action_bytes[d] = values_bytes + dry_memory::doubles(sizes.transient) + arena.bytes +
                              share_arenas[d].bytes + group_rows + pack_exchange + mix_exchange;
            if (homed) {
                const auto persistent = values_bytes + placement_tables[d] +
                                        (share_arenas[d].bytes - before_mix_calls) + group_rows +
                                        mix_exchange;
                premix_bytes[d] =
                    persistent +
                    dry_memory::doubles(group_out[d] + plan::exchange_staging(devices_, 2U));
                move_plan_bytes[d] = persistent + pack_exchange + move_plan_scratch;
                move_bytes[d] = persistent - home_scratch_bytes + pack_exchange +
                                dry_memory::doubles(plan::exchange_staging(devices_, 2U)) +
                                dry_memory::doubles(homes[0].elements[d]) +
                                dry_memory::doubles(homes[1].elements[d]);
            }
            action_need[d] = action_bytes[d] + solve_bytes;
            packed_left[d] = share.packed_elements[0] * sizeof(double);
            packed_right[d] = share.packed_elements[1] * sizeof(double);
            mix[d] = (share.mix_elements + group_out[d]) * sizeof(double);
            scratch[d] = sizes.transient * sizeof(double);
            if (!dump.empty())
                add_calls(calls, 1U, 4U, classes[d], device_flops[d]);
        });
        at_cuts(static_cast<const PlanningValues&>(*l), cuts[0], placement_tables);
        at_cuts(static_cast<const PlanningValues&>(*r), cuts[1], placement_tables);
        if (homed) {
            sample("premix", premix_bytes);
            sample("home_move_plan", move_plan_bytes);
            sample("move", move_bytes);
            for (int s = 0; s < 2; ++s) {
                const auto& v = static_cast<const PlanningValues&>(*(s == 0 ? l : r));
                v.homes = homes[s];
                for (Word d = 0; d < devices_; ++d)
                    v.resident[d] = dry_memory::doubles(homes[s].elements[d]);
            }
        }
        sample("assemble", action_bytes);
        action_resident_ = action_bytes;
        for (auto& bytes : action_resident_)
            bytes += solve_bytes;
        if (!dump.empty()) {
            fields << ",\"vector\":" << vector << ",\"left\":" << elements_of(*l)
                   << ",\"right\":" << elements_of(*r) << ",\"action\":{\"flops_per_device\":[";
            for (std::size_t d = 0U; d < device_flops.size(); ++d)
                fields << (d == 0U ? "" : ",") << json_list(device_flops[d]);
            fields << "],\"need_per_device\":" << json_list(action_need)
                   << ",\"packed_left\":" << json_list(packed_left)
                   << ",\"packed_right\":" << json_list(packed_right)
                   << ",\"mix\":" << json_list(mix) << ",\"scratch\":" << json_list(scratch)
                   << ",\"classes_per_device\":" << json_device_classes(classes) << "}";
        }
        left = elements_of(*l);
        right = elements_of(*r);
        action_states_ = {std::move(l), std::move(r)};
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
        return std::vector<std::size_t>(devices_, skip ? 0U : capacity);
    }

    bool replay = false;
    bool verbose = false;
    std::size_t capacity = 0U;
    std::vector<std::size_t> peak;
    std::vector<std::string> peak_at;
    std::vector<std::pair<std::string, std::vector<std::size_t>>> trace;
    // The engine explicitly allocates these outside the stream-ordered pool.
    static constexpr std::size_t lane_residents = std::size_t{33U} * (32U << 20U);
    // Each operation the measurement asks for, in order: a gauge since the last one first.
    void begin(std::string_view kind) {
        if (!replay)
            return;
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
    std::size_t operation_number_ = 0U;
    std::string operation_ = "setup";
    std::vector<std::unique_ptr<PlanningFactorization>> factorizations_;
    std::vector<const DenseFactorizationProvider*> providers_;
    std::vector<std::weak_ptr<PlanningValues>> states_;
    std::vector<std::size_t> action_resident_;
    std::array<PlannedHandle, 2U> action_states_;
    std::shared_ptr<PlanningValues> make(Word elements, std::vector<Word> cuts = {},
                                         std::vector<Word> rows = {}, std::vector<Word> full = {}) {
        auto v = std::make_shared<PlanningValues>(elements, std::move(cuts), std::move(rows),
                                                  std::move(full));
        v->resident.assign(devices_, 0U);
        states_.push_back(v);
        return v;
    }
    std::vector<std::size_t> slices(const std::vector<Word>& cuts) const {
        std::vector<std::size_t> out(devices_);
        for (Word d = 0; d < devices_; ++d)
            out[d] = dry_memory::doubles(cuts[d + 1U] - cuts[d]);
        return out;
    }
    std::vector<Word> cuts_for(const PlanningValues& v, const std::vector<Word>& rows,
                               Word extent) const {
        if (!v.cuts.empty() && v.cuts.back() == extent)
            return v.cuts;
        return v.full_rows.empty() ? plan::column_cuts(rows, extent, devices_)
                                   : plan::derived_cuts(rows, extent, v.full_rows, v.full_cuts);
    }
    void sample(std::string_view phase, std::vector<std::size_t> extra = {}) {
        if (!replay)
            return;
        if (extra.empty())
            extra.assign(devices_, 0U);
        std::erase_if(states_, [](const auto& w) { return w.expired(); });

        std::vector<std::size_t> resident(devices_, 0U);
        for (const auto& w : states_)
            if (const auto v = w.lock())
                for (Word d = 0; d < devices_; ++d)
                    resident[d] += v->resident[d];
        for (Word d = 0U; d < devices_; ++d)
            extra[d] += resident[d] + (action_resident_.empty() ? 0U : action_resident_[d]);
        const auto where = "operation " + std::to_string(operation_number_) + " " + operation_ +
                           " phase " + std::string(phase);
        if (peak.empty()) {
            peak.assign(devices_, 0U);
            peak_at.resize(devices_);
        }
        trace.emplace_back(where, extra);
        for (Word d = 0; d < devices_; ++d) {
            if (extra[d] > peak[d]) {
                peak[d] = extra[d];
                peak_at[d] = where;
            }
            if (verbose)
                std::cout << "LIVE " << where << " device " << d << " bytes " << extra[d]
                          << " capacity " << capacity << '\n';
        }
    }
    std::vector<std::size_t> copy_part(const PlanningValues& source,
                                       const std::vector<Word>& blocks,
                                       const std::vector<Word>& cuts,
                                       std::vector<std::size_t> beside, std::string_view phase) {
        if (beside.empty())
            beside.assign(devices_, 0U);
        const auto out = slices(cuts);
        auto route_plan = beside;
        for (Word d = 0; d < devices_; ++d) {
            auto cp = copy_plan::plan_copy(blocks, source.cuts, cuts, int(d), &source.homes);
            if (!source.homes.empty()) {
                plan::HostArena routing;
                const plan::HostExecution x;
                const auto h = plan::place_homes(x, source.homes, routing);
                const auto rows = plan::route_table(x, blocks, routing);
                const auto target = plan::route_table(x, cuts, routing);
                (void)h;
                (void)rows;
                (void)target;
                Word segments = 0, columns = 0;
                for (std::size_t q = 0; q < blocks.size(); q += 9) {
                    const auto loc = source.homes.locate(blocks[q]);
                    (void)loc;
                    const auto it = std::upper_bound(
                        source.homes.first.begin(), source.homes.first.end(), blocks[q],
                        [&](Word value, Word s) { return value < source.homes.slabs[s * 6 + 5]; });
                    const auto s = *std::prev(it);
                    const Word r = source.homes.slabs[s * 6 + 2];
                    const Word n = ((blocks[q] - source.homes.slabs[s * 6 + 5]) % r +
                                    blocks[q + 4] * blocks[q + 8] + r - 1) /
                                   r;
                    segments += n;
                    columns += n * blocks[q + 5];
                }
                route_plan[d] +=
                    dry_memory::route_generation(segments, columns, Word(blocks.size() / 9));
                if (!cp.direct)
                    throw std::logic_error("canonical home consumer has a scaled/transposed copy");
                route_plan[d] += routing.bytes +
                                 dry_memory::exchange(d, devices_, cp.send, cp.receive, true) +
                                 dry_memory::exchange_plan_scratch(devices_, cuts.back(), cp.send,
                                                                   cp.receive, false);
            }
            beside[d] +=
                out[d] + dry_memory::copy_work(blocks, source.cuts, cuts, d, &source.homes);
        }
        if (!source.homes.empty())
            sample(std::string(phase) + "_route_plan", route_plan);
        sample(phase, beside);
        return out;
    }
    void at_cuts(const PlanningValues& v, const std::vector<Word>& cuts,
                 std::vector<std::size_t> beside = {}) {
        if (beside.empty())
            beside.assign(devices_, 0U);
        if (!v.homes.empty()) {
            std::vector<Word> blocks;
            for (std::size_t q = 0; q < v.homes.slabs.size(); q += 6) {
                const auto* sl = v.homes.slabs.data() + q;
                blocks.insert(blocks.end(), {sl[5], sl[5], sl[2] * sl[4], sl[2] * sl[4],
                                             sl[2] * sl[4], sl[3], 0U, plan::as_word(1.0), 1U});
            }
            v.resident = copy_part(v, blocks, cuts, beside, "materialize_homes");
            v.homes = {};
            v.cuts = cuts;
            return;
        }
        if (v.pending) {
            const auto part = copy_part(*v.pending, v.blocks, cuts, beside, "materialize");
            v.pending->resident.assign(devices_, 0U);
            v.pending.reset();
            v.blocks.clear();
            v.resident = part;
            v.cuts = cuts;
        } else if (v.cuts.empty()) {
            v.resident = slices(cuts);
            v.cuts = cuts;
            sample("upload", beside);
        } else if (v.cuts != cuts) {
            const auto out = slices(cuts);
            for (Word d = 0; d < devices_; ++d) {
                std::vector<std::vector<Word>> send(devices_), receive(devices_);
                for (Word e = 0; e < devices_; ++e) {
                    const Word a = std::max(v.cuts[d], cuts[e]),
                               b = std::min(v.cuts[d + 1U], cuts[e + 1U]);
                    if (a < b)
                        send[e] = {a - v.cuts[d], b - a, a - cuts[e]};
                    const Word c = std::max(v.cuts[e], cuts[d]),
                               z = std::min(v.cuts[e + 1U], cuts[d + 1U]);
                    if (c < z)
                        receive[e] = {c - v.cuts[e], z - c, c - cuts[d]};
                }
                beside[d] += out[d] + dry_memory::doubles(plan::exchange_staging(devices_, 2U)) +
                             dry_memory::exchange(d, devices_, send, receive);
            }
            sample("redistribute", beside);
            v.resident = out;
            v.cuts = cuts;
        }
    }
    Word devices_, chunk_;
    std::size_t host_, qr_devices_;
    struct Held {
        std::weak_ptr<const PlanningValues> state;
        std::vector<std::size_t> slice; // bytes per GPU
        std::vector<bool> in_file;      // per GPU
    };
    std::vector<Held> held_;
};

// Thin QR changes only the normalized bond; providers record the same assigned QR shapes.
void normalize_shapes(MpsTensor& site, MpsTensor& adjacent, bool left,
                      vm::execution::TaskExecutor* executor,
                      std::span<const DenseFactorizationProvider* const> providers);

} // namespace vibemaquis::planning

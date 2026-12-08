#include "dmrg/plan/gpu_home_step.hpp"
#include "dmrg/contraction/adjoint.hpp"
#include "dmrg/plan/memory.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>

namespace vibemaquis::plan {
template StepPlan plan_step(const HostExecution&, const Word*, Index, Word, Word, HostArena&, bool);
GpuHomeStepProgram::GpuHomeStepProgram(std::span<const Word> input, const BatchedLayout& stored)
    : words(input.begin(), input.end()) {
    step = plan_step(HostExecution{}, words.data(), Index(words.size()), 1, step_batch_cap, arena,
                     true);
    source = gpu_home_step_source(step, stored);
    destination = gpu_home_step_destination(step);
}

BatchedLayout gpu_home_step_source(const StepPlan& step, const BatchedLayout& stored) {
    if (step.source_identities.width != 5)
        throw std::invalid_argument("home step source identity metadata is absent");
    std::vector<BatchedLayout::ClassShape> shapes;
    Word first = 0;
    for (Index c = 0; c < step.in.source_classes.count; ++c) {
        const auto* cls = step.in.source_classes.rows + c * 4;
        if (first + cls[1] > Word(step.source_identities.count))
            throw std::invalid_argument("home step source identity extent differs");
        BatchedLayout::ClassShape shape;
        shape.quantum.two_rank = int(cls[0]);
        for (Word m = 0; m < cls[1]; ++m) {
            const auto* id = step.source_identities.rows + (first + m) * 5;
            shape.members.push_back({OperatorFamily(id[0]), std::size_t(id[1]), std::size_t(id[2]),
                                     int(Index(id[3])), int(Index(id[4]))});
        }
        first += cls[1];
        for (Word b = cls[2]; b < cls[2] + cls[3]; ++b) {
            const auto* slab = step.in.source_slabs.rows + step.in.source_blocks.rows[b * 2] * 6;
            const auto from = batched_charge_from_word(slab[0]),
                       to = batched_charge_from_word(slab[1]);
            shape.quantum.particle_delta = to.particle_number - from.particle_number;
            shape.quantum.point_group_flux = to.point_group - from.point_group;
            shape.blocks.push_back({from, to, slab[2], slab[3]});
        }
        if (shape.blocks.empty() && !shape.members.empty()) {
            const auto key = adjoint_key(shape.members.front());
            auto found = stored.find(shape.members.front());
            bool transpose = false;
            if (!found) {
                found = stored.find(key.stored);
                transpose = key.transposed;
            }
            if (found) {
                shape.quantum = stored.classes()[found->first].quantum;
                if (transpose)
                    shape.quantum.particle_delta = -shape.quantum.particle_delta;
            }
        }
        shapes.push_back(std::move(shape));
    }
    if (first != Word(step.source_identities.count))
        throw std::invalid_argument("home step source identity count differs");
    return BatchedLayout(std::move(shapes));
}

std::vector<GpuHomeStepOutputCombination> gpu_home_step_output_combinations(const StepPlan& step) {
    std::vector<GpuHomeStepOutputCombination> result;
    for (Index i = 0; i < step.in.phase_c.count; ++i) {
        const auto* item = step.in.phase_c.rows + i * 8;
        const auto* cls = step.destination.classes + item[0] * 3;
        for (Word b = cls[1]; b < cls[1] + cls[2]; ++b) {
            const auto* block = step.destination.blocks + b * 2;
            auto append = [&](Word target, const auto& terms) {
                GpuHomeStepOutputCombination combination{{block[0], block[1] + target}, {}};
                for (const auto& [source, weight] : terms)
                    if (weight != 0)
                        combination.terms.push_back({{block[0], block[1] + source}, weight});
                if (!combination.terms.empty())
                    result.push_back(std::move(combination));
            };
            if (item[1]) {
                for (Word target = 0; target < item[5]; ++target) {
                    std::vector<std::pair<Word, double>> terms;
                    for (Word source = 0; source < item[4]; ++source)
                        terms.emplace_back(
                            item[3] + source,
                            as_double(step.in.weights.rows[item[6] + source + item[4] * target]));
                    append(item[2] + target, terms);
                }
            } else {
                for (Word r = item[2]; r < item[2] + item[3]; ++r) {
                    const auto* row = step.in.c_rows.rows + r * 3;
                    std::vector<std::pair<Word, double>> terms;
                    for (Word t = row[1]; t < row[1] + row[2]; ++t)
                        terms.emplace_back(step.in.c_terms.rows[t * 2],
                                           as_double(step.in.c_terms.rows[t * 2 + 1]));
                    append(row[0], terms);
                }
            }
        }
    }
    return result;
}
BatchedLayout gpu_home_step_destination(const StepPlan& step) {
    if (step.final_identities.width != 5 || step.final_identities.count != step.in.finals.count ||
        step.full_quantum.width != 3 || step.full_quantum.count != step.in.full_classes.count ||
        step.in.dest_classes.count != step.destination.class_count)
        throw std::invalid_argument(
            "home step requires complete destination identity/quantum metadata");
    std::vector<BatchedLayout::ClassShape> shapes(
        static_cast<std::size_t>(step.destination.class_count));
    for (Index c = 0; c < step.destination.class_count; ++c) {
        const Word* cls = step.destination.classes + c * 3;
        const Word full = step.in.dest_classes.rows[c * 2 + 1];
        if (full >= static_cast<Word>(step.full_quantum.count))
            throw std::invalid_argument("home step destination quantum class is invalid");
        const Word* quantum = step.full_quantum.rows + full * 3;
        auto& shape = shapes[static_cast<std::size_t>(c)];
        shape.quantum = {static_cast<int>(static_cast<Index>(quantum[0])),
                         static_cast<int>(static_cast<Index>(quantum[1])),
                         PG{static_cast<unsigned>(quantum[2])}};
        shape.members.resize(cls[0]);
        for (Word b = cls[1]; b < cls[1] + cls[2]; ++b) {
            const Word* slab = step.destination.slabs + step.destination.blocks[b * 2] * 6;
            shape.blocks.push_back({batched_charge_from_word(slab[0]),
                                    batched_charge_from_word(slab[1]), slab[2], slab[3]});
        }
    }
    std::vector<std::vector<unsigned char>> filled(shapes.size());
    for (std::size_t c = 0; c < shapes.size(); ++c)
        filled[c].resize(shapes[c].members.size());
    for (Index f = 0; f < step.in.finals.count; ++f) {
        const Word* where = step.in.finals.rows + f * 4;
        if (where[2] == step_detail::none)
            continue;
        if (where[2] >= shapes.size() || where[3] >= shapes[where[2]].members.size() ||
            filled[where[2]][where[3]])
            throw std::invalid_argument("home step destination label position is invalid");
        const Word* identity = step.final_identities.rows + f * 5;
        if (identity[0] > static_cast<Word>(OperatorFamily::rdm_string))
            throw std::invalid_argument("home step destination operator family is invalid");
        shapes[where[2]].members[where[3]] = {static_cast<OperatorFamily>(identity[0]),
                                              static_cast<std::size_t>(identity[1]),
                                              static_cast<std::size_t>(identity[2]),
                                              static_cast<int>(static_cast<Index>(identity[3])),
                                              static_cast<int>(static_cast<Index>(identity[4]))};
        filled[where[2]][where[3]] = true;
    }
    for (const auto& members : filled)
        if (std::find(members.begin(), members.end(), 0) != members.end())
            throw std::invalid_argument("home step destination has an unlabelled member");
    return BatchedLayout(std::move(shapes));
}

OperatorIdentity step_identity(const Word* row) {
    return {OperatorFamily(row[0]), std::size_t(row[1]), std::size_t(row[2]),
            int(static_cast<Index>(row[3])), int(static_cast<Index>(row[4]))};
}
BatchedLayout gpu_home_step_bare_layout(const BatchedLayout& stored_bare, const StepPlan& step) {
    std::map<OperatorClass, BatchedLayout::ClassShape> classes;
    for (Index i = 0; i < step.crossover_bare.count; ++i) {
        const auto id = step_identity(step.crossover_bare.rows + i * 6);
        const auto key = adjoint_key(id);
        auto at = stored_bare.find(id);
        bool transposed = false;
        if (!at) {
            at = stored_bare.find(key.stored);
            transposed = key.transposed;
        }
        if (!at)
            throw std::runtime_error("recorded AB canonical identity absent");
        const auto& cls = stored_bare.classes()[at->first];
        auto quantum = cls.quantum;
        if (transposed)
            quantum.particle_delta = -quantum.particle_delta;
        auto& shape = classes[quantum];
        shape.quantum = quantum;
        shape.members.push_back(id);
        if (shape.blocks.empty())
            for (Word b = 0; b < cls.blocks.size(); ++b) {
                const auto& slab = stored_bare.slab(at->first, b);
                shape.blocks.push_back(
                    transposed ? BatchedBlockShape{slab.target, slab.source, slab.cols, slab.rows}
                               : BatchedBlockShape{slab.source, slab.target, slab.rows, slab.cols});
            }
    }
    std::vector<BatchedLayout::ClassShape> shapes;
    shapes.reserve(classes.size());
    for (auto& [quantum, shape] : classes)
        shapes.push_back(std::move(shape));
    return BatchedLayout(std::move(shapes));
}
} // namespace vibemaquis::plan

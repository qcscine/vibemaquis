#pragma once

#include "base/text.hpp"
#include "dmrg/backend/slab_rows.hpp"
#include "dmrg/plan/step_plan.hpp"

#include <map>
#include <string>

namespace vibemaquis {

// One packed density for the single collective, with each symmetry block's extent and offset.
struct StepDensity {
    std::vector<double> values;
    std::map<plan::Word, std::pair<plan::Word, plan::Word>> blocks;
    explicit StepDensity(const ReducedBlockMatrix& density) {
        for (const auto& b : density.blocks()) {
            if (b.source != b.target || b.values.rows() != b.values.cols())
                throw std::invalid_argument(
                    "step density blocks must be square and diagonal: block is " +
                    vm::base::text(b.values.rows()) + "x" + vm::base::text(b.values.cols()) +
                    (b.source != b.target ? " with different source and target sectors" : ""));
            blocks.emplace(charge_word(b.source), std::pair{values.size(), b.values.rows()});
            values.insert(values.end(), b.values.data(), b.values.data() + b.values.size());
        }
    }
    void unpack(ReducedBlockMatrix& density) const {
        for (auto& b : density.blocks())
            std::copy_n(values.data() + blocks.at(charge_word(b.source)).first, b.values.size(),
                        b.values.data());
    }
};

struct StepGram {
    plan::Word round, a, c, n, k, lda;
    double weight;
    bool transpose = true;
};

template <class Execution>
std::vector<StepGram> base_grams(const Execution& x, const plan::StepPlan& p,
                                 const StepDensity& density) {
    std::vector<StepGram> out;
    if (!p.in.identity_bra)
        return out;
    const auto blocks = x.read(p.in.site_blocks.rows, p.in.site_blocks.count * 4);
    plan::Word at = 0U;
    for (plan::Index i = 0; i < p.in.site_blocks.count; ++i) {
        const auto* b = blocks.data() + i * 4;
        const auto [offset, n] = density.blocks.at(b[0]);
        const auto k = p.in.right != 0U ? b[2] : b[3];
        if (n != (p.in.right != 0U ? b[3] : b[2]))
            throw std::logic_error("ket and density sector extents differ: density " +
                                   vm::base::text(n) + ", ket " +
                                   vm::base::text(p.in.right != 0U ? b[3] : b[2]) +
                                   " (site block " + vm::base::text(i) + ")");
        out.push_back({0U, at, offset, n, k, b[2], 1.0, p.in.right != 0U});
        at += b[2] * b[3];
    }
    return out;
}

// Only density GEMMs: O_k psi itself is produced by the ordinary shared step planner.
// A class's members stack along the environment rows, summing their Grams in one GEMM.
template <class Execution>
std::vector<StepGram> step_grams(const Execution& x, const plan::StepPlan& p,
                                 const StepDensity& density) {
    const auto classes = x.read(p.destination.classes, p.destination.class_count * 3);
    const auto blocks = x.read(p.destination.blocks, p.destination.block_count * 2);
    const auto slabs = x.read(p.destination.slabs, p.destination.slab_count * 6);
    const auto ranks = x.read(p.in.full_classes.rows, p.in.full_classes.count * 2);
    std::vector<StepGram> out;
    for (plan::Index c = 0; c < p.destination.class_count; ++c) {
        const auto* cls = classes.data() + c * 3;
        for (auto b = cls[1]; b < cls[1] + cls[2]; ++b) {
            const auto* block = blocks.data() + b * 2;
            const auto* slab = slabs.data() + block[0] * 6;
            const auto [offset, n] = density.blocks.at(slab[1]);
            if (n != slab[3])
                throw std::logic_error("step output and density sector extents differ: density " +
                                       vm::base::text(n) + ", output " + vm::base::text(slab[3]) +
                                       " (class " + vm::base::text(c) + ", block " +
                                       vm::base::text(b) + ")");
            const auto r = std::upper_bound(p.round_begin.begin(), p.round_begin.end(), slab[5]) -
                           p.round_begin.begin() - 1;
            const double factor = p.in.right != 0U ? double(ranks[c * 2 + 1] + 1U) *
                                                         double((slab[1] & 65535U) + 1U) /
                                                         double((slab[0] & 65535U) + 1U)
                                                   : 1.0;
            out.push_back({plan::Word(r), slab[5] + slab[2] * block[1] - p.round_begin[r], offset,
                           n, slab[2] * cls[0], slab[2] * slab[4], factor});
        }
    }
    return out;
}

} // namespace vibemaquis

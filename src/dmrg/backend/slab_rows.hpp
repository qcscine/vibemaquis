#pragma once

#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/execution.hpp"

#include <cstdint>
#include <vector>

namespace vibemaquis {

inline plan::Word charge_word(ReducedCharge c) { // as the planners pack charges
    return plan::Word(std::uint16_t(c.spin_twice)) |
           plan::Word(std::uint16_t(c.particle_number + 32768)) << 16U |
           plan::Word(c.point_group.irrep) << 32U;
}
// Slab rows (source, target, rows, cols, members, offset) of a layout, as the planners list slabs
// (plan::column_cuts and plan::derived_cuts cut states at their columns).
inline std::vector<plan::Word> slab_rows(const BatchedLayout& layout) {
    std::vector<plan::Word> out;
    for (const auto& s : layout.slabs())
        out.insert(out.end(), {charge_word(s.source), charge_word(s.target), s.rows, s.cols,
                               s.members, s.offset});
    return out;
}

} // namespace vibemaquis

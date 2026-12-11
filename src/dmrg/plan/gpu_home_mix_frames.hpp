#pragma once
#include "dmrg/plan/gpu_home_action_schedule.hpp"

namespace vibemaquis::plan {
struct GpuHomeMixFrame {
    Word begin = 0, end = 0, elements = 0, base = 0;
};
struct GpuHomeMixFrames {
    const GpuHomeMixFrame* rows = nullptr;
    const Word* columns = nullptr;
    Word count = 0;
};
// All frame boundaries are immutable geometry, planned before any numerical frame is queued.
template <class Execution, class Arena>
GpuHomeMixFrames gpu_home_mix_frames(const Execution& x, GpuHomeMixBatchView whole, Word capacity,
                                     Arena& arena) {
    if (!capacity || whole.end != whole.shape_count)
        throw std::invalid_argument("home mixed work has inconsistent frame dimensions");
    if (!whole.shape_count)
        return {};
    auto* frames = arena.template get<GpuHomeMixFrame>(Index(whole.shape_count));
    auto* columns = arena.template get<Word>(Index(whole.shape_count));
    auto* result = arena.template get<Word>(2);
    each(x, 1, [=] VM_PLAN_FN(Index) {
        Word count = 0;
        for (Word begin = 0; begin < whole.shape_count;) {
            Word end = begin, elements = 0;
            while (end < whole.shape_count) {
                const auto s = whole.shapes[end];
                if ((s.rows && s.cols > gpu_home_none / s.rows) || s.rows * s.cols > capacity) {
                    result[0] = 0;
                    result[1] = 1;
                    return;
                }
                const Word size = s.rows * s.cols;
                if (size > capacity - elements)
                    break;
                columns[end++] = count;
                elements += size;
            }
            frames[count++] = {begin, end, elements, whole.shapes[begin].offset};
            begin = end;
        }
        result[0] = count;
        result[1] = 0;
    });
    const auto extent = x.read(result, 2);
    if (extent[1])
        throw std::invalid_argument("mixed sector exceeds bounded input batch");
    return {frames, columns, extent[0]};
}
} // namespace vibemaquis::plan

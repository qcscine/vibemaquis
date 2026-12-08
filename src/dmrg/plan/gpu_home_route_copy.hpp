#pragma once
#include "dmrg/plan/gpu_home_action_program.hpp"
#include <span>
#include <vector>

namespace vibemaquis::plan {
struct GpuHomeMixCopy {
    Word from = 0, to = 0, rows = 0, cols = 0, from_stride = 0, to_stride = 0;
};
struct GpuHomeMatrixRoute {
    Word from_region = 0, to_region = 0;
    GpuHomeMixCopy copy;
};
struct GpuHomeCopyBatch {
    Word first = 0, count = 0, tiles = 0;
};
inline constexpr Word gpu_home_copy_tile_elements = 4096;
struct GpuHomeCopyRoutes {
    std::vector<GpuHomeMatrixRoute> rows;
    std::vector<Word> first{0};
    GpuHomeCopyBatch append(std::span<const GpuHomeMatrixRoute> copies) {
        const Word begin = Word(rows.size()), tiles = first.back();
        for (const auto route : copies) {
            const auto c = route.copy;
            if (!c.rows || !c.cols)
                continue;
            if (route.from_region >= gpu_home_program_regions ||
                route.to_region >= gpu_home_program_regions || c.from_stride < c.rows ||
                c.to_stride < c.rows || c.rows > gpu_home_none / c.cols ||
                c.from > gpu_home_none - c.rows || c.to > gpu_home_none - c.rows ||
                (c.cols - 1 && (c.from_stride > (gpu_home_none - c.from - c.rows) / (c.cols - 1) ||
                                c.to_stride > (gpu_home_none - c.to - c.rows) / (c.cols - 1))))
                throw std::invalid_argument("invalid matrix gather route");
            const Word elements = c.rows * c.cols;
            const Word count = (elements - 1) / gpu_home_copy_tile_elements + 1;
            if (rows.size() == std::size_t(std::numeric_limits<Index>::max()) ||
                first.back() > gpu_home_none - count)
                throw std::overflow_error("matrix gather route table overflows");
            rows.push_back(route);
            first.push_back(first.back() + count);
        }
        return {begin, Word(rows.size()) - begin, first.back() - tiles};
    }
};
} // namespace vibemaquis::plan

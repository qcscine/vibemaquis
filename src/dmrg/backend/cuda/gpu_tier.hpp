// The reported disk traffic of the other processes.
#pragma once

#include "dmrg/backend/cuda/gpu_pinned.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vibemaquis::gpu_run {

using plan::Word;

// The disk traffic of other processes' GPUs in a report gathered from every rank: `all[r]` is
// rank r's word list, written and read bytes at words `at` and `at + 1`; ranks r of process p are
// p * gpus to p * gpus + gpus - 1.
[[nodiscard]] inline std::pair<Word, Word>
other_processes_disk(const std::vector<std::vector<Word>>& all, std::size_t gpus,
                     std::size_t process, std::size_t at) {
    std::pair<Word, Word> sum{0U, 0U};
    for (std::size_t r = 0; r < all.size(); ++r)
        if (r / gpus != process) {
            sum.first += all[r][at];
            sum.second += all[r][at + 1U];
        }
    return sum;
}

} // namespace vibemaquis::gpu_run

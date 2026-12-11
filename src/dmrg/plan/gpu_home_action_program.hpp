#pragma once

#include "dmrg/plan/gpu_home_action_census.hpp"
#include "dmrg/plan/gpu_home_action_schedule.hpp"
#include "execution/task_executor.hpp"
#include <cstring>
#include <span>

namespace vibemaquis::plan {
// Ahead programs are directories of immutable word tables; nested programs use the same format.
struct GpuHomeProgramView {
    std::span<const Word> words;
    explicit GpuHomeProgramView(std::span<const Word> input) : words(input) {
        if (input.empty() || input[0] > (input.size() - 1) / 2)
            throw std::invalid_argument("truncated home program directory");
        for (Word i = 0; i < input[0]; ++i) {
            const Word at = input[1 + 2 * i], n = input[2 + 2 * i];
            if (at < 1 + 2 * input[0] || at > input.size() || n > input.size() - at)
                throw std::invalid_argument("home program table is outside its packet");
        }
    }
    std::span<const Word> table(Word i, Word width = 1) const {
        if (i >= words[0] || !width || words[2 + 2 * i] % width)
            throw std::invalid_argument("home program table dimensions differ");
        return words.subspan(words[1 + 2 * i], words[2 + 2 * i]);
    }
    GpuHomeProgramView child(Word i) const { return GpuHomeProgramView(table(i)); }
};

struct GpuHomeProgramBuilder {
    std::vector<std::vector<Word>> tables;
    void add(std::span<const Word> values) { tables.emplace_back(values.begin(), values.end()); }
    template <class T>
    void add_objects(std::span<const T> values) {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(Word) == 0);
        auto& out = tables.emplace_back(values.size_bytes() / sizeof(Word));
        if (!out.empty())
            std::memcpy(out.data(), values.data(), values.size_bytes());
    }
    std::vector<Word> finish() const {
        std::vector<Word> result(1 + 2 * tables.size());
        result[0] = tables.size();
        for (std::size_t i = 0; i < tables.size(); ++i) {
            result[1 + 2 * i] = result.size();
            result[2 + 2 * i] = tables[i].size();
            result.insert(result.end(), tables[i].begin(), tables[i].end());
        }
        return result;
    }
};

inline constexpr Word gpu_home_program_regions = 23;
// Numerical bases: input/output, two virtual operands, partial/stage/weights/virtual mix,
// canonical left/right, complete mixes, C/I caches, zero, scalar diagonals, diagonal scratch,
// normal/transpose mix frames, partial/send/receive frames, immutable coefficient payload.
inline double* gpu_home_program_address(Word region) {
    // Symbolic regions are only decoded by the planner, never dereferenced.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<double*>((region + 1) << 43U);
}
inline std::span<const Word> gpu_home_word_section(std::span<const Word> words, Word tag) {
    std::span<const Word> found;
    for (Word at = 1; at < words.size();) {
        if (words.size() - at < 3 || !words[at + 2] ||
            words[at + 1] > (words.size() - at - 3) / words[at + 2])
            throw std::invalid_argument("truncated home action section");
        if (words[at] == tag) {
            if (!found.empty())
                throw std::invalid_argument("duplicate or invalid home action section");
            found = words.subspan(at + 3, words[at + 1] * words[at + 2]);
        }
        at += 3 + words[at + 1] * words[at + 2];
    }
    return found;
}

} // namespace vibemaquis::plan

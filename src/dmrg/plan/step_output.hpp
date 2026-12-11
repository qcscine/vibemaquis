#pragma once

#include "dmrg/plan/gpu_home_tables.hpp"

namespace vibemaquis::plan {
// A view into run-sized bitsets shared by host and device planning.
struct StepRankSet {
    Word first = 0, words = 0;
    VM_PLAN_FN bool contains(const Word* bits, Word rank) const {
        return rank / 64 < words && (bits[first + rank / 64] & (Word{1} << (rank % 64)));
    }
    VM_PLAN_FN Word count(const Word* bits) const {
        Word n = 0;
        for (Word i = 0; i < words; ++i)
            for (Word word = bits[first + i]; word; word &= word - 1)
                ++n;
        return n;
    }
    VM_PLAN_FN int compare(const Word* bits, StepRankSet other) const {
        for (Word i = words > other.words ? words : other.words; i; --i) {
            const Word a = i <= words ? bits[first + i - 1] : 0;
            const Word b = i <= other.words ? bits[other.first + i - 1] : 0;
            if (a != b)
                return a < b ? -1 : 1;
        }
        return 0;
    }
    VM_PLAN_FN bool operator==(const StepRankSet&) const = default;
};
// A complete canonical matrix. Only active contributors communicate; direct pairs stay local.
struct StepOutputRoute {
    MemberView target;
    StepRankSet active{};
    Word round = 0, partial_offset = gpu_home_none;
    bool direct = false;
};

} // namespace vibemaquis::plan

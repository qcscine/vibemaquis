#pragma once

#include "base/text.hpp"
#include "dmrg/backend/planned_backend.hpp"
#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/gemm_blocks.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vibemaquis {

// The member inner products sum_blocks <left member, right member> of `pairs`, as GEMMs where the
// right state lies. States lie over the ranks in slices cut at slab-column starts, and a block's
// product is a sum over its slab columns, so each right block's column range on a rank is computed
// on that rank. There the right block's needed members over the range are copied side by side, an
// E x N matrix (E = rows x range columns, member j at column j), and the left's needed members over
// the same columns of its matching block (brought from wherever they lie); one product X_a^T X_b
// per (class pair, block, rank) adds into the N_a x N_b class-pair matrix, and a pair reads one
// entry of it, summed over the ranks.
struct MemberGram {
    struct Copy { // one member's block columns: rows x cols with leading dimension ld, to rows x
                  // cols
        std::uint64_t from = 0, to = 0, ld = 0, rows = 0, cols = 0;
    };
    struct Product { // gram[0, na x nb) += X_a^T X_b, X_a e x na at a, X_b e x nb at b
        std::uint64_t a = 0, b = 0, e = 0, na = 0, nb = 0, gram = 0, ldc = 0;
    };
    // A rank's copies (destinations relative to its range) and their extent.
    struct Part {
        std::vector<Copy> copies;
        std::uint64_t elements = 0;
    };
    // Per rank its left and right copies and its products (relative to the rank's copies; those
    // of one class pair consecutive); the matrices' extent and per pair its entry.
    std::vector<Part> left, right;
    std::vector<std::vector<Product>> products;
    std::uint64_t gram_elements = 0;
    std::vector<std::uint64_t> pair_entry;
};

// `right_cuts`: the right state's slice boundaries over the ranks.
[[nodiscard]] inline MemberGram plan_member_gram(const BatchedLayout& layout,
                                                 std::span<const MemberPair> pairs,
                                                 const BatchedLayout& right,
                                                 std::span<const std::uint64_t> right_cuts) {
    using Word = std::uint64_t;
    static constexpr auto none = std::numeric_limits<std::uint32_t>::max();
    const std::size_t ranks = right_cuts.size() - 1U;
    // Per class its needed members in member order, and per member its column (none: unneeded).
    struct Needed {
        std::vector<std::vector<std::uint32_t>> column, members;
    };
    const auto needed = [](const BatchedLayout& layout, auto&& each_pair) {
        Needed out;
        out.column.resize(layout.classes().size());
        out.members.resize(layout.classes().size());
        each_pair([&](std::uint32_t cls, std::uint32_t member) {
            auto& c = out.column[cls];
            if (c.empty())
                c.assign(layout.classes()[cls].members.size(), none);
            c[member] = 0U;
        });
        for (std::size_t cls = 0; cls < out.column.size(); ++cls)
            for (std::uint32_t m = 0; m < out.column[cls].size(); ++m)
                if (out.column[cls][m] != none) {
                    out.column[cls][m] = std::uint32_t(out.members[cls].size());
                    out.members[cls].push_back(m);
                }
        return out;
    };
    const auto a = needed(layout, [&](auto&& add) {
        for (const auto& p : pairs)
            add(p.a_class, p.a_member);
    });
    const auto b = needed(right, [&](auto&& add) {
        for (const auto& p : pairs)
            add(p.b_class, p.b_member);
    });
    const auto key = [](std::uint32_t ca, std::uint32_t cb) { return (Word(ca) << 32U) | cb; };
    // A block's copies over columns [c0, c1) on rank r, at `base` of the rank's range.
    const auto place = [](const BatchedLayout& layout, std::uint32_t cls, std::size_t block,
                          const std::vector<std::uint32_t>& members, Word c0, Word c1,
                          MemberGram::Part& part) {
        const auto& slab = layout.slab(cls, block);
        const Word ld = slab.leading_dimension(), e = Word(slab.rows) * (c1 - c0);
        const auto base = part.elements;
        for (std::size_t j = 0; j < members.size(); ++j)
            part.copies.push_back({layout.offset(cls, block, members[j]) + c0 * ld, base + e * j,
                                   ld, slab.rows, c1 - c0});
        part.elements += e * members.size();
        return base;
    };
    // Each right block's column ranges by rank (rank, c0, c1, base), copied when first used.
    struct Range {
        std::size_t rank;
        Word c0, c1, base;
    };
    std::map<Word, std::vector<Range>> right_ranges;
    MemberGram out;
    out.left.resize(ranks);
    out.right.resize(ranks);
    out.products.resize(ranks);
    const auto ranges_of = [&](std::uint32_t cb, std::size_t block) -> const std::vector<Range>& {
        const auto at = key(cb, std::uint32_t(right.classes()[cb].blocks[block].slab));
        if (const auto found = right_ranges.find(at); found != right_ranges.end())
            return found->second;
        const auto& slab = right.slab(cb, block);
        const Word ld = slab.leading_dimension();
        const auto first_column = [&](Word cut) { // first column starting at or after `cut`
            return cut <= slab.offset
                       ? Word{0}
                       : std::min<Word>(slab.cols, (cut - slab.offset + ld - 1) / ld);
        };
        std::vector<Range> ranges;
        for (std::size_t r = 0; r < ranks; ++r) {
            const Word c0 = first_column(right_cuts[r]), c1 = first_column(right_cuts[r + 1U]);
            if (c0 < c1)
                ranges.push_back(
                    {r, c0, c1, place(right, cb, block, b.members[cb], c0, c1, out.right[r])});
        }
        return right_ranges.emplace(at, std::move(ranges)).first->second;
    };

    // The class pairs in order, each with its matrix's first entry.
    std::vector<Word> keys;
    keys.reserve(pairs.size());
    for (const auto& p : pairs)
        keys.push_back(key(p.a_class, p.b_class));
    std::ranges::sort(keys);
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<Word> first(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        first[i] = out.gram_elements;
        out.gram_elements +=
            Word(a.members[keys[i] >> 32U].size()) * b.members[keys[i] & 0xffffffffU].size();
    }
    out.pair_entry.reserve(pairs.size());
    for (const auto& p : pairs) {
        const auto at =
            std::size_t(std::ranges::lower_bound(keys, key(p.a_class, p.b_class)) - keys.begin());
        out.pair_entry.push_back(first[at] + a.column[p.a_class][p.a_member] +
                                 Word(a.members[p.a_class].size()) *
                                     b.column[p.b_class][p.b_member]);
    }
    // Per class pair, its blocks the right state has too, on each rank holding columns of the right
    // block; the left block's columns copied once per (block, rank, columns).
    std::map<std::array<Word, 4>, Word> left_at;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto ca = std::uint32_t(keys[i] >> 32U), cb = std::uint32_t(keys[i] & 0xffffffffU);
        const Word na = a.members[ca].size(), nb = b.members[cb].size();
        const auto& cls = layout.classes()[ca];
        for (std::size_t q = 0; q < cls.blocks.size(); ++q) {
            const auto& sa = layout.slab(ca, q);
            const auto other = right.find_block(cb, sa.source, sa.target);
            if (other == BatchedLayout::npos)
                continue;
            const auto& sb = right.slab(cb, other);
            if (sa.rows != sb.rows || sa.cols != sb.cols)
                throw std::logic_error(
                    "member inner product block shapes differ: left " + vm::base::text(sa.rows) +
                    "x" + vm::base::text(sa.cols) + ", right " + vm::base::text(sb.rows) + "x" +
                    vm::base::text(sb.cols) + " (classes " + vm::base::text(ca) + " and " +
                    vm::base::text(cb) + ", block " + vm::base::text(q) + ")");
            for (const auto& range : ranges_of(cb, other)) {
                const std::array<Word, 4> at{key(ca, std::uint32_t(cls.blocks[q].slab)), range.rank,
                                             range.c0, range.c1};
                auto found = left_at.find(at);
                if (found == left_at.end())
                    found = left_at
                                .emplace(at, place(layout, ca, q, a.members[ca], range.c0, range.c1,
                                                   out.left[range.rank]))
                                .first;
                const Word e = Word(sa.rows) * (range.c1 - range.c0);
                const plan::GemmBlocks blocks{na, nb};
                for (Word q = 0; q < blocks.count(); ++q) {
                    const auto block = blocks[q];
                    out.products[range.rank].push_back(
                        {found->second + block.row * e, range.base + block.column * e, e, block.m,
                         block.n, first[i] + block.row + block.column * na, na});
                }
            }
        }
    }
    return out;
}

} // namespace vibemaquis

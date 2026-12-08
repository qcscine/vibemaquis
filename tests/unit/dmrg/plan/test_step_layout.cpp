#include "dmrg/contraction/batched_boundary.hpp"
#include "dmrg/plan/step_layout.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

using namespace vibemaquis;

namespace {

// Host memory for the planner's tables.
struct HostArena {
    std::vector<std::unique_ptr<std::uint64_t[]>> blocks;
    template <class T>
    T* get(plan::Index count) {
        const auto words = (static_cast<std::size_t>(std::max<plan::Index>(count, 1)) * sizeof(T) +
                            sizeof(std::uint64_t) - 1U) /
                           sizeof(std::uint64_t);
        blocks.push_back(std::make_unique<std::uint64_t[]>(words));
        return reinterpret_cast<T*>(blocks.back().get());
    }
};

plan::Word pack(ReducedCharge charge) {
    return static_cast<plan::Word>(charge.spin_twice) |
           static_cast<plan::Word>(charge.particle_number + 32768) << 16U |
           static_cast<plan::Word>(charge.point_group.irrep) << 32U;
}

} // namespace

TEST_CASE("the planner's layout builder equals BatchedLayout's", "[plan]") {
    std::mt19937 random(7U);
    for (int trial = 0; trial < 200; ++trial) {
        const std::size_t class_count = 1U + random() % 6U;
        std::vector<BatchedLayout::ClassShape> shapes(class_count);
        std::vector<plan::Word> members(class_count), entries;
        std::vector<std::array<std::size_t, 2>> extent(9, {0U, 0U});
        for (auto& e : extent)
            e = {random() % 4U, random() % 3U};
        for (std::size_t c = 0; c < class_count; ++c) {
            members[c] = random() % 4U;
            for (std::size_t m = 0; m < members[c]; ++m)
                shapes[c].members.push_back({OperatorFamily::normal_scalar, c, m});
            for (std::size_t b = 0, n = random() % 5U; b < n; ++b) {
                const auto key = random() % 9U;
                const ReducedCharge source{
                    static_cast<int>(key % 3U), static_cast<int>(key / 3U), {}};
                const ReducedCharge target{
                    static_cast<int>(key / 3U), static_cast<int>(key % 3U), {}};
                bool repeated = false;
                for (const auto& block : shapes[c].blocks)
                    repeated = repeated || (block.source == source && block.target == target);
                if (repeated)
                    continue;
                shapes[c].blocks.push_back({source, target, extent[key][0], extent[key][1]});
                entries.insert(entries.end(),
                               {c, pack(source), pack(target), extent[key][0], extent[key][1]});
            }
        }
        const BatchedLayout reference(shapes);
        HostArena arena;
        const auto tables = plan::build_layout(
            plan::HostExecution{}, entries.data(), static_cast<plan::Index>(entries.size() / 5U),
            members.data(), static_cast<plan::Index>(class_count), arena);
        REQUIRE(tables.slab_count == static_cast<plan::Index>(reference.slabs().size()));
        REQUIRE(tables.elements == reference.elements());
        for (std::size_t s = 0; s < reference.slabs().size(); ++s) {
            const auto& slab = reference.slabs()[s];
            const plan::Word* row = tables.slabs + s * 6U;
            CHECK(row[0] == pack(slab.source));
            CHECK(row[1] == pack(slab.target));
            CHECK(row[2] == slab.rows);
            CHECK(row[3] == slab.cols);
            CHECK(row[4] == slab.members);
            CHECK(row[5] == slab.offset);
        }
        for (std::size_t c = 0; c < class_count; ++c) {
            const auto& cls = reference.classes()[c];
            REQUIRE(tables.classes[c * 3U + 2U] == cls.blocks.size());
            for (std::size_t b = 0; b < cls.blocks.size(); ++b) {
                const plan::Word* block = tables.blocks + (tables.classes[c * 3U + 1U] + b) * 2U;
                CHECK(block[0] == cls.blocks[b].slab);
                CHECK(block[1] == cls.blocks[b].run);
            }
        }
    }
}

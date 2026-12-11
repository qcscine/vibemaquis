#include "dmrg/plan/gpu_home_action_input.hpp"

namespace vibemaquis::plan {
std::vector<Word> gpu_home_action_alias_keys(const BatchedLayout& left,
                                             const BatchedLayout& right) {
    auto words = gpu_home_alias_key_words(left);
    const auto other = gpu_home_alias_key_words(right);
    words.insert(words.end(), other.begin(), other.end());
    return words;
}

void gpu_home_action_input_words(std::vector<Word>& words, const BatchedLayout& stored_left,
                                 const BatchedLayout& left, const BatchedLayout& stored_right,
                                 const BatchedLayout& right, Word orbitals, Word devices,
                                 Word elements, Word chunk, std::span<const Word> aliases) {
    if (!orbitals || !devices || !chunk ||
        !gpu_home_word_section(words, gpu_home_input_section).empty() ||
        aliases.size() != 7 * (left.member_count() + right.member_count()))
        throw std::invalid_argument("home action input extents differ or repeat");
    Word zero = 1;
    for (const auto* layout : {&left, &right})
        for (const auto& slab : layout->slabs())
            zero = std::max(zero, Word(slab.rows * slab.cols));
    GpuHomeProgramBuilder program;
    program.add(std::vector<Word>{devices, elements, chunk, zero, orbitals});
    for (const auto* stored : {&stored_left, &stored_right}) {
        const auto shape_words = batched_layout_words(*stored);
        GpuHomeProgramBuilder shape;
        shape.add(shape_words.classes);
        shape.add(shape_words.blocks);
        shape.add(shape_words.slabs);
        shape.add(shape_words.identities);
        program.add(shape.finish());
    }
    program.add(aliases);
    const auto payload = program.finish();
    words.insert(words.end(), {gpu_home_input_section, Word(payload.size()), 1});
    words.insert(words.end(), payload.begin(), payload.end());
}
} // namespace vibemaquis::plan

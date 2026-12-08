#pragma once

#include "io/fcidump.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vibemaquis::dmrg_detail {

enum class DirectEriLayout { full, fourfold, eightfold };

struct StridedDoubleView {
    const void* data = nullptr;
    std::vector<std::size_t> shape;
    std::vector<std::int64_t> byte_strides;
    bool readonly = true;
    std::size_t byte_length = 0;
};

struct DirectIntegralInput {
    std::size_t norb = 0;
    int nelec = 0;
    int ms2 = 0;
    std::vector<int> orbsym;
    double ecore = 0.0;
    std::string group_name = "c1";
    int target_spin_twice = 0;
    StridedDoubleView h1e;
    StridedDoubleView eri;
};

ParsedInput canonicalize_direct_integrals(const DirectIntegralInput& input);

[[nodiscard]] constexpr std::size_t direct_pair_index(std::size_t i, std::size_t j) noexcept {
    const auto a = i < j ? j : i;
    const auto b = i < j ? i : j;
    return a * (a + 1U) / 2U + b;
}

} // namespace vibemaquis::dmrg_detail

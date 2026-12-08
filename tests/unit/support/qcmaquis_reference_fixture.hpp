#pragma once

#include "su2_coupling_reference.hpp"
#include <array>
#include <cmath>
#include <string_view>
#include <vector>

namespace vibemaquis_test::qcmaquis_reference {

struct MatrixBlock {
    std::string_view left;
    std::string_view right;
    double value;
};

struct LocalOperator {
    std::string_view name;
    std::vector<MatrixBlock> blocks;
};

inline std::vector<LocalOperator> local_operators() {
    const double root_two = std::sqrt(2.0);
    return {
        {"ident", {{"A", "A", 1}, {"B", "B", 1}, {"C", "C", 1}, {"D", "D", 1}}},
        {"ident_full",
         {{"A", "A", 1},
          {"D", "D", 1},
          {"B", "B", 1},
          {"C", "C", 1},
          {"B", "C", 1},
          {"C", "B", 1}}},
        {"fill",
         {{"A", "A", 1},
          {"D", "D", 1},
          {"B", "B", -1},
          {"C", "C", -1},
          {"B", "C", -1},
          {"C", "B", -1}}},
        {"count", {{"A", "A", 2}, {"B", "B", 1}, {"C", "C", 1}}},
        {"docc", {{"A", "A", 1}}},
        {"e2d", {{"D", "A", 1}}},
        {"d2e", {{"A", "D", 1}}},
        {"create_fill", {{"B", "A", root_two}, {"C", "A", root_two}, {"D", "B", 1}, {"D", "C", 1}}},
        {"create", {{"B", "A", root_two}, {"C", "A", root_two}, {"D", "B", -1}, {"D", "C", -1}}},
        {"destroy_fill",
         {{"A", "B", 1}, {"A", "C", 1}, {"B", "D", -root_two}, {"C", "D", -root_two}}},
        {"destroy", {{"A", "B", 1}, {"A", "C", 1}, {"B", "D", root_two}, {"C", "D", root_two}}},
    };
}

struct WignerScalar {
    std::string_view name;
    std::array<int, 9> arguments;
    double mod_coupling_value;
    std::array<double, 4> set_coupling_values;
};

inline std::array<WignerScalar, 4> wigner_scalars() {
    return {{
        {"spinor_scalar_identity", {1, 0, 1, 0, 0, 0, 1, 0, 1}, 1.0, {1.0, 0.0, 0.0, 1.0}},
        {"spinor_spinor_to_singlet",
         {1, 1, 0, 1, 1, 0, 0, 0, 0},
         0.5,
         {1.0 / std::sqrt(2.0), 0.0, 0.0, 0.0}},
        {"spinor_spinor_to_triplet_rank2",
         {1, 1, 2, 1, 1, 2, 2, 2, 0},
         -0.5,
         {-std::sqrt(2.0) / 6.0, 0.0, -std::sqrt(2.0) / 6.0, 0.0}},
        {"rank1_flip_channel",
         {1, 2, 1, 1, 2, 1, 2, 2, 0},
         std::sqrt(2.0 / 3.0),
         {std::sqrt(2.0) / 3.0, std::sqrt(2.0) / 3.0, std::sqrt(2.0) / 3.0, std::sqrt(2.0) / 3.0}},
    }};
}

} // namespace vibemaquis_test::qcmaquis_reference

#include "catch2/catch_message.hpp"
#include "catch2/matchers/catch_matchers.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/measurement/su2/su2_rdm_tables.inc"
#include "dmrg/symmetry/point_group.hpp"
#include "dmrg/tensor/reduced_tensor.hpp"
#include "qcmaquis_reference_fixture.hpp"

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <string_view>
#include <utility>

using Catch::Matchers::WithinAbs;

namespace {

using vibemaquis::LocalOperatorKind;

struct ExpectedOperator {
    LocalOperatorKind kind;
    int rank;
    int action;
    int delta_n;
    std::array<double, 9> matrix; // source/target order: vacuum, single, pair
};

constexpr double r2 = 1.4142135623730950488;
constexpr double r32 = 1.2247448713915890491;

// Source-mapped golden corpus: QCMaquis 59635575,
// TermMakerSU2::construct_operators (term_maker.h:143-271). B/C are folded
// into one reduced Single sector without summing equal orientation entries.
const std::array expected = {
    ExpectedOperator{LocalOperatorKind::identity, 0, 0, 0, {1, 0, 0, 0, 1, 0, 0, 0, 1}},
    ExpectedOperator{LocalOperatorKind::identity_full, 0, 0, 0, {1, 0, 0, 0, 1, 0, 0, 0, 1}},
    ExpectedOperator{LocalOperatorKind::fill, 0, 0, 0, {1, 0, 0, 0, -1, 0, 0, 0, 1}},
    ExpectedOperator{LocalOperatorKind::create_fill, 1, 1, 1, {0, 1, 0, 0, 0, r2, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::create, 1, -1, 1, {0, -1, 0, 0, 0, r2, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::destroy_fill, 1, 1, -1, {0, 0, 0, -r2, 0, 0, 0, 1, 0}},
    ExpectedOperator{LocalOperatorKind::destroy, 1, -1, -1, {0, 0, 0, r2, 0, 0, 0, 1, 0}},
    ExpectedOperator{
        LocalOperatorKind::create_fill_couple_down, 1, -1, 1, {0, 1, 0, 0, 0, r2, 0, 0, 0}},
    ExpectedOperator{
        LocalOperatorKind::destroy_fill_couple_down, 1, -1, -1, {0, 0, 0, -r2, 0, 0, 0, 1, 0}},
    ExpectedOperator{LocalOperatorKind::create_couple_up, 1, 1, 1, {0, -1, 0, 0, 0, r2, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::destroy_couple_up, 1, 1, -1, {0, 0, 0, r2, 0, 0, 0, 1, 0}},
    ExpectedOperator{LocalOperatorKind::create_fill_count, 1, 1, 1, {0, 0, 0, 0, 0, r2, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::create_count, 1, -1, 1, {0, 0, 0, 0, 0, r2, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::destroy_fill_count, 1, 1, -1, {0, 0, 0, 0, 0, 0, 0, 1, 0}},
    ExpectedOperator{LocalOperatorKind::destroy_count, 1, -1, -1, {0, 0, 0, 0, 0, 0, 0, 1, 0}},
    ExpectedOperator{LocalOperatorKind::count, 0, 0, 0, {0, 0, 0, 0, 1, 0, 0, 0, 2}},
    ExpectedOperator{LocalOperatorKind::double_occupancy, 0, 0, 0, {0, 0, 0, 0, 0, 0, 0, 0, 1}},
    ExpectedOperator{LocalOperatorKind::empty_to_double, 0, 0, 2, {0, 0, 1, 0, 0, 0, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::double_to_empty, 0, 0, -2, {0, 0, 0, 0, 0, 0, 1, 0, 0}},
    ExpectedOperator{LocalOperatorKind::count_fill, 0, 0, 0, {0, 0, 0, 0, -1, 0, 0, 0, 2}},
    ExpectedOperator{LocalOperatorKind::flip_flat, 2, 0, 0, {0, 0, 0, 0, r32, 0, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::flip_up, 2, 2, 0, {0, 0, 0, 0, r32, 0, 0, 0, 0}},
    ExpectedOperator{LocalOperatorKind::flip_down, 2, -2, 0, {0, 0, 0, 0, r32, 0, 0, 0, 0}},
};

vibemaquis::ReducedCharge folded_charge(std::string_view label, vibemaquis::PG orbital_pg) {
    using vibemaquis::ReducedCharge;
    if (label == "A")
        return ReducedCharge{0, 2, orbital_pg + orbital_pg};
    if (label == "B" || label == "C")
        return ReducedCharge{1, 1, orbital_pg};
    if (label == "D")
        return ReducedCharge{0, 0, vibemaquis::PG{0}};
    FAIL("unknown QCMaquis local charge label");
    return {};
}

LocalOperatorKind kind_for_qcmaquis_name(std::string_view name) {
    if (name == "ident")
        return LocalOperatorKind::identity;
    if (name == "ident_full")
        return LocalOperatorKind::identity_full;
    if (name == "fill")
        return LocalOperatorKind::fill;
    if (name == "count")
        return LocalOperatorKind::count;
    if (name == "docc")
        return LocalOperatorKind::double_occupancy;
    if (name == "e2d")
        return LocalOperatorKind::empty_to_double;
    if (name == "d2e")
        return LocalOperatorKind::double_to_empty;
    if (name == "create_fill")
        return LocalOperatorKind::create_fill;
    if (name == "create")
        return LocalOperatorKind::create;
    if (name == "destroy_fill")
        return LocalOperatorKind::destroy_fill;
    if (name == "destroy")
        return LocalOperatorKind::destroy;
    FAIL("unknown QCMaquis local operator name");
    return LocalOperatorKind::identity;
}

double fermion_parity(const vibemaquis::ReducedCharge& charge) {
    return charge.particle_number % 2 == 0 ? 1.0 : -1.0;
}

} // namespace

TEST_CASE("vibemaquis local algebra exhaustively matches the pinned QCMaquis table",
          "[vibemaquis][local-algebra]") {
    using namespace vibemaquis;
    const vibemaquis::PG orbital_pg{5};
    const LocalAlgebra algebra(orbital_pg);
    const std::array charges = {ReducedCharge{0, 0, vibemaquis::PG{0}},
                                ReducedCharge{1, 1, orbital_pg},
                                ReducedCharge{0, 2, vibemaquis::PG{0}}};

    REQUIRE(algebra.operators().size() == expected.size());
    for (const auto& reference : expected) {
        const auto& op = algebra[reference.kind];
        CAPTURE(op.name);
        REQUIRE(op.name == to_string(reference.kind));
        REQUIRE(op.spin == SpinDescriptor{reference.rank, reference.action});
        REQUIRE(op.particle_delta == reference.delta_n);
        REQUIRE(op.point_group_delta ==
                (reference.delta_n % 2 == 0 ? vibemaquis::PG{0} : orbital_pg));
        std::size_t nonzero = 0U;
        for (std::size_t source = 0; source < 3U; ++source) {
            for (std::size_t target = 0; target < 3U; ++target) {
                const double wanted = reference.matrix[source * 3U + target];
                const double actual = op.element(charges[source], charges[target]);
                REQUIRE_THAT(actual,
                             WithinAbs(wanted, 32.0 * std::numeric_limits<double>::epsilon()));
                if (wanted != 0.0)
                    ++nonzero;
            }
        }
        REQUIRE(op.blocks.size() == nonzero);
        for (const auto& block : op.blocks.blocks()) {
            REQUIRE(block.target.particle_number - block.source.particle_number ==
                    op.particle_delta);
            REQUIRE(block.target.point_group == block.source.point_group + op.point_group_delta);
            REQUIRE(triangle(block.source.spin_twice, op.spin.two_rank, block.target.spin_twice));
        }
    }
}

// The generator records the runtime LocalAlgebra values as an explicit input
// (tools/su2_rdm_codegen/runtime_local.py) and derives the family adapter from
// them; any drift between that record and model.cpp must fail here, exactly.
TEST_CASE("generated runtime local operator table matches LocalAlgebra",
          "[vibemaquis][local-algebra][su2-rdm-codegen]") {
    using namespace vibemaquis;
    namespace generated = vibemaquis::generated_su2_rdm;
    const PG orbital_pg{5};
    const LocalAlgebra algebra(orbital_pg);
    const auto charge = [&](std::string_view name) {
        if (name == "vacuum")
            return ReducedCharge{0, 0, PG{0}};
        if (name == "single")
            return ReducedCharge{1, 1, orbital_pg};
        if (name == "pair")
            return ReducedCharge{0, 2, PG{0}};
        FAIL("unknown generated local multiplet");
        return ReducedCharge{};
    };
    REQUIRE(std::size(generated::runtime_local_operator_names) == algebra.operators().size());
    for (std::size_t i = 0; i < algebra.operators().size(); ++i) {
        const std::string_view name = generated::runtime_local_operator_names[i];
        REQUIRE(name == to_string(static_cast<LocalOperatorKind>(i)));
        REQUIRE(name == algebra.operators()[i].name);
    }
    std::map<std::string_view, std::size_t> counts;
    for (const auto& row : generated::local_blocks) {
        const auto where =
            std::find_if(algebra.operators().begin(), algebra.operators().end(),
                         [&](const SiteOperator& op) { return op.name == row.family; });
        REQUIRE(where != algebra.operators().end());
        CAPTURE(row.family, row.source, row.target);
        REQUIRE(where->spin == SpinDescriptor{row.two_rank, row.action});
        REQUIRE(where->particle_delta == row.particle_delta);
        REQUIRE(where->blocks.find_block(charge(row.source), charge(row.target)) != nullptr);
        REQUIRE(where->element(charge(row.source), charge(row.target)) == row.rme);
        ++counts[row.family];
    }
    REQUIRE(counts.size() == algebra.operators().size());
    for (const auto& op : algebra.operators())
        REQUIRE(counts.at(op.name) == op.blocks.size());
}

TEST_CASE("generated SU2 family adapter targets runtime kinds with matching spin descriptors",
          "[vibemaquis][local-algebra][su2-rdm-codegen]") {
    using namespace vibemaquis;
    namespace generated = vibemaquis::generated_su2_rdm;
    const LocalAlgebra algebra(PG{0});
    std::map<std::pair<std::uint8_t, int>, std::size_t> seen;
    for (const auto& row : generated::local_family_adapters) {
        REQUIRE(row.family < std::size(generated::local_family_names));
        REQUIRE(row.kind < algebra.operators().size());
        const std::string_view family = generated::local_family_names[row.family];
        CAPTURE(family, static_cast<int>(row.action));
        const auto component = std::find_if(std::begin(generated::local_components),
                                            std::end(generated::local_components),
                                            [&](const auto& c) { return family == c.family; });
        REQUIRE(component != std::end(generated::local_components));
        const auto& op = algebra[static_cast<LocalOperatorKind>(row.kind)];
        REQUIRE(op.spin == SpinDescriptor{component->two_rank, row.action});
        REQUIRE(std::isfinite(row.scale));
        REQUIRE(row.scale != 0.0);
        ++seen[{row.family, row.action}];
    }
    // Every family appears once per running-spin action -2k..2k.
    std::size_t expected = 0;
    for (std::size_t f = 0; f < std::size(generated::local_family_names); ++f) {
        const std::string_view family = generated::local_family_names[f];
        const auto component = std::find_if(std::begin(generated::local_components),
                                            std::end(generated::local_components),
                                            [&](const auto& c) { return family == c.family; });
        REQUIRE(component != std::end(generated::local_components));
        for (int action = -component->two_rank; action <= component->two_rank; action += 2) {
            CAPTURE(family, action);
            REQUIRE(seen.at({static_cast<std::uint8_t>(f), action}) == 1U);
            ++expected;
        }
    }
    REQUIRE(seen.size() == expected);
}

TEST_CASE("vibemaquis local algebra enforces every supported point-group delta",
          "[vibemaquis][local-algebra]") {
    using namespace vibemaquis;
    for (unsigned irrep = 0; irrep < 8U; ++irrep) {
        const LocalAlgebra algebra(vibemaquis::PG{irrep});
        for (const auto& op : algebra.operators()) {
            for (const auto& block : op.blocks.blocks()) {
                REQUIRE(block.target.point_group ==
                        block.source.point_group + op.point_group_delta);
            }
        }
    }
}

TEST_CASE("vibemaquis source-target blocks reconstruct pinned QCMaquis B/C records",
          "[vibemaquis][local-algebra][qcmaquis]") {
    using namespace vibemaquis;
    namespace reference = vibemaquis_test::qcmaquis_reference;
    const vibemaquis::PG orbital_pg{5};
    const LocalAlgebra algebra(orbital_pg);

    for (const auto& record : reference::local_operators()) {
        const auto& op = algebra[kind_for_qcmaquis_name(record.name)];
        std::map<std::pair<ReducedCharge, ReducedCharge>, double> folded_values;
        for (const auto& raw : record.blocks) {
            const auto source = folded_charge(raw.left, orbital_pg);
            const auto target = folded_charge(raw.right, orbital_pg);
            CAPTURE(record.name, raw.left, raw.right);
            REQUIRE_THAT(op.element(source, target), WithinAbs(raw.value, 1.0e-14));
            const auto [where, inserted] =
                folded_values.emplace(std::make_pair(source, target), raw.value);
            if (!inserted)
                REQUIRE_THAT(where->second, WithinAbs(raw.value, 1.0e-14));
        }
        REQUIRE(op.blocks.size() == folded_values.size());
    }
}

TEST_CASE("vibemaquis hermitian pairs obey the reduced source-target adjoint relation",
          "[vibemaquis][local-algebra][qcmaquis]") {
    using namespace vibemaquis;
    const LocalAlgebra algebra(vibemaquis::PG{3});
    const std::array pairs = {
        std::pair{LocalOperatorKind::create_fill, LocalOperatorKind::destroy_fill},
        std::pair{LocalOperatorKind::create, LocalOperatorKind::destroy},
        std::pair{LocalOperatorKind::empty_to_double, LocalOperatorKind::double_to_empty},
        std::pair{LocalOperatorKind::create_fill_count, LocalOperatorKind::destroy_fill_count},
        std::pair{LocalOperatorKind::create_count, LocalOperatorKind::destroy_count},
        std::pair{LocalOperatorKind::create_fill_couple_down,
                  LocalOperatorKind::destroy_fill_couple_down},
        std::pair{LocalOperatorKind::create_couple_up, LocalOperatorKind::destroy_couple_up},
    };
    for (const auto& pair : pairs) {
        const auto& forward = algebra[pair.first];
        const auto& reverse = algebra[pair.second];
        CAPTURE(forward.name, reverse.name);
        REQUIRE(reverse.particle_delta == -forward.particle_delta);
        REQUIRE(reverse.blocks.size() == forward.blocks.size());
        for (const auto& block : forward.blocks.blocks()) {
            const double value = block.values(0U, 0U);
            double expected_reverse = value;
            if (forward.spin.two_rank != 0) {
                // QCMaquis' left-to-right reduced-adjoint convention: reverse
                // source/target, apply target-state fermion parity, and the
                // square root of the SU(2) representation-dimension ratio.
                expected_reverse *= fermion_parity(block.target) *
                                    std::sqrt(static_cast<double>(block.target.spin_twice + 1) /
                                              static_cast<double>(block.source.spin_twice + 1));
            }
            REQUIRE_THAT(reverse.element(block.target, block.source),
                         WithinAbs(expected_reverse, 1.0e-14));
        }
    }
}

TEST_CASE("vibemaquis local algebra keeps deterministic sectors and hermitian metadata",
          "[vibemaquis][local-algebra]") {
    using namespace vibemaquis;
    const LocalAlgebra algebra(vibemaquis::PG{3});
    REQUIRE(algebra.physical_index().sectors().size() == 3U);
    REQUIRE(algebra.physical_index().sectors()[0].charge == ReducedCharge{0, 0, vibemaquis::PG{0}});
    REQUIRE(algebra.physical_index().sectors()[1].charge == ReducedCharge{0, 2, vibemaquis::PG{0}});
    REQUIRE(algebra.physical_index().sectors()[2].charge == ReducedCharge{1, 1, vibemaquis::PG{3}});
}

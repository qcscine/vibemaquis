#include "catch2/catch_message.hpp"
#include "dmrg/hamiltonian/integrals.hpp"
#include "dmrg/hamiltonian/model.hpp"
#include "dmrg/run/input_policy.hpp"
#include "dmrg/run/scalar_solver.hpp"
#include "dmrg/support/checked_size.hpp"
#include "dmrg/support/errors.hpp"
#include "dmrg/symmetry/point_group.hpp"
#include "io/fcidump.hpp"
#include "vibemaquis/dmrg.hpp"

#include "vibemaquis_dense_test_utils.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <istream>
#include <limits>
#include <set>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace api = vibemaquis;
namespace dense = vibemaquis_test;

namespace {

using Index = std::array<int, 4>;

struct SourceIntegral {
    Index index;
    double coefficient;
};

enum class Storage : std::uint8_t {
    compact_eightfold,
    within_both_pairs_fourfold,
    first_pair_twofold,
    second_pair_twofold,
    pair_exchange_twofold,
};

std::vector<Index> orbit(Index x) {
    const auto [i, j, k, l] = x;
    std::set<Index> unique{{i, j, k, l}, {j, i, k, l}, {i, j, l, k}, {j, i, l, k},
                           {k, l, i, j}, {l, k, i, j}, {k, l, j, i}, {l, k, j, i}};
    return {unique.begin(), unique.end()};
}

Index storage_key(Index x, Storage storage) {
    auto swap_first = [&] {
        if (x[1] < x[0])
            std::swap(x[0], x[1]);
    };
    auto swap_second = [&] {
        if (x[3] < x[2])
            std::swap(x[2], x[3]);
    };
    auto swap_pairs = [&] {
        if (std::array{x[2], x[3]} < std::array{x[0], x[1]}) {
            std::swap(x[0], x[2]);
            std::swap(x[1], x[3]);
        }
    };
    switch (storage) {
    case Storage::compact_eightfold:
        swap_first();
        swap_second();
        swap_pairs();
        break;
    case Storage::within_both_pairs_fourfold:
        swap_first();
        swap_second();
        break;
    case Storage::first_pair_twofold:
        swap_first();
        break;
    case Storage::second_pair_twofold:
        swap_second();
        break;
    case Storage::pair_exchange_twofold:
        swap_pairs();
        break;
    }
    return x;
}

std::vector<SourceIntegral> base_two_body() {
    return {
        {{0, 1, 2, 3}, 0.75},  // generic orbit of eight
        {{0, 0, 1, 2}, -0.25}, // one degenerate pair: orbit of four
        {{0, 0, 1, 1}, 0.5},   // pair exchange only: orbit of two
        {{0, 1, 0, 1}, 0.125}, // equal non-diagonal pairs: orbit of four
        {{2, 2, 2, 2}, -0.4},  // fully degenerate orbit of one
        {{0, 2, 1, 3}, 0.0},   // explicit zero remains an owned orbit
    };
}

std::string coefficient(double value, std::size_t row) {
    std::ostringstream out;
    out << std::scientific << std::setprecision(17) << value;
    auto text = out.str();
    const auto exponent = text.find('e');
    if (exponent != std::string::npos)
        text[exponent] = row % 2U == 0U ? 'D' : 'd';
    return text;
}

std::string make_input(Storage storage, std::size_t& one_rows, std::size_t& two_rows) {
    std::vector<SourceIntegral> rows;
    for (const auto& source : base_two_body()) {
        std::set<Index> emitted;
        for (const auto& member : orbit(source.index)) {
            if (emitted.insert(storage_key(member, storage)).second)
                rows.push_back({member, source.coefficient});
        }
    }
    std::rotate(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(rows.size() / 3U),
                rows.end());
    std::reverse(rows.begin(), rows.end());

    std::ostringstream out;
    out << "&FCI NORB=4, NELEC=2,\n ORBSYM=1,1,1,1, MS2=0, ISYM=1\n /\n";
    std::size_t row = 0;
    for (const auto& source : rows) {
        out << coefficient(source.coefficient, row++) << ' ';
        for (const int index : source.index)
            out << index + 1 << ' ';
        out << "\n";
    }
    two_rows = rows.size();

    out << "-1.25d+00 4 4 0 0\n";
    out << "+2.5D-01 3 1 0 0\n";
    one_rows = 2U;
    if (storage != Storage::compact_eightfold) {
        out << "+2.5d-01 1 3 0 0\n";
        ++one_rows;
    }
    out << "# a body comment does not alter source-record telemetry\n\n";
    out << "+1.75D+00 0 0 0 0\n";
    if (storage == Storage::pair_exchange_twofold)
        out << "+1.75d+00 0 0 0 0\n";
    return out.str();
}

api::DMRGOpts valid_request() {
    api::DMRGOpts request{vibemaquis::FcidumpText{""}, api::Su2Sector{0}};
    request.max_bond_dims = {4U};
    return request;
}

api::FcidumpData expected_integrals() {
    api::FcidumpData out;
    out.norb = 4U;
    out.nelec = 2;
    out.ms2 = 0;
    out.orbsym = {1, 1, 1, 1};
    out.core_energy = 1.75;
    out.one_body = api::OneBody(4U, 4U);
    out.one_body.fill(0.0);
    out.one_body(3, 3) = -1.25;
    out.one_body(2, 0) = out.one_body(0, 2) = 0.25;
    out.two_body.norb = 4U;
    out.two_body.data.assign(std::size_t{4} * 4U * 4U * 4U, 0.0);
    for (const auto& source : base_two_body())
        for (const auto& member : orbit(source.index))
            out.two_body(static_cast<std::size_t>(member[0]), static_cast<std::size_t>(member[1]),
                         static_cast<std::size_t>(member[2]), static_cast<std::size_t>(member[3])) =
                source.coefficient;
    return out;
}

void require_dense_equal(const api::FcidumpData& actual, const api::FcidumpData& expected) {
    REQUIRE(actual.norb == expected.norb);
    REQUIRE(actual.nelec == expected.nelec);
    REQUIRE(actual.ms2 == expected.ms2);
    REQUIRE(actual.orbsym == expected.orbsym);
    REQUIRE(actual.core_energy == expected.core_energy);
    for (std::size_t i = 0; i < actual.norb; ++i)
        for (std::size_t j = 0; j < actual.norb; ++j)
            REQUIRE(actual.one_body(i, j) == expected.one_body(i, j));
    REQUIRE(actual.two_body.data == expected.two_body.data);
}

void require_terms_equal(const std::vector<api::TaggedTerm>& actual,
                         const std::vector<api::TaggedTerm>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t n = 0; n < actual.size(); ++n) {
        CAPTURE(n);
        REQUIRE(actual[n].coefficient == expected[n].coefficient);
        REQUIRE(actual[n].topology == expected[n].topology);
        REQUIRE(actual[n].source_indices == expected[n].source_indices);
        REQUIRE(actual[n].factor_count == expected[n].factor_count);
        for (std::size_t f = 0; f < actual[n].factor_count; ++f)
            REQUIRE(actual[n].factors[f] == expected[n].factors[f]);
        REQUIRE(actual[n].bond_spins == expected[n].bond_spins);
    }
}

std::string minimal_body(std::string_view body) {
    return "&FCI NORB=4, NELEC=2, MS2=0, ORBSYM=1,1,1,1, ISYM=1 &END\n" + std::string(body);
}

void require_rejected(std::string_view body) {
    REQUIRE_THROWS_AS(api::dmrg_detail::parse_fcidump(minimal_body(body)),
                      api::dmrg_detail::ValidationError);
}

class FailingAfterContentStreamBuffer final : public std::streambuf {
public:
    explicit FailingAfterContentStreamBuffer(std::string content) : content_(std::move(content)) {
        setg(content_.data(), content_.data(), content_.data() + content_.size());
    }

private:
    int_type underflow() override { throw std::ios_base::failure("injected input failure"); }

    std::string content_;
};

} // namespace

TEST_CASE("vibemaquis FCIDUMP headers enforce the parser trust boundary",
          "[vibemaquis][fcidump][header][validation]") {
    struct Success {
        const char* name;
        const char* input;
        std::size_t norb;
        int nelec;
        int ms2;
        std::vector<int> orbsym;
    };
    const std::array successes{
        Success{"whitespace, decoy keys, and optional defaults",
                "\t&FCI XNORB=99, NORB \t = 2, XNELEC=99, NELEC\n =\t2, "
                "XMS2=7, XISYM=8, XORBSYM=8,8 &END\n",
                2U,
                2,
                0,
                {}},
        Success{"signed integer list",
                "&FCI NORB=2, NELEC=+2, MS2=-0, "
                "ORBSYM=+1,+8, ISYM=+8 &END\n",
                2U,
                2,
                0,
                {1, 8}},
        Success{
            "ISYM ignored in any numbering", "&FCI NORB=2, NELEC=2, ISYM=0 &END\n", 2U, 2, 0, {}},
    };
    for (const auto& test : successes) {
        CAPTURE(test.name);
        const auto parsed = api::dmrg_detail::parse_fcidump(test.input);
        REQUIRE(parsed.integrals.norb == test.norb);
        REQUIRE(parsed.integrals.nelec == test.nelec);
        REQUIRE(parsed.integrals.ms2 == test.ms2);
        REQUIRE(parsed.integrals.orbsym == test.orbsym);
    }

    struct Failure {
        const char* name;
        const char* input;
        const char* message;
    };
    const std::array failures{
        Failure{"missing NORB", "&FCI NELEC=2 &END\n", "FCIDUMP line 1: header is missing NORB"},
        Failure{"missing NELEC", "&FCI NORB=2 &END\n", "FCIDUMP line 1: header is missing NELEC"},
        Failure{"zero NORB", "&FCI NORB=0, NELEC=0 &END\n",
                "FCIDUMP line 1: NORB must be positive"},
        Failure{"NORB int overflow", "&FCI NORB=2147483648, NELEC=2 &END\n",
                "FCIDUMP line 1: header integer is out of range"},
        Failure{"NORB decimal overflow",
                "&FCI NORB=999999999999999999999999999999999999, NELEC=2 &END\n",
                "FCIDUMP line 1: header integer is out of range"},
        Failure{"checked dense-size overflow", "&FCI NORB=65536, NELEC=2 &END\n",
                "FCIDUMP line 1: dense integral N^4 size overflows"},
        Failure{"negative NELEC", "&FCI NORB=2, NELEC=-1 &END\n",
                "FCIDUMP line 1: NELEC is outside the active-space range"},
        Failure{"NELEC above capacity", "&FCI NORB=2, NELEC=5 &END\n",
                "FCIDUMP line 1: NELEC is outside the active-space range"},
        Failure{"ORBSYM wrong length", "&FCI NORB=2, NELEC=2, ORBSYM=1 &END\n",
                "FCIDUMP line 1: ORBSYM length must equal NORB"},
        Failure{"ORBSYM below range", "&FCI NORB=2, NELEC=2, ORBSYM=0,1 &END\n",
                "FCIDUMP line 1: ORBSYM entries must be in [1,8]"},
        Failure{"ORBSYM above range", "&FCI NORB=2, NELEC=2, ORBSYM=1,9 &END\n",
                "FCIDUMP line 1: ORBSYM entries must be in [1,8]"},
        Failure{"malformed ORBSYM", "&FCI NORB=2, NELEC=2, ORBSYM=1,+ &END\n",
                "FCIDUMP line 1: header has malformed ORBSYM"},
        Failure{"ORBSYM integer overflow", "&FCI NORB=2, NELEC=2, ORBSYM=1,2147483648 &END\n",
                "FCIDUMP line 1: header list integer is out of range"},
        Failure{"fractional NELEC", "&FCI NORB=2, NELEC=2.5 &END\n",
                "FCIDUMP line 1: header has malformed NELEC"},
        Failure{"NORB with trailing text", "&FCI NORB=2garbage, NELEC=2 &END\n",
                "FCIDUMP line 1: header has malformed NORB"},
        Failure{"ORBSYM entry with trailing text", "&FCI NORB=2, NELEC=2, ORBSYM=1,1x &END\n",
                "FCIDUMP line 1: header has malformed ORBSYM"},
        Failure{"key inside another identifier", "&FCI BAD_NORB=2, NELEC=2 &END\n",
                "FCIDUMP line 1: header is missing NORB"},
        Failure{"unrestricted integrals", "&FCI NORB=2, NELEC=2, IUHF=1 &END\n",
                "FCIDUMP line 1: unrestricted (IUHF) integrals are not supported"},
        Failure{"repeated key", "&FCI NORB=2, NELEC=2, NELEC=1 &END\n",
                "FCIDUMP line 1: header repeats NELEC"},
    };
    for (const auto& test : failures) {
        CAPTURE(test.name);
        REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump(test.input),
                            Catch::Matchers::StartsWith(test.message));
    }
}

TEST_CASE("vibemaquis canonical FCIDUMP storage variants have identical dense and lowered action",
          "[vibemaquis][fcidump][canonical]") {
    const auto expected = expected_integrals();
    const std::vector<api::PG> irreps(4U, api::PG{0});
    std::vector<api::IntegralRecord> source_records{
        {{-1, -1, -1, -1}, 1.75}, {{3, 3, -1, -1}, -1.25}, {{2, 0, -1, -1}, 0.25}};
    for (const auto& source : base_two_body())
        if (source.coefficient != 0.0)
            source_records.push_back({source.index, source.coefficient});
    const auto expected_action = dense::dense_second_quantized(4U, source_records);
    const std::array variants{Storage::compact_eightfold, Storage::within_both_pairs_fourfold,
                              Storage::first_pair_twofold, Storage::second_pair_twofold,
                              Storage::pair_exchange_twofold};

    for (const auto storage : variants) {
        std::size_t expected_one_rows = 0U;
        std::size_t expected_two_rows = 0U;
        const auto parsed = api::dmrg_detail::parse_fcidump(
            make_input(storage, expected_one_rows, expected_two_rows));
        CAPTURE(static_cast<int>(storage), expected_one_rows, expected_two_rows);
        REQUIRE(parsed.one_body_nrecords == expected_one_rows);
        REQUIRE(parsed.two_body_nrecords == expected_two_rows);
        require_dense_equal(parsed.integrals, expected);
        const auto parsed_terms = api::lower_integrals(parsed.integrals, irreps);
        REQUIRE(dense::max_difference(dense::dense_tagged_terms(irreps, parsed_terms),
                                      expected_action) <= 1.0e-12);
    }
}

TEST_CASE("vibemaquis dense FCIDUMP overload consumes each materialized orbit once",
          "[vibemaquis][fcidump][lowering]") {
    const auto dense = expected_integrals();
    const std::vector<api::PG> irreps(4U, api::PG{0});
    std::vector<api::IntegralRecord> records{
        {{-1, -1, -1, -1}, 1.75}, {{3, 3, -1, -1}, -1.25}, {{2, 0, -1, -1}, 0.25}};
    for (const auto& source : base_two_body())
        if (source.coefficient != 0.0)
            records.push_back({source.index, source.coefficient});
    require_terms_equal(api::lower_integrals(dense, irreps),
                        api::lower_integrals(4U, irreps, records));
}

TEST_CASE("vibemaquis FCIDUMP canonical owners coalesce equal rows and reject conflicts",
          "[vibemaquis][fcidump][conflict]") {
    auto parsed = api::dmrg_detail::parse_fcidump(
        minimal_body("0.5 1 2 3 4\n0.5 4 3 2 1\n-0.25 1 3 0 0\n-0.25 3 1 0 0\n"
                     "1.75 0 0 0 0\n1.75 0 0 0 0\n"));
    REQUIRE(parsed.two_body_nrecords == 2U);
    REQUIRE(parsed.one_body_nrecords == 2U);
    REQUIRE(parsed.integrals.two_body(0, 1, 2, 3) == 0.5);
    REQUIRE(parsed.integrals.one_body(0, 2) == -0.25);
    REQUIRE(parsed.integrals.core_energy == 1.75);

    const auto all_mates =
        api::dmrg_detail::parse_fcidump(minimal_body("+0.0 1 2 3 4\n-0.0 2 1 3 4\n+0.0 1 2 4 3\n"
                                                     "-0.0 2 1 4 3\n+0.0 3 4 1 2\n-0.0 4 3 1 2\n"
                                                     "+0.0 3 4 2 1\n-0.0 4 3 2 1\n"));
    REQUIRE(all_mates.two_body_nrecords == 8U);
    REQUIRE(all_mates.integrals.two_body(0, 1, 2, 3) == 0.0);

    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(
            minimal_body("0.5 1 2 3 4\n# retained body row\n0.6 4 3 2 1\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 4: two-body symmetry conflict with line 2"));
    // Mates within the relative tolerance (a last-bit difference, as 4-fold exports write)
    // are accepted and the first value is kept; a larger difference is a conflict.
    const auto last_bit = api::dmrg_detail::parse_fcidump(
        minimal_body("0.5 1 2 3 4\n0.5 4 3 2 1\n0.5000000000000001 2 1 4 3\n"
                     "-0.25 1 3 0 0\n-0.25000000000000006 3 1 0 0\n"
                     "1.75 0 0 0 0\n1.7500000000000002 0 0 0 0\n"));
    REQUIRE(last_bit.integrals.two_body(1, 0, 3, 2) == 0.5);
    REQUIRE(last_bit.integrals.one_body(2, 0) == -0.25);
    REQUIRE(last_bit.integrals.core_energy == 1.75);
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(
            minimal_body("0.5 1 2 3 4\n0.5 4 3 2 1\n0.50000000001 2 1 4 3\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 4: two-body symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("-0.25 1 3 0 0\n-0.5 3 1 0 0\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: one-body symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("1.75 0 0 0 0\n2.0 0 0 0 0\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: core symmetry conflict with line 2"));

    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("0.0 1 2 3 4\n0.25 4 3 2 1\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: two-body symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("0.25 1 2 3 4\n-0.0 4 3 2 1\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: two-body symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("0.0 1 3 0 0\n0.25 3 1 0 0\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: one-body symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("0.25 1 3 0 0\n0.0 3 1 0 0\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: one-body symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("0.0 0 0 0 0\n0.25 0 0 0 0\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: core symmetry conflict with line 2"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(minimal_body("0.25 0 0 0 0\n0.0 0 0 0 0\n")),
        Catch::Matchers::StartsWith("FCIDUMP line 3: core symmetry conflict with line 2"));
}

TEST_CASE("vibemaquis FCIDUMP body syntax and sentinels fail closed",
          "[vibemaquis][fcidump][validation]") {
    require_rejected("0.5 1 2 0 3\n");
    require_rejected("0.5 5 0 0 0\n");
    require_rejected("0.5 -1 2 0 0\n");
    require_rejected("0.5 5 2 0 0\n");
    require_rejected("0.5 1 2 3\n");
    require_rejected("0.5 1 2 3 4 trailing\n");
    require_rejected("nan 1 2 3 4\n");
    require_rejected("inf 1 2 3 4\n");
    require_rejected("1e999 1 2 3 4\n");
    require_rejected("0.5 1 2 3 4 5\n");

    const auto parsed = api::dmrg_detail::parse_fcidump(
        "&FCI NORB=4,\n NELEC=2, MS2=0,\n ORBSYM=1,1,1,1, ISYM=1\n &END\n"
        "! comment\n\n1.0d-01 1 1 0 0 # inline body comment\n-0.5 2 0 0 0\n");
    REQUIRE(parsed.one_body_nrecords == 1U); // the orbital energy (2 0 0 0) is not one
    REQUIRE(parsed.integrals.one_body(0, 0) == 0.1);
    REQUIRE(parsed.integrals.core_energy == 0.0);
}

TEST_CASE("vibemaquis tagged FCIDUMP sources retain trust-boundary validation",
          "[vibemaquis][fcidump][source]") {
    STATIC_REQUIRE(std::is_default_constructible_v<api::DMRGOpts>);
    api::FcidumpSource empty = api::FcidumpText{""};
    REQUIRE_THROWS_AS(api::dmrg_detail::validate_fcidump_source(empty),
                      api::dmrg_detail::ValidationError);
    empty = api::FcidumpText{std::string{"header\0tail", 11U}};
    REQUIRE_THROWS_AS(api::dmrg_detail::validate_fcidump_source(empty),
                      api::dmrg_detail::ValidationError);
    empty = api::FcidumpPath{std::filesystem::path{std::string{"path\0tail", 9U}}};
    REQUIRE_THROWS_AS(api::dmrg_detail::validate_fcidump_source(empty),
                      api::dmrg_detail::ValidationError);
}

TEST_CASE("vibemaquis FCIDUMP dialect accepts exact case-insensitive FCI tokens only",
          "[vibemaquis][fcidump][dialect]") {
    for (const std::string_view header : {
             "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n",
             "&fci NORB=2, NELEC=2, MS2=0, ORBSYM=1 1, ISYM=1 /\n",
             "! header comment\n &FcI NORB=2, # inline comment\n NELEC=2, MS2=0,\n ORBSYM=1,1, "
             "ISYM=1 &eNd\n",
         }) {
        const auto parsed =
            api::dmrg_detail::parse_fcidump(std::string(header) + "1.0D-1 1 1 0 0\n");
        REQUIRE(parsed.one_body_nrecords == 1U);
        REQUIRE(parsed.integrals.one_body(0, 0) == 0.1);
    }

    for (const std::string_view header : {
             "$FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 $END\n",
             "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 /END\n",
             "prefix &FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n",
             "&FCI_SUFFIX NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 &END\n",
             "&FCI NORB=2, NELEC=2, MS2=0, ORBSYM=1,1, ISYM=1 value&ENDmore\n",
         })
        REQUIRE_THROWS_AS(api::dmrg_detail::parse_fcidump(header),
                          api::dmrg_detail::ValidationError);
}

TEST_CASE("vibemaquis InputPolicy rejects invalid requests before DMRG work",
          "[vibemaquis][dmrg][input-policy][validation]") {
    using Action = void (*)(api::DMRGOpts&, api::FcidumpData&);
    struct Failure {
        const char* name;
        Action action;
        const char* message;
    };
    const std::array failures{
        Failure{"missing FCIDUMP source",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    static_cast<void>(api::dmrg_detail::load_dmrg_input(request, nullptr));
                },
                "FCIDUMP source is empty"},
        Failure{"MS2 projection out of range",
                [](api::DMRGOpts& request, api::FcidumpData& integrals) {
                    integrals.ms2 = std::numeric_limits<int>::min();
                    static_cast<void>(api::dmrg_detail::normalize_and_validate(request, integrals));
                },
                "FCIDUMP MS2 projection is out of range"},
        Failure{"zero orbitals",
                [](api::DMRGOpts& request, api::FcidumpData& integrals) {
                    integrals.norb = 0U;
                    static_cast<void>(api::dmrg_detail::normalize_and_validate(request, integrals));
                },
                "DMRG runs require at least one orbital"},
        Failure{"trivial ORBSYM with nontrivial irrep",
                [](api::DMRGOpts& request, api::FcidumpData& integrals) {
                    request.sector.irrep = 2;
                    static_cast<void>(api::dmrg_detail::normalize_and_validate(request, integrals));
                },
                "irrep must be 1 without a nontrivial FCIDUMP ORBSYM"},
        Failure{"nontrivial irrep missing ORBSYM",
                [](api::DMRGOpts& request, api::FcidumpData& integrals) {
                    request.sector.irrep = 2;
                    integrals.orbsym.clear();
                    static_cast<void>(api::dmrg_detail::normalize_and_validate(request, integrals));
                },
                "irrep must be 1 without a nontrivial FCIDUMP ORBSYM"},
        Failure{"irrep out of range",
                [](api::DMRGOpts& request, api::FcidumpData& integrals) {
                    request.sector.irrep = 9;
                    static_cast<void>(api::dmrg_detail::normalize_and_validate(request, integrals));
                },
                "irrep must be in [1,8]"},
        Failure{"bond dimension containing zero",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.max_bond_dims = {4U, 0U};
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.bond_dims.max must contain positive entries"},
        Failure{"bond floor containing zero",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.min_bond_dims = {0U};
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.bond_dims.min must contain positive entries"},
        Failure{"empty bond floor",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.min_bond_dims.clear();
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.bond_dims.min must contain positive entries"},
        // The floor's repeated last entry exceeds the cap's third: sweep 2 compares 8 with 4.
        Failure{"bond floor above the cap in a later sweep",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.max_bond_dims = {16U, 8U, 4U};
                    request.min_bond_dims = {2U, 8U};
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.bond_dims.min must not exceed dmrg.bond_dims.max in any sweep"},
        Failure{"maximum sweeps zero",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.max_sweeps = 0U;
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.sweeps.max must be positive"},
        Failure{"Davidson maximum zero",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.davidson_max_iterations = 0U;
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.davidson.max_iterations is outside the supported range"},
        Failure{"Davidson maximum above int range",
                [](api::DMRGOpts& request, api::FcidumpData&) {
                    request.davidson_max_iterations =
                        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1U;
                    api::dmrg_detail::validate_common_request_controls(request);
                },
                "dmrg.davidson.max_iterations is outside the supported range"},
        Failure{"orbital order wrong length",
                [](api::DMRGOpts& request, api::FcidumpData& integrals) {
                    request.orbital_order = {0U, 1U, 2U};
                    api::dmrg_detail::validate_order(request.orbital_order, integrals.norb);
                },
                "orbital order length must equal NORB"},
    };

    for (const auto& test : failures) {
        auto request = valid_request();
        auto integrals = expected_integrals();
        CAPTURE(test.name);
        try {
            test.action(request, integrals);
            FAIL("expected InputPolicy validation failure");
        } catch (const api::dmrg_detail::ValidationError& error) {
            REQUIRE(std::string_view{error.what()}.starts_with(test.message));
        }
    }
}

TEST_CASE("vibemaquis retained FCIDUMP parse-only record counts stay fixed",
          "[vibemaquis][fcidump][retained]") {
    struct Case {
        const char* path;
        std::size_t one;
        std::size_t two;
        std::size_t lowered_terms;
    };
    const std::array cases{
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas44.fcidump", 4U, 16U, 33U},
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas66.fcidump", 6U, 45U, 109U},
        Case{VM_TEST_SOURCE_DIR "/tests/data/c2-ccpvdz-cas88.fcidump", 10U, 122U, 333U},
    };
    for (const auto& test : cases) {
        const auto parsed = api::dmrg_detail::parse_fcidump_file(test.path);
        CAPTURE(test.path);
        REQUIRE(parsed.one_body_nrecords == test.one);
        REQUIRE(parsed.two_body_nrecords == test.two);
        const std::vector<api::PG> irreps(parsed.integrals.norb, api::PG{0});
        REQUIRE(api::lower_integrals(parsed.integrals, irreps).size() == test.lowered_terms);
    }
}

TEST_CASE("vibemaquis accepts NORB 33 and rejects impossible dense sizes before allocation",
          "[vibemaquis][fcidump][size]") {
    const auto parsed =
        api::dmrg_detail::parse_fcidump("&FCI NORB=33, NELEC=2, MS2=0, ISYM=1 &END\n");
    REQUIRE(parsed.integrals.norb == 33U);
    REQUIRE(parsed.integrals.one_body.size() == std::size_t{33} * 33U);
    REQUIRE(parsed.integrals.two_body.data.size() == std::size_t{33} * 33U * 33U * 33U);

    REQUIRE_THROWS_AS(
        api::dmrg_detail::checked_dense_integral_counts(std::numeric_limits<std::size_t>::max()),
        api::dmrg_detail::ValidationError);
}

TEST_CASE("vibemaquis FCIDUMP stream and text inputs report deterministic host failures",
          "[vibemaquis][fcidump][input-error]") {
    REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump(std::string_view{}),
                        Catch::Matchers::StartsWith("FCIDUMP line 1: input is empty"));
    REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump("! comment\n# another comment\n"),
                        Catch::Matchers::StartsWith("FCIDUMP line 1: header has no FCI namelist"));

    std::istringstream bad_header;
    bad_header.setstate(std::ios::badbit);
    REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump(bad_header),
                        Catch::Matchers::StartsWith("FCIDUMP line 1: input read failed"));

    FailingAfterContentStreamBuffer buffer(minimal_body("0.5 1 2 3 4\n"));
    std::istream bad_body(&buffer);
    REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump(bad_body),
                        Catch::Matchers::StartsWith("FCIDUMP line 2: input read failed"));

    const auto missing_path =
        std::filesystem::temp_directory_path() /
        ("vibemaquis-missing-fcidump-" + std::to_string(::getpid()) + "-input-error");
    std::filesystem::remove(missing_path);
    REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump_file(missing_path),
                        Catch::Matchers::StartsWith("cannot open FCIDUMP path"));
}

TEST_CASE("vibemaquis FCIDUMP diagnostics use absolute physical lines",
          "[vibemaquis][fcidump][diagnostics]") {
    REQUIRE_THROWS_WITH(api::dmrg_detail::parse_fcidump(
                            "! preface\n&FCI NORB=2,\n NELEC=oops, MS2=0, ISYM=1 &END\n"),
                        Catch::Matchers::StartsWith("FCIDUMP line 3: header has malformed NELEC"));
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump(
            "! preface\n&FCI NORB=2,\n NELEC=2, MS2=0,\n ISYM=1\n &END\n! body\nnot a record\n"),
        Catch::Matchers::StartsWith("FCIDUMP line 7: malformed integral record"));

    const auto path = std::filesystem::temp_directory_path() /
                      ("vibemaquis-bad-fcidump-" + std::to_string(::getpid()));
    {
        std::ofstream output(path);
        output << "! preface\n&FCI NORB=2, NELEC=2, MS2=0, ISYM=1 &END\nnot a record\n";
    }
    REQUIRE_THROWS_WITH(
        api::dmrg_detail::parse_fcidump_file(path),
        Catch::Matchers::StartsWith(path.string() + ":3: malformed integral record"));
    std::filesystem::remove(path);
}

TEST_CASE("vibemaquis streams FCIDUMP files larger than 128 MiB",
          "[vibemaquis][fcidump][streaming]") {
    const auto path = std::filesystem::temp_directory_path() /
                      ("vibemaquis-large-fcidump-" + std::to_string(::getpid()));
    {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        REQUIRE(output);
        output << "&FCI NORB=2, NELEC=2, MS2=0, ISYM=1 &END\n";
        const std::string comment(1022U, 'x');
        for (std::size_t line = 0U; line < 131073U; ++line)
            output << '!' << comment << '\n';
    }
    REQUIRE(std::filesystem::file_size(path) > (128U << 20U));
    const auto parsed = api::dmrg_detail::parse_fcidump_file(path);
    REQUIRE(parsed.integrals.norb == 2U);
    std::filesystem::remove(path);
}

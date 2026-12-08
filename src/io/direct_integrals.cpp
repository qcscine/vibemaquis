#include "io/direct_integrals.hpp"
#include "base/call_site.hpp"
#include "base/text.hpp"
#include "dmrg/hamiltonian/integrals.hpp"

#include "dmrg/support/checked_size.hpp"
#include "dmrg/support/errors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <new>
#include <source_location>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vibemaquis::dmrg_detail {
namespace {

std::pair<std::size_t, std::size_t> decode_pair(std::size_t packed) {
    std::size_t a = 0U;
    while (checked_npairs(a + 1U, "packed pair") <= packed)
        ++a;
    return {a, packed - direct_pair_index(a, 0U)};
}

template <typename Values>
std::string values_text(const Values& values) {
    std::ostringstream out;
    out << '(';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0U)
            out << ',';
        out << values[i];
    }
    return out << ')', out.str();
}

template <typename Left, typename Right>
std::string conflict_text(std::string_view name, const Left& left_index, double left,
                          const Right& right_index, double right) {
    std::ostringstream out;
    out << std::setprecision(17) << name << " symmetry conflict: first mate "
        << values_text(left_index) << '=' << left << ", expected " << values_text(right_index)
        << '=' << right << " within relative tolerance " << integral_symmetry_tolerance;
    return out.str();
}

void require_finite(double value, std::string_view kind,
                    std::source_location where = std::source_location::current()) {
    if (!std::isfinite(value))
        throw ValidationError("direct integral input contains a nonfinite " + std::string(kind) +
                              ": value " + vm::base::text(value) + vm::base::call_site(where));
}

std::size_t view_offset(const StridedDoubleView& view, std::span<const std::size_t> index) {
    std::size_t offset = 0U;
    for (std::size_t axis = 0; axis < index.size(); ++axis) {
        const auto stride = static_cast<std::size_t>(view.byte_strides[axis]);
        offset += checked_size_multiply(index[axis], stride, "direct buffer offset");
    }
    return offset;
}

double read_value(const StridedDoubleView& view, std::span<const std::size_t> index) {
    double value = 0.0;
    const auto* bytes = static_cast<const std::byte*>(view.data);
    std::memcpy(&value, bytes + view_offset(view, index), sizeof(value));
    return value;
}

template <std::size_t Rank>
double read_value(const StridedDoubleView& view, const std::array<std::size_t, Rank>& index) {
    return read_value(view, std::span<const std::size_t>(index));
}

bool strides_equal(const StridedDoubleView& view, std::span<const std::int64_t> expected) {
    return view.byte_strides.size() == expected.size() &&
           std::equal(expected.begin(), expected.end(), view.byte_strides.begin());
}

void validate_view_basics(const StridedDoubleView& view, std::string_view name) {
    if (view.data == nullptr)
        throw ValidationError(std::string(name) + " buffer pointer is null");
    if (view.shape.empty() || view.shape.size() != view.byte_strides.size())
        throw ValidationError(std::string(name) + " shape/stride rank is malformed: shape rank " +
                              vm::base::text(view.shape.size()) + ", stride count " +
                              vm::base::text(view.byte_strides.size()));
    if (reinterpret_cast<std::uintptr_t>(view.data) % alignof(double) != 0U)
        throw ValidationError(std::string(name) + " buffer is not double-aligned: address " +
                              vm::base::text(reinterpret_cast<std::uintptr_t>(view.data)) +
                              ", required alignment " + vm::base::text(alignof(double)));
    for (const auto extent : view.shape)
        if (extent == 0U)
            throw ValidationError(std::string(name) + " buffer has an empty axis: shape " +
                                  values_text(view.shape));
    for (const auto stride : view.byte_strides)
        if (stride <= 0 || stride % static_cast<std::int64_t>(sizeof(double)) != 0)
            throw ValidationError(std::string(name) +
                                  " strides must be positive and element-aligned: byte strides " +
                                  values_text(view.byte_strides));
}

} // namespace

static ParsedInput canonicalize_direct_integrals_impl(const DirectIntegralInput& input) {
    static_assert(sizeof(double) == 8U);
    static_assert(std::numeric_limits<double>::is_iec559);
    if (input.norb == 0U)
        throw ValidationError("direct NORB must be positive: got " + vm::base::text(input.norb));
    if (input.norb > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        throw ValidationError("direct NORB exceeds the internal charge representation: got " +
                              vm::base::text(input.norb));
    if (input.nelec < 0 ||
        static_cast<std::int64_t>(input.nelec) > 2LL * static_cast<std::int64_t>(input.norb))
        throw ValidationError("direct NELEC is outside the active-space range: NELEC = " +
                              vm::base::text(input.nelec) + ", allowed 0 to " +
                              vm::base::text(2LL * static_cast<std::int64_t>(input.norb)) +
                              " for NORB = " + vm::base::text(input.norb));
    if (input.orbsym.size() != input.norb)
        throw ValidationError(
            "direct ORBSYM length received " + std::to_string(input.orbsym.size()) +
            "; expected NORB=" + std::to_string(input.norb) + " for group " + input.group_name);
    for (std::size_t orbital = 0; orbital < input.orbsym.size(); ++orbital)
        if (input.orbsym[orbital] < 1 || input.orbsym[orbital] > 8)
            throw ValidationError("direct ORBSYM[" + std::to_string(orbital) + "] received " +
                                  std::to_string(input.orbsym[orbital]) + " for group " +
                                  input.group_name + "; expected input irrep in [1,8]");
    if (input.target_spin_twice < 0)
        throw ValidationError("direct target spin must be nonnegative: got " +
                              vm::base::text(input.target_spin_twice));
    static constexpr std::array<std::string_view, 8> groups{"c1", "ci",  "c2",  "cs",
                                                            "d2", "c2v", "c2h", "d2h"};
    if (std::find(groups.begin(), groups.end(), input.group_name) == groups.end())
        throw ValidationError("direct group received '" + input.group_name +
                              "'; expected one of c1, ci, c2, cs, d2, c2v, c2h, d2h");
    require_finite(input.ecore, "core energy");

    validate_view_basics(input.h1e, "h1e");
    validate_view_basics(input.eri, "eri");

    const auto n = input.norb;
    const auto [n2, n4] = checked_dense_integral_counts(n);
    const auto n3 = checked_size_multiply(n2, n, "direct n^3");
    const auto npair = checked_npairs(n, "direct pair");
    const auto n8 = checked_npairs(npair, "direct pair-of-pair");
    const auto n2_bytes = checked_vector_bytes<double>(n2, "one-body owner");
    const auto n4_bytes = checked_vector_bytes<double>(n4, "two-body owner");
    if (n4_bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        throw ValidationError(
            "direct dense strides exceed the int64 representation: two-body bytes " +
            vm::base::text(n4_bytes) + " for norb=" + vm::base::text(n));

    if (input.h1e.shape != std::vector<std::size_t>{n, n})
        throw ValidationError("h1e shape received " + values_text(input.h1e.shape) +
                              "; expected (" + std::to_string(n) + "," + std::to_string(n) +
                              ") for norb=" + std::to_string(n));
    const std::array<std::int64_t, 2> h1_c{static_cast<std::int64_t>(n * sizeof(double)),
                                           static_cast<std::int64_t>(sizeof(double))};
    const std::array<std::int64_t, 2> h1_f{static_cast<std::int64_t>(sizeof(double)),
                                           static_cast<std::int64_t>(n * sizeof(double))};
    const bool h1_is_c = strides_equal(input.h1e, h1_c);
    const bool h1_is_f = strides_equal(input.h1e, h1_f);
    if (!h1_is_c && !h1_is_f)
        throw ValidationError("h1e must be nonoverlapping C- or F-contiguous: byte strides " +
                              values_text(input.h1e.byte_strides) + ", norb=" + vm::base::text(n));
    if (input.h1e.byte_length != n2_bytes)
        throw ValidationError("h1e buffer byte length does not match its shape: received " +
                              vm::base::text(input.h1e.byte_length) + ", expected " +
                              vm::base::text(n2_bytes));

    DirectEriLayout layout;
    std::size_t eri_elements = 0U;
    if (input.eri.shape == std::vector<std::size_t>{n, n, n, n}) {
        const std::array<std::int64_t, 4> strides{static_cast<std::int64_t>(n3 * sizeof(double)),
                                                  static_cast<std::int64_t>(n2 * sizeof(double)),
                                                  static_cast<std::int64_t>(n * sizeof(double)),
                                                  static_cast<std::int64_t>(sizeof(double))};
        if (!strides_equal(input.eri, strides))
            throw ValidationError("full ERI must be nonoverlapping C-contiguous: byte strides " +
                                  values_text(input.eri.byte_strides) +
                                  ", norb=" + vm::base::text(n));
        layout = DirectEriLayout::full;
        eri_elements = n4;
    } else if (input.eri.shape == std::vector<std::size_t>{npair, npair}) {
        const std::array<std::int64_t, 2> strides{static_cast<std::int64_t>(npair * sizeof(double)),
                                                  static_cast<std::int64_t>(sizeof(double))};
        if (!strides_equal(input.eri, strides))
            throw ValidationError(
                "fourfold ERI must be nonoverlapping C-contiguous: byte strides " +
                values_text(input.eri.byte_strides) + ", norb=" + vm::base::text(n));
        layout = DirectEriLayout::fourfold;
        eri_elements = checked_size_multiply(npair, npair, "fourfold ERI");
    } else if (input.eri.shape == std::vector<std::size_t>{n8}) {
        const std::array<std::int64_t, 1> strides{static_cast<std::int64_t>(sizeof(double))};
        if (!strides_equal(input.eri, strides))
            throw ValidationError("eightfold ERI must be contiguous: byte strides " +
                                  values_text(input.eri.byte_strides) +
                                  ", norb=" + vm::base::text(n));
        layout = DirectEriLayout::eightfold;
        eri_elements = n8;
    } else {
        throw ValidationError("ERI shape received " + values_text(input.eri.shape) +
                              "; expected full (" + std::to_string(n) + "," + std::to_string(n) +
                              "," + std::to_string(n) + "," + std::to_string(n) + "), fourfold (" +
                              std::to_string(npair) + "," + std::to_string(npair) +
                              "), or eightfold (" + std::to_string(n8) + ")");
    }
    const auto eri_bytes = checked_vector_bytes<double>(eri_elements, "ERI source");
    if (input.eri.byte_length != eri_bytes)
        throw ValidationError("ERI buffer byte length does not match its shape: received " +
                              vm::base::text(input.eri.byte_length) + ", expected " +
                              vm::base::text(eri_bytes));

    ParsedInput parsed;
    auto& integrals = parsed.integrals;
    integrals.norb = n;
    integrals.nelec = input.nelec;
    integrals.ms2 = input.ms2;
    integrals.orbsym = input.orbsym;
    integrals.core_energy = normalized_zero(input.ecore);
    integrals.one_body = OneBody(n, n);
    integrals.one_body.fill(0.0);
    integrals.two_body.norb = n;
    integrals.two_body.data.assign(n4, 0.0);

    for (std::size_t packed = 0; packed < npair; ++packed) {
        const auto [a, b] = decode_pair(packed);
        const std::array<std::size_t, 2> representative{b, a};
        const std::array<std::size_t, 2> mate{a, b};
        const double value = read_value(input.h1e, representative);
        const double other = read_value(input.h1e, mate);
        require_finite(value, "one-body value");
        require_finite(other, "one-body value");
        if (!integral_mates_agree(value, other))
            throw ValidationError(conflict_text("h1e", representative, value, mate, other));
        const double stored = normalized_zero(value);
        integrals.one_body(a, b) = stored;
        integrals.one_body(b, a) = stored;
    }

    for (std::size_t high = 0; high < npair; ++high) {
        const auto [i, j] = decode_pair(high);
        for (std::size_t low = 0; low <= high; ++low) {
            const auto [k, l] = decode_pair(low);
            const auto orbit = two_body_orbit(i, j, k, l);
            double value = 0.0;
            if (layout == DirectEriLayout::full) {
                const auto representative = *std::min_element(orbit.begin(), orbit.end());
                value = read_value(input.eri, representative);
                require_finite(value, "two-body value");
                for (const auto& index : orbit) {
                    const double mate = read_value(input.eri, index);
                    require_finite(mate, "two-body value");
                    if (!integral_mates_agree(value, mate))
                        throw ValidationError(
                            conflict_text("full ERI", representative, value, index, mate));
                }
            } else if (layout == DirectEriLayout::fourfold) {
                const std::array<std::size_t, 2> representative{low, high};
                const std::array<std::size_t, 2> mate{high, low};
                value = read_value(input.eri, representative);
                const double other = read_value(input.eri, mate);
                require_finite(value, "two-body value");
                require_finite(other, "two-body value");
                if (!integral_mates_agree(value, other))
                    throw ValidationError(conflict_text("fourfold ERI pair-exchange",
                                                        representative, value, mate, other));
            } else {
                const std::array<std::size_t, 1> index{direct_pair_index(high, low)};
                value = read_value(input.eri, index);
                require_finite(value, "two-body value");
            }
            assign_two_body_orbit(integrals.two_body, orbit, normalized_zero(value));
        }
    }

    parsed.one_body_nrecords = npair;
    parsed.two_body_nrecords = n8;
    return parsed;
}

ParsedInput canonicalize_direct_integrals(const DirectIntegralInput& input) {
    try {
        return canonicalize_direct_integrals_impl(input);
    } catch (const std::bad_alloc&) {
        throw ValidationError("direct integral allocation failed: norb=" +
                              vm::base::text(input.norb));
    } catch (const std::length_error&) {
        throw ValidationError("direct integral allocation exceeds container capacity: norb=" +
                              vm::base::text(input.norb));
    }
}

} // namespace vibemaquis::dmrg_detail
